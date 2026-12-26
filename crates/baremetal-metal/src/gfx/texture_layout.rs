//! CPU upload provenance by root allocation. A table can name more than a shader samples.
use super::*;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

pub fn metering() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::TRACE_TEXTURE_PLAIN.on())
}

fn optimize() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::TEXTURE_GPU_LAYOUT.on())
}

#[derive(Default)]
struct State {
    frame: u64,
    roots: FastMap<usize, Root>,
    count: [usize; 3],
    bytes: [usize; 3],
    viewed: usize,
    pending: VecDeque<(usize, u64)>,
    budget: Budget,
}

struct Root {
    format: MTLPixelFormat,
    class: usize,
    bytes: usize,
    viewed: bool,
    counted: Option<u64>,
    cpu: bool,
    movie: bool,
    last: Option<u64>,
    queued: Option<UploadTarget>,
}

fn state() -> Option<std::sync::MutexGuard<'static, State>> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    (metering() || optimize()).then(|| STATE.get_or_init(Default::default).lock().unwrap())
}

pub(super) fn created(id: usize, tex: &ProtocolObject<dyn MTLTexture>, d: &TextureDesc) {
    let Some(mut s) = state() else { return };
    let (block, bytes) = d.format.block();
    // Conservative superset of textures::film_plane, before the first upload.
    let movie = d.mips == 1 && bytes <= 2 && !d.unordered_access && !d.render_target;
    s.roots.insert(id, Root {
        format: tex.pixelFormat(),
        class: if block > 1 { 0 } else if d.format.is_depth() { 2 } else { 1 },
        bytes: MTLResource::allocatedSize(tex),
        viewed: false, counted: None, cpu: false, movie, last: None, queued: None,
    });
}

pub(super) fn dropped(id: usize) {
    if let Some(mut s) = state() {
        s.roots.remove(&id);
    }
}

pub(super) fn view(t: &Texture, format: MTLPixelFormat) {
    if !metering() { return; }
    let Some(mut s) = state() else { return };
    let frame = s.frame;
    if let Some(root) = s.roots.get_mut(&t.root_ptr)
        && root.format != format && !root.viewed
    {
        root.viewed = true;
        if root.class == 1 && root.counted == Some(frame) {
            s.viewed += 1;
        }
    }
}

pub fn named<'a>(textures: impl Iterator<Item = &'a Texture>) {
    let Some(mut s) = state() else { return };
    s.named(textures.map(|t| t.root_ptr));
}

impl State {
    fn named(&mut self, ids: impl Iterator<Item = usize>) {
        let frame = self.frame;
        for id in ids {
            let Some(r) = self.roots.get_mut(&id) else { continue };
            if !r.cpu || r.counted == Some(frame) {
                continue;
            }
            r.counted = Some(frame);
            self.count[r.class] += 1;
            self.bytes[r.class] += r.bytes;
            self.viewed += usize::from(r.class == 1 && r.viewed);
        }
    }
}

pub fn present() {
    let Some(mut s) = state() else { return };
    let mb = |n: usize| n as f64 / 1048576.0;
    if metering() {
        tracing::info!("texture classes [block, colour, depth] tex_plain_count={:?} tex_plain_mb={:.3?} tex_plain_viewed={}",
            s.count, s.bytes.map(mb), s.viewed);
    }
    if optimize() {
        tracing::info!("tex_gpu_layout={} tex_gpu_layout_mb={:.3}", s.budget.count, mb(s.budget.bytes));
    }
    s.frame += 1;
    s.count = [0; 3];
    s.bytes = [0; 3];
    s.viewed = 0;
    s.budget = Budget::default();
}

// GPU layout requests. Multiple levels, layers and row ranges in a picture form one upload.
#[derive(Default)]
struct Budget {
    count: usize,
    bytes: usize,
}

impl Budget {
    fn take(&mut self, bytes: usize) -> bool {
        if self.count >= 8 || bytes > (16 << 20) - self.bytes {
            return false;
        }
        self.count += 1;
        self.bytes += bytes;
        true
    }
}

fn eligible(class: usize, bytes: usize, movie: bool, last: Option<u64>, frame: u64) -> bool {
    class == 1 && !movie && bytes > 256 << 10 && bytes <= 16 << 20
        && last.is_none_or(|n| frame.saturating_sub(n) > 60)
}

pub(super) fn uploaded(tex: &ProtocolObject<dyn MTLTexture>, format: Format) {
    let Some(mut s) = state() else { return };
    let id = std::ptr::from_ref(tex).cast::<u8>() as usize;
    let frame = s.frame;
    let Some(r) = s.roots.get_mut(&id) else { return };
    r.cpu = true;
    let last = r.last.replace(frame);
    if !optimize() || last == Some(frame) {
        return;
    }
    r.queued = None;
    if eligible(r.class, r.bytes, r.movie, last, frame) {
        r.queued = Some(UploadTarget { tex: tex.retain(), format });
        s.pending.push_back((id, frame));
    }
}

pub(super) fn copied(t: &Texture) {
    if let Some(mut s) = state() {
        let frame = s.frame;
        if let Some(r) = s.roots.get_mut(&t.root_ptr) {
            r.cpu = false;
            r.last = Some(frame);
            r.queued = None;
        }
    }
}

// A detile blit replaces the destination itself. Keep its provenance until completion,
// but don't spend the budget on it while encoding that same copy.
pub(crate) fn replacing<'a>(textures: impl Iterator<Item = &'a ProtocolObject<dyn MTLTexture>>) {
    if !optimize() { return; }
    let Some(mut s) = state() else { return };
    for tex in textures {
        let id = std::ptr::from_ref(tex).cast::<u8>() as usize;
        if let Some(r) = s.roots.get_mut(&id) {
            r.queued = None;
        }
    }
}

pub(crate) fn encode(e: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
    if !optimize() {
        return;
    }
    let Some(mut s) = state() else { return };
    while s.budget.count < 8 && s.budget.bytes < 16 << 20 {
        let Some((id, frame)) = s.pending.pop_front() else { break };
        let Some(r) = s.roots.get_mut(&id) else { continue };
        if r.last != Some(frame) { continue; }
        let Some(target) = r.queued.take() else { continue };
        let bytes = r.bytes;
        if !s.budget.take(bytes) {
            s.roots.get_mut(&id).unwrap().queued = Some(target);
            s.pending.push_front((id, frame));
            break;
        }
        request(e, &target.tex);
    }
}

pub(super) fn request(e: &ProtocolObject<dyn MTLBlitCommandEncoder>, tex: &ProtocolObject<dyn MTLTexture>) {
    // SAFETY: the encoder is open and the caller holds this shared root texture through the call.
    unsafe { objc2::msg_send![e, optimizeContentsForGPUAccess: tex] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_count_cpu_roots_once_per_picture() {
        let mut s = State::default();
        for (id, class) in [0, 1, 2, 1].into_iter().enumerate() {
            s.roots.insert(id, Root {
                format: MTLPixelFormat::RGBA8Unorm,
                class, bytes: 2 << id, viewed: true, counted: None, cpu: id != 3,
                movie: false, last: None, queued: None,
            });
        }
        s.named([0, 1, 1, 2, 3].into_iter());
        s.named(0..4);
        assert_eq!(s.count, [1, 1, 1]);
        assert_eq!(s.bytes, [2, 4, 8]);
        assert_eq!(s.viewed, 1);
        s.frame += 1;
        s.named(1..2);
        assert_eq!(s.count, [1, 2, 1]);
    }

    #[test]
    fn only_large_cold_colour_uploads() {
        let n = (256 << 10) + 1;
        assert!(eligible(1, n, false, None, 0));
        assert!(!eligible(1, n - 1, false, None, 0));
        assert!(!eligible(1, n, true, None, 0));
        for class in [0, 2] {
            assert!(!eligible(class, n, false, None, 0));
        }
        assert!(!eligible(1, n, false, Some(5), 65));
        assert!(eligible(1, n, false, Some(5), 66));
        assert!(!eligible(1, (16 << 20) + 1, false, None, 0));
    }

    #[test]
    fn both_limits_apply_across_encoders_until_present() {
        let mut b = Budget::default();
        for _ in 0..8 { assert!(b.take(1 << 20)); }
        assert!(!b.take(1 << 20));
        b = Budget::default();
        assert!(b.take(12 << 20));
        assert!(!b.take(5 << 20));
        assert!(b.take(4 << 20));
        assert!(!b.take(1));
    }
}

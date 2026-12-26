//! Which textures the processor filled, by root texture, for `BAREMETAL_TRACE_TEXTURE_PLAIN` and `BAREMETAL_TEXTURE_GPU_LAYOUT`.
//! A table can name more than a shader samples, so the meter says at most.
use super::*;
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
    asked: usize,
    budget: Budget,
}

struct Root {
    format: MTLPixelFormat,
    /// 0 block compressed, 1 colour, 2 depth.
    class: usize,
    bytes: usize,
    viewed: bool,
    counted: Option<u64>,
    /// Whether the processor filled it last.
    cpu: bool,
    /// Never asked for: a movie plane, or one that the GPU writes.
    never: bool,
    /// Whether anything was written into it.
    filled: bool,
    asked: bool,
}

fn state() -> Option<std::sync::MutexGuard<'static, State>> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    (metering() || optimize()).then(|| STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner()))
}

fn id(tex: &ProtocolObject<dyn MTLTexture>) -> usize {
    std::ptr::from_ref(tex).cast::<u8>() as usize
}

pub(super) fn created(id: usize, tex: &ProtocolObject<dyn MTLTexture>, d: &TextureDesc) {
    let Some(mut s) = state() else { return };
    let (block, bytes) = d.format.block();
    // The first: a superset of the movie planes (`textures::film_plane`), before the first upload.
    let never = (d.mips == 1 && bytes <= 2) || d.unordered_access || d.render_target;
    s.roots.insert(id, Root {
        format: tex.pixelFormat(),
        class: if block > 1 { 0 } else if d.format.is_depth() { 2 } else { 1 },
        bytes: MTLResource::allocatedSize(tex),
        viewed: false, counted: None, cpu: false, never, filled: false, asked: false,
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
            self.asked += if r.asked { r.bytes } else { 0 };
        }
    }
}

pub fn present() {
    let Some(mut s) = state() else { return };
    if metering() {
        for (metric, bytes) in [Metric::TexPlainBlockMb, Metric::TexPlainMb, Metric::TexPlainDepthMb].into_iter().zip(s.bytes) {
            frame_time::count(metric, (bytes >> 20) as u64);
        }
        frame_time::count(Metric::TexPlainCount, s.count[1] as u64);
        frame_time::count(Metric::TexPlainViewed, s.viewed as u64);
        frame_time::count(Metric::TexPlainAskedMb, (s.asked >> 20) as u64);
    }
    s.frame += 1;
    s.count = [0; 3];
    s.bytes = [0; 3];
    s.viewed = 0;
    s.asked = 0;
    s.budget = Budget::default();
}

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

fn eligible(r: &Root) -> bool {
    r.class == 1 && !r.never && !r.filled && r.bytes > 256 << 10
}

pub(super) fn uploaded(tex: &ProtocolObject<dyn MTLTexture>) {
    if let Some(mut s) = state()
        && let Some(r) = s.roots.get_mut(&id(tex))
    {
        (r.cpu, r.filled) = (true, true);
    }
}

pub(super) fn copied(t: &Texture) {
    if let Some(mut s) = state()
        && let Some(r) = s.roots.get_mut(&t.root_ptr)
    {
        (r.cpu, r.filled) = (false, true);
    }
}

/// `BAREMETAL_TEXTURE_GPU_LAYOUT`: those of `targets`, about to be uploaded, that get the chip's layout after it, with their place.
/// Only the first fill of a texture: nothing the GPU does can need what it held, while a later upload may change one part
/// of a texture whose other parts are being read, and the new layout moves them all.
pub fn first_fills<'a>(targets: impl Iterator<Item = (usize, &'a UploadTarget)>) -> Vec<(usize, &'a UploadTarget)> {
    if !optimize() { return Vec::new(); }
    let Some(mut s) = state() else { return Vec::new() };
    let s = &mut *s;
    targets.filter(|(_, t)| s.roots.get(&id(&t.tex)).is_some_and(|r| eligible(r) && s.budget.take(r.bytes))).collect()
}

/// After the uploads into `filled` and before any work that reads them is made. False if what they hold is lost.
pub fn request(filled: &[(usize, &UploadTarget)]) -> bool {
    let Some((_, first)) = filled.first() else { return true };
    let _wait = frame_time::Timer::new(Metric::TexGpuLayoutWait);
    if !crate::detile::gpu_layout(&first.tex.device(), filled.iter().map(|(_, t)| &*t.tex)) {
        tracing::error!("the chip's layout of {} textures failed", filled.len());
        return false;
    }
    let Some(mut s) = state() else { return true };
    for (_, t) in filled {
        if let Some(r) = s.roots.get_mut(&id(&t.tex)) {
            r.asked = true;
            frame_time::count(Metric::TexGpuLayout, 1);
            frame_time::count(Metric::TexGpuLayoutKib, (r.bytes >> 10) as u64);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(class: usize, bytes: usize) -> Root {
        Root {
            format: MTLPixelFormat::RGBA8Unorm, class, bytes, viewed: true, counted: None, cpu: true,
            never: false, filled: false, asked: false,
        }
    }

    #[test]
    fn names_count_cpu_roots_once_per_picture() {
        let mut s = State::default();
        for (id, class) in [0, 1, 2, 1].into_iter().enumerate() {
            s.roots.insert(id, Root { cpu: id != 3, asked: id == 1, ..root(class, 2 << id) });
        }
        s.named([0, 1, 1, 2, 3].into_iter());
        s.named(0..4);
        assert_eq!((s.count, s.bytes), ([1, 1, 1], [2, 4, 8]));
        assert_eq!((s.viewed, s.asked), (1, 4));
        s.frame += 1;
        s.named(1..2);
        assert_eq!(s.count, [1, 2, 1]);
    }

    #[test]
    fn only_the_first_fill_of_a_large_colour_texture() {
        let n = (256 << 10) + 1;
        assert!(eligible(&root(1, n)));
        assert!(!eligible(&root(1, n - 1)));
        assert!(!eligible(&root(0, n)) && !eligible(&root(2, n)));
        assert!(!eligible(&Root { never: true, ..root(1, n) }));
        assert!(!eligible(&Root { filled: true, ..root(1, n) }));
    }

    #[test]
    fn both_limits_apply_until_present() {
        let mut b = Budget::default();
        for _ in 0..8 { assert!(b.take(1 << 20)); }
        assert!(!b.take(1 << 20));
        b = Budget::default();
        assert!(b.take(12 << 20));
        assert!(!b.take(5 << 20));
        assert!(b.take(4 << 20));
        assert!(!b.take(1));
    }

    /// The texels stay as they were uploaded, and an upload after it lands where it should.
    #[test]
    fn texels_stay_through_the_chips_layout_and_a_later_upload() {
        let Ok(m) = Metal::new() else { return };
        let (w, h) = (512, 512);
        let t = m.create_texture(&TextureDesc { dim: TexDim::D2, format: Format::Rgba8Unorm, width: w, height: h,
            depth_or_layers: 1, mips: 1, unordered_access: false, render_target: false }).unwrap();
        let mut texels: Vec<u8> = (0..w * h * 4).map(|i| (i / 7) as u8).collect();
        m.upload_texture(&t, 0, 0, &texels, w * 4, 0);
        assert!(request(&[(0, &upload_target(&t))]));
        let read = |m: &Metal| { let mut out = vec![0; texels.len()]; m.read_texture(&t, 0, 0, &mut out, w * 4, 0); out };
        assert!(read(&m) == texels);
        let new = vec![9; 64 * w * 4];
        m.upload_texture_rows(&t, (0, 0), 64..128, &new, w * 4);
        let after = read(&m);
        texels[64 * w * 4..128 * w * 4].copy_from_slice(&new);
        assert!(after == texels);
    }
}

//! Late loads have missed off-lock preparation. Wait once for several pool uploads,
//! still before the entries are written. Only show_loaded supplies this mode and
//! its input is a set of distinct owners.

pub(super) use super::super::command_verify::PrepMode as Mode;
use super::super::{content_hash::Hash, host::DescriptorBackend};
use super::{PoolTable, PoolUpload, PresentBackend, ResourceBackend, Title, Tracked, subresource};
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{Metric, Timer, count};

#[cfg(target_os = "macos")]
pub(super) fn timer(metric: Metric) -> Option<Timer> {
    (mode() != Mode::Off).then(|| Timer::new(metric))
}

pub(super) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    let launch = *MODE.get_or_init(|| Mode::read(&baremetal_core::switches::LOADED_BATCH));
    #[cfg(target_os = "macos")]
    let launch = super::super::ab::Switch::LoadedBatch.mode(launch);
    launch
}

pub(super) type Read = (usize, (usize, usize, bool, u64), Hash);

pub(super) struct ResultInfo {
    pub key: usize,
    pub probe: Hash,
    pub hash: Hash,
    pub blank: bool,
    pub fresh_parts: subresource::Fresh,
    pub watch_pages: Option<Vec<Hash>>,
    pub detiled_mips: u32,
}

pub(super) struct Batch<B: ResourceBackend> {
    mode: Mode,
    generation: u64,
    uploads: Vec<PoolUpload<B::Buffer, B::Texture>>,
    results: Vec<ResultInfo>,
}

impl<B: PresentBackend + DescriptorBackend> Batch<B> {
    pub(super) fn new(mode: Mode, pools: &PoolTable) -> Self {
        let generation = if mode == Mode::Off {
            0
        } else {
            pools.generation()
        };
        Self {
            mode,
            generation,
            uploads: Vec::new(),
            results: Vec::new(),
        }
    }

    pub(super) fn accepts(&self, t: &Tracked<B>, size: usize) -> bool {
        // Bound the delay from scanning the first source to submitting the batch.
        self.mode != Mode::Off
            && size <= 1 << 20
            && t.info.flags
                & (super::RENDER_TARGET | super::DEPTH_STENCIL | super::UNORDERED_ACCESS)
                == 0
    }

    pub(super) fn push(&mut self, upload: PoolUpload<B::Buffer, B::Texture>, result: ResultInfo) {
        self.uploads.push(upload);
        self.results.push(result);
    }

    pub(super) fn full(&self) -> bool {
        self.uploads.len() == 16
    }

    pub(super) fn flush(
        &mut self,
        title: &mut Title<B>,
        read: &mut Vec<Read>,
        remaining: &mut Vec<usize>,
    ) {
        if self.uploads.is_empty() {
            return;
        }
        let pools = title.host.memory();
        // Only what the title mapped anew under an upload makes that one stale: it maps pages all the time.
        let now = pools.generation();
        let changed = pools.changed_since(self.generation);
        let (mut uploads, mut results) = (Vec::new(), Vec::new());
        for (u, result) in self.uploads.drain(..).zip(self.results.drain(..)) {
            if moved(title, &result, changed.as_deref()) {
                remaining.push(result.key);
            } else {
                uploads.push(u);
                results.push(result);
            }
        }
        let n = uploads.len();
        let together = n > 1 && {
            #[cfg(target_os = "macos")]
            let _timer = Timer::new(Metric::LoadedBatchTime);
            title.host.backend.detile_batch(&uploads)
        };
        #[cfg(target_os = "macos")]
        if together {
            count(Metric::LoadedBatches, 1);
            count(Metric::LoadedBatched, n as u64);
        }
        let mut kept = Vec::new();
        for (u, result) in uploads.into_iter().zip(results) {
            let backend = &title.host.backend;
            if !together || self.mode == Mode::Verify {
                let before = together.then(|| pixels(backend, &u));
                let ok = {
                    // Compare only the same uploads, excluding readback and singleton tails.
                    #[cfg(target_os = "macos")]
                    let _timer = together.then(|| Timer::new(Metric::LoadedSingleTime));
                    backend.detile_from_pool(&u.buffer, u.title, &u.texture, &u.plan)
                };
                if let Some(before) = before {
                    #[cfg(target_os = "macos")]
                    count(Metric::LoadedBatchChecked, 1);
                    // Memory that the title wrote between the two uploads is no difference of theirs.
                    if (!ok || before.is_none() || before != pixels(backend, &u))
                        && source(title, &u, &result) == Some(result.hash)
                    {
                        #[cfg(target_os = "macos")]
                        count(Metric::LoadedBatchDiff, 1);
                    }
                }
                if !ok {
                    invalidate(title, &result);
                    remaining.push(result.key);
                    continue;
                }
            }
            kept.push(result);
        }
        // A mapping that changed under the upload itself needs a fresh read in this submission.
        self.generation = pools.generation();
        let changed = pools.changed_since(now);
        for result in kept {
            if moved(title, &result, changed.as_deref()) {
                invalidate(title, &result);
                remaining.push(result.key);
            } else {
                title.finish_detile(result, read);
            }
        }
    }
}

/// Whether the memory of the texture is among what the title `changed` in its mappings (`None`: anything may be).
fn moved<B: PresentBackend + DescriptorBackend>(
    title: &Title<B>,
    result: &ResultInfo,
    changed: Option<&[(usize, usize)]>,
) -> bool {
    let (Some(t), Some(changed)) = (title.textures.get(&result.key), changed) else {
        return true;
    };
    let (from, to) = (t.info.memory as usize, t.info.memory as usize + t.info.size);
    changed.iter().any(|&(start, end)| start < to && from < end)
}

/// The hash of what the memory of an upload holds now.
fn source<B: PresentBackend + DescriptorBackend>(
    title: &Title<B>,
    u: &PoolUpload<B::Buffer, B::Texture>,
    result: &ResultInfo,
) -> Option<Hash> {
    let mut bytes = vec![0; title.textures.get(&result.key)?.info.size];
    // SAFETY: the plan was made for so many bytes at `title`, in a pool that `buffer` keeps.
    unsafe { super::copy_volatile(u.title, &mut bytes) };
    Some(super::super::content_hash::hash(&bytes))
}

// A failed command or a remap can leave pixels in the destination even though
// the old hash still matches memory. Force the CPU retry to replace those levels,
// including levels which now read as zero.
fn invalidate<B: PresentBackend + DescriptorBackend>(title: &mut Title<B>, result: &ResultInfo) {
    if let Some(t) = title.textures.get_mut(&result.key) {
        t.last = None;
        t.uploaded_mips |= result.detiled_mips;
        #[cfg(target_os = "macos")]
        {
            t.write_watch = Default::default();
        }
    }
}

fn pixels<B: ResourceBackend>(
    backend: &B,
    u: &PoolUpload<B::Buffer, B::Texture>,
) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    for m in &u.plan.mips {
        let row = m.elem_w as usize * u.plan.element_bytes as usize;
        let len = row * m.elem_h as usize;
        let start = bytes.len();
        bytes.resize(start + len, 0);
        if !super::read_checked(&mut bytes[start..], |out| {
            backend.read_texture(&u.texture, m.host_mip, m.host_slice, out, row, len);
        }) {
            return None;
        }
    }
    Some(bytes)
}

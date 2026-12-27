//! Share the largest job's private staging copy when a batch leaves helpers free.
use super::{Dimension, Job, Layout, Ready, SYNC_THREADS, helpers};
use crate::native::command_verify::PrepMode;
use crate::native::content_hash::{self, Hash};
use baremetal_formats::texture::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const MIN_BYTES: usize = 512 << 10;

#[derive(Default)]
pub(super) struct Batch {
    pub(super) target: Option<usize>,
    spare: usize,
    verify: bool,
    workers: AtomicUsize,
    helpers: AtomicUsize,
    pieces: AtomicUsize,
    diffs: AtomicUsize,
}

impl Batch {
    pub(super) fn new(jobs: &[Job], pooled: bool) -> Option<Self> {
        static LAUNCH: OnceLock<(PrepMode, bool)> = OnceLock::new();
        let (mode, trace) = *LAUNCH.get_or_init(|| {
            let switch = &baremetal_core::switches::TEXTURE_SPLIT;
            (PrepMode::read(switch), switch.value() == "trace")
        });
        #[cfg(target_os = "macos")]
        let mode = crate::native::ab::Switch::TextureSplit.mode(mode);
        if mode == PrepMode::Off && !trace {
            return None;
        }
        let spare = SYNC_THREADS.saturating_sub(jobs.len());
        let target = if pooled && spare > 0 && mode != PrepMode::Off {
            Self::largest(jobs.iter().map(|job| job.size))
        } else {
            None
        };
        Some(Self {
            target,
            spare,
            verify: mode == PrepMode::Verify,
            ..Self::default()
        })
    }

    fn largest(sizes: impl ExactSizeIterator<Item = usize>) -> Option<usize> {
        // With siblings, allow for starting scoped readers and their cold buffers.
        let min = if sizes.len() == 1 { MIN_BYTES } else { 4 << 20 };
        let (index, size) = sizes.enumerate().max_by_key(|&(_, size)| size)?;
        (size >= min).then_some(index)
    }

    pub(super) fn worker(&self) {
        self.workers.fetch_add(1, Relaxed);
    }

    pub(super) fn report(&self, ready: &[Ready], elapsed: Duration) {
        let times = ready.iter().map(|r| r.cost.iter().sum::<Duration>());
        let longest = times.clone().max().unwrap_or_default();
        let sum: Duration = times.sum();
        let bytes: usize = ready.iter().map(|r| r.bytes).sum();
        let helpers = self.helpers.load(Relaxed);
        let pieces = self.pieces.load(Relaxed);
        let diffs = self.diffs.load(Relaxed);
        #[cfg(target_os = "macos")]
        {
            use baremetal_metal::frame_time::{Metric, count};
            count(Metric::SyncSplitPieces, pieces as u64);
            count(Metric::SyncSplitDiffs, diffs as u64);
        }
        if baremetal_core::switch_on!(baremetal_core::switches::TRACE_TEXTURE_SYNC) {
            tracing::info!(
                "texture prepare jobs={} workers={} split_helpers={helpers} bytes={bytes} longest_us={} sum_us={} wall_us={} pieces={pieces} diffs={diffs}",
                ready.len(),
                self.workers.load(Relaxed),
                longest.as_micros(),
                sum.as_micros(),
                elapsed.as_micros(),
            );
        }
    }

    // Take disjoint output slices under the lock, then fill them without it. Late
    // helpers can miss a round altogether. Count only helpers that took work.
    fn fill<T: Send>(&self, out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
        let caller = std::thread::current().id();
        let used = AtomicUsize::new(0);
        let chunks = Mutex::new(out.chunks_mut(chunk).enumerate());
        let work = || {
            let mut taken = 0;
            loop {
                let next = chunks.lock().unwrap().next();
                let Some((i, dst)) = next else { break };
                taken += 1;
                f(i * chunk, dst);
            }
            if taken != 0 && std::thread::current().id() != caller {
                used.fetch_add(1, Relaxed);
                self.pieces.fetch_add(taken, Relaxed);
            }
        };
        if !helpers::run_on(self.spare, &work) {
            work();
        }
        self.helpers.fetch_max(used.load(Relaxed), Relaxed);
    }

    #[cfg(any(target_os = "macos", test))]
    pub(super) fn pages(&self, tiled: &[u8], size: usize) -> Arc<[Hash]> {
        self.hashes(
            tiled.len().div_ceil(size),
            |i| content_hash::hash(&tiled[i * size..tiled.len().min((i + 1) * size)]),
            || tiled.chunks(size).map(content_hash::hash).collect(),
        )
    }

    pub(super) fn hashes(
        &self,
        len: usize,
        hash: impl Fn(usize) -> Hash + Sync,
        serial: impl FnOnce() -> Arc<[Hash]>,
    ) -> Arc<[Hash]> {
        let mut out = vec![content_hash::hash(&[]); len];
        let chunk = len.div_ceil(2 * SYNC_THREADS).max(1);
        self.fill(&mut out, chunk, |start, dst| {
            for (i, h) in dst.iter_mut().enumerate() {
                *h = hash(start + i);
            }
        });
        if self.verify {
            let reference = serial();
            let differs = out.as_slice() != reference.as_ref();
            self.diffs.fetch_add(usize::from(differs), Relaxed);
            reference
        } else {
            out.into()
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn detile(
    batch: Option<&Batch>,
    layout: &Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    out: &mut [u8],
    row: usize,
    pitch: usize,
) -> Result<(), Error> {
    let serial = |dst: &mut [u8]| layout.detile(tiled, mip, slice, dst, row, pitch);
    let Some(batch) = batch.filter(|_| out.len() >= MIN_BYTES) else {
        return serial(out);
    };
    let height = layout.mips[mip as usize].height;
    if layout.desc.dimension != Dimension::Tex2d || height < 2 || row == 0 {
        return serial(out);
    }
    let rows = (height as usize)
        .div_ceil(2 * SYNC_THREADS)
        .next_multiple_of(16);
    if rows >= height as usize {
        return serial(out);
    }
    let failed = AtomicBool::new(false);
    batch.fill(out, rows * row, |start, dst| {
        let range = (start / row) as u32..((start + dst.len()) / row) as u32;
        if layout
            .detile_rows_band(tiled, mip, slice, dst, row, range)
            .is_err()
        {
            failed.store(true, Relaxed);
        }
    });
    if batch.verify {
        let mut reference = vec![0; out.len()];
        let result = serial(&mut reference);
        let differs = failed.load(Relaxed) != result.is_err()
            || (result.is_ok() && out != reference.as_slice());
        batch.diffs.fetch_add(usize::from(differs), Relaxed);
        out.copy_from_slice(&reference);
        result
    } else if failed.load(Relaxed) {
        serial(out)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::subresource::Parts;
    use super::*;
    use baremetal_formats::texture::{Desc, Swizzle};

    #[test]
    fn only_a_large_job_pays_for_scoped_siblings() {
        assert_eq!(Batch::largest([MIN_BYTES - 1].into_iter()), None);
        assert_eq!(Batch::largest([MIN_BYTES].into_iter()), Some(0));
        assert_eq!(Batch::largest([1, MIN_BYTES].into_iter()), None);
        assert_eq!(Batch::largest([1, 8 << 20, 4 << 20].into_iter()), Some(1));
    }

    #[test]
    fn odd_last_band_and_array_parts_match_serial() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 259,
            height: 513,
            depth: 2,
            mips: 6,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D_X,
        })
        .unwrap();
        let tiled: Vec<_> = (0..layout.size).map(|i| (i ^ (i >> 11)) as u8).collect();
        let parts = Parts::of(&layout, Dimension::Tex2d, tiled.len()).unwrap();
        let row = 259 * 4;
        let pitch = row * 513;
        let mut expected = vec![0; pitch];
        layout
            .detile(&tiled, 0, 1, &mut expected, row, pitch)
            .unwrap();
        for verify in [false, true] {
            let batch = Batch {
                spare: helpers::HELPERS,
                verify,
                ..Batch::default()
            };
            assert_eq!(parts.split_hash(&tiled, &batch), parts.hash(&tiled));
            let mut got = vec![0; pitch];
            detile(Some(&batch), &layout, &tiled, 0, 1, &mut got, row, pitch).unwrap();
            assert_eq!(got, expected);
            assert_eq!(batch.diffs.load(Relaxed), 0);
        }
    }

    #[test]
    fn partial_last_page_keeps_its_index_and_verify_returns_the_reference() {
        let bytes: Vec<_> = (0..4096 * 37 + 5).map(|i| (i >> 12) as u8).collect();
        let serial = || {
            bytes
                .chunks(4096)
                .map(content_hash::hash)
                .collect::<Arc<[_]>>()
        };
        let pages = serial();
        let batch = Batch {
            spare: helpers::HELPERS,
            ..Batch::default()
        };
        assert_eq!(batch.pages(&bytes, 4096), pages);
        let check = Batch {
            spare: helpers::HELPERS,
            verify: true,
            ..Batch::default()
        };
        assert_eq!(check.hashes(pages.len(), |_| pages[0], serial), pages);
        assert_eq!(check.diffs.load(Relaxed), 1);
    }
}

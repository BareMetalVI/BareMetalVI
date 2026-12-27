//! Reads title texture memory and stages data for the host upload.
use super::*;
use crate::native::content_hash::{self, Hash};

#[cfg(not(target_os = "macos"))]
type Bands = (Vec<Level>, u32);
#[cfg(not(target_os = "macos"))]
type Detiled = (Vec<Level>, u32, Result<(), String>);

impl Job {
    /// Reads its memory into `tiled` (kept from job to job: a fresh buffer each time maps and
    /// faults in new pages) and detiles it unless it is what the host texture holds.
    pub(super) fn read(&self, tiled: &mut Vec<u8>, batch: Option<&split::Batch>) -> Ready {
        let started = std::time::Instant::now();
        // Sampled before the whole read: a write between the two is then a change to the next
        // probe, not part of what it compares with.
        let probe = probe_hash(
            Some(&self.pools),
            self.memory,
            self.size,
            Some(&self.layout),
            false,
            self.partial,
            tiled,
        );
        if tiled.len() < self.size {
            tiled.resize(self.size, 0);
        }
        let tiled = &mut tiled[..self.size];
        let unreadable = read_into(Some(&self.pools), self.memory, tiled, self.partial);
        let read = started.elapsed();
        let mut reuse = Reuse::new();
        // With a prior hash, keep the unchanged path free of a second scan.
        let addressable = self.layout.addressable();
        let check_first = reuse.enabled && self.last.is_none() && addressable;
        let zero = check_first && is_all_zero(tiled);
        let hash = if zero { reuse.zeros(tiled) } else { content_hash::hash(tiled) };
        let changed = self.last != Some(hash);
        // #14: the part hashes of a change, recorded at its upload; with those of what the host
        // texture holds, only the parts that differ are detiled.
        let parts = self.parts.as_ref().filter(|_| changed).and_then(|before| {
            let parts = subresource::Parts::of(&self.layout, self.dimension, tiled.len())?;
            let now = if let Some(batch) = batch.filter(|_| !zero && parts.len() > 1) {
                parts.split_hash(tiled, batch)
            } else if reuse.enabled {
                parts.staged_hash(tiled, hash, zero, &mut reuse)
            } else {
                parts.hash(tiled)
            };
            Some((parts, before.clone(), now))
        });
        let hashed = started.elapsed();
        let blank = zero || (changed && addressable && !check_first && is_all_zero(tiled));
        #[cfg(target_os = "macos")]
        let mut comparison = self
            .snapshot
            .as_ref()
            .filter(|_| changed)
            .map(|snapshot| snapshot.compare(self, tiled, unreadable, blank, &mut reuse, batch));
        #[cfg(target_os = "macos")]
        let bands = comparison.as_mut().and_then(|c| c.bands.take());
        reuse.report();
        // The parts are narrowed against `self.last`: `sync_apply` drops them if that moved.
        #[cfg(target_os = "macos")]
        let narrowed = parts.as_ref().filter(|_| bands.is_none() && !(blank && self.uploaded_mips == 0)).and_then(
            |(parts, before, now)| {
                subresource::detile_parts(&self.layout, self.format, tiled, parts, before.as_deref()?, now, self.skip, batch)
            },
        );
        #[cfg(target_os = "macos")]
        let row_base = (bands.is_some() || narrowed.is_some()).then_some(self.last).flatten();
        #[cfg(not(target_os = "macos"))]
        let (bands, narrowed): (Option<Bands>, Option<Detiled>) = (None, None);
        let levels = changed.then(|| {
            if let Some((bands, mips)) = bands {
                (bands, mips, Ok(()))
            } else if blank && self.uploaded_mips == 0 {
                // Guess, checked by `a_new_texture_reads_zero_after_filled_ones_were_released`
                // (baremetal-metal `tests/resources.rs`, #17): fresh host textures start zeroed
                // (`MTLStorageMode::Shared`; Metal does not document it), so a never-uploaded
                // all-zero texture needs neither staging allocation, CPU detile, nor `replaceRegion`.
                crate::native::dropped_work::ZERO_TEXTURE_READS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (Vec::new(), 0, Ok(()))
            } else if let Some(narrowed) = narrowed {
                narrowed
            } else {
                detile_changed_hint(
                    &self.layout,
                    self.dimension,
                    self.format,
                    tiled,
                    self.uploaded_mips,
                    self.skip,
                    changed && addressable && !blank,
                    batch,
                )
            }
        });
        Ready {
            #[cfg(target_os = "macos")]
            comparison,
            #[cfg(target_os = "macos")]
            row_base,
            key: self.key,
            serial: self.serial,
            bytes: self.size,
            hash,
            probe,
            unreadable,
            blank,
            levels,
            parts: parts.map(|(_, _, now)| (self.skip, now)),
            cost: [read, hashed - read, started.elapsed() - hashed],
        }
    }
}

// Only the private staging copy can prove a range is zero. A placement, serial or
// unchanged probe says nothing about writes outside the sampled windows.
pub(super) struct Reuse {
    pub(super) enabled: bool,
    verify: bool,
    bytes: usize,
    diffs: usize,
}

impl Reuse {
    fn new() -> Self {
        use crate::native::command_verify::PrepMode;
        static MODE: std::sync::OnceLock<PrepMode> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| PrepMode::read(&baremetal_core::switches::TEXTURE_HASH_REUSE));
        #[cfg(target_os = "macos")]
        let mode = crate::native::ab::Switch::TextureHashReuse.mode(mode);
        Self { enabled: mode != PrepMode::Off, verify: mode == PrepMode::Verify, bytes: 0, diffs: 0 }
    }

    pub(super) fn hit(&mut self, bytes: &[u8], hash: Hash) -> Hash {
        self.bytes += bytes.len();
        if self.verify {
            let reference = content_hash::hash(bytes);
            self.diffs += usize::from(hash != reference);
            return reference;
        }
        hash
    }

    pub(super) fn zeros(&mut self, bytes: &[u8]) -> Hash {
        // One slot per size class per helper. Always compare the exact length.
        thread_local! {
            static CACHE: std::cell::RefCell<[Option<(usize, Hash)>; 64]> =
                const { std::cell::RefCell::new([None; 64]) };
        }
        CACHE.with_borrow_mut(|cache| {
            let len = bytes.len();
            let slot = &mut cache[len.max(1).ilog2() as usize];
            if let Some((n, hash)) = *slot && n == len {
                return self.hit(bytes, hash);
            }
            let hash = content_hash::hash(bytes);
            *slot = Some((len, hash));
            hash
        })
    }

    fn report(&self) {
        #[cfg(target_os = "macos")]
        if self.bytes != 0 {
            use baremetal_metal::frame_time::{Metric, count};
            count(Metric::SyncHashReusedBytes, self.bytes as u64);
            count(Metric::SyncHashDiffs, self.diffs as u64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_formats::texture::{Desc, Swizzle};

    fn reuse(verify: bool) -> Reuse {
        Reuse { enabled: true, verify, bytes: 0, diffs: 0 }
    }

    #[test]
    fn zero_hash_hits_require_the_exact_length() {
        let mut cache = reuse(false);
        let bytes = [0; 4097];
        cache.zeros(&bytes);
        let before = cache.bytes;
        for len in [4096, 4097, 4097] {
            assert_eq!(cache.zeros(&bytes[..len]), content_hash::hash(&bytes[..len]));
        }
        assert_eq!(cache.bytes - before, 4097);
    }

    #[test]
    fn verify_counts_bad_hits_and_returns_the_reference() {
        let mut cache = reuse(true);
        assert_eq!(cache.hit(&[1], content_hash::hash(&[0])), content_hash::hash(&[1]));
        assert_eq!((cache.bytes, cache.diffs), (1, 1));
    }

    #[test]
    fn whole_hash_requires_an_exact_part_even_with_trailing_padding() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 128,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        }).unwrap();
        for padding in [0, 1] {
            let bytes = vec![7; layout.size as usize + padding];
            let parts = subresource::Parts::of(&layout, Dimension::Tex2d, bytes.len()).unwrap();
            let mut cache = reuse(false);
            let actual = parts.staged_hash(&bytes, content_hash::hash(&bytes), false, &mut cache);
            assert_eq!(actual, parts.hash(&bytes));
            assert_eq!(cache.bytes, if padding == 0 { bytes.len() } else { 0 });
        }
    }
}

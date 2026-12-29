//! Same submission order and upload baseline as look_at_films. Never keep a pool pointer live
//! across a mapping change, or take the pool lock recursively on the checked-read fallback.
use super::*;
use crate::native::{ab, command_verify::PrepMode, content_hash, host::DescriptorBackend};
use baremetal_metal::frame_time::count;
use baremetal_platform::changes;

mod missing;
pub use missing::log_film_probes;

pub(super) fn mode() -> PrepMode {
    ab::Switch::FilmsFastLook.mode(launch(changes::film_look()))
}

fn launch(value: &str) -> PrepMode {
    match value {
        "on" => PrepMode::On,
        "verify-on" => PrepMode::Verify,
        value => PrepMode::from_value(value),
    }
}

const BYTES: usize = PROBE_PAGES * PROBE_SAMPLE;

pub(in crate::native) struct Plane {
    key: usize,
    live: std::rc::Weak<()>,
    at: usize,
    size: usize,
    upload: Option<content_hash::Hash>,
    pool_table: std::sync::Weak<PoolTable>,
    generation: Option<u64>,
    addresses: Option<[usize; PROBE_PAGES]>,
    last: Box<[u8; BYTES]>,
    verdict: Option<bool>,
    miss: Option<Box<missing::Miss>>,
}

impl Plane {
    fn new<B: ResourceBackend>(key: usize, t: &mut Tracked<B>) -> Self {
        let live = Rc::downgrade(t.film_token.insert(Rc::new(())));
        Self {
            key,
            live,
            at: t.info.memory as usize,
            size: t.info.size,
            upload: t.probe,
            pool_table: Default::default(),
            generation: None,
            addresses: None,
            last: Box::new([0; BYTES]),
            verdict: None,
            miss: None,
        }
    }

    fn resolve(
        &mut self,
        table: &Arc<PoolTable>,
        generation: u64,
        mapping: &dyn Fn(usize, usize) -> Option<usize>,
    ) {
        if self.generation == Some(generation) && self.pool_table.as_ptr() == Arc::as_ptr(table) {
            return;
        }
        self.pool_table = Arc::downgrade(table);
        self.generation = Some(generation);
        // Single mip, >=128 KiB: probe_read's eight offsets are distinct and never truncated.
        let pages = self.size.div_ceil(4096);
        let base = mapping(self.at, self.size);
        let mut addresses = [0; PROBE_PAGES];
        for (k, address) in addresses.iter_mut().enumerate() {
            let offset = k * pages / PROBE_PAGES * 4096;
            let Some(ptr) = base
                .map(|p| p + offset)
                .or_else(|| mapping(self.at + offset, PROBE_SAMPLE))
            else {
                self.addresses = None;
                return;
            };
            *address = ptr;
        }
        self.addresses = Some(addresses);
    }

    fn prefetch(&self) {
        #[cfg(target_arch = "aarch64")]
        if let Some(addresses) = self.addresses {
            for at in addresses {
                // SAFETY: non-faulting hints only, within the same locked windows as the loads.
                unsafe {
                    core::arch::asm!(
                        "prfm pldl1keep, [{p}]",
                        "prfm pldl1keep, [{p}, #128]",
                        p = in(reg) at, options(nostack, preserves_flags, readonly)
                    );
                }
            }
        }
    }

    // SAFETY: the caller must hold the pool read guard used to resolve these addresses.
    unsafe fn sample(&mut self, addresses: [usize; PROBE_PAGES]) -> (bool, bool) {
        let mut bytes = [0; BYTES];
        for (at, dst) in addresses
            .into_iter()
            .zip(bytes.chunks_exact_mut(PROBE_SAMPLE))
        {
            // SAFETY: resolve checked each window and the guard excludes unmapping.
            unsafe { copy_volatile(at as *const u8, dst) };
        }
        self.compare(&bytes)
    }

    // Reuse the verdict, including a pending write, until the upload probe itself changes.
    fn compare(&mut self, bytes: &[u8; BYTES]) -> (bool, bool) {
        if let Some(changed) = self.verdict
            && self.last.as_ref() == bytes
        {
            return (changed, false);
        }
        let changed = self.upload != Some(content_hash::hash(bytes));
        self.last.copy_from_slice(bytes);
        self.verdict = Some(changed);
        (changed, true)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Retry {
    Raced,
    Differs,
}

fn verify<B: ResourceBackend>(
    plane: &mut Plane,
    fast: bool,
    t: &Tracked<B>,
    memory: &Arc<PoolTable>,
    scratch: &mut Vec<u8>,
) -> (bool, Option<Retry>) {
    let mut probe = |at, size| {
        let hash = probe_hash(
            Some(memory),
            at,
            size,
            Some(&t.info.layout),
            false,
            t.partial,
            scratch,
        );
        t.probe != Some(hash)
    };
    let reference = probe(t.info.memory as usize, t.info.size);
    if fast == reference {
        return (reference, None);
    }

    // Retry in the same order. Keep the first original decision for renewal.
    let mapped = if crate::native::plain_reads() {
        memory.with_sample_mappings(|generation, mapping| {
            plane.resolve(memory, generation, mapping);
            // SAFETY: still under the guard used by resolve.
            plane
                .addresses
                .map(|addresses| unsafe { plane.sample(addresses) })
        })
    } else {
        None
    };
    let fast = if let Some((changed, hashed)) = mapped {
        count(Metric::PlainReads, PROBE_PAGES as u64);
        count(Metric::FilmsFastFull, u64::from(hashed));
        changed
    } else {
        count(Metric::FilmsFastFull, 1);
        probe(plane.at, plane.size)
    };
    let old = probe(t.info.memory as usize, t.info.size);
    if fast == old {
        return (reference, Some(Retry::Raced));
    }

    use std::time::{Duration, Instant};
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_none_or(|when| when.elapsed() >= Duration::from_secs(1)) {
        let offsets = |size: usize| {
            std::array::from_fn::<_, PROBE_PAGES, _>(|k| {
                k * size.div_ceil(4096) / PROBE_PAGES * 4096
            })
        };
        let desc = &t.info.layout.desc;
        tracing::warn!(
            width = desc.width, height = desc.height, size = t.info.size, format = t.info.format,
            sample_bytes = PROBE_SAMPLE, fast_offsets = ?offsets(plane.size),
            old_offsets = ?offsets(t.info.size), mapped = mapped.is_some(),
            fast_changed = fast, old_changed = old, "film probes still disagree on retry"
        );
        *last = Some(Instant::now());
    }
    (reference, Some(Retry::Differs))
}

pub(super) fn look<B: PresentBackend + DescriptorBackend>(
    title: &mut Title<B>,
    dirty: &mut FastSet<usize>,
    mode: PrepMode,
) {
    let memory = title.host.memory();
    let Title {
        textures,
        film_keys,
        film_samples: planes,
        probe_buf,
        ..
    } = title;
    // Keys only append and rotate here. A removed texture drops its token, even on key reuse.
    let mut i = 0;
    film_keys.retain(|&key| {
        if i < planes.len() && planes[i].key == key && planes[i].live.strong_count() != 0 {
            i += 1;
            return true;
        }
        let Some(t) = textures.get_mut(&key).filter(|t| film_plane(t)) else {
            if i < planes.len() {
                planes.remove(i);
            }
            return false;
        };
        if i == planes.len() {
            planes.push(Plane::new(key, t));
        } else {
            planes[i] = Plane::new(key, t);
        }
        i += 1;
        true
    });
    planes.truncate(i);
    let looked = planes.len().min(FILMS_LOOKED_AT);
    let batch = &mut planes[..looked];
    let plain = crate::native::plain_reads();
    let remember = matches!(changes::film_look(), "on" | "verify-on");
    let (mut full, mut differs, mut reads) = (0, 0, 0);
    let mut outcomes = [false; FILMS_LOOKED_AT];
    let mut start = 0;
    while start < looked {
        if plain {
            memory.with_sample_mappings(|generation, mapping| {
                let mut end = start;
                for plane in &mut batch[start..] {
                    plane.resolve(&memory, generation, mapping);
                    if plane.addresses.is_none() {
                        break;
                    }
                    end += 1;
                }
                let rest = &mut batch[start..end];
                const AHEAD: usize = 3;
                for plane in rest.iter().take(AHEAD) {
                    plane.prefetch();
                }
                for j in 0..rest.len() {
                    let Some(addresses) = rest[j].addresses else {
                        break;
                    };
                    if let Some(next) = rest.get(j + AHEAD) {
                        next.prefetch();
                    }
                    // SAFETY: the batch was resolved under this same guard.
                    let (changed, hashed) = unsafe { rest[j].sample(addresses) };
                    outcomes[start] = changed;
                    full += u64::from(hashed);
                    reads += PROBE_PAGES as u64;
                    start += 1;
                }
            });
        }
        if start < looked {
            // No stable pool alias. Keep probe_read's checked copies and zero fill on failure.
            let plane = &mut batch[start];
            let t = &textures[&plane.key];
            let mut probe = || {
                probe_hash(
                    Some(&memory),
                    plane.at,
                    plane.size,
                    Some(&t.info.layout),
                    false,
                    t.partial,
                    probe_buf,
                )
            };
            let hash = if remember {
                missing::probe(
                    &mut plane.miss,
                    &memory,
                    plane.at,
                    plane.size,
                    mode == PrepMode::Verify,
                    probe,
                )
            } else {
                probe()
            };
            outcomes[start] = t.probe != Some(hash);
            full += 1;
            start += 1;
        }
    }
    for (plane, mut changed) in batch.iter_mut().zip(outcomes) {
        if mode == PrepMode::Verify {
            let t = &textures[&plane.key];
            let (reference, retry) = verify(plane, changed, t, &memory, probe_buf);
            match retry {
                Some(Retry::Raced) => count(Metric::FilmsFastRaced, 1),
                Some(Retry::Differs) => differs += 1,
                None => {}
            }
            changed = reference;
        }
        if changed && dirty.insert(plane.key) {
            count(Metric::FilmsRenewed, 1);
        }
    }
    count(Metric::PlainReads, reads);
    count(Metric::FilmsLooked, looked as u64);
    count(Metric::FilmsFastLooks, looked as u64);
    count(Metric::FilmsFastFull, full);
    count(Metric::FilmsFastDiffers, differs);
    film_keys.rotate_left(looked);
    planes.rotate_left(looked);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{
        host::mirror_tests::Recording,
        memory::{PoolInfo, PoolObserver},
        textures::offlock_probe_tests::fixture,
    };
    use baremetal_formats::texture::Desc;

    pub(super) fn setup(bytes: &[u8]) -> Title<Recording> {
        setup_planes(bytes, 1)
    }

    fn setup_planes(bytes: &[u8], n: usize) -> Title<Recording> {
        let mut title = fixture(bytes, n);
        let pool = PoolInfo {
            id: 1,
            base: bytes.as_ptr() as usize,
            len: bytes.len(),
            memory_entry: None,
        };
        let memory = title.host.memory();
        memory.pool_created(&pool);
        memory.mapped(pool.base, pool.len, &pool, 0);
        for key in 0..n {
            let t = title.textures.get_mut(&key).unwrap();
            t.info.layout = Layout::new(&Desc {
                width: 512,
                height: 256,
                element_bytes: 1,
                ..t.info.layout.desc
            })
            .unwrap();
            t.info.format = 61;
            t.probe = Some(probe_hash(
                Some(&memory),
                pool.base,
                pool.len,
                Some(&t.info.layout),
                false,
                false,
                &mut Vec::new(),
            ));
            title.film_keys.push(key);
        }
        title
    }

    fn changed(title: &mut Title<Recording>) -> bool {
        let mut dirty = FastSet::default();
        look(title, &mut dirty, PrepMode::On);
        dirty.contains(&0)
    }

    #[test]
    fn write_between_looks_is_raced() {
        let mut bytes = vec![0; FILM_BYTES];
        let mut title = setup(&bytes);
        let fast = changed(&mut title);
        bytes[0] = 1;
        let memory = title.host.memory();
        let result = verify(
            &mut title.film_samples[0],
            fast,
            &title.textures[&0],
            &memory,
            &mut title.probe_buf,
        );
        assert_eq!(result, (true, Some(Retry::Raced)));
        assert!(changed(&mut title));
    }

    #[test]
    fn persistent_fast_miss_differs() {
        let mut bytes = vec![0; FILM_BYTES];
        let mut title = setup(&bytes);
        assert!(!changed(&mut title));
        bytes[0] = 1;
        // Simulate caching a new sample with the previous unchanged verdict.
        title.film_samples[0].last[0] = 1;
        let fast = changed(&mut title);
        assert!(!fast);
        let memory = title.host.memory();
        let result = verify(
            &mut title.film_samples[0],
            fast,
            &title.textures[&0],
            &memory,
            &mut title.probe_buf,
        );
        assert_eq!(result, (true, Some(Retry::Differs)));
    }

    #[test]
    fn every_sampled_byte_matters() {
        let mut bytes = vec![0; FILM_BYTES];
        let mut title = setup(&bytes);
        assert!(!changed(&mut title));
        assert!(title.film_samples[0].verdict.is_some());
        for k in 0..8 {
            for j in 0..256 {
                let at = k * 16384 + j;
                bytes[at] = 1;
                assert!(changed(&mut title), "offset {at}");
                bytes[at] = 0;
                assert!(!changed(&mut title));
            }
        }
    }

    #[test]
    fn remap_and_removal_retire_the_old_addresses() {
        let mut old = vec![0; FILM_BYTES];
        let mut title = setup(&old);
        assert!(!changed(&mut title));
        let mut next = vec![0u8; FILM_BYTES];
        let pool = PoolInfo {
            id: 2,
            base: next.as_ptr() as usize,
            len: next.len(),
            memory_entry: None,
        };
        let memory = title.host.memory();
        let at = old.as_ptr() as usize;
        memory.unmapped(at, old.len());
        memory.pool_created(&pool);
        memory.mapped(at, old.len(), &pool, 0);
        old[0] = 1;
        assert!(!changed(&mut title));
        assert_eq!(title.film_samples[0].addresses.unwrap()[0], pool.base);
        next[0] = 1;
        assert!(changed(&mut title));
        title.textures.remove(&0);
        assert_eq!(title.film_samples[0].live.strong_count(), 0);
        assert!(!changed(&mut title));
        assert!(title.film_samples.is_empty() && title.film_keys.is_empty());
    }

    #[test]
    fn more_than_a_batch_keeps_the_original_turns() {
        let bytes = vec![0u8; FILM_BYTES];
        let mut title = setup_planes(&bytes, FILMS_LOOKED_AT + 1);
        assert!(!changed(&mut title));
        assert_eq!(title.film_keys[0], FILMS_LOOKED_AT);
        assert!(title.film_samples[0].verdict.is_none());
        assert!(!changed(&mut title));
        assert_eq!(title.film_keys[0], FILMS_LOOKED_AT - 1);
        assert!(title.film_samples.iter().all(|p| p.verdict == Some(false)));
    }

    #[test]
    fn random_writes_and_pending_uploads_match_probe_hash() {
        let mut bytes = vec![0; FILM_BYTES + 4101];
        let mut title = setup(&bytes);
        let memory = title.host.memory();
        let mut seed = 37usize;
        for step in 0..512 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let offset = seed % bytes.len();
            bytes[offset] ^= 1;
            if step % 5 == 0 {
                bytes[seed % 256] ^= 1;
            }
            let t = title.textures.get_mut(&0).unwrap();
            let hash = probe_hash(
                Some(&memory),
                bytes.as_ptr() as usize,
                bytes.len(),
                Some(&t.info.layout),
                false,
                false,
                &mut Vec::new(),
            );
            if step % 7 == 0 {
                let _ = t.replace_probe(hash);
            }
            let expected = t.probe != Some(hash);
            assert_eq!(changed(&mut title), expected);
            assert_eq!(changed(&mut title), expected);
        }
    }
}

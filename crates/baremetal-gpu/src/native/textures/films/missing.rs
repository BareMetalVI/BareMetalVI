//! A failed read contributes zeros to probe_hash. Reuse that answer only for
//! an entire plane of inaccessible samples in reservations we still own.
use super::{BYTES, FILM_BYTES, PROBE_PAGES, PROBE_SAMPLE, PoolTable, content_hash};
use baremetal_platform::{changes, mem};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

type SampleAddresses = [usize; PROBE_PAGES];
type SampleStamps = [u64; PROBE_PAGES];

pub(super) struct Miss {
    words: SampleStamps,
    generation: u64,
}

static LEARNED: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static WARM: AtomicU64 = AtomicU64::new(0);
static RACED: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);

fn stamps(samples: &SampleAddresses) -> Option<SampleStamps> {
    let mut words = [0; PROBE_PAGES];
    for (word, &at) in words.iter_mut().zip(samples) {
        *word = changes::stamp(at, PROBE_SAMPLE)?;
    }
    Some(words)
}

impl Miss {
    fn valid(&self, memory: &PoolTable, samples: &SampleAddresses) -> bool {
        memory.with_sample_mappings(|generation, _| {
            generation == self.generation && stamps(samples) == Some(self.words)
        })
    }

    fn learn(memory: &PoolTable, samples: &SampleAddresses) -> Option<Self> {
        let words = stamps(samples)?;
        let mut end = 0;
        for &at in samples {
            if !changes::reserved(at, PROBE_SAMPLE) {
                return None;
            }
            if end < at + PROBE_SAMPLE {
                let region = mem::query(at)?;
                end = region.base.saturating_add(region.len);
                if region.protect != mem::Protect::NO_ACCESS || end < at + PROBE_SAMPLE {
                    return None;
                }
            }
        }
        // No kernel calls or reservation locks under this guard. A pool can
        // supply a readable alias even when the virtual address is closed.
        // Every pool edit advances generation, including removal and id reuse.
        memory.with_sample_mappings(|generation, mapping| {
            (samples
                .iter()
                .all(|&at| mapping(at, PROBE_SAMPLE).is_none())
                && stamps(samples) == Some(words))
            .then_some(Self { words, generation })
        })
    }
}

fn answer(
    cache: &mut Option<Box<Miss>>,
    memory: &PoolTable,
    samples: &SampleAddresses,
) -> Option<(content_hash::Hash, bool)> {
    let warm = cache.as_ref().is_some_and(|m| m.valid(memory, samples));
    if warm {
        REUSED.fetch_add(1, Relaxed);
    } else {
        if cache.is_some() {
            INVALIDATED.fetch_add(1, Relaxed);
        }
        *cache = Miss::learn(memory, samples).map(Box::new);
        cache.as_ref()?;
        LEARNED.fetch_add(1, Relaxed);
    }
    static ZERO: OnceLock<content_hash::Hash> = OnceLock::new();
    Some((*ZERO.get_or_init(|| content_hash::hash(&[0; BYTES])), warm))
}

pub(super) fn probe(
    cache: &mut Option<Box<Miss>>,
    memory: &PoolTable,
    at: usize,
    size: usize,
    verify: bool,
    read: impl FnOnce() -> content_hash::Hash,
) -> content_hash::Hash {
    // safe_read also consults the global table. Require one common lock.
    if !std::ptr::eq(memory, &**crate::native::glue::pools())
        || size < FILM_BYTES
        || at.checked_add(size).is_none()
    {
        SKIPPED.fetch_add(1, Relaxed);
        return read();
    }
    let pages = size.div_ceil(4096);
    let samples = std::array::from_fn(|k| at + k * pages / PROBE_PAGES * 4096);
    let Some((hash, warm)) = answer(cache, memory, &samples) else {
        FALLBACK.fetch_add(1, Relaxed);
        return read();
    };
    if !verify {
        return hash;
    }
    let reference = read();
    compare(
        cache.as_ref().unwrap(),
        memory,
        &samples,
        hash,
        reference,
        warm,
    );
    reference
}

fn compare(
    miss: &Miss,
    memory: &PoolTable,
    samples: &SampleAddresses,
    hash: content_hash::Hash,
    reference: content_hash::Hash,
    warm: bool,
) {
    // A readable page of zeros would fool a hash-only comparison.
    let mut bytes = [0; PROBE_SAMPLE];
    let open = samples
        .iter()
        .any(|&at| crate::native::safe_read(at as *const u8, &mut bytes));
    if !miss.valid(memory, samples) {
        RACED.fetch_add(1, Relaxed);
        return;
    }
    COMPARED.fetch_add(1, Relaxed);
    WARM.fetch_add(u64::from(warm), Relaxed);
    MISMATCH.fetch_add(u64::from(open || hash != reference), Relaxed);
}

pub fn log_film_probes() {
    let mode = changes::film_look();
    if !matches!(mode, "on" | "verify-on") {
        return;
    }
    let [
        learned,
        reused,
        fallback,
        skipped,
        compared,
        warm,
        raced,
        mismatch,
    ] = [
        &LEARNED, &REUSED, &FALLBACK, &SKIPPED, &COMPARED, &WARM, &RACED, &MISMATCH,
    ]
    .map(|n| n.load(Relaxed));
    let invalidated = INVALIDATED.load(Relaxed);
    let stripes_changed = changes::stripes_changed();
    let valid = reused > 0
        && skipped == 0
        && mismatch == 0
        && (mode == "on" || (warm > 0 && compared > warm && raced <= compared / 1000));
    tracing::warn!(
        learned,
        reused,
        invalidated,
        stripes_changed,
        fallback,
        skipped,
        compared,
        warm,
        raced,
        mismatch,
        valid,
        "film probe cache"
    );
}

#[cfg(test)]
mod tests;

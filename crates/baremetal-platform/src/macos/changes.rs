//! Track changes to reserved memory for movie probes. Only reservations can be cached.
//! A hole or a released page could be mapped by another library without our knowledge.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*, fence};
use std::sync::{Mutex, OnceLock};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// One launch value shared by the mapping hooks and the submit thread.
pub fn film_look() -> &'static str {
    static LOOK: OnceLock<String> = OnceLock::new();
    LOOK.get_or_init(|| {
        let value = baremetal_core::switches::FILMS_FAST_LOOK.value();
        ENABLED.store(matches!(value.as_str(), "on" | "verify-on"), Release);
        value
    })
}

// Stripes end on host page boundaries. A collision just forces another query.
// Each mapping call increments the generation and active count before touching
// the kernel. Overlapping calls must all finish before a sample can be cached.
const SPAN: usize = 2 << 20;
const N: usize = 1 << 14;
const ACTIVE: u64 = (1 << 16) - 1;
static WORDS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) struct Change(std::ops::Range<usize>);

impl Change {
    fn words(&self) -> impl Iterator<Item = &'static AtomicU64> {
        self.0.clone().map(|i| &WORDS[i % N])
    }
}

/// Also called on a write fault. Only atomics here and in Drop. The watch
/// initializes the mode before publishing its first ranges.
pub(crate) fn in_handler(at: usize, len: usize) -> Option<Change> {
    if !ENABLED.load(Acquire) || len == 0 {
        return None;
    }
    let first = at / SPAN;
    let end = at.saturating_add(len - 1) / SPAN + 1;
    let change = Change(first..end.min(first + N));
    for word in change.words() {
        word.fetch_add((1 << 16) + 1, Relaxed);
    }
    fence(SeqCst);
    Some(change)
}

pub(crate) fn change(at: usize, len: usize) -> Option<Change> {
    film_look();
    in_handler(at, len)
}

impl Drop for Change {
    fn drop(&mut self) {
        for word in self.words() {
            word.fetch_sub(1, Release);
        }
    }
}

/// A sample must fit one stripe, with no change in progress.
pub fn stamp(at: usize, len: usize) -> Option<u64> {
    let word = WORDS[at / SPAN % N].load(Acquire);
    (word & ACTIVE == 0 && len <= SPAN - at % SPAN).then_some(word)
}

/// Total stripe updates for the end-of-run report, including collisions.
pub fn stripes_changed() -> u64 {
    WORDS.iter().map(|w| w.load(Relaxed) >> 16).sum()
}

static RESERVED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

pub(crate) fn reserve(at: usize, len: usize) {
    // A fresh allocation cannot overwrite an existing reservation. Publish
    // ownership only after the kernel has finished closing the pages.
    if let Some(_change) = change(at, len) {
        RESERVED.lock().unwrap().insert(at, at + len);
    }
}

pub(crate) fn release(at: usize, len: usize) -> Option<Change> {
    let change = change(at, len)?;
    // Forget whole pages before deallocation, even if it later fails.
    let page = super::mem::page_size();
    let start = at & !(page - 1);
    let end = at.saturating_add(len).saturating_add(page - 1) & !(page - 1);
    let mut ranges = RESERVED.lock().unwrap();
    while let Some((&a, &b)) = ranges.range(..end).next_back() {
        if b <= start {
            break;
        }
        ranges.remove(&a);
        if b > end {
            ranges.insert(end, b);
        }
        if a < start {
            ranges.insert(a, start);
        }
    }
    Some(change)
}

/// Only meaningful between matching stamps. Never called under the pool lock.
pub fn reserved(at: usize, len: usize) -> bool {
    RESERVED
        .lock()
        .unwrap()
        .range(..=at)
        .next_back()
        .is_some_and(|(_, &end)| at.saturating_add(len) <= end)
}

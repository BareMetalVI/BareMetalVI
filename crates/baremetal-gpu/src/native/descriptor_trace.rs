//! `BAREMETAL_TRACE_DESCRIPTORS` (#43): how many descriptor records the title rewrites with plain
//! stores, which no device call reports. `NativeHost::remirror_tables` compares the records of
//! each bound table with those it last mirrored at every draw and dispatch; this counts, per heap,
//! the records it checked and those it found changed, and per submission the most changed. The
//! frame log prints the counts since its last line. It also counts the tables checked again in a
//! submission that already checked them, root slot 0 apart from the others, and how many of those
//! had changed records since (#15): records a submission's earlier draws read and its later draws
//! find changed. Off, the cost is one read of the switch per table remirror and per submission.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Mutex, OnceLock};

/// Whether the trace is on (any value of the variable).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_DESCRIPTORS").is_some())
}

/// `BAREMETAL_TRACE_DESCRIPTORS=sites`: also the title's store sites, through the write watch of
/// `baremetal_platform::watch` over the heaps' pages, closed again at each submission.
#[cfg(target_os = "macos")]
pub(crate) fn sites() -> bool {
    static SITES: OnceLock<bool> = OnceLock::new();
    *SITES.get_or_init(|| std::env::var("BAREMETAL_TRACE_DESCRIPTORS").is_ok_and(|v| v == "sites"))
}

/// One heap's records checked and found changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Heap {
    pub checked: u64,
    pub changed: u64,
}

/// Tables a submission checked again (#15): how many, how many had changed records, and those records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Repeat {
    pub tables: u64,
    pub changed_tables: u64,
    pub records: u64,
}

/// Remirror counts since the last summary.
#[derive(Debug, Default)]
pub(crate) struct Counts {
    /// By the heap's first descriptor address.
    pub heaps: BTreeMap<u64, Heap>,
    pub submissions: u64,
    /// Changed in the submission under way, and the most in one submission.
    current: u64,
    pub most: u64,
    /// Root slot 0, then every other slot.
    pub repeats: [Repeat; 2],
    /// The tables (heap, first, end) checked in the submission under way.
    seen: HashSet<(u64, usize, usize)>,
}

impl Counts {
    /// One table remirror of heap `heap`.
    pub(crate) fn add(&mut self, heap: u64, checked: u64, changed: u64) {
        let h = self.heaps.entry(heap).or_default();
        h.checked += checked;
        h.changed += changed;
        self.current += changed;
    }

    /// Table `at..end` of heap `heap`, bound at root slot `slot`, was checked: again, if this
    /// submission checked it before, with `changed` records found changed.
    pub(crate) fn table(&mut self, heap: u64, slot: usize, at: usize, end: usize, changed: u64) {
        if self.seen.insert((heap, at, end)) {
            return;
        }
        let r = &mut self.repeats[usize::from(slot != 0)];
        r.tables += 1;
        r.changed_tables += u64::from(changed != 0);
        r.records += changed;
    }

    /// A submission ended.
    pub(crate) fn submitted(&mut self) {
        self.seen.clear();
        self.submissions += 1;
        self.most = self.most.max(self.current);
        self.current = 0;
    }

    /// One line over `frames` frames: totals, then the heaps by records changed, most first.
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn summary(&self, frames: u64) -> String {
        let changed: u64 = self.heaps.values().map(|h| h.changed).sum();
        let checked: u64 = self.heaps.values().map(|h| h.checked).sum();
        let mut heaps: Vec<_> = self.heaps.iter().collect();
        heaps.sort_by(|a, b| b.1.changed.cmp(&a.1.changed).then(a.0.cmp(b.0)));
        let by_heap: Vec<String> = heaps
            .iter()
            .map(|(at, h)| format!("{at:#x} {} of {}", h.changed, h.checked))
            .collect();
        let again = |r: &Repeat| format!("{} tables, {} with changes, {} records", r.tables, r.changed_tables, r.records);
        format!(
            "{changed} records changed of {checked} checked over {frames} frames ({} a frame), \
             {} submissions, most in one {}; checked again in the same submission: slot 0 {}, \
             other slots {}; by heap (changed of checked): {}",
            changed / frames.max(1),
            self.submissions,
            self.most,
            again(&self.repeats[0]),
            again(&self.repeats[1]),
            by_heap.join(", ")
        )
    }
}

fn counts() -> std::sync::MutexGuard<'static, Counts> {
    static COUNTS: std::sync::LazyLock<Mutex<Counts>> = std::sync::LazyLock::new(Mutex::default);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A table remirror of heap `heap` (entries `at..end`, root slot `slot`) checked `checked` records
/// and found `changed` changed; a table skipped as clean checked none.
pub(crate) fn record(heap: u64, slot: usize, (at, end): (usize, usize), checked: u64, changed: u64) {
    if on() {
        let mut c = counts();
        c.add(heap, checked, changed);
        c.table(heap, slot, at, end, changed);
    }
}

/// Held through a submission (`NativeHost::execute`): its end, however it returns, counts it.
pub(crate) struct Submission;

impl Drop for Submission {
    fn drop(&mut self) {
        if on() {
            counts().submitted();
        }
    }
}

/// Logs the counts since the last call (from the frame log, at `frame`) and starts again.
#[cfg(target_os = "macos")]
pub(crate) fn log(frame: u64) {
    if !on() {
        return;
    }
    static LAST: Mutex<u64> = Mutex::new(0);
    let frames = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let n = frame.saturating_sub(*last);
        *last = frame;
        n
    };
    let taken = std::mem::take(&mut *counts());
    tracing::info!(frame, "descriptor remirror: {}", taken.summary(frames));
    if sites() {
        let (sites, overflow) = baremetal_platform::watch::sites();
        let top: Vec<String> = sites
            .iter()
            .take(SITES_LOGGED)
            .map(|(at, n)| format!("image+{at:#x} {n}"))
            .collect();
        tracing::info!(
            frame,
            distinct = sites.len(),
            overflow,
            "descriptor store sites since the start (first store per page per submission), most \
             first: {}",
            top.join(", ")
        );
    }
}

/// Store sites a summary names (all are counted in `distinct`).
#[cfg(target_os = "macos")]
const SITES_LOGGED: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_add_up_by_heap_and_submission() {
        let mut c = Counts::default();
        c.add(0x2000, 16, 3);
        c.add(0x1000, 16, 0);
        c.submitted();
        c.add(0x2000, 8, 5);
        c.add(0x1000, 16, 4);
        c.submitted();
        c.submitted();
        assert_eq!(c.submissions, 3);
        assert_eq!(c.most, 9, "the second submission changed 5 + 4");
        assert_eq!(
            c.heaps[&0x2000],
            Heap {
                checked: 24,
                changed: 8
            }
        );
        assert_eq!(
            c.heaps[&0x1000],
            Heap {
                checked: 32,
                changed: 4
            }
        );
        assert_eq!(
            c.summary(4),
            "12 records changed of 56 checked over 4 frames (3 a frame), 3 submissions, most in \
             one 9; checked again in the same submission: slot 0 0 tables, 0 with changes, 0 \
             records, other slots 0 tables, 0 with changes, 0 records; by heap (changed of \
             checked): 0x2000 8 of 24, 0x1000 4 of 32"
        );
        assert!(
            Counts::default()
                .summary(0)
                .starts_with("0 records changed of 0 checked")
        );
    }

    #[test]
    fn tables_checked_again_in_a_submission_count_by_slot() {
        let mut c = Counts::default();
        c.table(0x1000, 0, 8, 24, 0);
        c.table(0x1000, 0, 8, 24, 3);
        c.table(0x1000, 0, 8, 24, 0);
        c.table(0x1000, 2, 0, 4, 1);
        c.table(0x1000, 2, 0, 4, 2);
        assert_eq!(c.repeats[0], Repeat { tables: 2, changed_tables: 1, records: 3 });
        assert_eq!(c.repeats[1], Repeat { tables: 1, changed_tables: 1, records: 2 });
        // A new submission checks each table a first time again.
        c.submitted();
        c.table(0x1000, 0, 8, 24, 5);
        assert_eq!(c.repeats[0].tables, 2);
    }
}

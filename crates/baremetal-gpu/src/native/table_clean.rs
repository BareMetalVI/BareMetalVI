//! Clean tables: a bound table's records cannot have changed when the host
//! knows they were not written. Within one submission the scan's own marks say
//! so. Across submissions, `BAREMETAL_DESC_SITES` (#536) adds the record-time
//! write announces of the title's instrumented store sites
//! (`baremetal_core::desc_writes`): a table marked with the write generations
//! of its span stays clean while they hold, and a device-side write, a mapping
//! or resource change, or a released heap drops it again. Without the
//! announces, plain title stores give no notification, so the entries stay
//! within one submission and the next rescans as before.
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ops::Range,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dependencies {
    pub memory: u64,
    pub resources: u64,
    pub spans: u64,
}

pub(super) type Table = (u64, *const (), usize, usize); // title address, heap identity, first, end

enum Coverage {
    Full,
    Partial(Range<usize>),
}

#[derive(Default)]
pub(super) struct CleanTables {
    active: Cell<bool>,
    entries: RefCell<HashMap<Table, (Dependencies, Coverage)>>,
    /// Clean marks that survive submissions (#536): each holds the write
    /// generations its span was scanned under, and a later submission re-uses
    /// it only while they still hold.
    across: RefCell<HashMap<Table, Across>>,
    /// How many submissions have begun: bounds how long an `across` mark lives
    /// ([`crate::native::desc_sites::RESCAN_EVERY`]).
    submissions: Cell<u64>,
    /// Whether submissions may skip a table whose generations hold
    /// (`BAREMETAL_DESC_SITES=1`; `check` scans to compare).
    skips: Cell<bool>,
}

/// A clean mark that survives submissions: what it was scanned under.
#[derive(Clone, Debug)]
pub(super) struct Across {
    dependencies: Dependencies,
    /// The submission count when it was marked.
    marked: u64,
    /// The write generations of its span, read before its records.
    writes: super::desc_sites::SpanGens,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.entries.borrow_mut().clear();
    }
}

impl CleanTables {
    pub fn begin(&self, enabled: bool, skips_scans: bool) -> Preparation<'_> {
        self.entries.borrow_mut().clear();
        self.active.set(enabled);
        self.skips.set(skips_scans);
        self.submissions.set(self.submissions.get() + 1);
        Preparation(self)
    }

    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        if !self.active.get() {
            return false;
        }
        if self
            .entries
            .borrow()
            .get(&table)
            .is_some_and(|(saved, coverage)| {
                *saved == dependencies && matches!(coverage, Coverage::Full)
            })
        {
            return true;
        }
        if !self.skips.get() {
            return false;
        }
        self.across.borrow().get(&table).is_some_and(|a| {
            a.dependencies == dependencies
                && self.submissions.get().saturating_sub(a.marked) < super::desc_sites::RESCAN_EVERY
                && a.writes.current()
        })
    }

    /// The write generations of the table's span, read before its records, for
    /// the mark the scan ends with.
    pub fn mark(
        &self,
        table: Table,
        dependencies: Dependencies,
        writes: Option<super::desc_sites::SpanGens>,
    ) {
        if !self.active.get() {
            return;
        }
        self.entries
            .borrow_mut()
            .insert(table, (dependencies, Coverage::Full));
        if let Some(writes) = writes {
            self.across.borrow_mut().insert(
                table,
                Across {
                    dependencies,
                    marked: self.submissions.get(),
                    writes,
                },
            );
        }
    }

    pub fn mark_partial(&self, table: Table, dependencies: Dependencies, ordered: Range<usize>) {
        if self.active.get() {
            self.entries
                .borrow_mut()
                .insert(table, (dependencies, Coverage::Partial(ordered)));
        }
    }

    /// The table's surviving clean mark's write generations, read before this
    /// scan compares itself against them (`check`, #536).
    pub fn across_gens(&self, table: Table) -> Option<super::desc_sites::SpanGens> {
        self.across.borrow().get(&table).map(|a| a.writes.clone())
    }

    pub fn ordered_slots(&self, table: Table, dependencies: Dependencies) -> Option<Range<usize>> {
        let entries = self.entries.borrow();
        match entries.get(&table) {
            Some((saved, Coverage::Partial(ordered))) if *saved == dependencies => {
                Some(ordered.clone())
            }
            _ => None,
        }
    }

    pub fn invalidate(&self, heap: u64, first: usize, end: usize) {
        if self.active.get() {
            self.entries
                .borrow_mut()
                .retain(|&(h, _, a, b), _| h != heap || end <= a || b <= first);
        }
        // Device-side writes and releases happen between submissions too, where
        // the per-submission entries are empty (#536): a surviving mark that
        // covers one of these entries must not survive it.
        if !self.across.borrow().is_empty() {
            self.across
                .borrow_mut()
                .retain(|&(h, _, a, b), _| h != heap || end <= a || b <= first);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_dependencies_and_overlapping_writes() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        clean.mark(table, deps, None);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true, false);
            clean.mark(table, deps, None);
            assert!(clean.contains(table, deps));
            assert!(!clean.contains((100, heap, 4, 17), deps));
            assert!(!clean.contains((101, heap, 4, 16), deps));
            assert!(!clean.contains((100, std::ptr::null(), 4, 16), deps));
            for changed in [
                Dependencies { memory: 2, ..deps },
                Dependencies {
                    resources: 3,
                    ..deps
                },
                Dependencies { spans: 4, ..deps },
            ] {
                assert!(!clean.contains(table, changed));
            }
            for range in [(100, 0, 4), (100, 16, 20), (101, 4, 16)] {
                clean.invalidate(range.0, range.1, range.2);
                assert!(clean.contains(table, deps));
            }
            for range in [(3, 5), (15, 17), (5, 6), (0, 20)] {
                clean.mark(table, deps, None);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps, None);
            clean.mark_partial(table, deps, 2..3);
            assert!(!clean.contains(table, deps));
            assert_eq!(clean.ordered_slots(table, deps), Some(2..3));
            assert_eq!(
                clean.ordered_slots(table, Dependencies { memory: 2, ..deps }),
                None
            );
            clean.invalidate(100, 8, 9);
            assert_eq!(clean.ordered_slots(table, deps), None);
            clean.mark(table, deps, None);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true, false);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false, false);
        let deps = Dependencies {
            memory: 1,
            resources: 1,
            spans: 1,
        };
        clean.mark((1, std::ptr::dangling::<()>(), 0, 16), deps, None);
        assert!(!clean.contains((1, std::ptr::dangling::<()>(), 0, 16), deps));
    }

    #[test]
    fn a_mark_survives_submissions_while_its_generations_hold() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (0x600_0000, heap, 0, 64);
        let range = baremetal_core::desc_writes::register(0x600_0000, 0x600_0000 + 8 * 4096)
            .expect("a free slot");
        let writes =
            super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
        {
            let _begin = clean.begin(true, true);
            clean.mark(table, deps, Some(writes.clone()));
        }
        // The next submission: still clean while nothing announced itself...
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps));
        }
        // ...a write into the span ends that, and a scan under it re-marks.
        baremetal_core::desc_writes::note_range((0x600_0000 + 32) as usize, 32);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
            // The re-read sees the announce against the mark it carries.
            let now =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            assert_eq!(
                clean
                    .across_gens(table)
                    .as_ref()
                    .map(|marked| now.announced_since(marked)),
                Some(1)
            );
            let re_read =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            clean.mark(table, deps, Some(re_read));
        }
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps));
        }
        // `check` scans even a table whose generations hold.
        {
            let _begin = clean.begin(true, false);
            assert!(!clean.contains(table, deps));
        }
        // A device-side write between submissions drops the mark.
        clean.invalidate(0x600_0000, 2, 3);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
        }
        // A mark holds at most RESCAN_EVERY submissions: rescan again.
        {
            let _begin = clean.begin(true, true);
            let fresh =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            clean.mark(table, deps, Some(fresh));
        }
        for _ in 1..super::super::desc_sites::RESCAN_EVERY {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps), "clean until the rescan bound");
        }
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps), "the rescan bound reached");
        }
        baremetal_core::desc_writes::unregister(range, 0x600_0000);
    }

    #[test]
    fn a_mark_without_generations_stays_within_one_submission() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        {
            let _begin = clean.begin(true, true);
            clean.mark(table, deps, None);
            assert!(clean.contains(table, deps));
        }
        // No generations to prove the span unchanged: the next submission rescans.
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
        }
    }
}

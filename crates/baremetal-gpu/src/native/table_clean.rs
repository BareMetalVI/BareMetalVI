//! Clean tables are valid only while preparing one submission. Plain title stores have no
//! notification; the next submission must read the records again, even with unchanged epochs.
//! Entries found clean are kept as ranges, so a table overlapping earlier ones reads only the rest.
use super::super::told_slots::Checked;
use baremetal_core::fast_hash::HashMap;
use std::{cell::{Cell, RefCell, RefMut}, collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dependencies {
    pub memory: u64,
    pub resources: u64,
    pub spans: u64,
}

pub(super) type Table = (u64, *const (), usize, usize); // title address, heap identity, first, end

type Heap = (u64, *const ());

/// The entries of one heap found clean under one set of dependencies: disjoint, merged ranges
/// `start -> end`. A mark under other dependencies replaces them (older marks are only dropped).
#[derive(Default)]
struct Clean {
    dependencies: Option<Dependencies>,
    ranges: BTreeMap<usize, usize>,
    written: Option<HashMap<(usize, usize), Written>>,
}

#[derive(Default)]
pub(super) struct Written {
    pub records: Vec<[u8; 12]>,
    pub keys: Vec<usize>,
    pub written_epoch: u64,
}

#[derive(Default)]
pub(super) struct CleanTables {
    active: Cell<bool>,
    /// Every table of the submission's commands is clean under these.
    pub covered: Cell<Option<Dependencies>>,
    /// The entries written since, which ended that (`BAREMETAL_TRACE_LATE_CAUSE`).
    pub uncovered: Cell<Option<(u64, usize, usize)>>,
    entries: RefCell<HashMap<Heap, Clean>>,
    /// Tables the ordered (batched) path read only in part: the slots it still has to settle.
    partial: RefCell<HashMap<Table, (Dependencies, Range<usize>)>>,
    scratch: RefCell<Vec<(usize, usize)>>,
    touching: RefCell<Vec<usize>>,
    /// `BAREMETAL_TOLD_SLOTS`: the told heap's settled slots, kept across submissions. Its tables use them in place
    /// of `ranges` (except to `verify`).
    pub told: RefCell<Option<Checked<Dependencies>>>,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.covered.set(None);
        self.0.entries.borrow_mut().clear();
        self.0.partial.borrow_mut().clear();
    }
}

impl CleanTables {
    /// A previous command's verification scan may already have marked this table.
    #[cfg(target_os = "macos")]
    pub fn reread_for_verification(&self) {
        self.entries.borrow_mut().clear();
    }

    pub fn begin(&self, enabled: bool) -> Preparation<'_> {
        self.entries.borrow_mut().clear();
        self.partial.borrow_mut().clear();
        self.active.set(enabled);
        Preparation(self)
    }

    /// Notes that every table of the submission's commands was found clean, until a slot is written.
    #[cfg(target_os = "macos")]
    pub fn cover(&self, dependencies: Dependencies) { self.covered.set(self.active.get().then_some(dependencies)); }

    /// The cover and what was found clean under `was` hold under `now` too.
    #[cfg(target_os = "macos")]
    pub fn renew(&self, was: Dependencies, now: Dependencies) {
        self.covered.set(Some(now));
        for clean in self.entries.borrow_mut().values_mut().filter(|clean| clean.dependencies == Some(was)) {
            clean.dependencies = Some(now);
        }
    }

    #[inline]
    pub fn covered(&self, dependencies: impl FnOnce() -> Dependencies) -> bool {
        self.covered.get().is_some_and(|c| c == dependencies())
    }

    // Slot runs exclude told heaps. Merged ranges must contain the entire table in one interval.
    #[cfg(any(test, target_os = "macos"))]
    pub fn intact(&self, (addr, id, first, end): Table, deps: Dependencies) -> bool {
        first >= end || (self.active.get() && self.entries.borrow().get(&(addr, id))
            .filter(|clean| clean.dependencies == Some(deps))
            .and_then(|clean| clean.ranges.range(..=first).next_back())
            .is_some_and(|(_, &last)| last >= end))
    }

    #[cfg(test)]
    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        self.gaps(table, dependencies).is_empty()
    }

    /// The parts of `table` not known clean under `dependencies`, in order. Give the vector back
    /// to [`Self::recycle`] when done.
    pub fn gaps(&self, (addr, id, first, end): Table, dependencies: Dependencies) -> Vec<(usize, usize)> {
        if first >= end {
            return Vec::new();
        }
        if self.active.get()
            && let Some(told) = self.told.borrow_mut().as_mut().filter(|t| t.start == addr)
        {
            #[cfg(target_os = "macos")]
            if told.depend(dependencies) {
                baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::ToldDependencyChanges, 1);
            }
            if !told.verify {
                let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
                gaps.clear();
                told.gaps(first, end, &mut gaps);
                return gaps;
            }
        }
        let entries = self.entries.borrow();
        let clean = entries.get(&(addr, id)).filter(|c| self.active.get() && c.dependencies == Some(dependencies));
        let Some(clean) = clean else {
            let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
            gaps.clear();
            gaps.push((first, end));
            return gaps;
        };
        let before = clean.ranges.range(..=first).next_back().map(|(&a, &b)| (a, b));
        if before.is_some_and(|(_, b)| b >= end) {
            return Vec::new();
        }
        let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
        gaps.clear();
        let mut from = first;
        // The range starting at or before `first` may reach into the table; then those after it.
        for (a, b) in before.into_iter().chain(clean.ranges.range(first + 1..end).map(|(&a, &b)| (a, b))) {
            if from >= end {
                break;
            }
            if a > from {
                gaps.push((from, a.min(end)));
            }
            from = from.max(b);
        }
        if from < end {
            gaps.push((from, end));
        }
        gaps
    }

    pub fn recycle(&self, gaps: Vec<(usize, usize)>) {
        if gaps.capacity() != 0 {
            *self.scratch.borrow_mut() = gaps;
        }
    }

    pub fn mark(&self, (addr, id, first, end): Table, dependencies: Dependencies) {
        if !self.active.get() || first >= end || self.told_only(addr) {
            return;
        }
        self.partial.borrow_mut().remove(&(addr, id, first, end));
        let mut entries = self.entries.borrow_mut();
        let clean = entries.entry((addr, id)).or_default();
        if clean.dependencies != Some(dependencies) {
            clean.ranges.clear();
            clean.written = None;
            clean.dependencies = Some(dependencies);
        }
        let (mut a, mut b) = (first, end);
        // Merge every range that overlaps or touches [a, b).
        let mut touching = self.touching.borrow_mut();
        touching.clear();
        touching.extend(
            clean
                .ranges
                .range(..=b)
                .rev()
                .take_while(|&(_, &e)| e >= a)
                .map(|(&s, _)| s),
        );
        for &s in touching.iter() {
            let e = clean.ranges.remove(&s).expect("listed");
            a = a.min(s);
            b = b.max(e);
        }
        clean.ranges.insert(a, b);
    }

    pub fn written(
        &self,
        (addr, id, first, end): Table,
        dependencies: Dependencies,
    ) -> Option<RefMut<'_, Written>> {
        if !self.active.get() {
            return None;
        }
        let told = self.told_only(addr);
        if told {
            let gaps = self.gaps((addr, id, first, end), dependencies);
            let settled = gaps.is_empty();
            self.recycle(gaps);
            if !settled {
                return None;
            }
        }
        RefMut::filter_map(self.entries.borrow_mut(), |entries| {
            if told {
                let clean = entries.entry((addr, id)).or_default();
                if clean.dependencies != Some(dependencies) {
                    *clean = Clean { dependencies: Some(dependencies), ..Default::default() };
                }
                return Some(clean.written.get_or_insert_with(HashMap::default).entry((first, end)).or_default());
            }
            let clean = entries.get_mut(&(addr, id))?;
            if clean.dependencies != Some(dependencies)
                || !clean.ranges.range(..=first).next_back().is_some_and(|(_, &e)| e >= end)
            {
                return None;
            }
            Some(clean.written.get_or_insert_with(HashMap::default).entry((first, end)).or_default())
        }).ok()
    }

    /// Takes `table` out of the clean ranges and notes the `ordered` slots the batched path settled.
    pub fn mark_partial(&self, table: Table, dependencies: Dependencies, ordered: Range<usize>) {
        if !self.active.get() {
            return;
        }
        self.covered.set(None);
        let (addr, id, first, end) = table;
        if let Some(clean) = self.entries.borrow_mut().get_mut(&(addr, id)) {
            Self::cut(clean, first, end);
        }
        self.partial.borrow_mut().insert(table, (dependencies, ordered));
    }

    pub fn ordered_slots(&self, table: Table, dependencies: Dependencies) -> Option<Range<usize>> {
        match self.partial.borrow().get(&table) {
            Some((saved, ordered)) if self.active.get() && *saved == dependencies => Some(ordered.clone()),
            _ => None,
        }
    }

    /// Whether the tables of the heap at `addr` go by the told slots alone.
    fn told_only(&self, addr: u64) -> bool {
        self.told.borrow().as_ref().is_some_and(|t| t.start == addr && !t.verify)
    }

    /// The told slots alone: `first..end` are read again at the next table that names them.
    pub fn untell(&self, heap: u64, first: usize, end: usize) {
        if let Some(told) = self.told.borrow_mut().as_mut().filter(|t| t.start == heap) {
            told.clear(first, end);
        }
    }

    pub fn invalidate(&self, heap: u64, first: usize, end: usize) {
        self.untell(heap, first, end);
        if !self.active.get() {
            return;
        }
        if self.covered.take().is_some() {
            self.uncovered.set(Some((heap, first, end)));
        }
        for (&(addr, _), clean) in self.entries.borrow_mut().iter_mut() {
            if addr == heap {
                Self::cut(clean, first, end);
            }
        }
        self.partial.borrow_mut().retain(|&(h, _, a, b), _| h != heap || end <= a || b <= first);
    }

    fn cut(clean: &mut Clean, first: usize, end: usize) {
        if let Some(written) = &mut clean.written {
            written.retain(|&(a, b), _| end <= a || b <= first);
        }
        let hit: Vec<(usize, usize)> = clean
            .ranges
            .range(..end)
            .rev()
            .take_while(|&(_, &e)| e > first)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in hit {
            clean.ranges.remove(&s);
            if s < first {
                clean.ranges.insert(s, first);
            }
            if end < e {
                clean.ranges.insert(end, e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    #[test]
    fn the_cover_ends_with_the_first_write_change_or_submission() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let table = (100, std::ptr::dangling::<()>(), 4, 16);
        clean.cover(deps);
        assert!(!clean.covered(|| deps), "outside a submission nothing is kept");
        {
            let _scope = clean.begin(true);
            clean.cover(deps);
            clean.mark(table, deps);
            assert!(clean.covered(|| deps) && !clean.covered(|| Dependencies { spans: 4, ..deps }));
            clean.invalidate(100, 40, 41);
            assert!(!clean.covered(|| deps));
            let next = Dependencies { memory: 2, ..deps };
            clean.renew(deps, next);
            assert!(clean.covered(|| next) && clean.contains(table, next) && !clean.contains(table, deps));
            clean.renew(deps, Dependencies { memory: 3, ..deps });
            assert!(clean.contains(table, next), "not what was found under others");
            clean.cover(deps);
            clean.mark_partial(table, deps, 2..3);
            assert!(!clean.covered(|| deps));
            clean.cover(deps);
        }
        let _scope = clean.begin(true);
        assert!(!clean.covered(|| deps));
    }

    #[test]
    fn boundaries_dependencies_and_overlapping_writes() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        clean.mark(table, deps);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true);
            clean.mark(table, deps);
            assert!(clean.contains(table, deps));
            assert!(!clean.contains((100, heap, 4, 17), deps));
            assert!(!clean.contains((101, heap, 4, 16), deps));
            assert!(!clean.contains((100, std::ptr::null(), 4, 16), deps));
            for changed in [Dependencies { memory: 2, ..deps }, Dependencies { resources: 3, ..deps }, Dependencies { spans: 4, ..deps }] {
                assert!(!clean.contains(table, changed));
            }
            for range in [(100, 0, 4), (100, 16, 20), (101, 4, 16)] {
                clean.invalidate(range.0, range.1, range.2);
                assert!(clean.contains(table, deps));
            }
            for range in [(3, 5), (15, 17), (5, 6), (0, 20)] {
                clean.mark(table, deps);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps);
            clean.mark_partial(table, deps, 2..3);
            assert!(!clean.contains(table, deps));
            assert_eq!(clean.ordered_slots(table, deps), Some(2..3));
            assert_eq!(clean.ordered_slots(table, Dependencies { memory: 2, ..deps }), None);
            clean.invalidate(100, 8, 9);
            assert_eq!(clean.ordered_slots(table, deps), None);
            clean.mark(table, deps);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn intact_agrees_with_gaps_after_a_write_and_dependency_changes() {
        let clean = CleanTables::default();
        let _scope = clean.begin(true);
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        clean.mark((7, heap, 2, 10), deps);
        clean.invalidate(7, 5, 7);
        for first in 0..12 {
            for end in first..=12 {
                let table = (7, heap, first, end);
                for now in [deps, Dependencies { memory: 2, ..deps }, Dependencies { resources: 3, ..deps },
                    Dependencies { spans: 4, ..deps }] {
                    assert_eq!(clean.intact(table, now), clean.contains(table, now));
                }
            }
        }
        assert!(!clean.intact((7, std::ptr::null(), 2, 5), deps));
    }

    #[test]
    fn overlapping_tables_leave_only_the_unread_part() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let _scope = clean.begin(true);
        let h = std::ptr::dangling::<()>();
        assert_eq!(clean.gaps((7, h, 10, 26), deps), [(10, 26)]);
        clean.mark((7, h, 10, 26), deps);
        assert_eq!(clean.gaps((7, h, 14, 30), deps), [(26, 30)]);
        assert_eq!(clean.gaps((7, h, 4, 12), deps), [(4, 10)]);
        assert_eq!(clean.gaps((7, h, 4, 40), deps), [(4, 10), (26, 40)]);
        assert!(clean.gaps((7, h, 12, 20), deps).is_empty());
        assert_eq!(clean.gaps((8, h, 12, 20), deps), [(12, 20)]);
        clean.mark((7, h, 30, 40), deps);
        clean.mark((7, h, 26, 30), deps);
        assert!(clean.gaps((7, h, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert_eq!(clean.gaps((7, h, 10, 40), deps), [(20, 22)]);
        assert!(clean.gaps((7, h, 10, 20), deps).is_empty() && clean.gaps((7, h, 22, 40), deps).is_empty());
        let other = Dependencies { spans: 4, ..deps };
        assert_eq!(clean.gaps((7, h, 10, 12), other), [(10, 12)]);
        clean.mark((7, h, 10, 12), other);
        assert_eq!(clean.gaps((7, h, 10, 40), deps), [(10, 40)], "marks under other dependencies replace the old");
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false);
        let deps = Dependencies { memory: 1, resources: 1, spans: 1 };
        let h = std::ptr::dangling::<()>();
        clean.mark((1, h, 0, 16), deps);
        assert!(!clean.contains((1, h, 0, 16), deps));
    }
}

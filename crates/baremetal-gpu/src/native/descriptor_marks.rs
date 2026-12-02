//! Check which observed descriptor changes have a matching write notification.
//! The ordered reader stays authoritative. First observations are counted separately.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    marker::PhantomData,
    rc::Rc,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};

use super::{descriptor_stores::Source, ready_sync::MarkedSlots};

type Record = [u8; 12];

#[derive(Clone, Copy)]
struct Mark {
    bytes: Record,
    source: Option<Source>,
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        super::descriptor_stores::profile_enabled()
    })
}

#[derive(Default)]
struct Audit {
    heaps: BTreeMap<u64, Heap>,
    next_generation: u64,
    counts: Counts,
}

struct Heap {
    generation: u64,
    step: u64,
    count: usize,
    end: u64,
    registrations: usize,
    ambiguous: bool,
    marked: HashMap<usize, Mark>,
    observed: Arc<HashMap<usize, Record>>,
    ready: MarkedSlots,
}

#[derive(Clone, Copy)]
struct Slots {
    start: u64,
    generation: u64,
    first: usize,
}

#[derive(Default)]
struct Counts {
    observed: u64,
    first: u64,
    changed: u64,
    matched: u64,
    unmarked: u64,
    mismatched: u64,
    unreadable: u64,
    reported_slots: u64,
    matched_stores: u64,
    matched_copies: u64,
    predicted: u64,
    prediction_diffs: u64,
    prediction_fallbacks: u64,
    predicted_unreadable: u64,
}

impl Counts {
    fn untold(&self) -> u64 {
        self.unmarked + self.mismatched
    }
}

impl Audit {
    fn add_heap(&mut self, start: u64, step: u64, count: usize) {
        let end = start.saturating_add(step.saturating_mul(count as u64));
        let mut ambiguous = false;
        for heap in self.heaps.range_mut(..end).map(|(_, heap)| heap) {
            if start < heap.end {
                heap.ambiguous = true;
                heap.marked.clear();
                heap.observed = Arc::default();
                heap.ready = Arc::default();
                ambiguous = true;
            }
        }
        if let Some(heap) = self.heaps.get_mut(&start) {
            heap.end = heap.end.max(end);
            heap.registrations += 1;
            heap.ambiguous = true;
            heap.marked.clear();
            heap.observed = Arc::default();
            heap.ready = Arc::default();
            return;
        }
        self.next_generation += 1;
        self.heaps.insert(
            start,
            Heap {
                generation: self.next_generation,
                step,
                count,
                end,
                registrations: 1,
                ambiguous,
                marked: HashMap::new(),
                observed: Arc::default(),
                ready: Arc::default(),
            },
        );
    }

    fn remove_heap(&mut self, start: u64) {
        let Some(heap) = self.heaps.get_mut(&start) else {
            return;
        };
        heap.registrations -= 1;
        if heap.registrations == 0 {
            self.heaps.remove(&start);
        }
    }

    fn slots(&self, handle: u64, count: usize, step: Option<u64>) -> Option<Slots> {
        let mut heaps = self
            .heaps
            .range(..=handle)
            .rev()
            .filter(|(_, heap)| handle < heap.end);
        let (&start, heap) = heaps.next()?;
        let offset = handle - start;
        let first = usize::try_from(offset / heap.step).ok()?;
        if heap.ambiguous
            || heaps.next().is_some()
            || !offset.is_multiple_of(heap.step)
            || step.is_some_and(|step| step != heap.step)
            || count > heap.count - first
        {
            return None;
        }
        Some(Slots {
            start,
            generation: heap.generation,
            first,
        })
    }

    fn mark(&mut self, slots: Slots, records: impl IntoIterator<Item = Record>) {
        let Some(heap) = self
            .heaps
            .get_mut(&slots.start)
            .filter(|h| !h.ambiguous && h.generation == slots.generation)
        else {
            return;
        };
        for (slot, record) in (slots.first..heap.count).zip(records) {
            heap.marked.insert(
                slot,
                Mark {
                    bytes: record,
                    source: None,
                },
            );
        }
    }

    fn apply_store_marks(
        &mut self,
        start: u64,
        dirty: impl IntoIterator<Item = (usize, Source)>,
        retain: bool,
    ) -> Option<MarkedSlots> {
        let heap = self.heaps.get_mut(&start).filter(|heap| !heap.ambiguous && heap.step == 32)?;
        for (index, source) in dirty.into_iter().filter(|&(index, _)| index < heap.count) {
            let mut record = [0; 12];
            let address = start + index as u64 * heap.step;
            if super::safe_read(address as *const u8, &mut record) {
                heap.marked.insert(index, Mark { bytes: record, source: Some(source) });
                if retain {
                    Arc::make_mut(&mut heap.ready).insert(index, record);
                }
                self.counts.reported_slots += 1;
            } else if retain {
                heap.marked.remove(&index);
                Arc::make_mut(&mut heap.ready).remove(&index);
            }
        }
        // Coverage reads consume `marked`. Keep the bytes for later ready pieces.
        retain.then(|| Arc::clone(&heap.ready))
    }

    fn observe(&mut self, start: u64, index: usize, record: Option<Record>) {
        let Some(heap) = self.heaps.get_mut(&start).filter(|h| index < h.count) else {
            return;
        };
        let mark = heap.marked.remove(&index);
        let Some(record) = record else {
            if heap.observed.contains_key(&index) {
                Arc::make_mut(&mut heap.observed).remove(&index);
            }
            self.counts.unreadable += 1;
            return;
        };
        self.counts.observed += 1;
        let previous = heap.observed.get(&index).copied();
        if previous == Some(record) {
            return;
        }
        Arc::make_mut(&mut heap.observed).insert(index, record);
        match previous {
            None => self.counts.first += 1,
            Some(_) => {
                self.counts.changed += 1;
                match mark {
                    Some(expected) if expected.bytes == record => {
                        self.counts.matched += 1;
                        match expected.source {
                            Some(Source::Store) => self.counts.matched_stores += 1,
                            Some(Source::Copy) => self.counts.matched_copies += 1,
                            None => {}
                        }
                    }
                    Some(_) => self.counts.mismatched += 1,
                    None => self.counts.unmarked += 1,
                }
            }
        }
    }
}

struct Prediction {
    generation: u64,
    marks: HashMap<usize, Mark>,
    baseline: Arc<HashMap<usize, Record>>,
}

struct Segment(BTreeMap<u64, Prediction>);

impl Segment {
    fn capture(audit: &Audit) -> Self {
        Self(
            audit
                .heaps
                .iter()
                .filter(|(_, heap)| !heap.ambiguous)
                .map(|(&start, heap)| {
                    (
                        start,
                        Prediction {
                            generation: heap.generation,
                            marks: heap.marked.clone(),
                            baseline: Arc::clone(&heap.observed),
                        },
                    )
                })
                .collect(),
        )
    }

    fn compare(&self, audit: &mut Audit, start: u64, index: usize, record: Option<Record>) {
        let expected = self.0.get(&start).and_then(|prediction| {
            let heap = audit.heaps.get(&start)?;
            if heap.ambiguous || heap.generation != prediction.generation {
                return None;
            }
            prediction
                .marks
                .get(&index)
                .map(|mark| &mark.bytes)
                .or_else(|| prediction.baseline.get(&index))
        });
        match (expected, record) {
            (Some(expected), Some(actual)) => {
                audit.counts.predicted += 1;
                if *expected != actual {
                    audit.counts.prediction_diffs += 1;
                    if audit.counts.prediction_diffs == 1 {
                        eprintln!("DESCRIPTOR_MARK_PREDICTION_MISMATCH heap={start:#x} slot={index}");
                    }
                    if super::ready_sync::full_scan(start) {
                        super::ready_sync::disable();
                    }
                }
            }
            (Some(_), None) => audit.counts.predicted_unreadable += 1,
            (None, _) => audit.counts.prediction_fallbacks += 1,
        }
    }
}

thread_local! {
    static READY: RefCell<Option<Segment>> = const { RefCell::new(None) };
}

/// Keeps the mark snapshot fixed throughout one ready segment, including repeated table reads.
pub(super) struct ReadySegment {
    previous: Option<Segment>,
    _sync: Option<super::ready_sync::Scope>,
    _local: PhantomData<Rc<()>>,
}

impl ReadySegment {
    pub(super) fn begin() -> Option<Self> {
        if !enabled() {
            return None;
        }
        let mut state = audit();
        let retain = super::ready_sync::mode() != super::ready_sync::Mode::Off;
        let sync = super::descriptor_stores::take().and_then(|(heap, dirty)| {
            let marked = state.apply_store_marks(heap, dirty, retain)?;
            super::ready_sync::Scope::begin(heap, marked, super::glue::presents())
        });
        let segment = (super::descriptor_stores::coverage_enabled()
            || super::ready_sync::audit_reads()).then(|| Segment::capture(&state));
        Some(Self {
            previous: READY.replace(segment),
            _sync: sync,
            _local: PhantomData,
        })
    }
}

impl Drop for ReadySegment {
    fn drop(&mut self) {
        READY.set(self.previous.take());
    }
}

fn audit() -> MutexGuard<'static, Audit> {
    static AUDIT: OnceLock<Mutex<Audit>> = OnceLock::new();
    AUDIT
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn add_heap(start: u64, step: u64, count: usize) {
    if enabled() {
        audit().add_heap(start, step, count);
    }
}

pub(crate) fn remove_heap(start: u64) {
    if enabled() {
        audit().remove_heap(start);
    }
}

pub(crate) fn created(handle: u64, record: Record) {
    if enabled() {
        let mut audit = audit();
        if let Some(slots) = audit.slots(handle, 1, None) {
            audit.mark(slots, [record]);
        }
    }
}

pub(crate) struct CopyMark {
    slots: Slots,
    bytes: Vec<u8>,
    step: usize,
}

/// Snapshot the source before copying. A subsequent plain store can replace the destination.
pub(crate) fn before_copy(dst: u64, src: u64, count: u32, step: u64) -> Option<CopyMark> {
    if !enabled() || count == 0 {
        return None;
    }
    let slots = audit().slots(dst, count as usize, Some(step))?;
    let step = step as usize;
    let len = (count as usize).checked_mul(step)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    super::safe_read(src as *const u8, &mut bytes).then_some(CopyMark { slots, bytes, step })
}

pub(crate) fn copied(copy: Option<CopyMark>) {
    if let Some(CopyMark { slots, bytes, step }) = copy {
        audit().mark(
            slots,
            bytes.chunks_exact(step).map(|record| {
                record[..12]
                    .try_into()
                    .expect("descriptor record is at least 12 bytes")
            }),
        );
    }
}

pub(super) struct Scan {
    state: RefCell<MutexGuard<'static, Audit>>,
    start: u64,
    untold_before: u64,
}

impl Scan {
    pub(super) fn begin(start: u64, step: u64, count: usize) -> Option<Self> {
        if !enabled() || !(super::descriptor_stores::coverage_enabled() || READY.with_borrow(Option::is_some)) {
            return None;
        }
        let state = audit();
        let heap = state.heaps.get(&start)?;
        if heap.ambiguous || heap.step != step || heap.count != count {
            return None;
        }
        let untold_before = state.counts.untold();
        Some(Self {
            state: RefCell::new(state),
            start,
            untold_before,
        })
    }

    pub(super) fn observe(&self, index: usize, (record, read): (Record, bool)) -> (Record, bool) {
        let current = read.then_some(record);
        let mut state = self.state.borrow_mut();
        READY.with_borrow(|ready| {
            if let Some(segment) = ready {
                segment.compare(&mut state, self.start, index, current);
            }
        });
        state.observe(self.start, index, current);
        (record, read)
    }
}

impl Drop for Scan {
    fn drop(&mut self) {
        use baremetal_metal::frame_time::{self, Metric};

        let untold = self.state.get_mut().counts.untold() - self.untold_before;
        if untold != 0 {
            frame_time::count(Metric::DescriptorUntoldSlots, untold);
        }
    }
}

pub(super) fn report(submission: u64) {
    if enabled() && (submission == 1 || submission.is_multiple_of(256)) {
        let state = audit();
        let c = &state.counts;
        eprintln!(
            "DESCRIPTOR_WRITE_MARKS submission={submission} observed={} first={} changed={} matched={} unmarked={} mismatched={} unreadable={} reported_slots={} matched_stores={} matched_copies={}",
            c.observed,
            c.first,
            c.changed,
            c.matched,
            c.unmarked,
            c.mismatched,
            c.unreadable,
            c.reported_slots,
            c.matched_stores,
            c.matched_copies
        );
        eprintln!(
            "DESCRIPTOR_MARK_PREDICTION submission={submission} compared={} diffs={} fallbacks={} predicted_unreadable={}",
            c.predicted, c.prediction_diffs, c.prediction_fallbacks, c.predicted_unreadable
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_marks_survive_empty_ready_boundaries_but_not_heap_reuse() {
        let mut words = [0u32; 24];
        words[..3].copy_from_slice(&[1, 2, 3]);
        words[8..11].copy_from_slice(&[4, 5, 6]);
        let start = words.as_mut_ptr() as u64;
        let mut audit = Audit::default();
        audit.add_heap(start, 32, 3);
        let first = audit
            .apply_store_marks(start, [(0, Source::Store), (1, Source::Copy)], true)
            .unwrap();
        assert_eq!(first.len(), 2);
        audit.observe(start, 0, Some(first[&0]));
        audit.observe(start, 1, Some(first[&1]));
        assert!(audit.heaps[&start].marked.is_empty());
        let next = audit.apply_store_marks(start, [], true).unwrap();
        assert!(Arc::ptr_eq(&first, &next));

        words[0] = 7;
        std::hint::black_box(&words);
        let updated = audit.apply_store_marks(start, [(0, Source::Store)], true).unwrap();
        assert_ne!(updated[&0], first[&0]);
        assert_eq!(updated[&1], first[&1]);

        audit.remove_heap(start);
        audit.add_heap(start, 32, 3);
        assert!(audit.apply_store_marks(start, [], true).unwrap().is_empty());
    }

    #[test]
    fn counts_first_matched_and_uncovered_records_separately() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 3);
        let slots = audit.slots(0x1000, 3, Some(32)).unwrap();
        audit.observe(0x1000, 0, Some([0; 12]));
        audit.observe(0x1000, 1, Some([0; 12]));
        audit.mark(slots, [[1; 12], [2; 12], [3; 12]]);
        audit
            .heaps
            .get_mut(&0x1000)
            .unwrap()
            .marked
            .get_mut(&0)
            .unwrap()
            .source = Some(Source::Store);
        audit.observe(0x1000, 0, Some([1; 12]));
        audit.observe(0x1000, 1, Some([4; 12]));
        audit.observe(0x1000, 0, Some([5; 12]));
        // The scan consumed the marks of the first two slots only.
        assert_eq!(
            audit.heaps[&0x1000].marked.get(&2).map(|mark| mark.bytes),
            Some([3; 12])
        );
        let c = audit.counts;
        assert_eq!((c.observed, c.first, c.changed), (5, 2, 3));
        assert_eq!((c.matched, c.mismatched, c.unmarked), (1, 1, 1));
        assert_eq!(c.untold(), 2);
        assert_eq!((c.matched_stores, c.matched_copies), (1, 0));
    }

    #[test]
    fn rejects_a_copy_mark_when_the_heap_address_was_reused() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 2);
        let old = audit.slots(0x1000, 2, Some(32)).unwrap();
        audit.observe(0x1000, 0, Some([1; 12]));
        audit.remove_heap(0x1000);
        audit.add_heap(0x1000, 32, 2);
        audit.mark(old, [[2; 12], [3; 12]]);
        assert!(audit.heaps[&0x1000].marked.is_empty());
        audit.observe(0x1000, 0, Some([2; 12]));
        assert_eq!((audit.counts.first, audit.counts.changed), (2, 0));
    }

    #[test]
    fn rejects_ambiguous_unaligned_and_out_of_range_copy_marks() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 4);
        assert!(audit.slots(0x1001, 1, Some(32)).is_none());
        assert!(audit.slots(0x1000, 1, Some(16)).is_none());
        assert!(audit.slots(0x1060, 2, Some(32)).is_none());
        assert!(audit.slots(0x1060, 1, Some(32)).is_some());
        audit.add_heap(0x1040, 32, 1);
        assert!(audit.slots(0x1040, 1, Some(32)).is_none());
    }

    #[test]
    fn unreadable_slots_and_aliased_heaps_do_not_reuse_prior_marks() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 2);
        let old = audit.slots(0x1000, 1, None).unwrap();
        audit.observe(0x1000, 0, Some([0; 12]));
        audit.mark(old, [[2; 12]]);
        audit.observe(0x1000, 0, None);
        audit.observe(0x1000, 0, Some([2; 12]));
        assert_eq!(
            (
                audit.counts.first,
                audit.counts.changed,
                audit.counts.unreadable
            ),
            (2, 0, 1)
        );
        audit.add_heap(0x1000, 16, 2);
        audit.mark(old, [[3; 12]]);
        assert!(audit.heaps[&0x1000].marked.is_empty());
        audit.remove_heap(0x1000);
        assert!(audit.slots(0x1000, 1, None).is_none());
        audit.remove_heap(0x1000);
        audit.add_heap(0x1000, 32, 2);
        let new = audit.slots(0x1000, 1, None).unwrap();
        assert_ne!(new.generation, old.generation);
    }

    #[test]
    fn predicts_a_stale_mark_as_wrong_even_when_the_record_did_not_change() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 1);
        let slots = audit.slots(0x1000, 1, None).unwrap();
        audit.observe(0x1000, 0, Some([1; 12]));
        audit.mark(slots, [[2; 12]]);
        let segment = Segment::capture(&audit);
        segment.compare(&mut audit, 0x1000, 0, Some([1; 12]));
        audit.observe(0x1000, 0, Some([1; 12]));
        assert_eq!(audit.counts.changed, 0);
        assert_eq!(
            (audit.counts.predicted, audit.counts.prediction_diffs),
            (1, 1)
        );
    }

    #[test]
    fn freezes_marks_and_baseline_across_reads_until_the_next_ready_segment() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 1);
        let slots = audit.slots(0x1000, 1, None).unwrap();
        audit.observe(0x1000, 0, Some([1; 12]));
        let segment = Segment::capture(&audit);

        audit.mark(slots, [[2; 12]]);
        for _ in 0..2 {
            segment.compare(&mut audit, 0x1000, 0, Some([2; 12]));
            audit.observe(0x1000, 0, Some([2; 12]));
        }
        let next = Segment::capture(&audit);
        next.compare(&mut audit, 0x1000, 0, Some([2; 12]));
        assert_eq!(
            (audit.counts.predicted, audit.counts.prediction_diffs),
            (3, 2)
        );
    }

    #[test]
    fn separates_fallbacks_unreadable_predictions_and_reused_heap_generations() {
        let mut audit = Audit::default();
        audit.add_heap(0x1000, 32, 2);
        let first = audit.slots(0x1000, 1, None).unwrap();
        audit.mark(first, [[1; 12]]);
        let segment = Segment::capture(&audit);
        segment.compare(&mut audit, 0x1000, 0, None);
        segment.compare(&mut audit, 0x1000, 1, Some([2; 12]));
        audit.remove_heap(0x1000);
        audit.add_heap(0x1000, 32, 2);
        segment.compare(&mut audit, 0x1000, 0, Some([3; 12]));
        assert_eq!(
            (audit.counts.predicted, audit.counts.predicted_unreadable),
            (0, 1)
        );
        assert_eq!(audit.counts.prediction_fallbacks, 2);
    }
}

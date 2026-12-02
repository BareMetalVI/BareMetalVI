//! Parallel writes of raw descriptors read at an ordered table boundary.
//! The early union is only a prediction for the check mode.
use super::*;
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    pub(super) fn from_switch() -> Self {
        match baremetal_core::switches::DESCRIPTOR_BATCH_SYNC
            .var()
            .as_deref()
        {
            Ok("1") => Self::On,
            Ok("check") => Self::Check,
            _ => Self::Off,
        }
    }
}

type Slot = (*const (), usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    words: [u64; 3],
    allocation: Option<usize>,
}

impl Entry {
    fn from_buffer<B: DescriptorBackend>(
        backend: &B,
        buffer: &B::Buffer,
        address: *const u8,
        size: u32,
    ) -> Self {
        Self {
            words: [backend.gpu_address(buffer, address), 0, u64::from(size)],
            allocation: backend.buffer_allocation(buffer),
        }
    }

    fn read<B: DescriptorBackend>(backend: &B, heap: &B::Heap, index: usize) -> Option<Self> {
        Some(Self {
            words: backend.argument_words(heap, index)?,
            allocation: backend.descriptor_allocation(heap, index),
        })
    }
}

#[derive(Default)]
pub(super) struct RawProof {
    compared: usize,
    word_differences: usize,
    allocation_compared: usize,
    allocation_differences: usize,
}

impl RawProof {
    fn compare(&mut self, expected: Entry, actual: Entry) {
        self.compared += 1;
        self.word_differences += usize::from(expected.words != actual.words);
        self.allocation_compared += usize::from(expected.allocation.is_some());
        self.allocation_differences += usize::from(expected.allocation != actual.allocation);
    }
}

/// Delay raw argument writes only within their original ordered scan. Flush before a
/// general mirror can read or replace another entry, and before the command consumes
/// the table. Plain guest stores have no generation that authorizes an earlier read.
pub(super) struct RawWrites<'a, B: DescriptorBackend> {
    min_entries: usize,
    table_enabled: bool,
    host: &'a NativeHost<B>,
    pending: Vec<BufferEntry<Rc<B::Buffer>>>,
    proof: Option<&'a mut RawProof>,
}

impl<'a, B: DescriptorBackend> RawWrites<'a, B> {
    pub(super) fn new(
        host: &'a NativeHost<B>,
        traced: bool,
        proof: Option<&'a mut RawProof>,
    ) -> Self {
        let enabled = host.descriptor_batch == Mode::On;
        #[cfg(target_os = "macos")]
        let enabled = host.descriptor_batch != Mode::Check
            && super::super::ab::Switch::DescriptorBatch.enabled(enabled);

        let enabled = enabled && host.table_clean && !traced && !super::super::silent::on();
        Self {
            min_entries: if enabled {
                host.backend.raw_buffer_batch_min_entries()
            } else {
                usize::MAX
            },
            table_enabled: false,
            host,
            pending: Vec::new(),
            proof,
        }
    }

    pub(super) fn start_table(&mut self, heap: &NativeHeap<B>, entries: usize) {
        self.table_enabled = entries >= self.min_entries && heap.kind == HeapKind::Resource;
        if self.table_enabled && self.pending.capacity() == 0 {
            self.pending = self.host.raw_pending.take();
        }
    }

    pub(super) fn mirror(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        kind: Quick,
        state: ([u8; 12], u64, u64),
    ) -> Option<Result<bool, String>> {
        if self.table_enabled && matches!(kind, Quick::Buffer { .. }) {
            let result = host.mirror_quick_with(heap, index, kind, state, |entry| {
                self.pending.push(entry);
            });
            if result.is_none() {
                self.flush(host, heap);
            }
            return result;
        }
        if let Some(proof) = self.proof.as_deref_mut()
            && matches!(kind, Quick::Buffer { .. })
        {
            return host.mirror_quick_with(heap, index, kind, state, |entry| {
                let backend = &host.backend;
                let expected =
                    Entry::from_buffer(backend, &entry.buffer, entry.address, entry.size);
                backend.write_buffer(&heap.heap, index, &entry.buffer, entry.address, entry.size);
                if let Some(actual) = Entry::read(backend, &heap.heap, index) {
                    proof.compare(expected, actual);
                }
            });
        }
        self.flush(host, heap);
        let (record, memory, resources) = state;
        host.mirror_quick(heap, index, record, kind, memory, resources)
    }

    pub(super) fn flush(&mut self, host: &NativeHost<B>, heap: &NativeHeap<B>) {
        if !self.pending.is_empty() {
            host.backend.write_buffer_batch(&heap.heap, &self.pending);
            self.pending.clear();
        }
    }
}

impl<B: DescriptorBackend> Drop for RawWrites<'_, B> {
    fn drop(&mut self) {
        if self.pending.capacity() != 0 {
            self.pending.clear();
            self.host
                .raw_pending
                .replace(std::mem::take(&mut self.pending));
        }
    }
}

#[derive(Default)]
pub(super) struct Check {
    dependencies: Option<table_clean::Dependencies>,
    // Each certified table points into its heap's sorted list of ordered typed slots.
    covered: HashMap<table_clean::Table, Range<usize>>,
    ordered: HashMap<*const (), Vec<usize>>,
    writes: HashMap<Slot, Entry>,
    proof: RawProof,
    compared: usize,
    differences: usize,
    invalidated: usize,
    invalidated_differences: usize,
    ordered_slots: usize,
}

impl Check {
    fn covered_slots(&self, table: table_clean::Table) -> Option<&[usize]> {
        let range = self.covered.get(&table)?;
        if range.is_empty() {
            return Some(&[]);
        }
        Some(&self.ordered[&table.1][range.clone()])
    }

    pub(super) fn sync_tables<B: DescriptorBackend>(
        &mut self,
        host: &NativeHost<B>,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) {
        let Some(dependencies) = self.dependencies else {
            host.remirror_tables(root, binding);
            return;
        };
        if dependencies != host.batch_dependencies() {
            host.remirror_tables_with_proof(root, binding, Some(&mut self.proof));
            return;
        }
        // A batched slot starts with its predicted words until the legacy pass first reaches
        // it. For subsequent draws retain the words left by prior ordered operations such as
        // typed-view promotion. Capture untouched words before the legacy scan can change them.
        let mut expected = Vec::new();
        let mut ordered_slots = 0;
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, start)) = r else {
                continue;
            };
            if matches!(heap.records.get(), super::super::list::Records::Released) {
                continue;
            }
            let identity = Rc::as_ptr(heap).cast();
            let span = NativeHost::table_span(heap, slot, *start, binding);
            let covered = self.covered_slots((heap.start, identity, span.start, span.end));
            let mut ordered = covered.unwrap_or_default().iter().copied().peekable();
            ordered_slots += ordered.len();
            for index in span {
                if ordered.next_if_eq(&index).is_some() {
                    continue;
                }
                let key = (identity, index);
                let words = self.writes.get(&key).copied().or_else(|| {
                    covered.and_then(|_| Entry::read(&host.backend, &heap.heap, index))
                });
                if let Some(words) = words {
                    expected.push((heap, index, words));
                }
            }
        }
        self.ordered_slots += ordered_slots;
        host.remirror_tables_with_proof(root, binding, Some(&mut self.proof));
        // A change during the ordered scan can itself be caused by a later descriptor.
        // Keep the mismatch visible even when the early prediction became invalid.
        let stable = self.can_compare(host.batch_dependencies(), expected.len());
        for (heap, index, expected) in expected {
            self.writes.remove(&(Rc::as_ptr(heap).cast(), index));
            let Some(actual) = Entry::read(&host.backend, &heap.heap, index) else {
                continue;
            };
            self.compared += usize::from(stable);
            if actual != expected {
                self.differences += usize::from(stable);
                self.invalidated_differences += usize::from(!stable);
                tracing::warn!(
                    submission = host.submissions.get(),
                    heap = heap.start,
                    index,
                    stable,
                    ?expected,
                    ?actual,
                    "descriptor batch check: early argument word or allocation difference"
                );
            }
        }
    }

    fn can_compare(&mut self, dependencies: table_clean::Dependencies, count: usize) -> bool {
        if self.dependencies != Some(dependencies) {
            self.invalidated += count;
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(super) fn results(&self) -> (usize, usize) {
        (self.compared, self.differences)
    }

    pub(super) fn report(self, submission: u64) {
        #[cfg(target_os = "macos")]
        super::super::descriptor_marks::report(submission);
        if self.dependencies.is_some() {
            tracing::info!(
                submission,
                compared = self.compared,
                differences = self.differences,
                invalidated = self.invalidated,
                invalidated_differences = self.invalidated_differences,
                ordered_slots = self.ordered_slots,
                ordered_raw_compared = self.proof.compared,
                ordered_raw_differences = self.proof.word_differences,
                ordered_raw_allocation_compared = self.proof.allocation_compared,
                ordered_raw_allocation_differences = self.proof.allocation_differences,
                "descriptor batch check"
            );
        }
    }
}

/// Sort by start so each slot in a heap is visited once, including adjacent spans.
fn union(spans: &mut Vec<Range<usize>>) -> Vec<Range<usize>> {
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    spans.dedup();
    let mut merged: Vec<Range<usize>> = Vec::new();
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
        } else {
            merged.push(span.clone());
        }
    }
    merged
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn batch_dependencies(&self) -> table_clean::Dependencies {
        table_clean::Dependencies {
            memory: self.memory.generation(),
            resources: self.resources_epoch.get(),
            spans: self.spans_made.get(),
        }
    }

    pub(super) fn batch_tables(&self, lists: &[&NativeList<B>]) -> Check {
        let mut check = Check::default();
        if self.descriptor_batch != Mode::Check
            || !self.table_clean
            || super::super::descriptor_trace::on()
            || super::super::silent::on()
        {
            return check;
        }
        #[cfg(target_os = "macos")]
        let _remirror = Timer::new(Metric::Remirror);
        let dependencies = self.batch_dependencies();
        check.dependencies = Some(dependencies);
        let mut heaps = HashMap::<*const (), (&NativeHeap<B>, Vec<Range<usize>>)>::new();
        for cmd in lists.iter().flat_map(|list| &list.cmds) {
            let (root, binding) = match cmd {
                Cmd::Dispatch {
                    root,
                    pso,
                    indirect: None,
                    count: None,
                    ..
                } => (root, pso.binding.as_ref()),
                Cmd::Draw {
                    root,
                    binding,
                    targets,
                    pso,
                    indirect: None,
                    count: None,
                    ..
                } if !targets.color.is_empty()
                    || targets.depth.is_some()
                    || self.backend.render_pipeline_targetless(pso) =>
                {
                    (root, binding.as_deref())
                }
                _ => continue,
            };
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else {
                    continue;
                };
                let span = Self::table_span(heap, slot, *first, binding);
                if !span.is_empty()
                    && self.quick_mirrors(heap)
                    && !matches!(heap.records.get(), super::super::list::Records::Released)
                {
                    heaps
                        .entry(Rc::as_ptr(heap).cast())
                        .or_insert_with(|| (heap, Vec::new()))
                        .1
                        .push(span);
                }
            }
        }

        for (identity, (heap, mut spans)) in heaps {
            // Inaccessible and partially readable heaps keep the ordered kernel-read path.
            if !self.records_readable(heap) {
                continue;
            }
            let step = Self::step(heap.kind);
            let mut blocked = Vec::new();
            let mut ordered = Vec::new();
            let mut quick = self.quick.take();
            for span in union(&mut spans) {
                let first = ordered.len();
                ordered.extend(heap.typed_pending.borrow().batch_ordered(span.clone()));
                let typed = &ordered[first..];
                #[cfg(target_os = "macos")]
                if self.trace_mirrors {
                    frame_time::count(Metric::TableScan, 1);
                    frame_time::count(Metric::RecordLoads, 1);
                }
                quick.clear();
                self.classify_changes(heap, span, dependencies, &mut quick, |index| {
                    // SAFETY: records_readable covers the whole heap, including this slot.
                    unsafe { record_loaded(heap.start + index as u64 * step) }
                });
                for &(index, record, kind) in &quick {
                    // This slot may still hold a promoted Metal view when its table is used.
                    // Read the record then, so a late rewrite can remove the view in order.
                    if typed.binary_search(&index).is_ok() {
                        continue;
                    }
                    if !self.stage_batch_entry(heap, index, record, kind, &mut check) {
                        blocked.push(index..index + 1);
                    }
                }
            }
            self.quick.replace(quick);
            if self.batch_dependencies() != dependencies {
                continue;
            }
            for span in spans {
                let first = blocked.partition_point(|bad| bad.end <= span.start);
                if blocked.get(first).is_some_and(|bad| bad.start < span.end) {
                    continue;
                }
                let table = (heap.start, identity, span.start, span.end);
                let typed = ordered.partition_point(|&i| i < span.start)
                    ..ordered.partition_point(|&i| i < span.end);
                check.covered.insert(table, typed);
            }
            if !ordered.is_empty() {
                check.ordered.insert(identity, ordered);
            }
        }
        check
    }

    fn stage_batch_entry(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        kind: Quick,
        check: &mut Check,
    ) -> bool {
        match kind {
            Quick::Buffer { addr, size, .. } => {
                let Ok(Some((buffer, address, _))) =
                    self.resolve_pool_followed(addr, u64::from(size))
                else {
                    return false;
                };
                check.writes.insert(
                    ((heap as *const NativeHeap<B>).cast(), index),
                    Entry::from_buffer(&self.backend, &buffer, address, size),
                );
                true
            }
            Quick::Nothing { words: Some(_), .. } => {
                !self.cache_mirrors || !self.mirror_cache.borrow().contains_key(&record)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_argument_words_do_not_cover_the_wrong_allocation() {
        let mut proof = RawProof::default();
        let expected = Entry {
            words: [1, 0, 16],
            allocation: Some(2),
        };
        proof.compare(
            expected,
            Entry {
                allocation: Some(3),
                ..expected
            },
        );
        assert_eq!((proof.compared, proof.word_differences), (1, 0));
        assert_eq!(
            (proof.allocation_compared, proof.allocation_differences),
            (1, 1)
        );
    }

    #[test]
    fn a_dependency_change_during_ordered_remirror_invalidates_the_comparison() {
        let deps = table_clean::Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let mut check = Check {
            dependencies: Some(deps),
            ..Default::default()
        };
        assert!(check.can_compare(deps, 20));
        for changed in [
            table_clean::Dependencies { memory: 4, ..deps },
            table_clean::Dependencies {
                resources: 5,
                ..deps
            },
            table_clean::Dependencies { spans: 6, ..deps },
        ] {
            assert!(!check.can_compare(changed, 20));
        }
        assert_eq!(check.invalidated, 60);
        assert_eq!(check.results(), (0, 0));
    }
}

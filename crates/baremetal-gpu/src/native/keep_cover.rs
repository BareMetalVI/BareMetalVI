//! `BAREMETAL_KEEP_COVER`: a submission's slots stay read when the title maps pages that none of them shows.
//!
//! The title's threads map pages at any time, up to some 50 times under one submission on the road. Each command after that
//! read its tables again, 2.3 us for each of up to 2,000, and found the entries as they were. Here the first command after a
//! mapping asks whether a slot of the submission shows memory on the changed pages. If none does, the entries are as good
//! for the new mappings. Else, or if that is not known of a slot, the rest of the submission goes the old way.
//!
//! `BAREMETAL_KEEP_COVER_WIDE` keeps it in two more cases, which a drive through the town meets in every fifth picture:
//! - Nothing noted what memory a slot shows (a texel buffer's, [`NativeHost::shown_by_slot`]).
//! - The title mapped pages while the slots were being read. They were then all read again, up to three times, and after the
//!   third by each command ([`NativeHost::cover_read`]).
use super::*;
use table_clean::Dependencies;

type Bytes = (u64, u64);
type ResourceChange = (usize, Option<Bytes>, Option<Bytes>);
const HISTORY: usize = 256;

#[derive(Default)]
pub(super) struct History {
    spans: VecDeque<(u64, Bytes)>,
    resources: VecDeque<(u64, ResourceChange)>,
}

fn note<T>(log: &mut VecDeque<(u64, T)>, serial: u64, change: T) {
    // A scheduled off turn can leave a hole even in a short log.
    if log.back().is_some_and(|last| last.0.checked_add(1) != Some(serial)) {
        log.clear();
    }
    if log.len() == HISTORY {
        log.pop_front();
    }
    log.push_back((serial, change));
}

fn since<T>(log: &VecDeque<(u64, T)>, was: u64, now: u64) -> Option<impl Iterator<Item = &T>> {
    let n = usize::try_from(now.checked_sub(was)?).ok()?;
    if n > log.len() || n != 0 && log.back()?.0 != now {
        return None;
    }
    Some(log.iter().rev().take(n).map(|item| &item.1))
}

impl<F> SlotRuns<F> {
    pub(in crate::native) fn changes(&self) -> PrepMode {
        use crate::native::ab::Switch;
        let mode = Switch::CoverChanges.mode(self.changes);
        if mode != PrepMode::Off && Switch::KeepCover.enabled(self.keep) { mode } else { PrepMode::Off }
    }

    pub(in crate::native) fn note_span(&self, serial: u64, (start, len): (usize, usize)) {
        if self.changes() != PrepMode::Off {
            note(&mut self.history.borrow_mut().spans, serial, (start as u64, len as u64));
        }
    }

    pub(in crate::native) fn note_resource(&self, serial: u64, key: usize, old: Option<Bytes>, new: Option<Bytes>) {
        note(&mut self.history.borrow_mut().resources, serial, (key, old, new));
    }
}

/// The pages that the slots of this submission show.
#[derive(Default)]
pub(super) struct Reach {
    pages: Wanted,
    /// `None` until a command asks. `false`: this submission keeps nothing more.
    pub(super) keeps: Option<bool>,
    /// Whether the memory of one was known only by its own bytes.
    by_slot: bool,
    /// `BAREMETAL_KEEP_COVER_WIDE=verify`: each slot that shows memory, with its span and its range.
    shown: Vec<(*const (), usize, Option<SpanRef>, Option<(u64, u64)>)>,
}

impl Reach {
    pub(super) fn forget(&mut self) {
        self.pages.clear();
        self.keeps = None;
        self.by_slot = false;
        self.shown.clear();
    }

    fn add(&mut self, (addr, len): (u64, u64)) {
        let end = addr.saturating_add(len).div_ceil(1 << PAGE);
        let pages = (addr >> PAGE).min(PAGES as u64) as usize..end.min(PAGES as u64) as usize;
        if !pages.is_empty() {
            self.pages.add(pages, TypedPromote::None);
        }
    }

    /// Whether a slot shows memory on the pages from address `from` up to `to`.
    fn shows(&self, from: usize, to: usize) -> bool {
        let (first, end) = (from >> PAGE, to.div_ceil(1 << PAGE));
        // Views are not looked for beyond.
        if first >= end || end > PAGES {
            return first < end;
        }
        let (list, last) = (&self.pages.list, end - 1);
        let words = list[list.partition_point(|w| (w.0 as usize) < first / 64)..].iter();
        words
            .take_while(|w| w.0 as usize <= last / 64)
            .any(|&(word, mut bits)| {
                if word as usize == first / 64 {
                    bits &= !0 << (first % 64);
                }
                if word as usize == last / 64 {
                    bits &= !0 >> (63 - last % 64);
                }
                bits != 0
            })
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(in crate::native) fn span_removed(&self, range: (usize, usize)) {
        if self.slots.changes() != PrepMode::Off {
            let serial = self.spans_made.get().checked_add(1).expect("span version overflow");
            self.spans_made.set(serial);
            self.slots.note_span(serial, range);
        }
    }

    // Twins can serve several texture keys. Inserting or removing an own buffer can
    // change which predecessor an address lookup finds even beyond that buffer's end.
    pub(super) fn cover_aliases(&self) -> (u64, u64, usize) {
        (self.twins_version.get(), self.own_made.get(), self.own.borrow().len())
    }

    // The page reach alone omits images, unresolved records and buffers named by object.
    // Check the records used by the original scan, including slots of later commands.
    fn changes_clear<'a>(
        &self,
        wanted: impl Iterator<Item = (*const (), &'a Wanted)>,
        reach: &Reach,
        was: Dependencies,
        now: Dependencies,
    ) -> Result<(), Metric> {
        let dependency = Metric::CoverChangesByDependency;
        let resource_change = Metric::CoverChangesByResource;
        let history = self.slots.history.borrow();
        let (Some(spans), Some(resources)) = (
            since(&history.spans, was.spans, now.spans),
            since(&history.resources, was.resources, now.resources),
        ) else {
            frame_time::count(Metric::CoverChangesOverflow, 1);
            return Err(dependency);
        };
        if self.slots.aliases.get() != self.cover_aliases() {
            return Err(dependency);
        }
        let mut keys = baremetal_core::fast_hash::HashSet::default();
        let mut ranges = Vec::new();
        ranges.extend(spans.copied());
        let span_count = ranges.len();
        for &(key, old, new) in resources {
            keys.insert(key);
            ranges.extend(old);
            ranges.extend(new);
        }
        for (i, (start, len)) in ranges.iter_mut().enumerate() {
            let cause = if i < span_count { Metric::CoverChangesBySpan } else { resource_change };
            let end = start.checked_add(*len).ok_or(cause)?;
            if *len == 0 || reach.shows(*start as usize, end as usize) {
                return Err(cause);
            }
            *len = end;
        }
        ranges.sort_unstable();
        ranges.dedup_by(|next, previous| {
            if next.0 > previous.1 { return false; }
            previous.1 = previous.1.max(next.1);
            true
        });
        let check_range = |addr: u64, len: u64| {
            let end = addr.checked_add(len).ok_or(dependency)?;
            let first = ranges.partition_point(|&(_, to)| to <= addr);
            if ranges.get(first).is_none_or(|&(from, _)| from >= end) {
                return Ok(());
            }
            // The merged ranges lost their source. Recover it only on refusal.
            let span = history.spans.iter().rev().take(span_count)
                .any(|&(_, (from, size))| from < end && addr < from + size);
            Err(if span { Metric::CoverChangesBySpan } else { resource_change })
        };
        let heaps = self.heaps.borrow();
        let mut kept = self.slots.kept.borrow_mut();
        for (of, wanted) in wanted.filter(|w| !w.1.list.is_empty()) {
            let heap = heaps.iter().find(|h| Rc::as_ptr(h).cast() == of).ok_or(dependency)?;
            if heap.kind == HeapKind::Sampler { continue; }
            if self.slots.deferred.get() == Some(of) {
                let _capture = frame_time::Timer::new(Metric::CoverChangesCapture);
                let mut bytes = Vec::new();
                for (look, &(word, bits)) in self.slots.threads.looks.borrow().iter().zip(&wanted.list) {
                    look.capture(word as usize, bits, &mut bytes);
                }
                kept.push((of, bytes, Vec::new()));
                self.slots.deferred.set(None);
            }
            let (_, slots, _) = kept.iter().find(|k| k.0 == of).ok_or(dependency)?;
            if !self.reads_heap(heap) || matches!(heap.records.get(), crate::native::list::Records::Released)
                || slots.len() != wanted.list.iter().map(|w| w.1.count_ones() as usize).sum::<usize>()
            {
                return Err(dependency);
            }
            let pending = heap.pending_mirror.borrow();
            let stamps = heap.mirrored.borrow();
            let handed = heap.handed.borrow();
            let images = heap.images.borrow_mut();
            let light = heap.light.borrow();
            let own = heap.own_buffers.borrow();
            for &(index, slot) in slots {
                let slot = slot.ok_or(dependency)?;
                let tagged = slot[..4] == VIEW_TAG.to_le_bytes();
                if handed.unfinished(index) || self.read_guest_slot(heap, index, true).is_none_or(|current| {
                    current[..16] != slot[..16] || tagged && slot[12..16] != [0; 4] && current != slot
                }) {
                    return Err(dependency);
                }
                if images.of.get(&index).is_some_and(|key| keys.contains(key))
                    || light.shown(index).and_then(|v| v.1).is_some_and(|key| keys.contains(&key))
                    || own.of.get(&index).is_some_and(|key| keys.contains(key))
                {
                    return Err(resource_change);
                }
                let record = slot[..12].try_into().expect("12 bytes");
                // As in the late scan, a pending non-view without a stamp has no
                // resource or mapping dependency. Its tail was never loaded.
                if let Some((prev, _, _)) = pending.get(&index) {
                    if !tagged && *prev == record && !stamps.contains_key(&index)
                        && heap.guest.borrow().word(index / 64) & (1 << (index % 64)) == 0 {
                        continue;
                    }
                    return Err(dependency);
                }
                if record == [0; 12] || is_freelist_slot(&record, heap.count) { continue; }
                let direct = guest_descriptors::direct_record(&record);
                if (direct || slot[12..16] != [0; 4]) && !valid_slot(&slot) { return Err(dependency); }
                if direct {
                    let (addr, len, _) = vsharp_range(words(slot[16..].try_into().expect("16 bytes")));
                    check_range(addr, len)?;
                    continue;
                }
                let view = crate::descriptor::view_record(record).ok_or(dependency)?;
                use crate::descriptor::View;
                match &view {
                    View::Shader(key, _) if keys.contains(key) => return Err(resource_change),
                    View::Unordered(key, counter, _) if keys.contains(key) || keys.contains(counter) => return Err(resource_change),
                    _ => {}
                }
                match decode(&view, &self.resources.borrow()) {
                    Some(Decoded::Image { resource, .. }) if !keys.contains(&resource) => {}
                    Some(Decoded::Buffer { addr, size }) => check_range(addr, u64::from(size))?,
                    Some(Decoded::Image { .. }) => return Err(resource_change),
                    _ => return Err(dependency),
                }
            }
        }
        Ok(())
    }

    fn lost_cover(&self, cause: Metric) {
        if self.slots.local() != PrepMode::Off && self.slots.loss.get().is_none() {
            self.slots.loss.set(Some(cause));
        }
    }

    /// Charge the entire tail to its first loss, even if a later write clears the cover.
    /// Never renew it here. A different command may still need a dirty slot.
    pub(in crate::native) fn locally_covered(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) -> bool {
        let cause = self.slots.loss.get().unwrap_or_else(|| {
            if self.clean_tables.covered.get().is_none() && self.clean_tables.uncovered.get().is_some() {
                Metric::LateWritten
            } else {
                Metric::LateUncovered
            }
        });
        self.lost_cover(cause);
        frame_time::count(cause, 1);
        let deps = self.batch_dependencies();
        let verify = self.slots.local() == PrepMode::Verify;
        let mut clean = true;
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else { continue };
            if matches!(heap.records.get(), crate::native::list::Records::Released) {
                return false;
            }
            let end = Self::table_span(heap, slot, *first, binding).end;
            let table = (heap.start, Rc::as_ptr(heap).cast(), *first, end);
            let intact = self.clean_tables.intact(table, deps);
            clean &= intact;
            if verify {
                let gaps = self.clean_tables.gaps(table, deps);
                if intact != gaps.is_empty() {
                    frame_time::count(Metric::LateDiffers, 1);
                }
                self.clean_tables.recycle(gaps);
            } else if !clean {
                return false;
            }
        }
        if clean {
            frame_time::count(Metric::LateClean, 1);
        }
        clean && !verify
    }

    /// Renew only a complete cover across changes outside the submission's reach.
    #[cold]
    pub(in crate::native) fn keep_cover(&self) -> bool {
        if !crate::native::ab::Switch::KeepCover.enabled(self.slots.keep) {
            return false;
        }
        // Before the log is read: the next command sees what changes from here on.
        let now = self.batch_dependencies();
        let Some(was) = self.clean_tables.covered.get() else {
            return false;
        };
        let gathered = self.slots.wanted.borrow();
        self.keep_cover_of(gathered.iter().map(|w| (w.0, &w.1)), was, now)
    }

    /// [`Self::keep_cover`] for the slots `wanted` of this submission, read under `was`.
    fn keep_cover_of<'a>(
        &self,
        wanted: impl Iterator<Item = (*const (), &'a Wanted)> + Clone,
        was: Dependencies,
        now: Dependencies,
    ) -> bool {
        let mut reach = self.slots.reach.borrow_mut();
        if reach.keeps == Some(false) {
            return false;
        }
        let made = was.resources != now.resources || was.spans != now.spans;
        if made && self.slots.changes() == PrepMode::Off {
            frame_time::count(Metric::CoverMade, 1);
            self.lost_cover(if was.resources != now.resources {
                Metric::LateResources
            } else {
                Metric::LateSpans
            });
            return false;
        }
        let _renew = made.then(|| frame_time::Timer::new(Metric::CoverChangesRenew));
        let first = reach.keeps.is_none();
        let known = reach.keeps.unwrap_or_else(|| {
            let known = self.find_reach(wanted.clone(), &mut reach);
            reach.pages.sort();
            known
        });
        let changed = self.memory.changed_since(was.memory).filter(|_| known);
        let clear = changed.as_ref()
            .is_some_and(|changed| !changed.iter().any(|&(from, to)| reach.shows(from, to)));
        let refusal = if !clear {
            Some(Metric::CoverChangesByMemory)
        } else if made {
            self.changes_clear(wanted, &reach, was, now).err()
                .or_else(|| (self.batch_dependencies() != now).then_some(Metric::CoverChangesByDependency))
        } else {
            None
        };
        let kept = refusal.is_none()
            && (self.slots.wide != PrepMode::Verify || self.shows_present(&reach, now));
        if made {
            frame_time::count(if kept { Metric::CoverKeptChanged } else { Metric::CoverLostChanged }, 1);
            if !kept {
                frame_time::count(refusal.unwrap_or(Metric::CoverChangesByDependency), 1);
            }
            if kept && self.slots.changes() == PrepMode::Verify {
                self.slots.checking_changes.set(true);
            }
        }
        if !kept {
            self.lost_cover(if was.resources != now.resources {
                Metric::LateResources
            } else if was.spans != now.spans {
                Metric::LateSpans
            } else if !known {
                Metric::LateUnknown
            } else if changed.is_none() {
                Metric::LateHistory
            } else if !clear {
                Metric::LateTouched
            } else {
                Metric::LateMismatch
            });
        }
        reach.keeps = Some(kept);
        if kept && first && reach.by_slot {
            frame_time::count(Metric::CoverKnown, 1);
        }
        let metric = match (kept, known) {
            (true, _) => Metric::CoverKept,
            (_, true) => Metric::CoverTouched,
            _ => Metric::CoverUnsure,
        };
        frame_time::count(metric, 1);
        // For `verify` each command reads its tables again, which it does not where they are marked for the mappings of now.
        if kept && (self.slots.mode == PrepMode::Verify || self.slots.checking_changes.get()) {
            self.clean_tables.covered.set(Some(now));
        } else if kept {
            self.clean_tables.renew(was, now);
        }
        kept
    }

    // Keep the baseline's writes. Compare actual texture words too:
    // will_show alone reduces all non-null images to the same value.
    pub(in crate::native) fn check_changes(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        late: impl FnOnce(),
    ) -> bool {
        if !self.slots.checking_changes.get() || !self.slots.on.get() {
            return false;
        }
        let covered = self.clean_tables.covered.get();
        let shown = |heap: &NativeHeap<B>, index| (
            self.backend.argument_words(&heap.heap, index),
            heap.light.borrow().shown(index).map(|v| v.1)
                .unwrap_or_else(|| heap.images.borrow_mut().of.get(&index).copied()),
            self.will_show(heap, index),
            Self::verification_rows(heap, index),
        );
        let by_gpu = |heap: &NativeHeap<B>, index| heap.guest.borrow().claims(index) || heap.handed.borrow().unfinished(index);
        let typed = TypedReads::of(binding);
        let mut before = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else { continue };
            let reads = if binding.is_none() { TypedPromote::All } else { typed.table(slot, *first) };
            for index in Self::table_span(heap, slot, *first, binding) {
                let untyped = !reads.wants(index) || heap.typed_pending.borrow().contains(index);
                before.push((heap, index, shown(heap, index), by_gpu(heap, index), heap.is_pure(index), untyped));
            }
        }
        self.clean_tables.reread_for_verification();
        late();
        let kept = self.slots.kept.borrow();
        let mut different = 0;
        for (heap, index, mut was, gpu_had, plain, untyped) in before {
            // Compare unchanged non-views too. Only checked views had their payload read.
            let read = kept.iter().find(|k| k.0 == Rc::as_ptr(heap).cast()).and_then(|k| noted(&k.1, index));
            let Some(read) = read else { continue };
            let tagged = read[..4] == VIEW_TAG.to_le_bytes();
            if self.read_guest_slot(heap, index, true).is_none_or(|current| {
                current[..16] != read[..16] || tagged && read[12..16] != [0; 4] && current != *read
            }) { continue; }
            let mut now = shown(heap, index);
            let gpu_has = by_gpu(heap, index);
            if tagged && (gpu_had || gpu_has) {
                // The GPU writes the entry and its rows after this. `will_show` says what comes of the entry; the rows
                // that we wrote must be those it makes of the slot.
                (was.0, now.0) = (None, None);
                now.3 = if gpu_had { was.3 } else {
                    let v = words(read[16..].try_into().expect("16 bytes"));
                    (was.3.0.map(|_| [v[0], v[1], v[2], v[3], 0, 0, 0, 0]), was.3.1.map(|_| [vsharp_range(v).2, 0]))
                };
            }
            if was.2.is_none() || now.2.is_none() { (was.2, now.2) = (None, None); }
            if was.1.is_none() && now.1.is_none() {
                self.normalize_texels(&mut was.0, &mut now.0, plain, untyped);
            }
            if was != now {
                different += 1;
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    tracing::warn!("BAREMETAL_COVER_CHANGES: slot {index} of the heap at {:#x}: {read:x?}, kept {was:x?}, today {now:x?}", heap.start);
                }
            }
        }
        drop(kept);
        if different != 0 && covered.is_some_and(|deps| self.memory.generation() == deps.memory) {
            frame_time::count(Metric::CoverChangesMismatch, different);
            self.clean_tables.covered.set(None);
        }
        true
    }

    fn keeps_wide(&self) -> bool {
        crate::native::ab::Switch::KeepCoverWide.enabled(self.slots.wide != PrepMode::Off)
    }

    /// For a submission that has read its slots from `was` on, while the title mapped pages: whether the slots are as good
    /// for the mappings of now, and so covered. Else they are to be read again.
    pub(super) fn cover_read(
        &self,
        heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)],
        was: Dependencies,
    ) -> bool {
        if !self.keeps_wide() || !crate::native::ab::Switch::KeepCover.enabled(self.slots.keep) {
            return false;
        }
        let now = self.batch_dependencies();
        // A creation during the scan can affect a slot already read. Finish a stable round first.
        if self.slots.changes() != PrepMode::Off && (was.resources != now.resources || was.spans != now.spans) {
            return false;
        }
        let wanted = heaps.iter().map(|h| (Rc::as_ptr(&h.0).cast(), &h.2));
        if !self.keep_cover_of(wanted, was, now) {
            // The next reading is of other mappings.
            self.slots.reach.borrow_mut().forget();
            return false;
        }
        frame_time::count(Metric::CoverRead, 1);
        // A reading that a mapping overtook has marked nothing.
        if self.slots.mode != PrepMode::Verify {
            for (heap, _, wanted) in heaps.iter().filter(|h| h.1) {
                let table =
                    |run: Range<usize>| (heap.start, Rc::as_ptr(heap).cast(), run.start, run.end);
                wanted.runs(|run| self.clean_tables.mark(table(run), now));
            }
        }
        true
    }

    /// The memory that entry `index` shows, `size` bytes at `gpu`, by what its slot holds: if that is a view of as much, now
    /// at the same address. Whatever the slot held when it was read, the entry is then right for the mappings of now.
    fn shown_by_slot(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        (gpu, size): (u64, u64),
    ) -> Option<(u64, u64)> {
        let slot = self.read_guest_slot(heap, index, self.records_readable(heap))?;
        let record = slot[..12].try_into().expect("12 bytes");
        let (addr, len) = if guest_descriptors::direct_record(&record) {
            let v = words(slot[16..].try_into().expect("16 bytes"));
            let (addr, len, _) = valid_slot(&slot).then(|| vsharp_range(v))?;
            (addr, len)
        } else {
            let view = crate::descriptor::view_records().get(record).ok()?.clone();
            match crate::native::descriptors::decode(&view, &self.resources.borrow())? {
                Decoded::Buffer { addr, size } => (addr, u64::from(size)),
                _ => return None,
            }
        };
        (len == size && self.gpu_now(heap, addr, len) == Some(gpu)).then_some((addr, len))
    }

    /// Where the title's `len` bytes at `addr` are by the mappings of now, if one holds them.
    fn gpu_now(&self, heap: &NativeHeap<B>, addr: u64, len: u64) -> Option<u64> {
        let mut pages = self.slots.pages.borrow_mut();
        pages.follow(&self.memory, self.memory.generation());
        pages.gpu(self, heap, addr, len)
    }

    /// `BAREMETAL_KEEP_COVER_WIDE=verify`: whether every slot of a submission about to stay covered shows its memory where
    /// the mappings of `now` have it.
    #[cold]
    fn shows_present(&self, reach: &Reach, now: Dependencies) -> bool {
        let (heaps, mut same) = (self.heaps.borrow(), true);
        frame_time::count(Metric::CoverChecked, reach.shown.len() as u64);
        for &(of, index, span, range) in &reach.shown {
            let Some(heap) = heaps.iter().find(|heap| Rc::as_ptr(heap).cast() == of) else {
                continue;
            };
            let entry = self.backend.argument_words(&heap.heap, index);
            let [gpu, _, size] = entry.unwrap_or_default();
            let right = if let Some((key, _)) = span {
                let layout = self.memory.covering(key.0, key.0 + key.1);
                self.spans
                    .borrow()
                    .get(&key)
                    .is_some_and(|s| s.layout == layout)
            } else if let Some((addr, len)) = range {
                match self.gpu_now(heap, addr, len) {
                    Some(at) => (gpu, size & 0xffff_ffff) == (at, len),
                    // Nothing, or memory of several mappings: by their signature.
                    None => {
                        let sig = heap.title_views.borrow().get(&index).and_then(|v| v.2);
                        let present = self.alias_signature(addr, len);
                        sig.is_none_or(|sig| present == Some(sig) || present == Some(!sig))
                    }
                }
            } else {
                true
            };
            // Else the next command sees what the title has mapped meanwhile.
            if !right && self.memory.generation() == now.memory {
                same = false;
                self.slot_differs(format_args!(
                    "slot {index} of the heap at {:#x} stays covered with {entry:x?}, not its memory {range:x?} {span:x?}",
                    heap.start
                ));
            }
        }
        same
    }

    /// Gathers the pages of every slot this submission has read. Whether they are known of each.
    fn find_reach<'a>(
        &self,
        wanted: impl Iterator<Item = (*const (), &'a Wanted)>,
        reach: &mut Reach,
    ) -> bool {
        reach.pages.fit(PAGES);
        let (wide, verify) = (self.keeps_wide(), self.slots.wide == PrepMode::Verify);
        let heaps = self.heaps.borrow();
        for (of, wanted) in wanted.filter(|w| !w.1.list.is_empty()) {
            let Some(heap) = heaps.iter().find(|heap| Rc::as_ptr(heap).cast() == of) else {
                return false;
            };
            if heap.kind == HeapKind::Sampler {
                continue;
            }
            let (guest, title) = (heap.guest.borrow(), heap.title_views.borrow());
            let (spanned, own) = (heap.spanned.borrow(), heap.own_buffers.borrow());
            let left = heap.pending_mirror.borrow();
            for &(word, mut bits) in &wanted.list {
                while bits != 0 {
                    let index = word as usize * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(range) = guest.range(index) {
                        reach.add(range);
                        continue;
                    }
                    let entry = self
                        .backend
                        .argument_words(&heap.heap, index)
                        .unwrap_or([!0; 3]);
                    let (gpu, size) = (entry[0], entry[2] & 0xffff_ffff);
                    if gpu == 0 && entry[1] != 0 {
                        continue; // An image.
                    }
                    let nothing = gpu == 0 || size == 0;
                    let of_span = spanned.get(&index).copied();
                    let span = of_span.map(|((start, len), _)| (start as u64, len as u64));
                    // A view of memory that is not mapped shows nothing and has a range too.
                    let range = title.get(&index).map(|&(addr, len, _)| (addr, len));
                    let own = || {
                        let key = own.of.get(&index)?;
                        let resources = self.resources.borrow();
                        crate::native::descriptors::registered_buffer(&resources, *key)
                    };
                    let range = range
                        .filter(|range| nothing || size == range.1)
                        .or_else(own);
                    let range = range.or_else(|| {
                        let unknown =
                            wide && span.is_none() && !nothing && !left.contains_key(&index);
                        let shown =
                            unknown.then(|| self.shown_by_slot(heap, index, (gpu, size)))?;
                        reach.by_slot |= shown.is_some();
                        shown
                    });
                    if verify && !left.contains_key(&index) {
                        reach.shown.push((of, index, of_span, range));
                    }
                    match (span, range) {
                        // A mapping changes no entry that shows nothing, and none of a slot whose view could not be made: one of
                        // a ray structure, or of a resource that is not registered yet.
                        (None, None) if nothing || left.contains_key(&index) => {}
                        (None, None) => {
                            static TOLD: AtomicUsize = AtomicUsize::new(0);
                            if TOLD.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::info!(
                                    "BAREMETAL_KEEP_COVER: slot {index} of the heap at {:#x} shows {entry:x?}, of memory not known",
                                    heap.start
                                );
                            }
                            return false;
                        }
                        (span, range) => {
                            [span, range]
                                .into_iter()
                                .flatten()
                                .for_each(|range| reach.add(range));
                        }
                    }
                }
            }
        }
        true
    }

    /// `verify`: reads the tables of a command that the cover was kept for again, as without it. What they show must stay.
    #[cold]
    pub(super) fn verify_kept(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        deps: Dependencies,
    ) {
        let mut shown = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else {
                continue;
            };
            shown.extend(
                Self::table_span(heap, slot, *first, binding)
                    .map(|index| (heap, index, self.will_show(heap, index))),
            );
        }
        self.remirror_tables(root, binding);
        let kept = self.slots.kept.borrow();
        for (heap, index, was) in shown {
            let now = self.will_show(heap, index);
            // The next command sees what the title maps meanwhile, and the next submission what it writes. That scan leaves
            // anything in a slot that holds no view.
            let read = kept
                .iter()
                .find(|k| k.0 == Rc::as_ptr(heap).cast())
                .and_then(|k| noted(&k.1, index));
            let read = read.filter(|read| read[..4] == VIEW_TAG.to_le_bytes());
            if was.zip(now).is_some_and(|(was, now)| was != now)
                && self.memory.generation() == deps.memory
                && read.is_some_and(|read| self.read_guest_slot(heap, index, true) == Some(*read))
            {
                self.slot_differs(format_args!("slot {index} of the heap at {:#x} was kept: {read:x?}, {was:x?}, today {now:x?}", heap.start));
            }
        }
        // That scan ends the cover where it writes an entry.
        self.clean_tables.covered.set(Some(deps));
    }

    /// The words of entry `index` as the commands of this submission will find it, those of a typed buffer as of a plain one.
    /// `None` where the GPU is to translate a view that no one mapping holds: the CPU then writes it at the end.
    fn will_show(&self, heap: &NativeHeap<B>, index: usize) -> Option<[u64; 3]> {
        let guest = heap.guest.borrow();
        if let Some((addr, size)) = guest.range(index).filter(|_| guest.claims(index)) {
            let mut pages = self.slots.pages.borrow_mut();
            pages.follow(&self.memory, self.memory.generation());
            return if size == 0 {
                Some([0; 3])
            } else {
                let gpu = pages.gpu(self, heap, addr, size)?;
                Some([gpu, 0, size])
            };
        }
        let [gpu, texture, size] = self
            .backend
            .argument_words(&heap.heap, index)
            .unwrap_or_default();
        Some(match size & 0xffff_ffff {
            _ if gpu == 0 => [0, u64::from(texture != 0), 0],
            0 => [0; 3],
            size => [gpu, 0, size],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct_vsharp::tests::{cbv_vsharp, struct_vsharp, write_guest_slot};
    use super::super::tests::{TEXTURES, World, pool, random, texture_view, typed_view};
    use super::*;
    use crate::descriptor::View;
    use crate::native::memory::PoolObserver;
    use PrepMode::{On, Verify};

    /// Memory of the title's own, outside the pools, and a page that no slot shows.
    const OWN: u64 = 0x7800_0000;
    const ELSEWHERE: u64 = 0x7100_0000;

    /// A host whose GPU takes its jobs.
    fn world(mode: PrepMode, keep: bool) -> World {
        let mut world = World::new((mode, true)).names();
        world.host.slots.keep = keep;
        world.host.slots.changes = PrepMode::Off;
        world.host.slots.wide = PrepMode::Off;
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        world.host.backend.recalls.set(true);
        for key in TEXTURES {
            world.host.register_texture(key, &Rc::new(key));
        }
        world.host.register_own_buffer(0xb0f, OWN, 0x1_0000);
        world
    }

    /// The same with the title's pools whole (0) or in pieces of so many title pages, as `BAREMETAL_POOL_CHUNKS` has them.
    fn cut(mut world: World, pages: u64) -> World {
        if pages != 0 {
            world.cut(pages);
        }
        world
    }

    fn map(world: &World, page: u64, id: usize) {
        world
            .host
            .memory
            .mapped(page as usize, 0x1_0000, &pool(id), 0x1_0000);
    }

    /// Runs `then` with a way to map pages each time the slots of a submission are about to be read.
    fn map_during(world: &World, mut then: impl FnMut(&dyn Fn(u64, usize)) + 'static) {
        let memory = std::ptr::from_ref(&world.host.memory);
        world.host.slots.meanwhile.replace(Some(Box::new(move || {
            // SAFETY: the host is in no test moved or dropped before its slots are read, by this thread.
            let memory = unsafe { &*memory };
            then(&|page, id| memory.mapped(page as usize, 0x1_0000, &pool(id), 0x1_0000));
        })));
    }

    /// What a command finds in the slots of its table.
    type Found = Vec<(usize, Option<[u64; 3]>)>;

    /// Prepares a submission of a command over each of `tables`, with `between` before each but the first. The GPU then runs.
    fn prepare(
        world: &World,
        tables: &[(usize, usize, Option<u64>)],
        mut between: impl FnMut(usize),
    ) -> Vec<Found> {
        // What a submission does first.
        world.submit(&[]);
        let list = world.list(tables);
        let _tables = world.host.clean_tables.begin(true);
        world.host.take_slots(&[&list]);
        let mut check = world.host.batch_tables(&[&list]);
        let mut found = Vec::new();
        for (n, (root, binding)) in world.host.table_commands(&[&list]).enumerate() {
            if n != 0 {
                between(n);
            }
            check.sync_tables(&world.host, root, binding);
            world.host.materialize_typed_buffers(root, binding, None);
            let Some(Root::Table(heap, first)) = &root[0] else {
                unreachable!()
            };
            let slots = NativeHost::table_span(heap, 0, *first, binding);
            let mut finds = |index| {
                // Above the pools: a span, a buffer of this host's own.
                let shown = world.host.will_show(heap, index);
                (index, shown.map(|[gpu, a, b]| [gpu.min(1 << 32), a, b]))
            };
            found.push(slots.map(&mut finds).collect());
        }
        world.host.translate_guests();
        world.host.keep_typed_views();
        while world.run_job() {}
        assert_eq!(
            world.host.slots.differs.get(),
            0,
            "{}",
            world.host.slots.last.borrow()
        );
        found
    }

    fn keeps(world: &World) -> Option<bool> {
        world.host.slots.reach.borrow().keeps
    }

    /// The slots 0 to 9 with a view of each kind.
    fn fill(world: &mut World) {
        for (index, view) in [
            cbv_vsharp(0x7000_0400, 256),
            struct_vsharp(0x7001_0400, 32, 8),
            // Over two pools, and of memory of the title's own.
            struct_vsharp(0x7001_ff00, 16, 32),
            cbv_vsharp(OWN + 0x400, 256),
            NULL_VSHARP,
        ]
        .into_iter()
        .enumerate()
        {
            write_guest_slot(&mut world.records[index], u32::MAX, 1, view);
        }
        world.record(5, &View::Constant(0x7002_0400, 256));
        world.record(6, &typed_view(0x7003_0000, 64));
        world.record(7, &texture_view(TEXTURES[0], false));
        world.record(8, &View::Constant(0, 256));
        world.records[9] = [0; 8];
    }

    #[test]
    fn history_requires_every_serial_even_after_an_off_turn() {
        let mut log = VecDeque::new();
        let last = HISTORY as u64 + 1;
        for serial in 1..=last { note(&mut log, serial, serial); }
        assert!(since(&log, 0, last).is_none());
        assert_eq!(since(&log, 1, last).unwrap().count(), HISTORY);
        assert!(since(&log, last, last + 1).is_none());
        note(&mut log, last + 2, 42);
        assert!(since(&log, last, last + 2).is_none());
        assert_eq!(since(&log, last + 1, last + 2).unwrap().next(), Some(&42));
    }

    #[test]
    fn pending_non_views_ignore_epochs_only_for_the_same_record() {
        for mode in [On, Verify] {
            for same in [true, false] {
                let mut w = world(On, true);
                w.host.slots.changes = mode;
                // A non-view with nonzero check and tail words. The scan reads only its head.
                w.records[0] = [0, 0, 0, 1, 2, 3, 4, 5];
                prepare(&w, &[(0, 1, None); 2], |_| {
                    let record = if same { [0; 12] } else { [1; 12] };
                    w.heap.pending_mirror.borrow_mut().insert(0, (record, 0, 0));
                    w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
                });
                assert_eq!(keeps(&w), Some(same));
            }
        }
    }

    #[test]
    fn verify_rereads_a_previously_clean_non_view() {
        let mut w = world(On, true);
        w.host.slots.changes = Verify;
        let list = w.list(&[(0, 1, None)]);
        let _tables = w.host.clean_tables.begin(true);
        w.host.take_slots(&[&list]);
        w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
        assert!(w.host.keep_cover());
        let table = (w.heap.start, Rc::as_ptr(&w.heap).cast(), 0, 1);
        let deps = w.host.batch_dependencies();
        w.host.clean_tables.mark(table, deps);
        let (entries, _) = w.host.direct_pool_slots(&w.heap).unwrap();
        for (root, binding) in w.host.table_commands(&[&list]) {
            assert!(w.host.check_changes(root, binding, || {
                assert!(!w.host.clean_tables.contains(table, deps));
                // SAFETY: only this test writes the simulated late result.
                unsafe { entries.write([0, 22, 0]) };
            }));
        }
        assert!(w.host.clean_tables.covered.get().is_none());
    }

    #[test]
    fn deferred_capture_uses_the_threaded_read_even_after_a_store() {
        for store in [false, true] {
            let mut w = world(On, true);
            w.host.slots.changes = Verify;
            w.host.slots.threads = slot_threads::Threads::new(2, false, 1);
            write_guest_slot(&mut w.records[0], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
            let slot = std::ptr::from_mut(&mut w.records[0]);
            prepare(&w, &[(0, 192, None); 2], |_| {
                assert!(w.host.slots.deferred.get().is_some());
                assert!(w.host.slots.kept.borrow().is_empty());
                if store {
                    // SAFETY: this test owns the slot and the helpers have finished.
                    write_guest_slot(unsafe { &mut *slot }, u32::MAX, 1, cbv_vsharp(ELSEWHERE, 256));
                }
                w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
            });
            assert_eq!(keeps(&w), Some(!store));
            assert!(w.host.slots.deferred.get().is_none());
        }
    }

    #[test]
    fn changes_check_the_whole_submission_and_verify_really_reads_again() {
        for mode in [On, Verify] {
            let mut w = world(On, true);
            fill(&mut w);
            w.host.slots.changes = mode;
            prepare(&w, &[(0, 1, None); 2], |_| {
                w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
                w.host.span_removed((ELSEWHERE as usize, 0x10000));
            });
            assert_eq!(keeps(&w), Some(true));
            assert_eq!(w.heap.is_pure(0), mode == On);
            prepare(&w, &[(0, 1, None), (0, 1, None), (7, 1, None)], |_| {
                w.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[2]));
            });
            assert_eq!(keeps(&w), Some(false), "only the last command names the texture");
        }
    }

    #[test]
    fn scheduled_changes_resume_after_an_unrecorded_resource_change() {
        let mut w = world(On, true);
        for index in [0, 32, 64] {
            write_guest_slot(&mut w.records[index], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
        }
        let mut results = Vec::new();
        crate::native::ab::with_schedule("COVER_CHANGES=1/COVER_CHANGES=0/COVER_CHANGES=1;2s", || {
            let index = results.len() * 32;
            prepare(&w, &[(index, 1, None); 2], |_| {
                w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
            });
            results.push((w.host.slots.changes(), keeps(&w), w.heap.is_pure(index)));
        });
        assert_eq!(results, [(On, Some(true), true), (PrepMode::Off, None, false), (On, Some(true), true)]);
    }

    #[test]
    fn verify_detects_only_a_corrupt_stride() {
        for corrupt in [false, true] {
            let mut w = world(On, true);
            write_guest_slot(&mut w.records[1], u32::MAX, 1, struct_vsharp(0x7001_0400, 32, 8));
            w.host.slots.changes = Verify;
            let list = w.list(&[(1, 1, None)]);
            let _tables = w.host.clean_tables.begin(true);
            w.host.take_slots(&[&list]);
            let expected = w.shown(1);
            assert_eq!((expected.0.2, expected.0.3), (8, false));
            let stride = w.heap.strides.borrow().as_ref().unwrap().ptr().cast::<u32>();
            // SAFETY: slot one belongs to this test and has no GPU writer.
            unsafe { stride.add(1).write(expected.0.2 ^ u32::from(corrupt)) };
            w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
            let mut check = w.host.batch_tables(&[&list]);
            for (root, binding) in w.host.table_commands(&[&list]) {
                check.sync_tables(&w.host, root, binding);
            }
            assert_eq!(keeps(&w), Some(true));
            assert_eq!(w.host.clean_tables.covered.get().is_none(), corrupt);
            assert!(w.shown(1).0.3, "today's scan leaves the slot to the GPU, which writes its rows");
        }
    }

    #[test]
    fn verify_accepts_equivalent_texels_but_checks_images_and_mapping_generation() {
        for (gpu, texture, remap, same) in [
            (4096, 22, false, true), (4096, 0, false, true),
            (0, 22, false, false), (0, 22, true, true),
        ] {
            let mut w = world(On, true);
            w.host.slots.changes = Verify;
            w.host.slots.wide = On;
            let index = 0;
            let view = if gpu == 0 { texture_view(TEXTURES[0], false) } else { typed_view(0x7003_0000, 64) };
            w.record(index, &view);
            let list = w.list(&[(index, 1, Some(1))]);
            let _tables = w.host.clean_tables.begin(true);
            w.host.take_slots(&[&list]);
            w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
            assert!(w.host.keep_cover());
            let (entries, _) = w.host.direct_pool_slots(&w.heap).unwrap();
            for (root, binding) in w.host.table_commands(&[&list]) {
                // SAFETY: only this test writes these heap entries.
                unsafe { entries.add(index).write([gpu, 11, 256]) };
                assert!(w.host.check_changes(root, binding, || {
                    // SAFETY: the simulated late scan owns the same entry.
                    unsafe { entries.add(index).write([gpu, texture, 256]) };
                    if remap { map(&w, ELSEWHERE, 3); }
                }));
            }
            assert_eq!(w.host.clean_tables.covered.get().is_some(), same);
        }
    }

    #[test]
    fn verify_drops_a_wrong_entry_and_keeps_the_late_result() {
        let mut w = world(On, true);
        fill(&mut w);
        w.host.slots.changes = Verify;
        let list = w.list(&[(0, 1, None)]);
        let _tables = w.host.clean_tables.begin(true);
        w.host.take_slots(&[&list]);
        let mut check = w.host.batch_tables(&[&list]);
        let (entries, _) = w.host.direct_pool_slots(&w.heap).unwrap();
        let expected = w.shown(0).0.0;
        // SAFETY: slot zero belongs to this test's heap and has no GPU writer.
        unsafe { entries.write([1, 0, 256]) };
        w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
        for (root, binding) in w.host.table_commands(&[&list]) {
            check.sync_tables(&w.host, root, binding);
        }
        assert_eq!(keeps(&w), Some(true));
        assert!(w.host.clean_tables.covered.get().is_none());
        assert_eq!(w.shown(0).0.0, expected);
    }

    #[test]
    fn both_ends_of_a_move_and_a_release_invalidate_address_only_views() {
        for change in 0..5 {
            let mut w = world(On, true);
            fill(&mut w);
            w.host.slots.changes = On;
            let here = 0x7000_0400;
            w.host.register_buffer(42, if change == 1 { ELSEWHERE } else { here }, 256);
            prepare(&w, &[(0, 1, None); 2], |_| match change {
                0 => w.host.register_buffer(42, ELSEWHERE, 256),
                1 => w.host.register_buffer(42, here, 256),
                2 => w.host.forget_resource(42),
                3 => w.host.span_removed((here as usize, 256)),
                _ => {
                    for _ in 0..=HISTORY { w.host.register_buffer(43, ELSEWHERE, 256); }
                }
            });
            assert_eq!(keeps(&w), Some(false), "change {change}");
        }
    }

    #[test]
    fn a_store_without_an_invalidation_cannot_hide_behind_an_unrelated_change() {
        let mut w = world(On, true);
        fill(&mut w);
        w.host.slots.changes = On;
        let slot = std::ptr::from_mut(&mut w.records[0]);
        prepare(&w, &[(0, 1, None); 2], |_| {
            // SAFETY: the test owns this slot and only this thread uses it.
            write_guest_slot(unsafe { &mut *slot }, u32::MAX, 1, cbv_vsharp(ELSEWHERE, 256));
            w.host.register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
        });
        assert_eq!(keeps(&w), Some(false));
    }

    #[test]
    fn a_page_that_no_slot_shows_leaves_the_slots_read() {
        for mode in [On, Verify] {
            let [mut old, mut new] = [false, true].map(|keep| world(mode, keep));
            for world in [&mut old, &mut new] {
                fill(world);
                // The first command makes typed buffers of the two that can be.
                let table = |typed| (0, 10, typed);
                prepare(
                    world,
                    &[table(Some(0b100_0010)), table(None), table(None)],
                    |n| {
                        // A slot that a command writes is then the only one to read again.
                        let gaps = |deps| world.host.slot_gaps(&world.heap, 0..10, deps);
                        assert!(
                            n == 1 || gaps(world.host.batch_dependencies()).is_empty(),
                            "{mode:?}"
                        );
                        map(world, ELSEWHERE, n);
                    },
                );
            }
            assert_eq!([keeps(&old), keeps(&new)], [None, Some(true)], "{mode:?}");
            for index in 0..10 {
                let [old, new] = [&old, &new].map(|world| world.shown(index).0);
                assert_eq!(
                    (old.0, old.1, old.2),
                    (new.0, new.1, new.2),
                    "{mode:?}, slot {index}"
                );
            }
            assert_eq!(
                [&old, &new].map(|world| world.heap.is_pure(0)),
                [false, mode == On],
                "{mode:?}: only a scan ends that"
            );
            assert_ne!(
                new.shown(3).0.0,
                [1 << 32, 0, 0],
                "a view of the title's own memory"
            );
        }
    }

    #[test]
    fn a_page_under_a_slot_is_seen_by_the_next_command() {
        for (mode, pages) in [
            (On, 0),
            (Verify, 0),
            (On, 1),
            (Verify, 1),
            (On, 2),
            (Verify, 2),
        ] {
            // The slot, and the page mapped anew: the last for the first time.
            for (index, page) in [
                (0, 0x7000_0000),
                (1, 0x7001_0000),
                (2, 0x7002_0000),
                (3, OWN),
                (5, 0x7002_0000),
                (6, 0x7003_0000),
                (9, 0x7200_0000),
            ] {
                let mut worlds = [false, true].map(|keep| cut(world(mode, keep), pages));
                for world in &mut worlds {
                    fill(world);
                    world.record(9, &View::Constant(0x7200_0400, 256));
                    prepare(world, &[(0, 10, None)], |_| {});
                    let before = world.shown(index).0;
                    // One elsewhere first: what the slots show is gathered only once.
                    prepare(world, &[(0, 10, None); 3], |n| {
                        map(world, [ELSEWHERE, page][n - 1], 3)
                    });
                    assert!(
                        index == 2 || world.shown(index).0.0 != before.0,
                        "{mode:?}, pieces {pages}, slot {index}: {before:x?}"
                    );
                }
                assert_eq!(
                    worlds.each_ref().map(keeps),
                    [None, Some(false)],
                    "{mode:?}, slot {index}"
                );
                let [old, new] = worlds.each_ref().map(|world| world.shown(index).0);
                assert_eq!(
                    (old.0, old.1, old.2),
                    (new.0, new.1, new.2),
                    "{mode:?}, slot {index}"
                );
            }
        }
    }

    #[test]
    fn a_slot_of_unknown_memory_or_written_again_ends_it() {
        let mut world = world(On, true);
        fill(&mut world);
        prepare(&world, &[(0, 10, None); 2], |_| {
            world.heap.title_views.borrow_mut().remove(&0);
            map(&world, ELSEWHERE, 1);
        });
        assert_eq!(keeps(&world), Some(false), "nothing says what slot 0 shows");
        prepare(&world, &[(0, 10, None); 2], |_| {
            world.heap.title_views.borrow_mut().remove(&0);
            let mut left = world.heap.pending_mirror.borrow_mut();
            left.insert(0, ([0; 12], 0, 0));
            map(&world, ELSEWHERE, 1);
        });
        assert_eq!(keeps(&world), Some(true), "no view could be made of slot 0");
        prepare(&world, &[(0, 10, None); 2], |_| map(&world, ELSEWHERE, 2));
        assert_eq!(keeps(&world), Some(true), "the next submission starts anew");
        prepare(&world, &[(0, 10, None); 2], |_| {
            world.host.clean_tables.invalidate(world.heap.start, 0, 1);
            map(&world, ELSEWHERE, 1);
        });
        assert_eq!(keeps(&world), None);
        prepare(&world, &[(0, 10, None); 2], |_| {
            world
                .host
                .register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
            map(&world, ELSEWHERE, 2);
        });
        assert_eq!(keeps(&world), None, "a slot may show that texture");
        prepare(&world, &[(0, 10, None); 2], |_| {
            (0..20_000).for_each(|n| map(&world, ELSEWHERE, 1 + n % 2))
        });
        assert_eq!(keeps(&world), Some(false), "the log does not reach back");
    }

    /// A host with `BAREMETAL_KEEP_COVER_WIDE`, its slots filled.
    fn wide(mode: PrepMode, wide: PrepMode) -> World {
        let mut world = world(mode, true);
        world.host.slots.wide = wide;
        fill(&mut world);
        world
    }

    #[test]
    fn a_write_leaves_only_the_other_command_locally_covered() {
        for mode in [On, Verify] {
            let mut world = wide(On, On);
            world.host.slots.local = mode;
            let host = &world.host;
            let list = world.list(&[(0, 1, None), (1, 1, None)]);
            let _tables = host.clean_tables.begin(true);
            host.take_slots(&[&list]);
            assert!(host.clean_tables.covered.get().is_some());
            host.clean_tables.invalidate(world.heap.start, 0, 1);
            let answers: Vec<_> = host.table_commands(&[&list])
                .map(|(root, binding)| host.locally_covered(root, binding))
                .collect();
            assert_eq!(answers, [false, mode == On]);
            assert_eq!(host.slots.loss.get(), Some(Metric::LateWritten));
            assert!(host.clean_tables.covered.get().is_none());
            map(&world, ELSEWHERE, 1);
            assert!(host.table_commands(&[&list]).all(|(root, binding)| !host.locally_covered(root, binding)));
        }
    }

    #[test]
    fn a_slot_itself_says_what_memory_it_shows() {
        // A direct view, one that its record names, and such a one as a command made a texel buffer.
        let table = (0, 10, Some(0b100_0010));
        for (index, page) in [(0, 0x7000_0000), (5, 0x7002_0000), (6, 0x7003_0000)] {
            for (mode, check, pages) in [
                (On, On, 0),
                (On, Verify, 0),
                (Verify, On, 0),
                (On, On, 1),
                (On, Verify, 1),
                (Verify, On, 1),
            ] {
                let world = cut(wide(mode, check), pages);
                let forget = |world: &World| {
                    world.heap.title_views.borrow_mut().remove(&index);
                };
                prepare(&world, &[table; 2], |_| {
                    forget(&world);
                    map(&world, ELSEWHERE, 1);
                });
                assert_eq!(keeps(&world), Some(true), "slot {index}, {mode:?}");
                let before = world.shown(index).0;
                prepare(&world, &[table; 3], |n| {
                    forget(&world);
                    map(&world, [ELSEWHERE, page][n - 1], 3);
                });
                assert_eq!(
                    keeps(&world),
                    Some(false),
                    "slot {index}: its page is followed"
                );
                assert_ne!(world.shown(index).0, before);
                assert_eq!(world.promoted(index), index == 6);
                // A slot that holds another view by now says nothing of its entry.
                let mut world = cut(wide(mode, On), pages);
                let other = cbv_vsharp(0x7003_0400, 256);
                let slot = std::ptr::from_mut(&mut world.records[index]);
                prepare(&world, &[table; 2], |_| {
                    forget(&world);
                    // SAFETY: a slot of the test's heap, which only this thread uses.
                    write_guest_slot(unsafe { &mut *slot }, u32::MAX, 1, other);
                    map(&world, ELSEWHERE, 1);
                });
                assert_eq!(keeps(&world), Some(false), "slot {index}, {mode:?}");
            }
        }
    }

    /// Address and length are no proof that the slot still holds the view it was read with. It need not be: a view written
    /// over one of a submission that is under way is for the next one, and the cover without a mapping leaves it alone too.
    #[test]
    fn a_stride_written_during_a_submission_is_for_the_next_one() {
        let table = (0, 10, None);
        for mapped in [false, true] {
            let mut world = wide(On, On);
            let slot = std::ptr::from_mut(&mut world.records[1]);
            prepare(&world, &[table; 2], |_| {
                assert_eq!(world.shown(1).0.2, 8);
                world.heap.title_views.borrow_mut().remove(&1);
                // SAFETY: a slot of the test's heap, which only this thread uses.
                write_guest_slot(unsafe { &mut *slot }, u32::MAX, 1, struct_vsharp(0x7001_0400, 16, 16));
                if mapped {
                    map(&world, ELSEWHERE, 1);
                }
            });
            assert_eq!(keeps(&world), mapped.then_some(true));
            assert_eq!(world.shown(1).0.2, 8, "mapped: {mapped}");
            prepare(&world, &[table], |_| {});
            assert_eq!(world.shown(1).0.2, 16, "mapped: {mapped}");
        }
    }

    #[test]
    fn pages_mapped_while_the_slots_are_read_are_not_read_for_again() {
        for (mode, check, pages) in [
            (On, On, 0),
            (On, Verify, 0),
            (Verify, Verify, 0),
            (On, On, 1),
            (On, Verify, 1),
            (Verify, Verify, 1),
        ] {
            for page in [ELSEWHERE, 0x7000_0000] {
                let (mut old, new) = (cut(world(mode, true), pages), cut(wide(mode, check), pages));
                fill(&mut old);
                let mut covered = Vec::new();
                for world in [&old, &new] {
                    let mut id = 1;
                    map_during(world, move |map| {
                        id = 3 - id;
                        map(page, id);
                    });
                    let _tables = world.host.clean_tables.begin(true);
                    world.host.take_slots(&[&world.list(&[(0, 10, None)])]);
                    covered.push(world.host.clean_tables.covered.get().is_some());
                    world.host.slots.meanwhile.take();
                    assert_eq!(
                        world.host.slots.differs.get(),
                        0,
                        "{}",
                        world.host.slots.last.borrow()
                    );
                }
                assert_eq!(
                    covered,
                    [false, page == ELSEWHERE],
                    "{mode:?}, {check:?}, {page:#x}"
                );
                for world in [&old, &new] {
                    prepare(world, &[(0, 10, None)], |_| {});
                }
                for index in 0..10 {
                    assert_eq!(old.shown(index).0, new.shown(index).0, "slot {index}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "stays covered")]
    fn verify_finds_an_entry_that_is_not_its_memory() {
        let world = wide(On, Verify);
        prepare(&world, &[(0, 10, None); 3], |n| {
            if n == 2 {
                world.host.slots.reach.borrow_mut().pages.clear();
            }
            map(&world, [ELSEWHERE, 0x7000_0000][n - 1], 3);
        });
    }

    #[test]
    #[should_panic(expected = "was kept")]
    fn verify_counts_a_page_that_was_missed() {
        let mut world = world(Verify, true);
        fill(&mut world);
        prepare(&world, &[(0, 10, None); 3], |n| {
            if n == 2 {
                world.host.slots.reach.borrow_mut().pages.clear();
            }
            map(&world, [ELSEWHERE, 0x7000_0000][n - 1], 3);
        });
    }

    #[test]
    fn the_reach_is_the_pages_of_its_views() {
        for seed in 1..200 {
            let mut random = random(seed);
            let mut reach = Reach::default();
            for _ in 0..2 {
                reach.forget();
                reach.pages.fit(PAGES);
                let base = random(1 << 40);
                let mut any = |most: u64| (base + random(1 << 26), random(most));
                let views: Vec<_> = (0..20)
                    .map(|n| any(if n == 0 { 1 << 25 } else { 1 << 17 }))
                    .collect();
                views.iter().for_each(|&view| reach.add(view));
                reach.pages.sort();
                for _ in 0..200 {
                    let (from, len) = any(1 << 20);
                    let pages = |(at, len): (u64, u64)| at >> PAGE..(at + len).div_ceil(1 << PAGE);
                    let changed = pages((from, len));
                    let shown = views.iter().any(|&view| {
                        let view = pages(view);
                        changed.start.max(view.start) < changed.end.min(view.end)
                    });
                    let beyond = changed.end > PAGES as u64;
                    assert_eq!(
                        reach.shows(from as usize, (from + len) as usize),
                        !changed.is_empty() && (shown || beyond),
                        "seed {seed}: {from:#x}+{len:#x}"
                    );
                }
            }
        }
    }

    /// Slots, tables and mappings changing at random, most of these where no slot shows them, with a host that keeps the cover
    /// and one that reads the tables of each later command again.
    #[test]
    fn every_command_finds_what_it_finds_when_it_reads_its_tables_again() {
        // With the pools whole, and in pieces.
        let mut counts = [(0, 0, 0); 2];
        for seed in 1..=120 {
            // The later ones have their pools in pieces, of one title page or two.
            let pages = if seed > 60 { 1 + seed % 2 } else { 0 };
            let (kept, ended, wide) = &mut counts[usize::from(pages != 0)];
            let mut random = random(seed);
            let mut worlds = [(On, false), (On, true), (Verify, true), (On, true)]
                .map(|(mode, keep)| cut(world(mode, keep), pages));
            worlds[3].host.slots.wide = Verify;
            for step in 0..50 {
                for _ in 0..random(24) {
                    let (index, from, kind, few) = (
                        random(200) as usize,
                        random(200) as usize,
                        random(12),
                        random(3) as usize,
                    );
                    let (at, size) = (
                        0x7000_0000 + random(4) * 0x1_0000 + random(256) * 256,
                        16 * (1 + random(180) as u32),
                    );
                    let stride = [4, 8, 16, 32, 48][random(5) as usize];
                    for world in &mut worlds {
                        let copied = world.records[from];
                        let slot = &mut world.records[index];
                        match kind {
                            0..=2 => write_guest_slot(slot, u32::MAX, 1, cbv_vsharp(at, size)),
                            3..=5 => write_guest_slot(
                                slot,
                                u32::MAX,
                                1,
                                struct_vsharp(at, size.div_ceil(stride), stride),
                            ),
                            6 => write_guest_slot(
                                slot,
                                u32::MAX,
                                1,
                                [NULL_VSHARP, cbv_vsharp(OWN + 256, 256)][few % 2],
                            ),
                            7 => *slot = [0; 8],
                            8 => world.record(index, &texture_view(TEXTURES[few], false)),
                            9 => world.record(index, &View::Constant(at, size)),
                            10 => world.record(
                                index,
                                &typed_view(0x7000_0000 + few as u64 * 0x1_8000, 64),
                            ),
                            _ => *slot = copied,
                        }
                    }
                }
                let tables: Vec<_> = (0..random(8))
                    .map(|_| {
                        let (at, slots) = (random(200) as usize, 1 + random(90) as usize);
                        let typed = (at..(at + 64).min(200))
                            .filter(|&i| worlds[0].is_typed(i))
                            .fold(0, |mask, i| mask | 1 << (i - at));
                        (
                            at,
                            slots,
                            (random(3) == 0).then(|| typed & random(u64::MAX)),
                        )
                    })
                    .collect();
                let changes: Vec<_> = tables
                    .iter()
                    .map(|_| {
                        (
                            random(3),
                            random(8),
                            random(4) * 0x1_0000,
                            1 + random(3) as usize,
                        )
                    })
                    .collect();
                // While the slots are read: a page once that a slot can show, another each time.
                let during =
                    (random(3) == 0).then(|| (random(4) * 0x1_0000, 1 + random(3) as usize));
                let found = worlds.each_ref().map(|world| {
                    if let Some((page, id)) = during {
                        let mut times = 0;
                        map_during(world, move |map| {
                            times += 1;
                            if times == 1 {
                                map(0x7000_0000 + page, id);
                            }
                            map(ELSEWHERE, 1 + times % 2);
                        });
                    }
                    prepare(world, &tables, |n| match changes[n] {
                        (0, ..) => {}
                        (_, 0, page, id) => map(world, 0x7000_0000 + page, id),
                        (_, 1, page, _) => world
                            .host
                            .memory
                            .unmapped((ELSEWHERE + page) as usize, 0x1_0000),
                        (_, _, page, id) => map(world, ELSEWHERE + page, id),
                    })
                });
                worlds
                    .iter()
                    .for_each(|world| drop(world.host.slots.meanwhile.take()));
                for (n, command) in found[0].iter().enumerate() {
                    for (slot, &(index, old)) in command.iter().enumerate() {
                        // An older view's entry can outlive it in an empty slot, by the way each host last wrote it.
                        let view = worlds[0].records[index][0] == VIEW_TAG;
                        for (world, new) in [1, 2, 3].map(|world| (world, found[world][n][slot].1))
                        {
                            assert!(
                                old.zip(new).is_none_or(|(old, new)| old == new)
                                    || world == 3 && !view,
                                "seed {seed}, step {step}, command {n}, slot {index}: {old:x?}, {new:x?}"
                            );
                        }
                    }
                }
                for index in 0..200 {
                    let [last_old, last_new] = [0, 1].map(|world| {
                        let mut slots = found[world].iter().rev().flatten();
                        slots.find(|slot| slot.0 == index).map(|slot| slot.1)
                    });
                    if last_old.is_none() {
                        continue;
                    }
                    let [old, new, verified] = [0, 1, 2].map(|n| worlds[n].shown(index).0);
                    // A page can be mapped under a slot after the last command that reads it. The GPU then shows it, and what the
                    // CPU wrote for that command stays: a typed buffer, of which the next command to read the slot again can
                    // make the GPU's. (That writes the two rows too, here only the entry.)
                    let stayed = [(old.0, last_old), (new.0, last_new)]
                        .iter()
                        .any(|(entry, last)| *last == Some(Some(*entry)));
                    assert!(
                        old.0 == verified.0
                            && (old.0 == new.0 || stayed)
                            && [new, verified]
                                .iter()
                                .all(|w| old.3 || w.3 || (old.1, old.2) == (w.1, w.2)),
                        "seed {seed}, step {step}, slot {index}: {old:x?}, {new:x?}, {verified:x?}, last {last_old:x?}, {last_new:x?}"
                    );
                }
                *kept += usize::from(keeps(&worlds[1]) == Some(true));
                *ended += usize::from(keeps(&worlds[1]) == Some(false));
                *wide += usize::from(keeps(&worlds[3]) == Some(true));
            }
        }
        for (kept, ended, wide) in counts {
            assert!(
                kept > 900 && ended > 200 && wide > kept + 300,
                "of {counts:?}: {kept} submissions kept their slots, {ended} did not; {wide} with the wide switch"
            );
        }
    }
}

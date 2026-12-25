//! `BAREMETAL_VALUE_EVENTS=verify`: a list that waits on the GPU is encoded before the work it waits for has run, and
//! the view slots and texture names it uses are read then. Here they are read again once the awaited values are there.
//! What has changed by then that work may have written, and the list went without it.
//!
//! The scan takes every word of every buffer it finds for a name, also past the end of the tables a program declares.
//! So a texture that came to a named slot is only missed if a program of the list takes a view at that word.
//!
//! Not seen: a write between the encoding and the first look at the end of the same pump, and what GPU work writes in
//! the title's copy of a texture.
use super::*;
use crate::native::host::table_check_count;
use std::ops::Range;

type Slot = [u8; 32];

/// Lists on the GPU behind values that were not there yet.
pub(in crate::native) struct Sent<B: PresentBackend + DescriptorBackend> {
    lists: Vec<Rc<NativeList<B>>>,
    queue: Rc<B::Queue>,
    /// The number of their command buffer on the queue.
    number: Option<u64>,
    waits: Vec<(Rc<B::Fence>, u64)>,
    first: Option<First<B>>,
}

/// What the lists used when they went.
struct First<B: PresentBackend + DescriptorBackend> {
    /// The slots their tables declare, and what was in each, by address.
    tables: Vec<(Rc<NativeHeap<B>>, Range<usize>)>,
    declared: Vec<(u64, Slot)>,
    /// What was in the slots their constants name.
    named: HashMap<u64, Slot>,
}

impl<B: PresentBackend + DescriptorBackend> Sent<B> {
    /// Notes in `late` that `lists` went to `queue` as its command buffer `number`, behind `waits`, of which only those
    /// on an event in `values` count: a title fence is waited for on the GPU with every setting.
    pub(in crate::native) fn note(
        late: &mut Vec<Self>,
        backend: &B,
        values: &HashMap<usize, (Rc<B::Fence>, u64)>,
        (queue, number): (&Rc<B::Queue>, Option<u64>),
        mut waits: Vec<(Rc<B::Fence>, u64)>,
        lists: &[Rc<NativeList<B>>],
    ) {
        waits.retain(|(f, _)| values.values().any(|(v, _)| Rc::ptr_eq(f, v)));
        // What follows on the same queue is just as early.
        if let Some(before) = late.iter().rfind(|s| Rc::ptr_eq(&s.queue, queue)) {
            waits.extend(before.waits.iter().cloned());
        }
        waits.retain(|(f, v)| backend.completed(f) < *v);
        if !waits.is_empty() {
            late.push(Self { lists: lists.to_vec(), queue: queue.clone(), number, waits, first: None });
        }
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Reads the slots of what was sent since the last call, and again those of what has got its values.
    /// Returns what it counts: the metrics below, in that order.
    pub(in crate::native) fn look_late(&mut self) -> [u64; 6] {
        let [mut pieces, mut slots, mut differs, mut named, mut missed, mut unjudged] = [0; 6];
        let Some(mut late) = self.held_late.take() else { return [0; 6] };
        self.host.begin_mirror_scope();
        let mut scan = HeapDrawScan::new_fast(self.host.memory(), true);
        late.retain_mut(|s| {
            let waiting = || s.waits.iter().any(|(f, v)| self.host.backend.completed(f) < *v);
            // shortcut: names of one command buffer in four, as two scans of each would hold up the submit thread by
            // 4 to 7 ms a frame; of all if only a rare writer is left to find.
            let names = s.number.is_none_or(|n| n.wrapping_mul(ENSURE_FIB_MULT) >> 62 == 0);
            let named_by = |scan: &mut _| names.then(|| self.scan_together(scan, &s.lists.iter().collect::<Vec<_>>()));
            let Some(first) = &s.first else {
                let tables = self.tables_declared(&s.lists);
                let declared = self.slots_in(&tables);
                let named = named_by(&mut scan).map_or_else(Default::default, |noted| self.slots_named(&noted));
                s.first = Some(First { tables, declared, named });
                let in_time = waiting();
                unjudged += u64::from(!in_time);
                return in_time;
            };
            if waiting() {
                return true;
            }
            let declared = self.slots_in(&first.tables);
            let noted = named_by(&mut scan);
            let names = noted.as_ref().map_or_else(Default::default, |noted| self.slots_named(noted));
            // Asked after the reads. Once the lists have run, the title may use their slots for something else.
            let progress = self.host.backend.queue_commit_progress(&s.queue);
            let running = progress.zip(s.number).is_some_and(|((_, done), number)| done < number);
            pieces += 1;
            slots += (declared.len() + names.len()) as u64;
            let mut fault = |nth: u64, at: u64, then: Option<Slot>, now: Slot, read: bool, words: Option<String>| {
                static LOGGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
                // At most 3 of one command buffer: textures that move change dozens of slots at once.
                if nth < 3 && LOGGED[usize::from(running) * 2 + usize::from(read)].fetch_add(1, Relaxed) < 32 {
                    let by = read.then(|| self.used_by(&mut scan, &s.lists, at));
                    tracing::warn!(running, read, words, by, "BAREMETAL_VALUE_EVENTS=verify: view slot {at:#x} was {then:02x?} when its list went, {now:02x?} when the value came");
                }
                u64::from(read)
            };
            let mut found = [0; 3];
            for (&(at, then), &(_, now)) in first.declared.iter().zip(&declared) {
                if then != now {
                    found[0] += fault(found[0], at, Some(then), now, true, None);
                }
            }
            for (&at, &now) in names.iter().filter(|(at, now)| first.named.get(at) != Some(now)) {
                found[1] += 1;
                if self.lacks_texture(at)
                    && let Some((read, words)) = noted.as_ref().and_then(|noted| self.read_by(&s.lists, noted, at))
                {
                    found[2] += fault(found[2], at, first.named.get(&at).copied(), now, read, Some(words));
                }
            }
            if running {
                differs += found[0];
                named += found[1];
                missed += found[2];
            } else {
                unjudged += u64::from(found[0] + found[2] > 0);
            }
            false
        });
        self.held_late = Some(late);
        let counts = [pieces, slots, differs, named, missed, unjudged];
        use Metric::*;
        for (metric, n) in [ValueLatePieces, ValueLateSlots, ValueLateDiffers, ValueLateNamed, ValueLateMissed, ValueLateUnjudged].into_iter().zip(counts) {
            ft::count(metric, n);
        }
        counts
    }

    /// The slots that the tables of `lists` declare, each once.
    fn tables_declared(&self, lists: &[Rc<NativeList<B>>]) -> Vec<(Rc<NativeHeap<B>>, Range<usize>)> {
        let lists: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
        let mut tables = Vec::new();
        for (root, binding) in self.host.table_commands(&lists) {
            for (slot, r) in root.iter().enumerate() {
                if let Some(Root::Table(heap, first)) = r && heap.kind == HeapKind::Resource {
                    let end = first + table_check_count(slot, binding, 0);
                    tables.push((heap.clone(), *first..end.min(heap.count)));
                }
            }
        }
        tables.sort_unstable_by_key(|(heap, slots)| (heap.start, slots.start));
        tables.dedup_by(|(heap, slots), (last, joined)| {
            let joins = Rc::ptr_eq(heap, last) && slots.start <= joined.end;
            joined.end = if joins { joined.end.max(slots.end) } else { joined.end };
            joins
        });
        tables
    }

    fn slots_in(&self, tables: &[(Rc<NativeHeap<B>>, Range<usize>)]) -> Vec<(u64, Slot)> {
        tables.iter().flat_map(|(heap, slots)| slots.clone().map(|index| self.slot(heap, index))).collect()
    }

    fn slots_named(&self, noted: &HeldScan<B>) -> HashMap<u64, Slot> {
        noted.found.iter().flat_map(|(heap, slots, ..)| slots.iter().map(|&index| self.slot(heap, index))).collect()
    }

    /// Where slot `index` of `heap` is and what is in it, zeros if it cannot be read.
    pub(super) fn slot(&self, heap: &NativeHeap<B>, index: usize) -> (u64, Slot) {
        let slot = self.host.read_guest_slot(heap, index, self.host.records_readable_heap(heap));
        (heap.start + index as u64 * 32, slot.unwrap_or_default())
    }

    /// Whether the slot at `at` holds a view of a texture that its entry does not show.
    fn lacks_texture(&self, at: u64) -> bool {
        let Some((heap, index)) = self.host.heap_at(at) else { return false };
        self.host.entry_texture(&heap, index).is_some_and(|(key, _)| {
            self.host.shows_at(&heap, index) != Some(key) || self.host.entry_mirror_status(&heap, index, Some(key)).1 != "mir=ok"
        })
    }

    /// The programs of `lists` that use the slot at `at`, for the log: at which entry of which table, or by a word that
    /// a scan of their command alone takes for its index.
    fn used_by(&self, scan: &mut HeapDrawScan<B>, lists: &[Rc<NativeList<B>>], at: u64) -> String {
        let mut by = Vec::new();
        let refs: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
        for (root, binding) in self.host.table_commands(&refs) {
            for (slot, r) in root.iter().enumerate() {
                if let Some(Root::Table(heap, first)) = r && heap.kind == HeapKind::Resource {
                    let declared = *first..first + table_check_count(slot, binding, 0);
                    if let Some(entry) = declared.clone().find(|&i| heap.start + i as u64 * 32 == at) {
                        let program = binding.map_or("no program", |b| &b.name);
                        by.push(format!("entry {} of table {slot} of {program}", entry - declared.start));
                    }
                }
            }
        }
        for cmd in lists.iter().flat_map(|l| &l.cmds) {
            scan.clear_reuse_keep_caches();
            scan.note_reads();
            let Some(program) = scan.visit_cmd(self, cmd) else { continue };
            let named = scan.noted().expect("noted from the start").found;
            if named.iter().any(|(heap, slots, ..)| slots.iter().any(|&i| heap.start + i as u64 * 32 == at)) {
                by.push(format!("a word of {}", program.name));
            }
        }
        by.sort_unstable();
        by.dedup();
        by.truncate(4);
        by.join("; ")
    }

    /// Whether a program of `lists` may take a view at a word that is the index of the slot at `at`, and for the log
    /// where these words are: in which entry of which program's table, how many it declares, the offset in the buffer.
    fn read_by(&self, lists: &[Rc<NativeList<B>>], noted: &HeldScan<B>, at: u64) -> Option<(bool, String)> {
        let index = self.host.heap_at(at)?.1;
        let (mut buf, mut words) = (Vec::new(), Vec::new());
        for b in &noted.bufs {
            let n = read_buffer(&self.host.memory(), &mut buf, b.addr, b.len, b.fallback);
            let all = buf[..n].as_chunks::<4>().0.iter().enumerate();
            words.extend(all.filter(|(_, w)| u32::from_le_bytes(**w) as usize == index).map(|(i, _)| (b, i * 4)));
        }
        let mut read = noted.deps.words.iter().any(|(_, w)| w.is_some_and(|w| texture_index(w) == index));
        let mut found = Vec::new();
        let lists: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
        for (root, binding) in self.host.table_commands(&lists) {
            let Some(b) = binding.filter(|b| is_heap_draw(b)) else { continue };
            for (slot, r) in root.iter().enumerate() {
                match r {
                    Some(Root::Constants(c)) => read |= c.iter().any(|&w| w as usize == index),
                    Some(Root::View(a)) => read |= words.iter().any(|(b, _)| b.addr == *a),
                    Some(Root::Table(heap, first)) if heap.kind == HeapKind::Resource => {
                        for entry in *first..table_span_end(b, slot, *first, heap) {
                            let view = self.host.entry_buffer(heap, entry).map(|(addr, _)| addr);
                            for (buffer, offset) in words.iter().filter(|(b, _)| Some(b.addr) == view) {
                                let taken = b.takes_index(slot, entry - first, *offset);
                                read |= taken;
                                found.push(format!(
                                    "{} {:#x}+{offset:#x} of {:#x} in entry {} of {} of table {slot} of {}, taken {taken}",
                                    buffer.src, buffer.addr, buffer.len, entry - first, table_check_count(slot, binding, 0), b.name
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        read |= found.is_empty();
        found.sort_unstable();
        found.dedup();
        found.truncate(4);
        Some((read, found.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use crate::native::list::{Binding, ComputePso, View as RootView};
    use crate::native::memory::{PoolInfo, PoolObserver};

    #[test]
    fn the_log_names_the_programs_that_use_a_slot() {
        let leak = |words: usize| Box::leak(vec![0u32; words].into_boxed_slice()).as_mut_ptr();
        let memory = std::sync::Arc::new(PoolTable::default());
        let mut t = Title::new(Recording::default(), memory.clone());
        let (pool, va) = (leak(0x4000), 0x4_0000_0000);
        let info = PoolInfo { id: 1, base: pool as usize, len: 0x1_0000, memory_entry: None };
        memory.pool_created(&info);
        memory.mapped(va, 0x1_0000, &info, 0);
        let heap = t.host.heap(HeapKind::Resource, leak(32 * 8) as u64, 32).unwrap();
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        for (name, index, table) in [("one", 5, 8), ("two", 6, 9)] {
            let binding = Binding {
                name: name.into(),
                heap: true,
                views: vec![(0, RootView::Cbv)],
                table_entries: vec![(1, 3)],
                ..Binding::default()
            };
            let at = 0x1000 * index;
            // SAFETY: a word of the leaked pool.
            unsafe { pool.add(at / 4).write_volatile(index as u32) };
            list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(binding) }));
            list.set_compute_root_view(0, va as u64 + at as u64);
            list.set_compute_root_table(1, &heap, table);
            list.dispatch(1, 1, 1).unwrap();
        }
        let (lists, mut scan) = ([Rc::new(list)], HeapDrawScan::new_fast(memory, true));
        let mut by = |slot: u64| t.used_by(&mut scan, &lists, heap.start + 32 * slot);
        assert_eq!(by(5), "a word of one");
        assert_eq!(by(6), "a word of two");
        assert_eq!(by(8), "entry 0 of table 1 of one");
        assert_eq!(by(10), "entry 1 of table 1 of two; entry 2 of table 1 of one");
        assert_eq!(by(20), "");
    }
}

//! `BAREMETAL_TOLD_SLOTS` in the table scan: what a finished scan settles, and `verify` (see `told_slots.rs`).
use baremetal_backend::guest_descriptor::VIEW_TAG;
use baremetal_metal::frame_time::{self, Metric, Timer};

use std::sync::atomic::{AtomicU64, Ordering};

use super::super::told_slots::{self, Checked};
use super::*;

/// `verify`: a settled slot before the scan that should find nothing to do in it.
pub(super) struct Settled {
    index: usize,
    /// Its bytes are the ones it was settled with.
    same: bool,
    words: Option<[u64; 3]>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Takes the slots told since the last submission, before its tables are looked at.
    pub(super) fn take_told_slots(&self) {
        if told_slots::mode() == PrepMode::Off {
            return;
        }
        let _take = Timer::new(Metric::ToldTake);
        let mut told = self.clean_tables.told.borrow_mut();
        *told = Checked::of_adopted(told.take());
        if let Some(told) = told.as_mut() {
            let (slots, copied) = told.take();
            frame_time::count(Metric::ToldSlots, slots);
            frame_time::count(Metric::ToldCopied, copied);
        }
    }

    /// Texture or buffer `key` was registered, released or given a twin: the entries showing it are looked at again.
    pub(super) fn untell_resource(&self, key: usize) {
        let mut told = self.clean_tables.told.borrow_mut();
        let Some(told) = told.as_mut() else { return };
        let start = told.start;
        for heap in self.heaps.borrow().iter().filter(|h| h.start == start) {
            for index in heap.entries_of(key) {
                told.clear(index, index + 1);
            }
        }
    }

    /// How many slots of `at..end` the told slots leave to read: `gaps`, or with `verify`, which reads today's `gaps`,
    /// what they would be without it. `None` for a heap that is not told.
    pub(super) fn told_unsettled(&self, h: &NativeHeap<B>, at: usize, end: usize, gaps: &[(usize, usize)]) -> Option<u64> {
        let told = self.clean_tables.told.borrow();
        let told = told.as_ref().filter(|t| t.start == h.start)?;
        let read = |gaps: &[(usize, usize)]| gaps.iter().map(|g| (g.1 - g.0) as u64).sum();
        if !told.verify {
            return Some(read(gaps));
        }
        let mut gaps = Vec::new();
        told.gaps(at, end, &mut gaps);
        Some(read(&gaps))
    }

    /// The scan of `table` found every entry current, or made it so, under `dependencies`.
    pub(super) fn settle_told(&self, h: &NativeHeap<B>, (_, _, first, end): table_clean::Table, dependencies: table_clean::Dependencies) {
        let mut told = self.clean_tables.told.borrow_mut();
        let Some(told) = told.as_mut().filter(|t| t.start == h.start) else { return };
        if !self.records_readable(h) {
            return;
        }
        let end = end.min(h.count);
        if told.verify {
            for i in (first..end).filter(|&i| !told.settled(i)).collect::<Vec<_>>() {
                told.seen[i] = slot_bytes(h, i);
            }
        }
        let guest = h.guest.borrow();
        let (mirrored, pending) = (h.mirrored.borrow(), h.pending_mirror.borrow());
        let titled = h.title_views.borrow();
        told.settle(first, end, dependencies, |i| {
            // SAFETY: the heap's records are readable, and `i` is inside it.
            let record = unsafe { record_loaded(h.start + i as u64 * 32) };
            if record[..4] != VIEW_TAG.to_le_bytes() {
                return true;
            }
            // The GPU reads the title's own record, whatever is mapped.
            if self.guest_mode == PrepMode::On && guest.claims(i) {
                return true;
            }
            if pending.contains_key(&i) || guest.promoted(i) {
                return false;
            }
            mirrored.get(&i).is_some_and(|s| same_record(&s.record, &record) && match s.resources {
                // By address alone: `follow_title_pages` writes it again when its pages change.
                None => s.quick_buffer && titled.contains_key(&i),
                // `untell_resource` takes it back when the texture changes.
                Some((key, _)) => s.memory_independent && h.shown(i) == Some(key),
            })
        });
    }

    /// `verify`: the settled slots of `first..end`, before the scan that runs all the same.
    pub(super) fn told_before(&self, h: &NativeHeap<B>, first: usize, end: usize) -> Vec<Settled> {
        let told = self.clean_tables.told.borrow();
        let Some(told) = told.as_ref().filter(|t| t.verify && t.start == h.start) else { return Vec::new() };
        if !self.records_readable(h) {
            return Vec::new();
        }
        (first..end.min(h.count))
            .filter(|&i| told.settled(i))
            .map(|index| Settled {
                index,
                same: slot_bytes(h, index) == told.seen[index],
                words: self.backend.argument_words(&h.heap, index),
            })
            .collect()
    }

    /// `verify`: counts the settled slots that had changed with no mark, each change once, and the entries the scan
    /// made different.
    pub(super) fn told_after(&self, h: &NativeHeap<B>, before: Vec<Settled>) {
        let mut told = self.clean_tables.told.borrow_mut();
        let Some(told) = told.as_mut().filter(|_| !before.is_empty()) else { return };
        for Settled { index, same, words } in before {
            let now = self.backend.argument_words(&h.heap, index);
            // Marked: written for a later submission while this one is prepared, and told at the next taking.
            if if same { now == words } else { told_slots::marked(index) } {
                continue;
            }
            let bytes = slot_bytes(h, index);
            told.seen[index] = bytes;
            if !same && bytes[..4] != VIEW_TAG.to_le_bytes() {
                frame_time::count(Metric::ToldUntoldOther, 1);
                continue;
            }
            // Settled again by the next scan: what it was settled as was the old record's.
            told.clear(index, index + 1);
            frame_time::count(if same { Metric::ToldEntryDiffers } else { Metric::ToldUntoldViews }, 1);
            static LOGGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            let n = LOGGED[usize::from(same)].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                let record: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4 bytes")));
                let stamp = h.mirrored.borrow().get(&index).map(|s| (s.quick_buffer, s.memory_independent, s.memory, s.resources));
                let guest = h.guest.borrow();
                tracing::warn!(
                    n, index, untold = !same, by = told.by[index], record = format_args!("{record:x?}"),
                    words = format_args!("{words:x?} -> {now:x?}"), ?stamp, memory = self.memory.generation(),
                    guest = guest.claims(index), promoted = guest.promoted(index), titled = h.title_views.borrow().contains_key(&index),
                    "BAREMETAL_TOLD_SLOTS=verify: the scan found a change nothing told of (by: last mark, 1 store, 2 copy, 3 device)"
                );
            }
        }
    }
}

fn slot_bytes<B: DescriptorBackend>(h: &NativeHeap<B>, index: usize) -> [u8; 32] {
    let at = (h.start + index as u64 * 32) as *const u8;
    // SAFETY: the callers checked that the heap's records are readable and `index < h.count`.
    let (head, tail) = unsafe { (read_volatile_16(at), read_volatile_16(at.add(16))) };
    let mut slot = [0; 32];
    slot[..16].copy_from_slice(&head);
    slot[16..].copy_from_slice(&tail);
    slot
}

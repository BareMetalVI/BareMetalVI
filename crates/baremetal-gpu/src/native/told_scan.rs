//! `BAREMETAL_TOLD_SLOTS` in the table scan: what a finished scan settles, and `verify` (see `told_slots.rs`).
use baremetal_backend::guest_descriptor::{VIEW_TAG, valid_slot};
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
            let heap = self.heaps.borrow().iter().find(|h| h.start == told.start && self.records_readable(h)).cloned();
            let taken = told.take(|i| heap.as_ref().is_some_and(|h| Self::shows_record(h, i)));
            frame_time::count(Metric::ToldSlots, taken.slots);
            frame_time::count(Metric::ToldCopied, taken.copied);
            frame_time::count(Metric::ToldKept, taken.kept);
            frame_time::count(Metric::ToldUnread, taken.unread);
        }
    }

    /// Whether slot `i` of `h`, whose records are readable, holds what its entry was last made from, by the bytes the
    /// scan compares. A settled entry depends on nothing else that has not taken it back already.
    pub(super) fn shows_record(h: &NativeHeap<B>, i: usize) -> bool {
        if i >= h.count {
            return false;
        }
        let slot = slot_bytes(h, i);
        let stamped = h.mirrored.borrow().get(&i).is_some_and(|s| {
            slot[..12] == s.record
                && match s.direct_pool {
                    // Such a slot carries a check word, never 0.
                    Some(shown) => slot[12..16] != [0; 4] && slot[16..] == shown,
                    // The record names one view; a direct one has only a fingerprint of its view, the rest of the slot.
                    None => !guest_descriptors::direct_record(&s.record),
                }
        });
        stamped || h.guest.borrow().holds(i, &slot)
    }

    /// Texture or buffer `key` was registered, released or given a twin: the entries showing it are looked at again.
    pub(super) fn untell_resource(&self, key: usize) {
        let mut told = self.clean_tables.told.borrow_mut();
        let Some(told) = told.as_mut() else { return };
        let start = told.start;
        for heap in self.heaps.borrow().iter().filter(|h| h.start == start) {
            for index in heap.entries_of(key, self.settle_shown(heap, key)) {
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
                Some((key, _)) => s.memory_independent && self.shows_at(h, i) == Some(key),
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
            // Encoded by the GPU from the title's record, at a time of its own: the scan writes nothing there.
            if same && h.guest.borrow().claims(index) {
                continue;
            }
            let bytes = slot_bytes(h, index);
            let was = std::mem::replace(&mut told.seen[index], bytes);
            if !same && !another_view(&was, &bytes) && (now == words || bytes[..4] != VIEW_TAG.to_le_bytes()) {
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

/// Whether a slot that held `was` now holds a different whole view. The title's constants share the heap's memory: laid
/// over an old table they can leave the head of a view with their own bytes behind it.
fn another_view(was: &[u8; 32], now: &[u8; 32]) -> bool {
    now[..4] == VIEW_TAG.to_le_bytes() && if now[12..16] == [0; 4] { was[..16] != now[..16] } else { valid_slot(now) }
}

#[test]
fn constants_over_the_rest_of_a_view_are_not_another_view() {
    let slot = |head: [u32; 4], rest: [u32; 4]| {
        let mut slot = [0; 32];
        for (out, word) in slot.chunks_exact_mut(4).zip(head.into_iter().chain(rest)) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        slot
    };
    let ticket = slot([VIEW_TAG, 5, 1, 0], [0; 4]);
    assert!(!another_view(&ticket, &slot([VIEW_TAG, 5, 1, 0], [0x3f80_0000, 0, 0, 0])));
    assert!(another_view(&ticket, &slot([VIEW_TAG, 6, 1, 0], [0; 4])));
    let checked = |v| {
        let words = baremetal_backend::guest_descriptor::checked_words([7, 1], v);
        slot([VIEW_TAG, 7, 1, words[0]], v)
    };
    let mut torn = checked([1, 2, 3, 4]);
    assert!(another_view(&ticket, &torn));
    torn[16] = 9;
    assert!(!another_view(&checked([1, 2, 3, 4]), &torn));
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

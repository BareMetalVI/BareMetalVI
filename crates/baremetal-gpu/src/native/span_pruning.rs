//! Retirement of idle stitched span buffers (#8).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use baremetal_core::fast_hash::HashSet;
use super::{DescriptorBackend, HeapKind, IDLE_SPANS, NativeHeap, NativeHost, is_freelist_slot, span_may_go};

static RETIRED: AtomicU64 = AtomicU64::new(0);
static RETIRED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Entries of one heap to clear, with the submission count and the backend's work mark when they were found.
pub(super) type Lost<B> = (u64, Option<u64>, std::rc::Weak<NativeHeap<B>>, Vec<usize>);

/// Every so many submissions the entries that show a span are looked at for slots the title emptied unseen.
pub(super) const LOOK: u64 = 256;

impl<B: DescriptorBackend> NativeHost<B> {
    /// `BAREMETAL_LOST_WRAPS`: when the title frees a slot, the host drops its note of the span shown there, but the backend's
    /// entry went on naming the buffer, which kept it alive and resident until the title wrote the slot again. Such an
    /// entry is cleared here, once the work submitted before has finished and if the slot still holds no view.
    pub(super) fn clear_lost_wraps(&self, now: u64) {
        let Some(waiting) = &self.lost_wraps else { return };
        let mut waiting = waiting.borrow_mut();
        let mut later = Vec::new();
        while waiting.front().is_some_and(|(at, mark, ..)| span_may_go(*at, *mark, now, |m| self.backend.work_done(m))) {
            let Some((_, _, heap, entries)) = waiting.pop_front() else { break };
            let Some(heap) = heap.upgrade() else { continue };
            let mut unread = Vec::new();
            for index in entries {
                let emptied = self.emptied(&heap, index);
                if emptied && heap.spanned.borrow().contains_key(&index) {
                    // As when a table that holds the slot is read; the note goes, and the entry is cleared in the next turn.
                    count(Counted::Unseen);
                    let _ = self.mirror(heap.start + index as u64 * Self::step(heap.kind));
                } else if self.slots.pieces && (heap.is_pure(index) || heap.light.borrow().shown(index).is_some()) {
                    // `BAREMETAL_SLOT_RUNS` wrote it since. Such an entry owns nothing, so what it holds is the old span.
                    self.backend.release_entries(&heap.heap, &[index]);
                } else if emptied && !self.shows(&heap, index) {
                    count(Counted::Cleared);
                    self.clean_tables.invalidate(heap.start, index, index + 1);
                    self.clear_guest_entry(&heap, index);
                } else if self.slots.pieces && !self.shows(&heap, index) {
                    // A view that no table has read yet: `BAREMETAL_SLOT_RUNS` may write its entry in this submission.
                    unread.push(index);
                }
            }
            if !unread.is_empty() { later.push((now, self.backend.work_mark(), std::rc::Rc::downgrade(&heap), unread)); }
        }
        waiting.extend(later);
        for heap in self.heaps.borrow().iter().filter(|h| h.kind == HeapKind::Resource) {
            let mut found = heap.spanned.borrow_mut().dropped.as_mut().map(std::mem::take).unwrap_or_default();
            found.retain(|&i| {
                let lost = !self.shows(heap, i);
                // A view that could not be shown yet keeps what the entry had.
                if lost && !self.emptied(heap, i) { count(Counted::Kept); }
                lost && self.emptied(heap, i)
            });
            if now.is_multiple_of(LOOK) {
                found.extend(heap.spanned.borrow().iter().map(|(i, _)| i).filter(|&i| self.emptied(heap, i)));
            }
            found.sort_unstable();
            found.dedup();
            if !found.is_empty() { waiting.push_back((now, self.backend.work_mark(), std::rc::Rc::downgrade(heap), found)); }
        }
    }

    /// Whether the title has no view in slot `index`: zeros, or a link of its list of free slots.
    fn emptied(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        is_freelist_slot(&self.entry_record(heap, index), heap.count)
    }

    /// Whether the host knows of something that entry `index` shows.
    /// shortcut: without `BAREMETAL_SLOT_PIECES` an entry `BAREMETAL_SLOT_RUNS` wrote is left alone, but may still hold its
    /// last span. Let the repair in [`Self::clear_lost_wraps`] act always once that switch is judged.
    fn shows(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        let guest = heap.guest.borrow();
        heap.mirrored.borrow().contains_key(&index) || heap.spanned.borrow().contains_key(&index)
            || heap.is_pure(index) || heap.light.borrow().shown(index).is_some() || guest.claims(index) || guest.promoted(index)
    }

    pub(super) fn prune_idle_spans(&self, now: u64) -> usize {
        let made = self.spans_made.get();
        let mut spans = self.spans.borrow_mut();
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::maximum(
            baremetal_metal::frame_time::Metric::Spans,
            spans.len() as u64,
        );
        // With the index only once as many new ones could be idle: each look goes over all of them.
        let looked = self.spans_indexed() && made - spans.pruned < IDLE_SPANS as u64;
        if !self.span_prune || spans.len() <= IDLE_SPANS || looked {
            return 0;
        }
        spans.pruned = made;

        // Descriptor entries can keep resolved addresses between submissions. Honor
        // every tracked span reference regardless of the heap kind. Root views instead
        // record title addresses. Submission preparation resolves them again and keeps
        // the resolved buffers with the GPU work that uses them.
        let mut shown = HashSet::default();
        for heap in self.heaps.borrow().iter() {
            shown.extend(heap.spanned.borrow().live_span_keys());
        }

        let mut idle: Vec<_> = spans
            .iter()
            .filter(|&(&key, span)| !shown.contains(&key) && span.used < now)
            .map(|(&key, span)| (span.used, key))
            .collect();
        // Counted without the shown ones: with more than the limit of those alone, every range a root
        // view shows would go at each submission, and the span made again makes each table that was
        // checked before it be read again.
        let excess = idle.len().saturating_sub(IDLE_SPANS);
        idle.sort_unstable();

        let mut pruned = 0;
        let mut pruned_bytes = 0;
        for (_, key) in idle.into_iter().take(excess) {
            if let Some(old) = spans.remove(&key) {
                #[cfg(target_os = "macos")]
                self.span_removed(key);
                self.retired_spans
                    .borrow_mut()
                    .push_back((now, self.backend.work_mark(), old.buf));
                pruned += 1;
                pruned_bytes += key.1 as u64;
            }
        }
        if pruned != 0 {
            RETIRED.fetch_add(pruned as u64, Relaxed);
            RETIRED_BYTES.fetch_add(pruned_bytes, Relaxed);
        }
        pruned
    }
}

#[derive(Clone, Copy)]
enum Counted { Cleared, Kept, Unseen }

fn count(what: Counted) {
    #[cfg(target_os = "macos")]
    baremetal_metal::frame_time::count(match what {
        Counted::Cleared => baremetal_metal::frame_time::Metric::LostWraps,
        Counted::Kept => baremetal_metal::frame_time::Metric::LostWrapsKept,
        Counted::Unseen => baremetal_metal::frame_time::Metric::LostWrapsUnseen,
    }, 1);
    #[cfg(not(target_os = "macos"))]
    let _ = what;
}

/// The cumulative count and range size handed to the span retirement queue.
#[cfg(target_os = "macos")]
pub(in crate::native) fn retired_totals() -> (u64, u64) {
    (RETIRED.load(Relaxed), RETIRED_BYTES.load(Relaxed))
}

//! Ray structure builds read the title's memory through the address it was written through
//! (`BAREMETAL_ONE_ADDRESS`).
//!
//! A title buffer whose pages are scattered in the pool is shown through a span
//! ([`NativeHost::span`]), a short range of it whose pages are neighbours there through the pool's
//! buffer. That is one memory at two GPU addresses, and the GPU's cache goes by the address: a line
//! written through one is still the old one through the other until something pushes it out. A fence,
//! a memory barrier, a copy pass and a plain event leave it so (M5 Pro, macOS 27.2: 16,384 of 16,384
//! lines); only the wait for a shared event does not. So builds right behind the title's skinning,
//! which writes through a view of the whole buffer, took a few corners of the frame before, or
//! another job's list that was in that memory. Rays through a structure refitted over those took
//! 87 ms, not 0.02.

use super::{DescriptorBackend, NativeHost, PrepError};
use std::rc::Rc;

/// The title ranges of all spans, to find the longest over an input without a walk over all of
/// them: up to 1,181 on a street, for every input of every build.
#[derive(Default)]
pub(super) struct ByStart {
    /// [`NativeHost::spans_made`] when this was made.
    made: u64,
    /// `(start, size)` by start, each with the furthest end up to it.
    ranges: Vec<((usize, usize), usize)>,
}

impl ByStart {
    fn of(made: u64, spans: impl Iterator<Item = (usize, usize)>) -> Self {
        let mut ranges: Vec<_> = spans.map(|k| (k, 0)).collect();
        ranges.sort_unstable();
        let mut furthest = 0;
        for (k, end) in &mut ranges {
            furthest = furthest.max(k.0 + k.1);
            *end = furthest;
        }
        Self { made, ranges }
    }

    /// The longest over all of `[at, end)`, of those that are still `there`.
    fn longest(
        &self,
        at: usize,
        end: usize,
        there: impl Fn(&(usize, usize)) -> bool,
    ) -> Option<(usize, usize)> {
        let before = self.ranges.partition_point(|(k, _)| k.0 <= at);
        self.ranges[..before]
            .iter()
            .rev()
            .take_while(|(_, furthest)| end <= *furthest)
            .map(|(k, _)| *k)
            .filter(|k| end <= k.0 + k.1 && there(k))
            .max_by_key(|k| k.1)
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// [`Self::resolve_or_alias`] for what a structure build reads.
    pub(super) fn resolve_build_input(
        &self,
        addr: u64,
        len: u64,
    ) -> Result<(Rc<B::Buffer>, *const u8), PrepError> {
        let shown = self.resolve_or_alias(addr, len)?;
        let on = self.one_address;
        #[cfg(target_os = "macos")]
        let on = super::super::ab::Switch::OneAddress.enabled(on);
        let Some(span) = on.then(|| self.longest_span(addr, len)).flatten() else {
            return Ok(shown);
        };
        #[cfg(target_os = "macos")]
        if !Rc::ptr_eq(&span.0, &shown.0) {
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::OneAddress, 1);
        }
        Ok(span)
    }

    /// The buffer of the longest span over the range, and where the range is in it. A view as long
    /// as the title's buffer is what its programs write through.
    // shortcut: what was written through the pool's buffer (a copy, a short view) and is read here
    // through a span is still two addresses; track the writes if a build's inputs come that way.
    fn longest_span(&self, addr: u64, len: u64) -> Option<(Rc<B::Buffer>, *const u8)> {
        let at = usize::try_from(addr).ok()?;
        let end = at.checked_add(usize::try_from(len).ok()?)?;
        let mut spans = self.spans.borrow_mut();
        let mut by_start = self.spans_by_start.borrow_mut();
        if by_start.made != self.spans_made.get() {
            *by_start = ByStart::of(self.spans_made.get(), spans.keys().copied());
        }
        let (start, size) = by_start.longest(at, end, |k| spans.contains_key(k))?;
        let span = spans.get_mut(&(start, size))?;
        let generation = self.memory.generation();
        if span.generation != generation {
            // Mapped differently since: its buffer shows the old pages until the next submission.
            if self.memory.covering(start, start + size) != span.layout {
                return None;
            }
            span.generation = generation;
        }
        span.used = self.submissions.get();
        Some((
            span.buf.clone(),
            span.base.wrapping_add(at - start).cast_const(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror_tests::Recording;
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver};

    /// The title skins through a view of its whole buffer, whose pages are scattered, and builds a
    /// structure from corners on two pages that are neighbours in the pool.
    #[test]
    fn a_build_reads_through_the_buffer_its_corners_were_written_through() {
        const PAGE: usize = 1 << 16;
        const VA: usize = 0x23_4560_0000;
        let pool = PoolInfo {
            id: 11,
            base: 0x1000_4000,
            len: 8 * PAGE,
            memory_entry: None,
        };
        let corners = (VA + PAGE + 48) as u64;
        for on in [false, true] {
            let mut h = NativeHost::new(Recording::default());
            h.one_address = on;
            for (page, place) in [(0, 2), (1, 0), (2, 1), (4, 5)] {
                h.memory.mapped(VA + page * PAGE, PAGE, &pool, place * PAGE);
            }
            let (written, base, _) = h.span(VA as u64, 3 * PAGE as u64).unwrap();
            let (read, at) = h.resolve_build_input(corners, PAGE as u64).unwrap();
            assert_eq!(Rc::ptr_eq(&read, &written), on);
            assert_eq!(
                at as usize,
                if on { base as usize } else { pool.base - PAGE } + PAGE + 48
            );

            // A longer view made later is what the title writes through from there on.
            let (longer, _, _) = h.span(VA as u64, 5 * PAGE as u64).unwrap();
            let (read, _) = h.resolve_build_input(corners, 64).unwrap();
            assert_eq!(Rc::ptr_eq(&read, &longer), on);
            h.spans.borrow_mut().remove(&(VA, 5 * PAGE));

            // Outside the span, and where nothing is mapped, as before.
            let (_, at) = h.resolve_build_input((VA + 4 * PAGE) as u64, 64).unwrap();
            assert_eq!(at as usize, pool.base + 5 * PAGE);
            assert!(h.resolve_build_input((VA + 3 * PAGE) as u64, 64).is_err());

            // The title maps another page there: the span's buffer still shows the old one.
            h.memory.mapped(VA + PAGE, PAGE, &pool, 7 * PAGE);
            let (read, at) = h.resolve_build_input(corners, 64).unwrap();
            assert!(!Rc::ptr_eq(&read, &written));
            assert_eq!(at as usize, pool.base + 7 * PAGE + 48);
        }
    }

    #[test]
    fn the_longest_span_is_the_one_a_walk_over_all_finds() {
        let mut seed = 1u64;
        let mut random = |below: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % below
        };
        let mut found = 0;
        for _ in 0..200 {
            let spans: Vec<_> = (0..random(40))
                .map(|_| (random(64), 1 + random(32)))
                .collect();
            let by_start = ByStart::of(1, spans.iter().copied());
            // One the title no longer needs, removed since.
            let gone = spans.first().copied();
            for _ in 0..200 {
                let at = random(100);
                let end = at + 1 + random(20);
                let over = |k: &&(usize, usize)| k.0 <= at && end <= k.0 + k.1 && Some(**k) != gone;
                let walk = spans.iter().filter(over).map(|k| k.1).max();
                let longest = by_start.longest(at, end, |k| Some(*k) != gone);
                assert_eq!(longest.map(|k| k.1), walk, "{at} to {end} in {spans:?}");
                found += usize::from(walk.is_some());
            }
        }
        assert!(found > 4_000, "only {found} inputs lay in a span");
    }
}

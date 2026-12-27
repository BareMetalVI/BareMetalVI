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
        let range = spans.longest(at, end)?;
        let span = spans.get_mut(&range)?;
        let generation = self.memory.generation();
        // Mapped differently since: its buffer shows the old pages until the next submission.
        if !self.span_current(span, generation) && !span.check(range, &self.memory, generation) {
            return None;
        }
        span.used = self.submissions.get();
        Some((
            span.buf.clone(),
            span.base.wrapping_add(at - range.0).cast_const(),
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
}

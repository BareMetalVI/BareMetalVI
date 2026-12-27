//! `BAREMETAL_OWN_RANGE`, the host's part: makes the pools of [`own_range`](super::super::memory).
//!
//! A title range of 64 MB or more that a span shows (the scene buffer's 174 MB) gets a pool of its
//! own at the start of the next submission, before the host looks at the pool table: the heap
//! entries over the range are then written again as after any change of the title's. Each change
//! waits until the chip has finished all it was given. Its cache then keeps nothing under an
//! address that goes out of use, and no program that still runs finds both in its heap.

use super::{DescriptorBackend, NativeHost};
use crate::native::ab::Switch;
use crate::native::memory::own_range::{Move, is_own, next_id};
use baremetal_metal::frame_time::{self, Metric};
use baremetal_metal::mem::Stitch;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Zeros behind a range, for a program that reads a little past the end: a pool goes on there.
const GUARD: usize = 1 << 16;
/// The least time between two changes of ours: the title may change a range as often as it likes.
const REST: Duration = Duration::from_secs(2);
/// How long a change waits for the chip, which may itself wait for something later on this thread.
const PATIENCE: Duration = Duration::from_millis(250);

pub(super) struct OwnRanges {
    /// The switch at launch.
    on: bool,
    shortest: usize,
    /// Ranges that got a span since the last change.
    wanted: RefCell<Vec<(usize, usize)>>,
    changed: Cell<Option<Instant>>,
    /// The parts of the ranges in the pool table at the last look.
    moves: RefCell<Vec<Move>>,
    /// The mappings under the pools, by pool id, until no work can reach them.
    mappings: RefCell<HashMap<usize, Stitch>>,
}

#[cfg(test)]
thread_local! {
    static COUNTED: RefCell<HashMap<usize, u64>> = RefCell::default();
}

fn count(metric: Metric, n: u64) {
    #[cfg(test)]
    COUNTED.with(|c| *c.borrow_mut().entry(metric as usize).or_default() += n);
    frame_time::count(metric, n);
}

impl OwnRanges {
    pub(super) fn new() -> Self {
        Self {
            on: baremetal_core::switches::OWN_RANGE.on(),
            shortest: 64 << 20,
            wanted: RefCell::default(),
            changed: Cell::default(),
            moves: RefCell::default(),
            mappings: RefCell::default(),
        }
    }

    /// Title range `(start, size)` got a span over `pieces`.
    pub(super) fn spanned(&self, range: (usize, usize), pieces: &[(usize, usize, usize, usize)]) {
        let mut wanted = self.wanted.borrow_mut();
        if range.1 >= self.shortest && !wanted.contains(&range) {
            wanted.push(range);
        }
        // A view over the edge of a range with a pool shows the part inside at a second address.
        if pieces.iter().any(|p| is_own(p.2)) {
            count(Metric::OwnRangeOld, 1);
        }
    }

    /// No work can reach released pool `id` any more.
    pub(super) fn let_go(&self, id: usize) {
        self.mappings.borrow_mut().remove(&id);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Gives the ranges that got a span a pool of their own, and takes up what the title changed.
    pub(super) fn settle_own_ranges(&self) {
        let own = &self.own_ranges;
        if *own.moves.borrow() != self.memory.own_moves() {
            self.wait_for_chip();
            self.look_at_own_ranges();
        }
        let on = Switch::OwnRange.enabled(own.on);
        let done = if on {
            own.wanted.borrow().is_empty()
        } else {
            own.moves.borrow().is_empty()
        };
        if !done && own.changed.get().is_none_or(|at| at.elapsed() > REST) {
            own.changed.set(Some(Instant::now()));
            if self.wait_for_chip() {
                if on {
                    for range in own.wanted.take() {
                        self.make_own_range(range);
                    }
                } else {
                    self.memory.give_back_own(0, usize::MAX);
                }
                self.look_at_own_ranges();
            }
        }
        if !own.moves.borrow().is_empty() {
            count(Metric::OwnRange, 1);
        }
    }

    fn make_own_range(&self, (start, size): (usize, usize)) {
        if self.memory.resolve(start as u64, size as u64).is_some() {
            return; // One run by now: the title's, or that of a longer range with a pool.
        }
        self.memory.give_back_own(start, start + size);
        let (own, id, mut mapping) = (&self.own_ranges, next_id(), None);
        let made = self.memory.enter_own(id, (start, start + size), |parts| {
            let all = mapping.insert(Stitch::new(size + GUARD, parts)?);
            Ok((all.ptr as usize, all.len))
        });
        match made {
            Ok(()) => own.mappings.borrow_mut().extend(mapping.map(|m| (id, m))),
            Err(why) => {
                count(Metric::OwnRangeLeft, 1);
                tracing::info!(
                    start = format!("{start:#x}"),
                    why,
                    "a long title range keeps its span"
                );
            }
        }
    }

    /// Takes up which ranges the pool table has now.
    fn look_at_own_ranges(&self) {
        let now = self.memory.own_moves();
        let before = self.own_ranges.moves.replace(now.clone());
        let only_in = |a: &[Move], b: &[Move]| {
            let starts = a.iter().filter(|v| v.to.1 == 0 && !b.contains(v));
            starts.count() as u64
        };
        let (made, back) = (only_in(&now, &before), only_in(&before, &now));
        count(Metric::OwnRangeMade, made);
        count(Metric::OwnRangeBack, back);
        tracing::info!(
            made,
            back,
            parts = now.len(),
            "long title ranges with a pool of their own"
        );
    }

    /// Counts a pool's buffer asked for at `offset` though the page there is in a pool of its own
    /// now: whoever asks missed the change, and the chip would see that page at two addresses.
    // shortcut: goes through all parts, 3 for the scene buffer; sort them if a range has hundreds.
    pub(in crate::native) fn check_own_ranges(&self, pool: usize, offset: usize) {
        let there = |moves: &[Move]| moves.iter().any(|v| v.has(pool, offset, 1));
        // The title may have taken the pages back since the last look.
        if there(&self.own_ranges.moves.borrow()) && there(&self.memory.own_moves()) {
            count(Metric::OwnRangeOld, 1);
        }
    }

    /// Waits until the chip has finished all it was given; `false` when that takes too long.
    fn wait_for_chip(&self) -> bool {
        let mark = self.backend.work_mark();
        let done = || mark.is_none_or(|mark| self.backend.work_done(mark));
        let start = Instant::now();
        while !done() && start.elapsed() < PATIENCE {
            std::thread::sleep(Duration::from_micros(100));
        }
        done()
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror_tests::Recording;
    use super::super::{HeapKind, NativeHeap, addr};
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_metal::mem::Region;
    use std::rc::Rc;

    const PAGE: usize = 1 << 16;
    const VA: usize = 0x23_4560_0000;
    /// The second title address of a page of the range, its fourth.
    const TWIN: usize = VA + 64 * PAGE;

    /// A title with one pool, whose pages hold their number, and a heap of buffer views.
    struct World {
        host: NativeHost<Recording>,
        heap: Rc<NativeHeap<Recording>>,
        pool: PoolInfo,
        records: Box<[u32; 64]>,
        _memory: Region,
    }

    impl World {
        /// Six pages from `VA` in three runs of the pool. View 0 shows them all, the others a part.
        fn new() -> Self {
            Self::in_pieces(0)
        }

        /// The same with the pools in pieces of so many bytes, if not 0.
        fn in_pieces(bytes: usize) -> Self {
            COUNTED.with(|c| c.borrow_mut().clear());
            let memory = Region::new(16 * PAGE, None).unwrap();
            for page in 0..16 {
                // SAFETY: inside the region.
                unsafe { memory.ptr.add(page * PAGE).write_bytes(page as u8, PAGE) };
            }
            let pool = PoolInfo {
                id: 5,
                base: memory.ptr as usize,
                len: 16 * PAGE,
                memory_entry: None,
            };
            let mut host = NativeHost::new(Recording::default());
            (host.own_ranges.on, host.own_ranges.shortest) = (true, 6 * PAGE);
            host.pool_chunks.set_chunk_bytes_for_test(bytes as u64);
            let records = Box::new([0u32; 64]);
            let heap = host
                .heap(HeapKind::Resource, records.as_ptr() as u64, 8)
                .unwrap();
            let world = Self {
                host,
                heap,
                pool,
                records,
                _memory: memory,
            };
            for (at, pages, from) in [
                (VA, 2, 4),
                (VA + 2 * PAGE, 3, 10),
                (VA + 5 * PAGE, 1, 1),
                (TWIN, 1, 11),
            ] {
                world.map(at, pages, from);
            }
            world.view(0, VA, 6 * PAGE);
            world.view(1, VA + 3 * PAGE + 256, 1024);
            world.view(2, TWIN + 256, 1024);
            world.view(3, VA + 5 * PAGE + 64, 256);
            world
        }

        fn map(&self, at: usize, pages: usize, from: usize) {
            self.host
                .memory
                .mapped(at, pages * PAGE, &self.pool, from * PAGE);
        }

        fn view(&self, index: usize, at: usize, len: usize) {
            let mut resource = [0u32; 14];
            resource[0] = 1;
            let mut view = [0u32; 16];
            (view[1], view[6], view[8], view[10], view[11]) =
                (1, len as u32 / 4, 1, at as u32, (at >> 32) as u32);
            let record = self.records.as_ptr() as u64 + 32 * index as u64;
            crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, record);
            assert!(self.host.mirror(record).unwrap());
        }

        fn submit(&self) {
            self.host.execute(&(), &[], &[], &[]).unwrap();
        }

        /// A submission long enough after the last change of a range.
        fn submit_later(&self) {
            self.host.own_ranges.changed.set(None);
            self.submit();
        }

        /// The address entry `index` gives the chip.
        fn address(&self, index: usize) -> usize {
            self.heap.heap.borrow()[&index].0
        }

        /// Whether the small views lie in the long one, and that one shows the title's pages.
        fn one_address(&self) -> bool {
            let all = self.address(0);
            let parts = [1, 2, 3].map(|i| self.address(i).wrapping_sub(all));
            let one = parts == [3 * PAGE + 256, 3 * PAGE + 256, 5 * PAGE + 64];
            if one {
                // SAFETY: the pages of a mapping the host keeps.
                let pages = [0, 1, 2, 3, 4].map(|k| unsafe { *((all + k * PAGE) as *const u8) });
                assert_eq!(pages, [4, 5, 10, 11, 12], "the title's pages, in its order");
            }
            one
        }
    }

    fn counted(metric: Metric) -> u64 {
        COUNTED.with(|c| c.borrow().get(&(metric as usize)).copied().unwrap_or(0))
    }

    /// Without the switch the chip sees a page at two addresses, with it at one, and the switch may
    /// change during a run.
    #[test]
    fn a_page_of_a_long_range_has_one_address() {
        let mut w = World::new();
        for turn in 0..3 {
            w.host.own_ranges.on = false;
            w.submit_later();
            assert!(
                !w.one_address(),
                "turn {turn}: the span and the pool's buffer"
            );
            assert_eq!(
                w.address(1),
                w.pool.base + 11 * PAGE + 256,
                "turn {turn}: as without the switch"
            );
            assert!(w.host.memory.own_moves().is_empty());
            w.host.own_ranges.on = true;
            w.submit_later();
            assert!(w.one_address(), "turn {turn}");
            assert!(w.host.spans.borrow().is_empty());
            let root = w.host.resolve((TWIN + 512) as u64, 16).unwrap().1 as usize;
            assert_eq!(root, w.address(2) + 256, "a view without a heap entry");
        }
        assert_eq!(
            [
                Metric::OwnRangeMade,
                Metric::OwnRangeBack,
                Metric::OwnRangeOld
            ]
            .map(counted),
            [3, 2, 0]
        );
        w.host
            .pool_buffer_span(w.pool.id, w.pool.base, w.pool.len, 11 * PAGE, 4)
            .unwrap();
        assert_eq!(
            counted(Metric::OwnRangeOld),
            1,
            "whoever still asks for the old place is counted"
        );
    }

    /// With the pools in pieces a long range is one buffer still, whether a view or a program's own look-up asks, and
    /// all of it shows.
    #[test]
    fn a_long_range_stays_whole_where_the_pools_are_in_pieces() {
        let w = World::in_pieces(2 * PAGE);
        let buffer = |at: usize, len: u64| w.host.resolve_or_alias(at as u64, len).unwrap().0;
        assert!(!Rc::ptr_eq(
            &buffer(VA, 6 * PAGE as u64),
            &buffer(TWIN + 256, 1024)
        ));
        w.submit_later();
        assert!(w.one_address());
        let all = buffer(VA, 6 * PAGE as u64);
        for at in [VA + 3 * PAGE + 256, TWIN + 256, VA + 5 * PAGE + 64] {
            assert!(Rc::ptr_eq(&all, &buffer(at, 256)), "{at:#x}");
        }
        let base = w.address(0);
        for small in [false, true] {
            if small {
                // Nobody names the range but one that ends in its first page, and a view of 256 bytes.
                let own = w.host.memory.mapping_at(VA as u64).unwrap().pool;
                w.host.pool_chunks.release_pool(own, &mut Vec::new());
                w.host.pool_chunks.note_touched(own, PAGE, 0, PAGE);
                buffer(TWIN + 256, 256);
            }
            let table = w.host.memory_table(&w.heap).unwrap();
            // SAFETY: the buffer holds that many words, and nobody writes them meanwhile.
            let words = unsafe {
                std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4)
            };
            for page in 0..6 {
                let m = w.host.memory.mapping_at((VA + page * PAGE) as u64).unwrap();
                let at = m.offset + (VA + page * PAGE) as u64 - m.at;
                let key = addr::PairKey {
                    pool: m.pool,
                    base: m.base,
                    chunk: at / (2 * PAGE as u64),
                    len: m.pool_len,
                };
                let (shown, from, _) = w.host.pair_buffer(&key).unwrap();
                assert!(Rc::ptr_eq(&all, &shown), "page {page}");
                let (_, inside) =
                    addr::lookup(words, (VA + page * PAGE) as u64).expect("the page shows");
                assert_eq!(from as usize + inside as usize, base + page * PAGE);
            }
        }
    }

    /// The title takes a page away, and later its pool, while work is in flight that reads the range:
    /// the pages go back at once, and what that work reads stays mapped until it is done.
    #[test]
    fn work_in_flight_keeps_the_address_it_uses() {
        for release in [false, true] {
            let w = World::new();
            w.host.backend.work.set(Some((3, 3)));
            w.submit();
            assert!(w.one_address());
            let old = w.address(1);
            w.host.backend.work.set(Some((5, 3)));
            if release {
                w.host.memory.pool_released(&w.pool);
            } else {
                w.host.memory.unmapped(VA + 2 * PAGE, PAGE);
            }
            assert!(
                w.host.memory.own_moves().is_empty(),
                "the title's change comes first"
            );
            w.submit();
            assert_ne!(w.address(1), old);
            // SAFETY: mapped, which is what this checks.
            assert_eq!(unsafe { *(old as *const u8) }, 11);
            assert_eq!(w.host.own_ranges.mappings.borrow().len(), 1);
            w.host.backend.work.set(Some((6, 6)));
            w.submit();
            assert!(
                w.host.own_ranges.mappings.borrow().is_empty(),
                "let go once the work is done"
            );
            w.submit_later();
            assert_eq!(
                counted(Metric::OwnRangeLeft),
                u64::from(!release),
                "a range with a gap keeps its span"
            );
        }
    }

    /// Nothing moves under running work: a program could find both addresses in its heap.
    #[test]
    fn a_range_gets_its_pool_when_the_chip_has_finished() {
        let w = World::new();
        w.host.backend.work.set(Some((5, 4)));
        w.submit();
        assert!(!w.one_address());
        w.host.backend.work.set(Some((5, 5)));
        w.submit_later();
        assert!(w.one_address());
    }

    /// The title may change its pages as often as it likes: a change stops the submissions, so the
    /// range is a span until some time after the last one.
    #[test]
    fn a_range_the_title_changes_has_its_pool_again_after_a_rest() {
        let w = World::new();
        for turn in 0..3 {
            w.submit_later();
            assert!(w.one_address(), "turn {turn}");
            w.map(VA + 5 * PAGE, 1, turn % 2);
            for _ in 0..3 {
                w.submit();
                assert!(!w.one_address(), "turn {turn}");
            }
        }
        let made = [Metric::OwnRangeMade, Metric::OwnRangeBack];
        assert_eq!(made.map(counted), [3, 3]);
    }

    /// A longer range takes the place of one inside it; a view over the edge of a range has its
    /// span, and is counted: the part inside has two addresses.
    #[test]
    fn ranges_that_overlap() {
        let w = World::new();
        w.map(VA + 6 * PAGE, 2, 14);
        w.view(4, VA + 5 * PAGE + 64, PAGE);
        w.submit();
        assert!(w.one_address());
        assert_eq!(counted(Metric::OwnRangeOld), 1);
        w.view(5, VA, 8 * PAGE);
        w.submit_later();
        assert!(w.one_address());
        assert_eq!([w.address(5), w.address(4)], [w.address(0), w.address(3)]);
        assert_eq!(
            [Metric::OwnRangeMade, Metric::OwnRangeBack].map(counted),
            [2, 1]
        );
    }
}

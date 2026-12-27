//! `BAREMETAL_TABLE_PAGES`: the table in which shaders look up title addresses follows the title page by page.
//!
//! While the player drives through a town, the title maps some 64 KiB pages before nearly every submission and under many of
//! them. After each time the whole 256 MiB block around a page was made again, from up to 4,096 mappings, and written to a table
//! that no work under way reads: a new one of 3 MB where none was idle. Here only the entries of the changed pages are made. They
//! go into the table in use where no work can tell: where each showed nothing before, as most do, or where no command
//! buffer was made since the table came into use. An entry that shows other memory now, or nothing any more, still goes into
//! another table, as work under way may need the old one.
use super::*;

/// How many runs of entries a table may be behind before it is written whole, and how many tables there are at most.
pub(super) const LIMITS: (usize, usize) = (4096, 24);
/// `verify` compares one table in this many: a whole one takes milliseconds to make, and an entry that is wrong stays wrong.
#[cfg(target_os = "macos")]
const COMPARED: u64 = 8;

/// Counts the entries in `words` words of a table that were written.
pub(super) fn written(words: usize) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::TablePages, words as u64 / 2);
    #[cfg(not(target_os = "macos"))]
    let _ = words;
}

/// Counts a new table of `words` words.
pub(super) fn made(words: usize) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::TableMade, 1);
    written(words);
}

impl<B: GraphicsBackend> HeapPageTable<B> {
    /// Whether the table in use shows the kept words as they were before the last change. With the pools in pieces a turn
    /// without the switch leaves one that was built beside them.
    pub(super) fn in_use_is_kept(&self) -> bool {
        self.current.is_some_and(|at| {
            self.ring[at]
                .pending_runs
                .as_ref()
                .is_some_and(Vec::is_empty)
        })
    }

    /// Writes what changed into the table in use and returns it, if no work can tell. `mark`: the number of the next command
    /// buffer.
    #[cfg(target_os = "macos")]
    pub(super) fn write_in_use(
        &mut self,
        dirty: &addr::DirtyL2Runs,
        mark: Option<u64>,
    ) -> Option<Rc<Pages<B>>> {
        let at = self.current?;
        let (words, used) = (self.cache.words(), &self.ring[at]);
        let unread = mark.is_some() && used.work_mark == mark;
        if !(self.in_use_is_kept() && (dirty.only_new || unread))
            || used.pages.byte_len() < words.len() * 4
        {
            return None;
        }
        let table = used.pages.clone();
        for run in &dirty.dword_runs {
            table.write_at(run.start, &words[run.clone()]);
            written(run.len());
        }
        frame_time::count(Metric::TableInUse, 1);
        for (_, slot) in self.ring.iter_mut().enumerate().filter(|(n, _)| *n != at) {
            slot.owe(dirty, LIMITS.0);
        }
        Some(table)
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Whether the table follows page by page now.
    pub(super) fn table_by_page(&self) -> bool {
        #[cfg(target_os = "macos")]
        return crate::native::ab::Switch::TablePages.enabled(self.table_pages != PrepMode::Off);
        #[cfg(not(target_os = "macos"))]
        false
    }

    /// `verify`: compares `table`, which is for `generation`, with one built whole.
    #[cfg(target_os = "macos")]
    pub(super) fn check_table(
        &self,
        heap: &NativeHeap<B>,
        table: &Pages<B>,
        generation: u64,
        pairs: &mut addr::Pairs,
    ) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if self.table_pages != PrepMode::Verify || SEEN.fetch_add(1, Relaxed) % COMPARED != 0 {
            return;
        }
        let (now, maps) = self.memory.mappings_addr();
        if self.pool_chunks.table_generation(now) != generation {
            return; // The title mapped more meanwhile.
        }
        let mut whole = Vec::new();
        self.pool_chunks.with_pieces(|pieces| match pieces {
            Some(p) => addr::build_fast_chunked_into(
                &maps,
                pairs,
                heap.count as u32,
                &mut whole,
                p.bytes,
                p.named,
                p.pools,
            ),
            None => addr::build_into(&maps, pairs, heap.count as u32, &mut whole),
        });
        // SAFETY: the buffer holds that many words, and only this thread writes them.
        let words =
            unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4) };
        let differ: Vec<u64> = addr::pages_that_differ(words, &whole).collect();
        frame_time::count(Metric::TableCompared, 1);
        frame_time::count(Metric::TableDiffers, differ.len() as u64);
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        if let Some(&first) = differ.first()
            && SHOWN.fetch_add(1, Relaxed) < 16
        {
            let [is, whole] = [words, &whole].map(|words| addr::lookup(words, first));
            tracing::warn!(
                pages = differ.len(),
                "BAREMETAL_TABLE_PAGES=verify: page {first:#x} is {is:x?} in the table, {whole:x?} in one built whole"
            );
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::super::mirror_tests::Recording;
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver};

    const PAGE: usize = 1 << 16;
    const VA: usize = 0x7000_0000;

    fn host(mode: PrepMode) -> NativeHost<Recording> {
        let mut host = NativeHost::new(Recording::default());
        host.memory_table_fast = PrepMode::On;
        host.table_pages = mode;
        host
    }

    /// What each of the first pages is in `table`: the page of the pool.
    fn shown(host: &NativeHost<Recording>, table: &Pages<Recording>) -> [Option<u32>; 6] {
        let heap = host.host_heap().unwrap();
        let whole = addr::build(
            &host.memory.mappings_addr().1,
            &mut host.contract.borrow_mut().pairs,
            heap.count as u32,
        );
        // SAFETY: the buffer holds that many words, and nobody writes them meanwhile.
        let words =
            unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4) };
        let table_now = host.memory_table(&heap).unwrap();
        if std::ptr::eq(&raw const *table_now, table) {
            assert_eq!(addr::pages_that_differ(words, &whole).next(), None);
        }
        std::array::from_fn(|n| {
            addr::lookup(words, (VA + n * PAGE) as u64).map(|(_, at)| at / PAGE as u32)
        })
    }

    #[test]
    fn a_new_page_goes_into_the_table_in_use_and_one_that_work_may_read_stays_there() {
        for mode in [PrepMode::On, PrepMode::Verify] {
            let host = host(mode);
            let heap = host.host_heap().unwrap();
            let pool = PoolInfo {
                id: 1,
                base: 0x3000_0000,
                len: 64 * PAGE,
                memory_entry: None,
            };
            let map = |page: usize, pages, to| {
                host.memory
                    .mapped(VA + page * PAGE, pages * PAGE, &pool, to * PAGE)
            };
            let table = || host.memory_table(&heap).unwrap();
            // The next command buffer's number, and the first that has not ended.
            let work = |next, first| host.backend.work.set(Some((next, first)));

            work(1, 0);
            map(0, 2, 10);
            let first = table();
            assert_eq!(
                shown(&host, &first),
                [Some(10), Some(11), None, None, None, None]
            );

            // Work that reads it is under way. It has no use for the entry of a page that was not mapped.
            work(2, 0);
            map(2, 1, 20);
            assert!(
                Rc::ptr_eq(&first, &table()),
                "{mode:?}: a new page needs no other table"
            );
            assert_eq!(shown(&host, &first)[..3], [Some(10), Some(11), Some(20)]);

            // But for what it may read, that a page has gone or shows other memory.
            host.memory.unmapped(VA, PAGE);
            map(1, 1, 30);
            let second = table();
            assert!(
                !Rc::ptr_eq(&first, &second),
                "{mode:?}: work under way reads the old entries"
            );
            assert_eq!(shown(&host, &first)[..3], [Some(10), Some(11), Some(20)]);
            assert_eq!(shown(&host, &second)[..3], [None, Some(30), Some(20)]);

            // No command buffer was made since: whatever changes, nobody has read the table.
            map(1, 1, 31);
            host.memory.unmapped(VA + 2 * PAGE, PAGE);
            assert!(
                Rc::ptr_eq(&second, &table()),
                "{mode:?}: nobody has read it"
            );
            assert_eq!(shown(&host, &second)[..3], [None, Some(31), None]);

            // The first table is idle once the work before the second has ended, and gets what it missed.
            let old = Rc::as_ptr(&first);
            drop(first);
            work(3, 2);
            map(3, 2, 40);
            host.memory.unmapped(VA + PAGE, PAGE);
            let third = table();
            assert_eq!(
                Rc::as_ptr(&third),
                old,
                "{mode:?}: an idle table is written, not a new one"
            );
            assert_eq!(
                shown(&host, &third),
                [None, None, None, Some(40), Some(41), None]
            );
            assert_eq!(shown(&host, &second)[..3], [None, Some(31), None]);
        }
    }

    /// With the pools in pieces a page shows once work has named its piece, whatever the title maps in between, and what
    /// it maps between two command buffers costs no other table.
    #[test]
    fn with_pools_in_pieces_the_table_is_as_one_built_whole() {
        let mut host = host(PrepMode::On);
        host.pool_chunks.set_chunk_bytes_for_test(4 * PAGE as u64);
        let heap = host.host_heap().unwrap();
        let pools = [1, 2].map(|id| PoolInfo {
            id,
            base: id << 28,
            len: 64 * PAGE,
            memory_entry: None,
        });
        let mut seed = 0x5EED_C0DE_u64;
        let mut random = |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize % below
        };
        let (mut most, mut made) = (0, Vec::new());
        for step in 0..3000u64 {
            let work = step / 100;
            host.backend.work.set(Some((work + 1, work)));
            // Quarters of a page, on both sides of the border of a 256 MiB block.
            let pool = &pools[random(2)];
            let (at, len) = (
                VA - 32 * PAGE + random(256) * PAGE / 4,
                (1 + random(24)) * PAGE / 4,
            );
            match random(4) {
                0 => host.memory.unmapped(at, len),
                1 => host.pool_chunks.note_touched(
                    pool.id,
                    pool.len,
                    random(pool.len),
                    random(6 * PAGE),
                ),
                _ => host.memory.mapped(
                    at,
                    len,
                    pool,
                    random((pool.len - len) / (PAGE / 4)) * PAGE / 4,
                ),
            }
            let table = host.memory_table(&heap).unwrap();
            let mut whole = Vec::new();
            host.pool_chunks.with_pieces(|pieces| {
                let (maps, p) = (host.memory.mappings_addr().1, pieces.unwrap());
                let pairs = &mut host.contract.borrow_mut().pairs;
                addr::build_fast_chunked_into(
                    &maps,
                    pairs,
                    heap.count as u32,
                    &mut whole,
                    p.bytes,
                    p.named,
                    p.pools,
                );
            });
            // SAFETY: the buffer holds that many words, and nobody writes them meanwhile.
            let words = unsafe {
                std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4)
            };
            assert_eq!(
                addr::pages_that_differ(words, &whole).next(),
                None,
                "step {step}"
            );
            let shows = (0..64)
                .filter(|n| addr::lookup(words, (VA - 32 * PAGE + n * PAGE) as u64).is_some());
            most = most.max(shows.count());
            made.push(host.backend.host_buffers.get());
        }
        assert!(most > 30, "{most}");
        assert!(
            made.chunks(100).all(|tables| tables[99] <= tables[0] + 1),
            "{made:?}"
        );
        assert!(
            made[2999] - made[0] < 6,
            "idle tables are written again: {}",
            made[2999] - made[0]
        );
    }

    /// Work under way keeps seeing nothing in a piece that is named meanwhile, and a turn without the switch leaves nothing
    /// of its own.
    #[test]
    fn a_piece_named_later_goes_into_another_table_and_turns_may_change() {
        let mut host = host(PrepMode::On);
        host.pool_chunks.set_chunk_bytes_for_test(4 * PAGE as u64);
        let heap = host.host_heap().unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 64 * PAGE,
            memory_entry: None,
        };
        let first_page = |table: &Pages<Recording>| {
            // SAFETY: the buffer holds that many words, and nobody writes them meanwhile.
            let words = unsafe {
                std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4)
            };
            addr::lookup(words, VA as u64).map(|(pair, at)| (pair, at / PAGE as u32))
        };
        let map = |to: usize| host.memory.mapped(VA, PAGE, &pool, to * PAGE);
        let name = |to: usize| {
            host.pool_chunks
                .note_touched(pool.id, pool.len, to * PAGE, 1)
        };
        let work = |next, first| host.backend.work.set(Some((next, first)));

        work(1, 0);
        map(1);
        // The page after it shows already: naming its piece changes one entry and no more.
        name(20);
        host.memory.mapped(VA + PAGE, PAGE, &pool, 20 * PAGE);
        let table = host.memory_table(&heap).unwrap();
        assert_eq!(first_page(&table), None);
        // The piece has its view already, as from an address in root arguments, and work that reads the table is under way.
        let key = addr::PairKey {
            pool: pool.id,
            base: pool.base,
            chunk: 0,
            len: pool.len as u64,
        };
        host.contract.borrow_mut().pairs.pair(key).unwrap();
        work(2, 0);
        name(1);
        let named = host.memory_table(&heap).unwrap();
        assert_eq!(first_page(&table), None);
        let was = first_page(&named);
        assert_eq!(was.unwrap().1, 1);

        host.table_pages = PrepMode::Off;
        host.memory.mapped(VA, PAGE, &pool, 2 * PAGE);
        assert_eq!(first_page(&host.memory_table(&heap).unwrap()).unwrap().1, 2);
        host.table_pages = PrepMode::On;
        host.memory.mapped(VA, PAGE, &pool, PAGE);
        assert_eq!(first_page(&host.memory_table(&heap).unwrap()), was);
    }

    /// `BAREMETAL_POOL_CHUNKS=4` at its real size: a named page shows at each address the title gives it, with the rest of its
    /// 2 MiB and no more; what is named later shows from the next table on.
    #[test]
    fn a_piece_of_two_mib_shows_at_all_its_addresses_and_the_next_one_only_once_named() {
        const PIECE: usize = 2 << 20;
        assert_eq!(addr::piece_bytes(Some("4")), PIECE as u64);
        assert_eq!(addr::pairs_for(PIECE as u64), addr::SMALL_PAIRS);
        let mut host = host(PrepMode::On);
        host.pool_chunks.set_chunk_bytes_for_test(PIECE as u64);
        let heap = host.host_heap().unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 2 * PIECE + PAGE,
            memory_entry: None,
        };
        let again = VA + (64 << 20);
        host.memory.mapped(VA, pool.len, &pool, 0);
        host.memory.mapped(again, PIECE, &pool, PIECE);
        let shown = |table: &Pages<Recording>, at: usize| {
            // SAFETY: the buffer holds that many words, and nobody writes them meanwhile.
            let words = unsafe {
                std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4)
            };
            addr::lookup(words, at as u64).is_some()
        };
        let pages = |table: &Pages<Recording>, at: usize| {
            (0..=2 * PIECE / PAGE)
                .filter(|n| shown(table, at + n * PAGE))
                .collect::<Vec<_>>()
        };
        let of = PIECE / PAGE;

        // The last page of the second piece, named by one address of two.
        host.note_guest_ranges(std::iter::once(((VA + 2 * PIECE - 1) as u64, 1)));
        let table = host.memory_table(&heap).unwrap();
        assert_eq!(pages(&table, VA), (of..2 * of).collect::<Vec<_>>());
        assert_eq!(pages(&table, again), (0..of).collect::<Vec<_>>());

        // Under way while a range over the border to the odd page at the end is named: that work sees nothing new.
        host.backend.work.set(Some((2, 0)));
        host.note_guest_ranges(std::iter::once(((VA + 2 * PIECE - 1) as u64, 2)));
        let next = host.memory_table(&heap).unwrap();
        assert_eq!(pages(&table, VA).len(), of);
        assert_eq!(pages(&next, VA), (of..=2 * of).collect::<Vec<_>>());
    }

    /// In an A/B schedule the turns without the switch cost what a run without it does.
    #[test]
    fn a_turn_without_the_switch_lets_go_of_the_tables_beyond_its_own() {
        let mut host = host(PrepMode::On);
        let heap = host.host_heap().unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 64 * PAGE,
            memory_entry: None,
        };
        // The page shows other memory each time, and the work that reads the old tables goes on.
        let change = |host: &NativeHost<Recording>, n: usize| {
            host.backend.work.set(Some((n as u64 + 1, 0)));
            host.memory.mapped(VA, PAGE, &pool, n * PAGE);
            host.memory_table(&heap).unwrap();
            heap.page_table.borrow().ring.len()
        };
        assert_eq!((0..20).map(|n| change(&host, n)).last(), Some(20));
        host.table_pages = PrepMode::Off;
        assert_eq!((20..24).map(|n| change(&host, n)).last(), Some(10));
    }

    #[test]
    fn without_the_switch_each_change_goes_into_another_table() {
        let host = host(PrepMode::Off);
        let heap = host.host_heap().unwrap();
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 64 * PAGE,
            memory_entry: None,
        };
        host.backend.work.set(Some((1, 0)));
        host.memory.mapped(VA, PAGE, &pool, 0);
        let first = host.memory_table(&heap).unwrap();
        host.memory.mapped(VA + PAGE, PAGE, &pool, PAGE);
        let second = host.memory_table(&heap).unwrap();
        assert!(!Rc::ptr_eq(&first, &second));
        assert_eq!(shown(&host, &first)[..2], [Some(0), None]);
        assert_eq!(shown(&host, &second)[..2], [Some(0), Some(1)]);
    }
}

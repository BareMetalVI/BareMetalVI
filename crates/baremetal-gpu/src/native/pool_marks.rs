//! With `BAREMETAL_TRACE_POOL_PAGES` and `BAREMETAL_POOL_CHUNKS`: which 64 KiB pages of the title's pools work has
//! named, when last and for what, so that the count of the pools (`xmem_physical::pool_census`) can say what of the
//! pieces Metal holds is in use, and what smaller pieces would hold.

use super::host::{DescriptorBackend, NativeHost};
use super::memory::own_range::is_own;
use baremetal_core::fast_hash::HashMap as CacheMap;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

const PAGE: usize = 1 << 16;
/// Pages kept together.
const BLOCK: usize = 128;

/// Named to unpack a texture.
pub const TEXTURE: u32 = 1;
/// Named by a view, a root address itself, a vertex or an index buffer.
pub const VIEW: u32 = 2;
/// An entry of a heap shows it, at the last report of `BAREMETAL_TRACE_MEMORY`.
pub const ENTRY: u32 = 4;
/// Held by a buffer of its own over scattered pages, at that report.
pub const SPAN: u32 = 8;
/// Named as part of the title's buffer that holds a root address, as far as that goes.
pub const ROOT: u32 = 16;
/// Any of those that name.
pub const NAMED: u32 = TEXTURE | VIEW | ROOT;
const KINDS: u32 = 5;

type Block = Arc<[AtomicU32; BLOCK]>;

/// By pool and block of pages; each page the picture it was last named in, above its kinds.
static MARKS: Mutex<BTreeMap<(usize, usize), Block>> = Mutex::new(BTreeMap::new());

static REPORT: AtomicU32 = AtomicU32::new(0);

/// Ask the host to drain its root counts at the next read, even without TRACE_MEMORY.
pub fn begin_report() {
    REPORT.fetch_add(1, Relaxed);
}

pub(super) fn picture() -> u32 {
    #[cfg(target_os = "macos")]
    return super::glue::presents() as u32;
    #[cfg(not(target_os = "macos"))]
    0
}

/// The kinds of page `page` of pool `pool`, and for how many pictures nobody has named it.
pub fn of_pool(pool: usize, pages: usize) -> Vec<(u32, u32)> {
    let now = picture();
    let marks = MARKS.lock().unwrap_or_else(|e| e.into_inner());
    let mut of = vec![(0, u32::MAX); pages];
    for (&(_, block), marks) in marks.range((pool, 0)..=(pool, usize::MAX)) {
        for (of, mark) in of.iter_mut().skip(block * BLOCK).zip(marks.iter()) {
            let mark = mark.load(Relaxed);
            if mark != 0 {
                *of = (mark & ((1 << KINDS) - 1), now.saturating_sub(mark >> KINDS));
            }
        }
    }
    of
}

/// The host's side: it alone writes.
pub(super) struct Marks {
    blocks: RefCell<CacheMap<(usize, usize), Block>>,
    /// What names pages now.
    pub(super) kind: Cell<u32>,
    /// The program and root parameter whose arguments are being made.
    reader: RefCell<(std::rc::Rc<str>, u8)>,
    /// Root addresses in no buffer of the title's since the last report.
    unknown: RefCell<BTreeMap<Readers, Unknown>>,
    report: Cell<u32>,
}

/// Kind of program, root parameter, pool, and whether the memory around the address is a stretch
/// ([`super::memory::PoolTable::stretch`]).
type Readers = (String, u8, usize, bool);

#[derive(Default)]
struct Unknown {
    reads: u64,
    addresses: BTreeSet<u64>,
    /// The stretches by start: length, and the most pieces of one that nobody had named when it was looked at.
    stretches: BTreeMap<u64, (u64, usize)>,
    /// All those pieces.
    unnamed: BTreeSet<(usize, u64)>,
    program: String,
}

impl Marks {
    pub(super) fn from_env() -> Option<Self> {
        baremetal_core::switches::TRACE_POOL_PAGES
            .var()
            .ok()
            .map(|_| Self::new())
    }

    fn new() -> Self {
        Self {
            blocks: RefCell::default(),
            kind: Cell::new(VIEW),
            unknown: RefCell::default(),
            reader: RefCell::new(("".into(), 0)),
            report: Cell::new(REPORT.load(Relaxed)),
        }
    }

    pub(super) fn release_pool(&self, pool: usize) {
        let mut marks = MARKS.lock().unwrap_or_else(|e| e.into_inner());
        self.blocks.borrow_mut().retain(|key, _| {
            if key.0 != pool {
                return true;
            }
            marks.remove(key);
            false
        });
        drop(marks);
        self.unknown.borrow_mut().retain(|key, _| key.2 != pool);
    }

    fn each(&self, pool: usize, at: usize, len: usize, set: impl Fn(&AtomicU32)) {
        let mut blocks = self.blocks.borrow_mut();
        let (mut page, end) = (at / PAGE, at.saturating_add(len.max(1)).div_ceil(PAGE));
        while page < end {
            let of = page / BLOCK;
            let block = blocks.entry((pool, of)).or_insert_with(|| {
                let block: Block = Arc::new([const { AtomicU32::new(0) }; BLOCK]);
                MARKS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert((pool, of), block.clone());
                block
            });
            let last = end.min((of + 1) * BLOCK);
            block[page - of * BLOCK..last - of * BLOCK]
                .iter()
                .for_each(&set);
            page = last;
        }
    }

    /// Work names `len` bytes at `at` of pool `pool`.
    pub(super) fn named(&self, pool: usize, at: usize, len: usize) {
        if is_own(pool) {
            return; // Its pages are marked as held at each report.
        }
        let mark = picture() << KINDS | self.kind.get();
        let kinds = (1 << KINDS) - 1;
        self.each(pool, at, len, |m| {
            m.store(m.load(Relaxed) & kinds | mark, Relaxed)
        });
    }

    pub(super) fn reads_root(&self, program: &std::rc::Rc<str>, slot: u8) {
        *self.reader.borrow_mut() = (program.clone(), slot);
    }

    /// A root address in no buffer of the title's. `unnamed`: the pieces of `stretch` without a name, where they were looked up.
    pub(super) fn unknown_root(
        &self,
        pool: usize,
        a: u64,
        stretch: Option<&std::ops::Range<u64>>,
        unnamed: Vec<(usize, u64)>,
    ) {
        let report = REPORT.load(Relaxed);
        if self.report.replace(report) != report {
            self.unknown_roots()
                .iter()
                .for_each(|line| tracing::info!("{line}"));
        }
        let (program, slot) = &*self.reader.borrow();
        let kind = program.split(' ').next().unwrap_or_default().to_string();
        let mut unknown = self.unknown.borrow_mut();
        let of = unknown
            .entry((kind, *slot, pool, stretch.is_some()))
            .or_default();
        of.reads += 1;
        of.addresses.insert(a);
        if let Some(s) = stretch {
            let seen = of.stretches.entry(s.start).or_default();
            *seen = (s.end - s.start, seen.1.max(unnamed.len()));
        }
        if !unnamed.is_empty() || of.program.is_empty() {
            of.program = program.to_string();
        }
        of.unnamed.extend(unnamed);
    }

    /// The ten groups of [`Self::unknown_root`] with the most reads, and a new count.
    fn unknown_roots(&self) -> Vec<String> {
        let mut groups: Vec<_> = std::mem::take(&mut *self.unknown.borrow_mut())
            .into_iter()
            .collect();
        groups.sort_by_key(|g| std::cmp::Reverse(g.1.reads));
        let line = |((kind, slot, pool, _), of): (Readers, Unknown)| {
            let (low, high) = (
                of.addresses.first().unwrap_or(&0),
                of.addresses.last().unwrap_or(&0),
            );
            let longest = of.stretches.values().map(|s| s.0).max().unwrap_or(0) >> 10;
            let short = of.stretches.values().filter(|s| s.1 > 0).count();
            format!(
                "pool census: roots in no buffer: {kind} root {slot} pool {pool}: {} reads of {} addresses, {low:#x} to {high:#x}, in {} stretches (longest {longest} KiB), {short} of them with {} pieces that nobody had named; {}",
                of.reads,
                of.addresses.len(),
                of.stretches.len(),
                of.unnamed.len(),
                of.program
            )
        };
        groups.into_iter().take(10).map(line).collect()
    }

    fn holds(&self, pool: usize, at: usize, len: usize, kind: u32) {
        self.each(pool, at, len, |m| _ = m.fetch_or(kind, Relaxed));
    }

    fn forget_held(&self) {
        for block in self.blocks.borrow().values() {
            block
                .iter()
                .for_each(|m| _ = m.fetch_and(!(ENTRY | SPAN), Relaxed));
        }
    }
}

/// How many bytes `ranges` cover, each once.
fn covered(mut ranges: Vec<(usize, usize)>) -> usize {
    ranges.sort_unstable();
    let mut end = 0;
    ranges
        .into_iter()
        .map(|(a, b)| {
            let new = b.saturating_sub(a.max(end));
            end = end.max(b);
            new
        })
        .sum()
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// What `name` names is marked as `kind`.
    pub(super) fn named_as<T>(&self, kind: u32, name: impl FnOnce() -> T) -> T {
        let set = |k| {
            if let Some(marks) = &self.pool_chunks.marks {
                marks.kind.set(k)
            }
        };
        set(kind);
        let done = name();
        set(VIEW);
        done
    }

    /// The title memory that Metal's buffers hold, each page once however many of them show it: the pieces, the ranges
    /// with a pool of their own and `under`, what the span buffers show (as addresses in the pools' own mappings).
    /// Marks what heap entries show and what is held outside the pieces.
    pub(super) fn title_memory_held(&self, under: &[(usize, usize)]) -> usize {
        let (_, maps) = self.mapping_list();
        let pools: BTreeMap<usize, (usize, usize)> = maps
            .iter()
            .filter(|m| !is_own(m.pool))
            .map(|m| (m.base, (m.pool, m.pool_len as usize)))
            .collect();
        let bases: CacheMap<usize, usize> = pools
            .iter()
            .map(|(&base, &(pool, _))| (pool, base))
            .collect();
        let own = self.memory.own_moves();
        let own = own.iter().filter_map(|v| {
            bases
                .get(&v.from.0)
                .map(|base| (base + v.from.1, base + v.from.1 + v.len))
        });
        let mut held: Vec<_> = own.chain(under.iter().copied()).collect();
        if let Some(marks) = &self.pool_chunks.marks {
            marks.forget_held();
            marks
                .unknown_roots()
                .iter()
                .for_each(|line| tracing::info!("{line}"));
            for &(a, b) in &held {
                if let Some((base, &(pool, len))) = pools.range(..=a).next_back()
                    && a - base < len
                {
                    marks.holds(pool, a - base, b - a, SPAN);
                }
            }
            for heap in self.heaps.borrow().iter() {
                for &(at, len, _) in heap.title_views.borrow().values() {
                    for (pool, at, len) in self.memory.pool_ranges(at, len) {
                        if !is_own(pool) {
                            marks.holds(pool, at as usize, len as usize, ENTRY);
                        }
                    }
                }
            }
        }
        if let Some(pieces) = self.pool_chunks.borrow_buffers() {
            held.extend(pieces.keys().filter_map(|&(pool, start, len)| {
                bases
                    .get(&pool)
                    .map(|base| (base + start, base + start + len))
            }));
        }
        covered(held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_of_unknown_roots_names_the_largest_groups_first() {
        let marks = Marks::new();
        for slot in 0..12 {
            marks.reads_root(&"mesh ab".into(), slot);
            for a in 0..=u64::from(slot) {
                marks.unknown_root(
                    3,
                    0x1000 + a,
                    Some(&(0x1000..0x5000)),
                    if a == 0 {
                        vec![(3, 7), (3, 8)]
                    } else {
                        Vec::new()
                    },
                );
            }
        }
        let lines = marks.unknown_roots();
        assert_eq!(lines.len(), 10);
        assert_eq!(
            lines[0],
            "pool census: roots in no buffer: mesh root 11 pool 3: 12 reads of 12 addresses, 0x1000 to 0x100b, in 1 stretches (longest 16 KiB), 1 of them with 2 pieces that nobody had named; mesh ab"
        );
        assert!(marks.unknown_roots().is_empty());
    }

    #[test]
    fn a_census_starts_a_new_root_count_without_a_memory_trace() {
        let marks = Marks::new();
        marks.unknown_root(3, 0x1000, None, Vec::new());
        begin_report();
        marks.unknown_root(3, 0x2000, None, Vec::new());
        assert!(marks.unknown_roots()[0].contains("1 reads of 1 addresses, 0x2000"));
    }

    #[test]
    fn a_page_keeps_who_named_it_and_what_holds_it_is_new_at_each_report() {
        let (marks, pool) = (Marks::new(), usize::MAX >> 20);
        marks.named(pool, 126 * PAGE + 5, 3 * PAGE); // Over the border of two blocks, and into a fourth page.
        marks.kind.set(TEXTURE);
        marks.named(pool, 127 * PAGE, 0);
        marks.holds(pool, 0, PAGE, SPAN);
        let kinds = || {
            of_pool(pool, 131)
                .into_iter()
                .map(|p| p.0)
                .enumerate()
                .filter(|p| p.1 != 0)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            kinds(),
            [
                (0, SPAN),
                (126, VIEW),
                (127, VIEW | TEXTURE),
                (128, VIEW),
                (129, VIEW)
            ]
        );
        marks.forget_held();
        assert_eq!(kinds().len(), 4);
        marks.release_pool(pool);
        assert!(marks.blocks.borrow().is_empty());
        assert!(kinds().is_empty());
        assert!(of_pool(pool + 1, 4).iter().all(|&p| p == (0, u32::MAX)));
        marks.named(is_own_id(), 0, PAGE);
        assert!(of_pool(is_own_id(), 1)[0].0 == 0);
    }

    fn is_own_id() -> usize {
        super::super::memory::own_range::next_id()
    }

    #[test]
    fn a_page_in_two_buffers_counts_once() {
        assert_eq!(covered(vec![(10, 20), (0, 5), (12, 15), (18, 30)]), 25);
    }
}

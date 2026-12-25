//! `BAREMETAL_TOLD_SLOTS`: the title's own descriptor stores tell the host which slots of its view heap they wrote.
//!
//! The title takes each draw's and dispatch's descriptor tables from the memory of its placed shader-visible view heap
//! and fills them with plain stores no device call reports, so every submission reads the slots of every bound table
//! again. Here the writers mark the slot after the store: the lifted code (`told_store` in `baremetal-recomp`), our
//! `memcpy` and `memmove`, and the device's own view calls. [`Checked`] remembers, across submissions, which slots a
//! scan has settled; `CleanTables` leaves those out until a mark, or a change they depend on, takes them back.
//!
//! The two maps (a byte a slot, a byte for 128 slots), the order marks are written and taken in, and the rule that a
//! copy marks a slot only when it leaves a view record there are ported from WinMac (sahib453/WinMac,
//! GPL-3.0-or-later), crates/winmac-gpu/src/descriptor/reports.rs. A slot overwritten with anything else is not told:
//! its entry keeps the view it had, which no table names any more.
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use baremetal_backend::guest_descriptor::VIEW_TAG;

use super::command_verify::PrepMode;

const SLOT: u64 = 32;
const CHUNK: usize = 128;

/// What marked a slot: the lifted code's stores write 1 (`TOLD_C`), the title's copies and our device calls these.
const COPY: u8 = 2;
const DEVICE: u8 = 3;

/// `RtTold` of the lifted code (`TOLD_C` in `baremetal-recomp`'s lift.rs).
#[repr(C)]
#[derive(Default)]
pub struct Cells {
    start: AtomicU64,
    /// The heap's bytes; 0 marks nothing. Written last.
    len: AtomicU64,
    slots: AtomicPtr<AtomicU8>,
    chunks: AtomicPtr<AtomicU8>,
}

/// The lifted title's cells, set only with the switch on: null marks nothing here.
static CELLS: AtomicPtr<Cells> = AtomicPtr::new(std::ptr::null_mut());

/// Whether the title's `memcpy` and `memmove` must be ours, to tell the view records they copy: it ships its own
/// `vcruntime140.dll`, whose lifted copies tell nothing.
pub fn wants_copies() -> bool {
    mode() != PrepMode::Off
}

pub(super) fn mode() -> PrepMode {
    static MODE: std::sync::OnceLock<PrepMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| PrepMode::read(&baremetal_core::switches::TOLD_SLOTS))
}

/// Gives the host the lifted title's cells (`None`: a lift without the marks). Does nothing with the switch off.
///
/// # Safety
/// `cells` is an `RtTold` that lives as long as the process.
pub unsafe fn install(cells: Option<*mut std::ffi::c_void>) {
    if mode() == PrepMode::Off {
        return;
    }
    match cells {
        Some(cells) => CELLS.store(cells.cast(), Release),
        None => tracing::warn!("BAREMETAL_TOLD_SLOTS: this lift does not tell its descriptor stores (lift it again); every table is scanned"),
    }
}

fn cells() -> Option<&'static Cells> {
    // SAFETY: null, or what `install` was given, which lives as long as the process.
    unsafe { CELLS.load(Acquire).as_ref() }
}

/// A placed shader-visible view heap was made: the first one is the heap whose slots are told.
/// shortcut: one heap a process, and none after it is released; adopt again if a title makes a second.
pub(crate) fn heap_made(start: u64, count: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if let Some(cells) = cells()
        && start.is_multiple_of(SLOT)
    {
        ONCE.call_once(|| {
            cells.adopt(start, count);
            tracing::info!(count, "BAREMETAL_TOLD_SLOTS: the title's descriptor stores tell the slots they write");
        });
    }
}

pub(crate) fn heap_released(start: u64) {
    if let Some(cells) = cells()
        && cells.start.load(Relaxed) == start
    {
        cells.len.store(0, Release);
    }
}

/// The title copied `len` bytes to `at`.
#[inline]
pub fn copied(at: u64, len: usize) {
    if let Some(cells) = cells() {
        cells.wrote(at, len, COPY);
    }
}

/// A device call of ours wrote the `len` bytes at `at`.
#[inline]
pub(crate) fn recorded(at: u64, len: usize) {
    if let Some(cells) = cells() {
        cells.wrote(at, len, DEVICE);
    }
}

impl Cells {
    fn adopt(&self, start: u64, count: usize) {
        // Leaked: a title thread may be about to mark for as long as the process lives.
        let map = |n: usize| Box::leak((0..n).map(|_| AtomicU8::new(0)).collect::<Box<[_]>>()).as_mut_ptr();
        self.slots.store(map(count), Relaxed);
        self.chunks.store(map(count.div_ceil(CHUNK)), Relaxed);
        self.start.store(start, Relaxed);
        self.len.store(count as u64 * SLOT, Release);
    }

    /// The heap (start, slots) and its two maps, once one is adopted.
    fn maps(&self) -> Option<(u64, &[AtomicU8], &[AtomicU8])> {
        let count = (self.len.load(Acquire) / SLOT) as usize;
        if count == 0 {
            return None;
        }
        // SAFETY: `adopt` published `len` after maps of exactly these lengths, which are never freed.
        unsafe {
            Some((
                self.start.load(Relaxed),
                std::slice::from_raw_parts(self.slots.load(Relaxed), count),
                std::slice::from_raw_parts(self.chunks.load(Relaxed), count.div_ceil(CHUNK)),
            ))
        }
    }

    fn wrote(&self, at: u64, len: usize, by: u8) {
        let Some((start, slots, chunks)) = self.maps() else { return };
        let end = at.saturating_add(len as u64).min(start + slots.len() as u64 * SLOT);
        if at >= end || end <= start {
            return;
        }
        for i in (at.max(start) - start) / SLOT..(end - start).div_ceil(SLOT) {
            // SAFETY: a slot of the title's live heap, part of which was just written.
            if unsafe { ((start + i * SLOT) as *const u32).read_volatile() } == VIEW_TAG {
                slots[i as usize].store(by, Release);
                chunks[i as usize / CHUNK].store(1, Release);
            }
        }
    }

    /// Takes every mark, giving each slot and what marked it to `f`. The chunk's byte goes first, so a mark made meanwhile either shows
    /// in the slots read next or leaves its chunk marked for the next taking.
    fn take(&self, mut f: impl FnMut(usize, u8)) {
        let Some((_, slots, chunks)) = self.maps() else { return };
        for (c, chunk) in chunks.iter().enumerate() {
            if chunk.load(Relaxed) == 0 || chunk.swap(0, Acquire) == 0 {
                continue;
            }
            for (i, slot) in slots.iter().enumerate().skip(c * CHUNK).take(CHUNK) {
                if slot.load(Relaxed) != 0 {
                    match slot.swap(0, Acquire) {
                        0 => {}
                        by => f(i, by),
                    }
                }
            }
        }
    }
}

/// Whether slot `index` holds a mark not taken yet.
pub(super) fn marked(index: usize) -> bool {
    cells().and_then(Cells::maps).is_some_and(|(_, slots, _)| slots.get(index).is_some_and(|s| s.load(Acquire) != 0))
}

/// What one taking of the marks found.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Taken {
    pub slots: u64,
    /// Of them, told by the title's copies.
    pub copied: u64,
    /// Told with the record their entry already shows: left settled.
    pub kept: u64,
    /// Told over a changed record no table was scanned for: a mirror made when it was told would have been wasted.
    pub unread: u64,
}

/// The slots of the told heap a scan has settled: scanned again now, today's path would find nothing to do.
pub(super) struct Checked<D> {
    pub start: u64,
    /// `verify`: the tables are scanned as without the switch, and only compared with this.
    pub verify: bool,
    /// Settled whatever is mapped or registered since: no view record there, or an entry the host follows itself.
    keep: Vec<u64>,
    /// Settled under `dependencies` only; `words` bounds the words of it that may be set.
    under: Vec<u64>,
    words: std::ops::Range<usize>,
    dependencies: Option<D>,
    /// Told with a record its entry does not show, and in no table scanned since.
    unread: Vec<u64>,
    /// `verify`: each settled slot's bytes when it was settled or last looked at, and what marked it last (0: nothing).
    pub seen: Vec<[u8; 32]>,
    pub by: Vec<u8>,
}

impl<D: PartialEq + Copy> Checked<D> {
    /// `kept` while its heap is the adopted one, else a new one for the heap that is, if any: slots of a heap that is
    /// no longer told must not stay settled.
    pub fn of_adopted(kept: Option<Self>) -> Option<Self> {
        let (start, slots, _) = cells()?.maps()?;
        kept.or_else(|| Some(Self::new(start, slots.len(), mode() == PrepMode::Verify)))
    }

    pub(super) fn new(start: u64, count: usize, verify: bool) -> Self {
        let words = count.div_ceil(64);
        Self {
            start,
            verify,
            keep: vec![0; words],
            under: vec![0; words],
            words: 0..0,
            dependencies: None,
            unread: vec![0; words],
            seen: vec![[0; 32]; if verify { count } else { 0 }],
            by: vec![0; if verify { count } else { 0 }],
        }
    }

    /// Takes the marks made since the last time. Their slots are read again, but for a settled one that still holds
    /// what its entry shows (`same`).
    pub fn take(&mut self, mut same: impl FnMut(usize) -> bool) -> Taken {
        let mut n = Taken::default();
        if let Some(cells) = cells() {
            cells.take(|i, by| {
                n.slots += 1;
                n.copied += u64::from(by == COPY);
                if self.verify {
                    self.by[i] = by;
                }
                self.tell(i, same(i), &mut n);
            });
        }
        n
    }

    pub(super) fn tell(&mut self, i: usize, same: bool, n: &mut Taken) {
        if same && self.settled(i) {
            n.kept += 1;
            return;
        }
        self.clear(i, i + 1);
        let (word, bit) = (&mut self.unread[i >> 6], 1 << (i & 63));
        n.unread += u64::from(*word & bit != 0);
        *word = if same { *word & !bit } else { *word | bit };
    }

    pub fn clear(&mut self, first: usize, end: usize) {
        let end = end.min(self.keep.len() * 64);
        let mut i = first;
        while i < end {
            let next = ((i | 63) + 1).min(end);
            let mask = !(u64::MAX >> (64 - (next - i)) << (i & 63));
            self.keep[i >> 6] &= mask;
            self.under[i >> 6] &= mask;
            i = next;
        }
    }

    /// Drops what was settled under other dependencies. Returns whether there was any.
    pub fn depend(&mut self, dependencies: D) -> bool {
        if self.dependencies == Some(dependencies) {
            return false;
        }
        self.dependencies = Some(dependencies);
        let words = std::mem::take(&mut self.words);
        self.under[words.clone()].fill(0);
        !words.is_empty()
    }

    pub fn settled(&self, index: usize) -> bool {
        self.known(index) & 1 != 0
    }

    /// The settled bits from `index` to the end of its word.
    fn known(&self, index: usize) -> u64 {
        self.keep.get(index >> 6).map_or(0, |k| (k | self.under[index >> 6]) >> (index & 63))
    }

    /// The runs of `first..end` not settled, in order.
    pub fn gaps(&self, first: usize, end: usize, gaps: &mut Vec<(usize, usize)>) {
        let mut i = first;
        while i < end {
            let open = !self.known(i) & (u64::MAX >> (i & 63));
            if open == 0 {
                i = (i | 63) + 1;
                continue;
            }
            i += open.trailing_zeros() as usize;
            let from = i;
            while i < end {
                match self.known(i) {
                    0 => i = (i | 63) + 1,
                    known => {
                        i += known.trailing_zeros() as usize;
                        break;
                    }
                }
            }
            if from < end {
                gaps.push((from, i.min(end)));
            }
        }
    }

    /// A scan of `first..end` under `dependencies` left nothing to do. `keeps` says which slots stay settled when the
    /// dependencies change.
    pub fn settle(&mut self, first: usize, end: usize, dependencies: D, mut keeps: impl FnMut(usize) -> bool) {
        if self.dependencies != Some(dependencies) {
            return;
        }
        for i in first..end.min(self.keep.len() * 64) {
            if self.settled(i) {
                continue;
            }
            let (word, bit) = (i >> 6, 1 << (i & 63));
            self.unread[word] &= !bit;
            if keeps(i) {
                self.keep[word] |= bit;
            } else {
                self.under[word] |= bit;
                self.words = if self.words.is_empty() { word..word + 1 } else { self.words.start.min(word)..self.words.end.max(word + 1) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_mark_the_view_records_they_leave_and_are_taken_once() {
        const COUNT: usize = 300;
        #[repr(align(32))]
        struct Heap([[u32; 8]; COUNT]);
        let mut heap = Box::new(Heap([[0; 8]; COUNT]));
        let start = heap.0.as_ptr() as u64;
        let cells = Cells::default();
        let taken = |cells: &Cells| {
            let mut t = Vec::new();
            cells.take(|i, by| t.push((i, by)));
            t
        };
        cells.wrote(start, 64, COPY);
        assert!(taken(&cells).is_empty(), "no heap yet");
        cells.adopt(start, COUNT);
        for i in [2, 3, 127, 128, 299] {
            heap.0[i][0] = VIEW_TAG;
        }
        cells.wrote(start + 32, 3 * 32, COPY);
        assert_eq!(taken(&cells), [(2, COPY), (3, COPY)], "slot 1 holds no view");
        assert!(taken(&cells).is_empty());
        // Part of a slot, across a chunk, and past both ends of the heap.
        cells.wrote(start + 127 * 32 + 16, 32, DEVICE);
        assert_eq!(taken(&cells), [(127, DEVICE), (128, DEVICE)]);
        cells.wrote(start - 64, 64, COPY);
        cells.wrote(start + COUNT as u64 * 32, 64, COPY);
        assert!(taken(&cells).is_empty());
        cells.wrote(start - 64, (COUNT + 4) * 32, COPY);
        assert_eq!(taken(&cells), [2, 3, 127, 128, 299].map(|i| (i, COPY)));
    }

    #[test]
    fn settled_slots_are_left_out_until_told_or_a_dependency_changes() {
        let mut c = Checked::<u32>::new(0, 256, false);
        let gaps = |c: &Checked<u32>, a, b| {
            let mut g = Vec::new();
            c.gaps(a, b, &mut g);
            g
        };
        assert_eq!(gaps(&c, 10, 200), [(10, 200)]);
        c.settle(10, 200, 1, |_| true);
        assert_eq!(gaps(&c, 10, 200), [(10, 200)], "nothing is settled under dependencies not asked about");
        assert!(!c.depend(1));
        // The even slots keep.
        c.settle(10, 200, 1, |i| i % 2 == 0);
        assert!(gaps(&c, 10, 200).is_empty());
        assert_eq!(gaps(&c, 0, 256), [(0, 10), (200, 256)]);
        c.clear(63, 65);
        c.clear(130, 131);
        assert_eq!(gaps(&c, 10, 200), [(63, 65), (130, 131)]);
        assert!(c.depend(2));
        assert_eq!(gaps(&c, 10, 15), [(11, 12), (13, 14)]);
        c.settle(10, 200, 2, |_| false);
        assert!(gaps(&c, 10, 200).is_empty());
        let mut n = Taken::default();
        c.tell(20, true, &mut n);
        assert!(gaps(&c, 10, 200).is_empty(), "told what it shows");
        c.tell(20, false, &mut n);
        c.tell(20, false, &mut n);
        assert_eq!(gaps(&c, 10, 200), [(20, 21)]);
        assert_eq!((n.kept, n.unread), (1, 1));
        c.settle(20, 21, 2, |_| false);
        c.tell(20, false, &mut n);
        c.tell(20, true, &mut n);
        assert_eq!(gaps(&c, 10, 200), [(20, 21)], "not settled: read whatever it holds");
        assert_eq!((n.kept, n.unread), (1, 2), "the scan read the one before");
        c.clear(0, usize::MAX);
        assert_eq!(gaps(&c, 0, 300), [(0, 300)], "past the heap nothing is settled");
    }
}

//! `BAREMETAL_SLOT_RUNS`: every view slot the tables of a submission reach, read once.
//!
//! The title's view heap is a ring: nearly every slot is new at each submission, and each of some 23,000 tables a frame
//! read its own part of it, stamping each slot for a next look that rarely came. Here a submission's tables are gathered
//! first and their slots read in merged runs. A plain buffer slot becomes its heap entry from its 32 bytes and one word
//! about the title page it starts in ([`PageWords`]). It is written whenever it is read, so nothing has to say whether it
//! is current: kept of it are a bit ([`NativeHeap::pure`]) and its title range, for remaps. With `2` the same goes for a
//! slot whose view the mirror cache has ([`LightViews`]) and for one without a view, whose entry is cleared. Every other
//! changed slot goes through the code a table's scan uses. So does a buffer of small strides, for the GPU to translate: with
//! `2` only if a shader reads a typed buffer there.
use super::guest_check::GuestCheck;
use super::guest_descriptors::is_typed_candidate_v;
use super::light_views::Long;
use super::quick_run::{TypedPromote, TypedReads};
use super::*;
use baremetal_backend::guest_descriptor::{GuestCompactEntry, NULL_VSHARP, VIEW_TAG, slots_hold, valid_slot, vsharp_range};
use baremetal_shader::emit::FixedReads;
use std::cell::{Ref, RefMut};
use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

#[path = "cover_again.rs"]
mod cover_again;
#[path = "cover_hold.rs"]
mod cover_hold;
#[path = "draw_tables.rs"]
mod draw_tables;
#[path = "early_reuse.rs"]
mod early_reuse;
#[path = "keep_cover.rs"]
mod keep_cover;
#[path = "let_go_again.rs"]
mod let_go_again;
#[path = "slot_copies.rs"]
mod slot_copies;
#[path = "slot_plan.rs"]
pub(in crate::native) mod slot_plan;
#[path = "slot_rounds.rs"]
mod slot_rounds;
#[path = "slot_threads.rs"]
mod slot_threads;
#[path = "typed_once.rs"]
mod typed_once;
pub(super) use typed_once::TypedOnce;

/// The console's memory page.
const PAGE: u32 = 16;
/// The title pages a V# can start in: a pool view's address has 40 bits.
const PAGES: usize = 1 << (40 - PAGE);
/// The most pages a view may touch, as in [`NativeHost::try_write_direct_vsharp`].
const REACH: usize = 2048;
/// Metal buffers over pools start at 16 KiB pages and GPU addresses have 48 bits: the bits outside hold the reach.
const BASE: u64 = 0xffff_ffff_c000;
/// Looked up: no whole page of one pool mapping.
const NONE: u64 = 1 << 63;
/// Of this many commands one is timed, and charged as many times.
const TIMED: u32 = 7;

/// The switch, with what is kept between submissions.
pub(super) struct SlotRuns<F> {
    pub(super) mode: PrepMode,
    /// `BAREMETAL_SLOT_VIEWS`: slots without a view, those with a cached one and buffers of small strides too.
    light: bool,
    /// `BAREMETAL_SLOT_NAMED`: and buffers of pool memory that a record names.
    pub(super) named: bool,
    /// `verify`: today's scan makes the views again that outlived a change of the resources or stayed in a full cache.
    pub(super) anew: Cell<bool>,
    /// `BAREMETAL_SLOT_COPIES`, and the slots of its reads: the next one uses their memory.
    pub(super) copies: bool,
    copied: RefCell<Wanted>,
    /// `BAREMETAL_SLOT_THREADS`.
    threads: slot_threads::Threads,
    /// `BAREMETAL_SLOT_PIECES`: also where the title's pools are wrapped in pieces (`BAREMETAL_POOL_CHUNKS`).
    pub(super) pieces: bool,
    /// `BAREMETAL_KEEP_COVER`.
    pub(super) keep: bool,
    /// `BAREMETAL_KEEP_COVER_WIDE`.
    wide: PrepMode,
    /// `BAREMETAL_KEEP_COVER_LOCAL` at the start ([`Self::local`]).
    local: PrepMode,
    loss: Cell<Option<Metric>>,
    /// `BAREMETAL_COVER_AGAIN`.
    again: cover_again::Again,
    /// `BAREMETAL_COVER_HOLD`.
    pub(super) hold: cover_hold::Hold,
    reach: RefCell<keep_cover::Reach>,
    /// Whether this submission goes the new way.
    pub(super) on: Cell<bool>,
    pages: RefCell<PageWords>,
    /// The slots of this submission's tables, by heap. The next one uses their memory.
    wanted: RefCell<Vec<(*const (), Wanted)>>,
    commands: Cell<u32>,
    pub(super) differs: Cell<u64>,
    #[cfg(test)]
    last: RefCell<String>,
    raced: Cell<u64>,
    /// `verify`: slots the title wrote between the two scans, where these differ.
    rewritten: Cell<u64>,
    /// `verify`: slots that only today's scan makes texel buffers, after another one of the same view.
    others_texels: Cell<u64>,
    /// Runs before each of the two scans.
    #[cfg(test)]
    meanwhile: RefCell<Option<Box<dyn FnMut()>>>,
    /// `verify`: the slots of each heap as this submission read them, and which of them a command has reached.
    kept: RefCell<Vec<(*const (), SlotBytes, Vec<bool>)>>,
    /// `verify`: the slots the shaders of this submission say they read of each table.
    declared: RefCell<Vec<(*const (), Range<usize>)>>,
    early: RefCell<early_reuse::Early<F>>,
    traced: RefCell<draw_tables::Traced>,
    trace_word: Cell<usize>,
}

type SlotBytes = Vec<(usize, Option<GuestSlot>)>;

/// Slot `index` as `bytes` has it.
fn noted(bytes: &[(usize, Option<GuestSlot>)], index: usize) -> Option<&GuestSlot> {
    bytes[bytes.binary_search_by_key(&index, |slot| slot.0).ok()?].1.as_ref()
}

impl<F> SlotRuns<F> {
    pub(super) fn local(&self) -> PrepMode {
        crate::native::ab::Switch::KeepCoverLocal.mode(self.local)
    }

    /// Whether `BAREMETAL_COVER_HOLD` kept slots over a mapping in the last submission.
    pub(super) fn held(&self) -> bool {
        self.hold.held.get()
    }

    pub(super) fn new(mode: PrepMode, light: bool) -> Self {
        Self {
            mode, light, named: baremetal_core::switches::SLOT_NAMED.on(), anew: Cell::new(false),
            copies: baremetal_core::switches::SLOT_COPIES.on(), copied: RefCell::default(),
            threads: slot_threads::Threads::launch(), pieces: baremetal_core::switches::SLOT_PIECES.on(),
            keep: baremetal_core::switches::KEEP_COVER.on(),
            local: PrepMode::read(&baremetal_core::switches::KEEP_COVER_LOCAL), loss: Cell::new(None), again: cover_again::Again::new(), hold: cover_hold::Hold::new(),
            wide: PrepMode::read(&baremetal_core::switches::KEEP_COVER_WIDE), reach: RefCell::default(),
            on: Cell::new(false), pages: RefCell::default(), wanted: RefCell::default(), commands: Cell::new(0),
            differs: Cell::new(0),
            #[cfg(test)]
            last: RefCell::default(),
            raced: Cell::new(0), rewritten: Cell::new(0), others_texels: Cell::new(0),
            #[cfg(test)]
            meanwhile: RefCell::default(),
            kept: RefCell::default(), declared: RefCell::default(),
            early: RefCell::new(early_reuse::Early::new(baremetal_core::switches::TRACE_EARLY_REUSE.on())),
            traced: RefCell::new(draw_tables::Traced::from_switch()),
            trace_word: Cell::new(0),
        }
    }

    /// Whether `BAREMETAL_SLOT_NAMED` is on now.
    #[inline]
    pub(super) fn names(&self) -> bool { super::super::ab::Switch::SlotNamed.enabled(self.named) }

    /// Whether a view of [`NO_RESOURCE`] stays as it is whatever resources the title makes and drops.
    pub(super) fn outlive_resources(&self) -> bool { self.names() && !self.anew.get() }

    /// Times one command in [`TIMED`] for `slot_time`: a timer on each would itself cost half a millisecond a frame.
    #[inline]
    pub(super) fn sample(&self) -> Option<Sample> {
        let n = self.commands.get().wrapping_add(1);
        self.commands.set(n);
        if n % TIMED == 0 { frame_time::start().map(Sample) } else { None }
    }
}

pub(super) struct Sample(Instant);

impl Drop for Sample {
    fn drop(&mut self) { frame_time::count(Metric::SlotTime, u64::from(TIMED) * self.0.elapsed().as_nanos() as u64); }
}

/// Which entries a job of the GPU's translation may still write. One can run frames after the title gave a slot another
/// view, and would then put the old view over what the CPU wrote since; the queue runs a later job after it.
#[derive(Default)]
pub(in crate::native) struct Handed {
    /// The last job with each entry, counted from 1.
    last: Vec<u32>,
    /// The jobs up to this one have finished.
    done: u32,
    /// The work mark after each later job, once its command buffer is made.
    open: VecDeque<Option<u64>>,
}

impl Handed {
    #[inline]
    pub(super) fn unfinished(&self, index: usize) -> bool { self.last.get(index).is_some_and(|&job| job > self.done) }

    pub(super) fn add(&mut self, count: usize, job: &[GuestCompactEntry]) {
        self.last.resize(count, 0);
        self.open.push_back(None);
        let number = self.done + self.open.len() as u32;
        for entry in job {
            if let Some(last) = self.last.get_mut(entry.index as usize) { *last = number; }
        }
    }

    /// Notes which jobs have finished. Called at the start of a submission: the jobs of the earlier ones are in command
    /// buffers by then.
    fn follow<B: DescriptorBackend>(&mut self, backend: &B) {
        for job in self.open.iter_mut().rev().take_while(|job| job.is_none()) { *job = backend.work_mark(); }
        while self.open.front().is_some_and(|job| job.is_none_or(|mark| backend.work_done(mark))) {
            self.open.pop_front();
            self.done += 1;
        }
    }
}

/// For each title page, the GPU address of its first byte and, in the low bits, how many pages from it on one mapping
/// holds (at most [`REACH`]); 0 is not looked up yet.
#[derive(Default)]
struct PageWords {
    words: Vec<u64>,
    generation: u64,
}

impl PageWords {
    /// Forgets the pages whose mappings changed, and those before them whose reach they end or extend.
    fn follow(&mut self, memory: &PoolTable, generation: u64) {
        if self.generation == generation && !self.words.is_empty() { return; }
        let changed = if self.words.is_empty() { None } else { memory.changed_since(self.generation) };
        self.generation = generation;
        let Some(changed) = changed else {
            self.words = vec![0; PAGES];
            return;
        };
        for (from, to) in changed {
            let (from, to) = ((from >> PAGE).min(PAGES), to.div_ceil(1 << PAGE).min(PAGES));
            for page in from.saturating_sub(REACH)..from {
                if (self.words[page] & !BASE) as usize >= from - page { self.words[page] = 0; }
            }
            self.words[from..to].fill(0);
        }
    }

    /// The page a view of `size` bytes at `addr` starts in, if there can be one.
    #[inline]
    fn first(addr: u64, size: u64) -> Option<usize> {
        let can_be = addr != 0 && size != 0 && size <= u64::from(u32::MAX) && addr + size <= 1 << 40;
        can_be.then_some((addr >> PAGE) as usize)
    }

    /// The GPU address of the title's `size` bytes at `addr`, if one mapping holds them.
    #[inline]
    fn gpu<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, heap: &NativeHeap<B>, addr: u64, size: u64) -> Option<u64> {
        let first = Self::first(addr, size)?;
        if self.words[first] == 0 { self.look_up(host, heap, first); }
        self.known(addr, size)
    }

    /// [`Self::gpu`] as far as the page is looked up.
    #[inline]
    fn known(&self, addr: u64, size: u64) -> Option<u64> {
        let first = Self::first(addr, size)?;
        let word = self.words[first];
        let pages = ((addr + size - 1) >> PAGE) as usize - first + 1;
        if word == NONE || pages > (word & !BASE) as usize { return None; }
        Some((word & BASE) + (addr & 0xffff))
    }

    #[cold]
    fn look_up<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, heap: &NativeHeap<B>, page: usize) {
        let at = (page as u64) << PAGE;
        self.words[page] = NONE;
        if let Some((_, end, delta)) = host.direct_pool_run(heap, at, 1 << PAGE, at + (1 << PAGE))
            && at.wrapping_add(delta) & !BASE == 0
        {
            let (gpu, end) = (at.wrapping_add(delta), (end >> PAGE) as usize);
            for (n, word) in self.words[page..end.min(page + REACH)].iter_mut().enumerate() {
                *word = (gpu + ((n as u64) << PAGE)) | (end - page - n).min(REACH) as u64;
            }
        }
    }
}

static PLANNED: AtomicUsize = AtomicUsize::new(0);
static FALLBACK: AtomicUsize = AtomicUsize::new(0);
static MISMATCH: AtomicUsize = AtomicUsize::new(0);

pub fn log_slot_plans() {
    let (mode, enabled) = slot_plan::mode();
    if !enabled { return; }
    let [planned, fallback, mismatch] = [&PLANNED, &FALLBACK, &MISMATCH].map(|n| n.load(Ordering::Relaxed));
    let compared = if mode == PrepMode::Verify { planned } else { 0 };
    let walked = fallback + compared;
    let valid = planned > 0 && mismatch == 0;
    tracing::warn!(planned, walked, fallback, compared, mismatch, valid, "slot plans");
}

/// The slots wanted of one heap, a bit each, and a bit for each word of those in use; then those words in order.
#[derive(Default, PartialEq)]
struct Wanted {
    slots: Vec<u64>,
    /// The slots a shader reads as typed buffers.
    typed: Vec<u64>,
    words: Vec<u64>,
    list: Vec<(u32, u64)>,
}

impl Wanted {
    fn fit(&mut self, count: usize) {
        let words = count.div_ceil(64).max(self.slots.len());
        self.slots.resize(words, 0);
        self.typed.resize(words, 0);
        self.words.resize(words.div_ceil(64), 0);
    }

    #[inline]
    fn add(&mut self, span: Range<usize>, typed: TypedPromote) {
        let (first, last) = (span.start / 64, (span.end - 1) / 64);
        for word in first..=last {
            let mut bits = !0u64;
            if word == first { bits &= !0 << (span.start % 64); }
            if word == last { bits &= !0 >> (63 - (span.end - 1) % 64); }
            self.slots[word] |= bits;
            self.words[word / 64] |= 1 << (word % 64);
            self.typed[word] |= match typed {
                TypedPromote::Mask(at, mask) => {
                    let (at, low) = (at / 64, at % 64);
                    bits & if word == at { mask << low } else if word == at + 1 && low != 0 { mask >> (64 - low) } else { 0 }
                }
                TypedPromote::All => bits,
                _ => 0,
            };
        }
    }

    /// Moves the wanted slots into `list`.
    fn sort(&mut self) {
        for (n, words) in self.words.iter_mut().enumerate().filter(|w| *w.1 != 0) {
            let mut bits = std::mem::take(words);
            while bits != 0 {
                let word = n * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.list.push((word as u32, std::mem::take(&mut self.slots[word])));
            }
        }
    }

    /// Empties it for another submission.
    fn clear(&mut self) {
        for (word, _) in self.list.drain(..) { self.typed[word as usize] = 0; }
    }

    /// The runs of neighbouring slots in `list`.
    fn runs(&self, mut f: impl FnMut(Range<usize>)) {
        let mut open = 0..0;
        for &(word, bits) in &self.list {
            let (first, mut at) = (word as usize * 64, 0u32);
            while at < 64 && bits >> at != 0 {
                let from = at + (bits >> at).trailing_zeros();
                at = from + (!(bits >> from)).trailing_zeros().min(64 - from);
                let run = first + from as usize..first + at as usize;
                if open.end == run.start {
                    open.end = run.end;
                } else {
                    if !open.is_empty() { f(open); }
                    open = run;
                }
            }
        }
        if !open.is_empty() { f(open); }
    }
}

/// The tables gathered of a submission by heap: whether [`NativeHost::read_heap`] can read it, and its slots.
struct Gathered<B: GraphicsBackend> {
    heaps: Vec<(Rc<NativeHeap<B>>, bool, Wanted)>,
    /// Nearly every table is in one heap.
    last: usize,
    spare: Vec<Wanted>,
    check: Option<Vec<(usize, usize, Option<*const Binding>)>>,
}

impl<B: DescriptorBackend> Gathered<B> {
    #[inline]
    fn of(&mut self, host: &NativeHost<B>, heap: &Rc<NativeHeap<B>>) -> &mut (Rc<NativeHeap<B>>, bool, Wanted) {
        if !self.heaps.get(self.last).is_some_and(|h| Rc::ptr_eq(&h.0, heap)) {
            self.last = self.heaps.iter().position(|h| Rc::ptr_eq(&h.0, heap)).unwrap_or_else(|| {
                let mut wanted = self.spare.pop().unwrap_or_default();
                wanted.fit(heap.count);
                self.heaps.push((heap.clone(), self.check.is_none() && host.reads_heap(heap), wanted));
                self.heaps.len() - 1
            });
        }
        &mut self.heaps[self.last]
    }
}

// Sample whole words, advancing across submissions even for heaps of just one word.
// At four boundaries per slot, 100,000 slots cost about 1,600 clock reads at this rate.
const EVERY: usize = 256;

fn sample_word(n: usize, bits: u64, helpers: bool) -> bool {
    // Stamp check, cache miss, named fallback, write. Helpers can do three more
    // reads per slot in verify. The fixed part covers raw reads and bookkeeping.
    let slots = u64::from(bits.count_ones());
    n.is_multiple_of(EVERY) && frame_time::slot_budget(if helpers { 10 + 11 * slots } else { 4 + 8 * slots })
}

#[derive(Default)]
struct SlotClock {
    since: Option<Instant>,
    ns: [u64; 5],
}

impl SlotClock {
    fn start(&mut self, sample: bool) {
        self.since = sample.then(Instant::now);
    }

    fn resume(&mut self) {
        if self.since.is_some() { self.start(true); }
    }

    #[inline]
    fn end(&mut self, part: usize) {
        if let Some(start) = self.since {
            let now = Instant::now();
            self.ns[part] += (now - start).as_nanos() as u64;
            self.since = Some(now);
        }
    }

    fn report(&self) {
        let parts = [Metric::SlotRaw, Metric::SlotLookup, Metric::SlotMake, Metric::SlotWrite, Metric::SlotBooks];
        for (metric, ns) in parts.into_iter().zip(self.ns) {
            if ns != 0 { frame_time::count(metric, ns * EVERY as u64); }
        }
    }
}

const RAW: usize = 0;
const LOOKUP: usize = 1;
const MAKE: usize = 2;
const WRITE: usize = 3;
const BOOKS: usize = 4;

/// What a scan leaves to do once the heap's state is no longer borrowed, and its counts.
#[derive(Default)]
struct Found {
    /// Slots that are no plain buffer and may have changed, in order.
    left: Vec<usize>,
    /// Slots stamped for the same view, and of the others in `left` why they are not light.
    same: u64,
    long: [u64; 4],
    /// Slots left to the GPU's translation whose stamp or note must go.
    stale: Vec<usize>,
    release: Vec<usize>,
    cleanup: Vec<usize>,
    strided: u64,
    /// Buffers that a shader reads as typed: written as such, and left to its command.
    typed: u64,
    typed_left: u64,
    ranges: u64,
    empty: u64,
    light: u64,
    named: u64,
    let_go: u64,
    empty_before: u64,
    unchanged: u64,
    changed: u64,
    /// Tagged slots needing the full mirror path without a matching stamp. Overlaps the prior-state counts.
    need_view: u64,
    behind: u64,
    overtaken: u64,
    /// Entries of something else that still counted as showing an image.
    old_images: u64,
}

impl Found {
    fn kinds(&mut self, wanted: u64, old: u64, same: u64) {
        self.empty_before += u64::from((wanted & !old).count_ones());
        self.unchanged += u64::from((old & same).count_ones());
        self.changed += u64::from((old & !same).count_ones());
    }
}

/// Whether an entry is a texel buffer, as far as it shows that of the view `tail`. The GPU sees a pool at a multiple of its
/// own 16 KiB pages, not of the title's 64 KiB.
#[inline]
fn shows_texels([gpu, texture, size]: [u64; 3], tail: &[u8; 16]) -> bool {
    let (addr, bytes, _) = vsharp_range(std::array::from_fn(|i| u32::from_le_bytes(tail[4 * i..4 * i + 4].try_into().expect("4 bytes"))));
    texture != 0 && size & 0xffff_ffff == bytes && (gpu ^ addr) & 0x3fff == 0
}

/// The four words of a V#.
#[inline]
fn words(tail: &[u8; 16]) -> [u32; 4] {
    let bits = u128::from_le_bytes(*tail);
    [bits as u32, (bits >> 32) as u32, (bits >> 64) as u32, (bits >> 96) as u32]
}

/// 64 slots as they were read: their halves, and which of the wanted ones name a view, with a check too, and hold the right
/// one.
struct Look {
    heads: [[u8; 16]; 64],
    tails: [[u8; 16]; 64],
    tagged: u64,
    checked: u64,
    valid: u64,
    /// What the threads of [`slot_threads`] have written already: buffers, and the nothing of slots that hold no view any more.
    written: u64,
    emptied: u64,
    /// For them: the entries that something is kept of besides, and the title ranges.
    held: u64,
    same_pure: u64,
    sample: bool,
    titles: Option<super::super::list::LentTitles>,
}

impl Default for Look {
    fn default() -> Self {
        Self { heads: [[0; 16]; 64], tails: [[0; 16]; 64], tagged: 0, checked: 0, valid: 0, written: 0, emptied: 0, held: 0, same_pure: 0, sample: false, titles: None }
    }
}

impl Look {
    /// Reads the slots `wanted` of the 64 from `64 * word` on, of the heap at `start` or, for `verify`, as they were `before`.
    fn read(&mut self, start: u64, before: Option<&SlotBytes>, word: usize, wanted: u64) {
        let (first, tag) = (word * 64, VIEW_TAG.to_le_bytes());
        let slots: [GuestSlot; 64];
        let base = match before {
            None => start + first as u64 * 32,
            Some(before) => {
                slots = std::array::from_fn(|i| noted(before, first + i).copied().unwrap_or_default());
                slots.as_ptr() as u64
            }
        };
        // SAFETY: a table's span ends within its heap, all of which `reads_heap` found readable, or within `slots`.
        let load = |i: usize, half: u64| unsafe { read_volatile_16((base + i as u64 * 32 + half) as *const u8) };
        let (mut tagged, mut checked, mut bits) = (0u64, 0u64, wanted);
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.heads[i] = load(i, 0);
            tagged |= u64::from(self.heads[i][..4] == tag) << i;
            checked |= u64::from(self.heads[i][12..] != [0; 4]) << i;
        }
        checked &= tagged;
        // Pairs with the title side's Release between a slot's payload and its check.
        if checked != 0 { std::sync::atomic::fence(Ordering::Acquire); }
        bits = checked;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.tails[i] = load(i, 16);
        }
        (self.tagged, self.checked, self.valid) = (tagged, checked, slots_hold(checked, &self.heads, &self.tails));
        (self.written, self.emptied) = (0, 0);
    }
}

/// What the chip reads of a heap's slots: the entries, and their rows of the tables of addresses and strides.
struct Rows<'a, B: DescriptorBackend> {
    entries: *mut [u64; 3],
    addresses: Option<&'a addr::Pages<B>>,
    strides: Option<&'a addr::Pages<B>>,
}

impl<B: DescriptorBackend> Rows<'_, B> {
    #[inline]
    fn write(&self, index: usize, entry: [u64; 3], address: &[u32; 8], [stride, image]: [u32; 2]) {
        // SAFETY: `reads_heap` found an entry in this coherent heap storage for each slot of the heap.
        unsafe { self.entries.add(index).write(entry) };
        if let Some(pages) = self.addresses { pages.write_at(8 * index, address); }
        if let Some(pages) = self.strides { NativeHost::<B>::write_stride_words(pages, index, stride, image); }
    }

    // Compare before a helper overwrites a pure buffer. A missing address row gives no evidence of equality.
    fn same_buffers(&self, word: usize, pure: u64, look: &Look) -> u64 {
        let Some(pages) = self.addresses else { return 0 };
        let mut bits = pure & look.valid;
        let mut same = 0;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: as in write, in the thread that owns this word.
            let old = unsafe { pages.ptr().cast::<[u32; 8]>().add(word * 64 + i).read_volatile() };
            let v = words(&look.tails[i]);
            if old[..4] == (if v == NULL_VSHARP { [0; 4] } else { v }) { same |= 1 << i; }
        }
        same
    }

    /// Writes entry `index` for the buffer view `v`.
    #[inline]
    fn write_buffer(&self, index: usize, v: [u32; 4], entry: [u64; 3], stride: u32) {
        let address = if v == NULL_VSHARP { [0; 8] } else { [v[0], v[1], v[2], v[3], 0, 0, 0, 0] };
        self.write(index, entry, &address, [stride, 0]);
    }

    /// Whether entry `index` is a texel buffer, as far as it shows that of the view `tail`. Its stamp can be gone since.
    #[inline]
    fn texels(&self, index: usize, tail: &[u8; 16]) -> bool {
        // SAFETY: as in [`Self::write`].
        shows_texels(unsafe { self.entries.add(index).read() }, tail)
    }

    /// The entry of a buffer of small strides that no shader of this submission reads as typed, with the words `plain`.
    #[inline]
    fn unread(&self, index: usize, plain: [u64; 3], pure: bool) -> Option<[u64; 3]> {
        // SAFETY: as in [`Self::write`].
        let shown = unsafe { self.entries.add(index).read() };
        // A command of an earlier submission may still read it as typed.
        let same = shown[1] != 0 && [shown[0], shown[2] & 0xffff_ffff] == [plain[0], plain[2]];
        if same { pure.then_some(shown) } else { Some(plain) }
    }
}

/// One heap while its wanted slots are read.
struct Scan<'a, B: DescriptorBackend> {
    host: &'a NativeHost<B>,
    heap: &'a NativeHeap<B>,
    rows: Rows<'a, B>,
    pages: &'a mut PageWords,
    stamps: RefMut<'a, super::super::list::MirrorStamps>,
    notes: RefMut<'a, super::super::packed::Packed<super::super::list::PendingMirror>>,
    guest: RefMut<'a, GuestHeap>,
    images: RefMut<'a, super::super::list::Shown>,
    title: RefMut<'a, super::super::list::TitleViews>,
    pure: RefMut<'a, Vec<u64>>,
    views: RefMut<'a, LightViews>,
    handed: Ref<'a, Handed>,
    /// [`SlotRuns::light`] and [`SlotRuns::named`].
    light: bool,
    named: bool,
    /// With `BAREMETAL_TYPED_ONCE`.
    windows: Option<RefMut<'a, typed_once::Windows<B::Descriptor>>>,
    deps: table_clean::Dependencies,
    found: Found,
    trace: bool,
    clock: SlotClock,
}

impl<B: DescriptorBackend> Scan<'_, B> {
    /// Goes over the slots `wanted` of the 64 from `64 * word` on as `look` has them, of which shaders read `typed` as typed
    /// buffers: writes the plain buffers and cached views, hands the other buffers to the GPU's translation and lists what
    /// else may have changed.
    fn read(&mut self, word: usize, wanted: u64, typed: u64, look: &Look) {
        let first = word * 64;
        let (stamps, guest, lit) = (self.stamps.word(word), self.guest.word(word), self.views.word(word));
        // The note of an image can outlive its stamp ([`NativeHost::remirror_shown`]).
        let notes = self.notes.word(word) | self.images.of.word(word);
        let mut pure = self.pure[word];
        // With most slots nothing is left to do: what the threads have written, if nothing else was kept of the entry, and slots
        // without a view that had none before.
        let (held, done) = (stamps | notes | guest | lit, look.written | look.emptied);
        let none = if self.light { !(look.tagged | held | pure) } else { 0 };
        let mut bits = wanted & !(done & !held | none);
        pure = pure & !look.emptied | look.written;
        self.found.ranges += u64::from(look.written.count_ones());
        self.found.empty += u64::from(look.emptied.count_ones());
        if self.trace {
            let old = wanted & (held | self.pure[word]);
            let mut same = look.same_pure & old;
            let mut check = old & (lit | stamps | guest) & look.tagged;
            while check != 0 {
                let i = check.trailing_zeros() as usize;
                check &= check - 1;
                let (index, bit, head) = (first + i, 1u64 << i, look.heads[i]);
                let matches = if guest & bit != 0 && look.valid & bit != 0 {
                    self.guest.holds(index, &std::array::from_fn(|j| if j < 16 { head[j] } else { look.tails[i][j - 16] }))
                } else {
                    self.views.shows_record(index, &head[..12])
                        || self.stamps.get(&index).is_some_and(|s| s.record == head[..12])
                };
                if matches { same |= bit; }
            }
            self.found.kinds(wanted, old, same);
            self.clock.resume();
        } else {
            self.found.let_go += u64::from((look.emptied & !held).count_ones());
        }
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (index, bit, head, tail) = (first + i, 1u64 << i, look.heads[i], look.tails[i]);
            if done & bit != 0 {
                self.forget(index);
                continue;
            }
            let record = head[..12].try_into().expect("12 bytes");
            if look.checked & bit == 0 {
                let (view, held) = (look.tagged & bit != 0, (stamps | guest | pure | lit) & bit != 0);
                if !view && self.light {
                    if held || notes & bit != 0 {
                        pure &= !bit;
                        self.empty(index, (stamps | notes | guest | lit) & bit != 0);
                    }
                } else if held || !(record == [0; 12] || is_freelist_slot(&record, self.heap.count)) {
                    self.found.overtaken += u64::from(view && self.handed.unfinished(index));
                    // One that is stamped for the same view stays so: a shader may take it by its index each time.
                    if stamps & bit != 0 { self.clock.end(BOOKS); }
                    let stamp = if stamps & bit != 0 { self.stamps.get(&index).filter(|s| s.record == record) } else { None };
                    if stamps & bit != 0 { self.clock.end(LOOKUP); }
                    let needs_view = view && stamp.is_none();
                    if let Some(stamp) = stamp {
                        self.found.same += 1;
                        // Today's scan of it changes nothing either.
                        if self.named && guest & bit == 0 && self.host.stamp_current(stamp, self.deps.memory, self.deps.resources) { continue; }
                    } else if view && self.light {
                        let noted = (stamps | notes | guest) & bit != 0;
                        // A texel buffer serves shaders that read the plain one too.
                        match self.cached(index, &record, self.named || typed & bit != 0, noted) {
                            Ok(()) => {
                                pure &= !bit;
                                continue;
                            }
                            Err(Long::Uncached) if self.named && self.by_record(index, record, noted || lit & bit != 0) => {
                                pure |= bit;
                                continue;
                            }
                            Err(why) => self.found.long[why as usize] += 1,
                        }
                    }
                    if self.trace && needs_view { self.found.need_view += 1; }
                    self.found.left.push(index);
                }
                continue;
            }
            if look.valid & bit == 0 {
                // The writer of a direct record is not done.
                if guest_descriptors::direct_record(&record) { continue; }
                if self.guest.deactivate(index) { self.host.backend.clear_guest_active(&self.heap.heap, index); }
                if self.trace { self.found.need_view += 1; }
                self.found.left.push(index);
                continue;
            }
            if self.windows.is_some() && is_typed_candidate_v(&tail) && self.small_strides(index, &record, &tail, typed & bit != 0, pure & bit != 0) {
                pure |= bit;
                if (stamps | notes | guest | lit) & bit != 0 { self.forget(index); }
                continue;
            }
            // A command makes a texel buffer of such a view if a shader wants one, and an earlier one may still read it.
            let texels = is_typed_candidate_v(&tail) && (!self.light || typed & bit != 0 || self.rows.texels(index, &tail));
            // Then the entry is left to the next job, as in [`NativeHost::try_write_direct_vsharp`]. A pure one has no job.
            let behind = pure & bit == 0 && !texels && self.handed.unfinished(index);
            if behind {
                let slot = std::array::from_fn(|i| if i < 16 { head[i] } else { tail[i - 16] });
                self.found.behind += u64::from(!self.guest.holds(index, &slot));
            } else if !texels && self.plain(index, &tail) {
                pure |= bit;
                if (stamps | notes | guest | lit) & bit != 0 { self.forget(index); }
                continue;
            }
            match self.guest.claim_verified_slot_parts(index, head, tail, PrepMode::On) {
                GuestClaim::Guest => {
                    if (pure | lit) & bit != 0 {
                        pure &= !bit;
                        self.views.end(index);
                        self.title.remove(&index);
                    }
                    if stamps & bit != 0 { self.guest.mark_dirty(index); }
                    if (stamps | notes) & bit != 0 { self.found.stale.push(index); }
                }
                GuestClaim::TypedPromoted => {}
                // The GPU refused these bytes before.
                _ => {
                    if self.trace { self.found.need_view += 1; }
                    self.found.left.push(index);
                    continue;
                }
            }
            self.found.strided += 1;
        }
        self.pure[word] = pure;
    }

    /// Writes entry `index` if its slot is a plain buffer view that one pool mapping holds.
    #[inline]
    fn plain(&mut self, index: usize, tail: &[u8; 16]) -> bool { self.buffer(index, tail, |_, words, _| Some(words)) }

    /// [`Self::plain`] with the entry that `made` gives for the plain one's words and the stride, if it does.
    #[inline]
    fn buffer(&mut self, index: usize, tail: &[u8; 16], made: impl FnOnce(&mut Self, [u64; 3], u32) -> Option<[u64; 3]>) -> bool {
        self.clock.end(BOOKS);
        let v = words(tail);
        let (entry, stride) = if v == NULL_VSHARP {
            self.title.remove(&index);
            ([0; 3], 0)
        } else {
            let (addr, size, stride) = vsharp_range(v);
            let Some(gpu) = self.pages.gpu(self.host, self.heap, addr, size) else { return false };
            let Some(entry) = made(self, [gpu, 0, size], stride) else { return false };
            // Followed on remaps for shaders that read the entry by a computed index (#1066).
            self.title.insert(index, (addr, size, None));
            self.found.ranges += 1;
            (entry, stride)
        };
        self.clock.end(MAKE);
        self.rows.write_buffer(index, v, entry, stride);
        self.clock.end(WRITE);
        true
    }

    /// Writes entry `index` if the mirror cache has the view `record` of its slot and it can go light. `noted`: something
    /// else is still kept of the entry.
    #[inline]
    fn cached(&mut self, index: usize, record: &[u8; 12], typed: bool, noted: bool) -> Result<(), Long> {
        self.clock.end(BOOKS);
        let id = self.host.light_view(self.heap, &mut self.views, record, typed, self.deps, self.rows.entries);
        self.clock.end(LOOKUP);
        let id = id?;
        if noted { self.forget(index); }
        let view = self.views.view(id);
        let (entry, address, strides, title) = (view.entry, view.address, view.strides, view.title);
        match title {
            Some(range) => self.title.insert(index, range),
            None => self.title.remove(&index),
        };
        self.clock.end(BOOKS);
        self.rows.write(index, entry, &address, strides);
        self.clock.end(WRITE);
        self.host.backend.words_copied(&self.heap.heap, index, || self.heap.pin(id).expect("made with one"));
        self.views.put(index, id);
        self.found.light += 1;
        Ok(())
    }

    /// Writes entry `index` if the view `record` of its slot is a plain buffer that one pool mapping holds. The mirror cache
    /// has none of these. The entry is then as that of a direct view.
    fn by_record(&mut self, index: usize, record: [u8; 12], noted: bool) -> bool {
        // A pure one has no job: the next submission would write a direct view here before that job has run.
        if self.handed.unfinished(index) { return false; }
        self.clock.end(BOOKS);
        let kind = NativeHost::<B>::classify(crate::descriptor::view_records().get(record), &self.host.resources.borrow());
        self.clock.end(LOOKUP);
        let Quick::Buffer { addr, size, words: Some((address, stride)), .. } = kind else { return false };
        let Some(gpu) = self.pages.gpu(self.host, self.heap, addr, size.into()) else { return false };
        if noted { self.forget(index); }
        self.title.insert(index, (addr, size.into(), None));
        self.clock.end(MAKE);
        self.rows.write(index, [gpu, 0, size.into()], &address, [stride, 0]);
        self.clock.end(WRITE);
        self.found.named += 1;
        true
    }

    /// The title's slot `index` holds no view: a free-list link, zeros or what is past a table's end. Its entry then shows
    /// nothing, as when the title ends a view that the GPU translated.
    fn empty(&mut self, index: usize, held: bool) {
        self.found.empty += 1;
        if !self.trace || held { self.found.let_go += 1; }
        self.drop_state(index);
        self.title.remove(&index);
        self.clock.end(BOOKS);
        self.rows.write(index, [0; 3], &[0; 8], [0; 2]);
        self.clock.end(WRITE);
    }

    /// Drops what a stamp, a note, a cached view or the GPU's translation still says of entry `index`.
    fn forget(&mut self, index: usize) {
        self.found.let_go += 1;
        self.drop_state(index);
    }

    fn drop_state(&mut self, index: usize) {
        self.views.end(index);
        let (stamp, image) = (self.stamps.remove(&index), self.images.of.contains_key(&index));
        self.found.old_images += u64::from(image && stamp.as_ref().is_none_or(|s| s.quick_buffer));
        // An entry whose new view could not be made still holds the buffer of the one before (`BAREMETAL_LOST_WRAPS`).
        let waited = self.notes.remove(&index).is_some() && self.host.lost_wraps.is_some() && self.host.slots.pieces;
        if image || stamp.as_ref().map_or(waited, |s| s.direct_pool.is_none()) { self.found.release.push(index); }
        if image || stamp.is_some_and(|s| !s.quick_buffer) { self.found.cleanup.push(index); }
        if self.guest.deactivate(index) { self.host.backend.clear_guest_active(&self.heap.heap, index); }
        self.guest.claim_non_guest(index, VIEW_TAG, PrepMode::On);
    }
}

/// What `verify` compares of an entry.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shown {
    /// `None` where the GPU's translation writes it or still may, as with its two rows: maybe just now.
    entry: Option<[u64; 3]>,
    address: Option<[u32; 8]>,
    stride: Option<[u32; 2]>,
    range: Option<TitleView>,
    image: Option<usize>,
    /// The record, and whether it is a plain buffer's.
    stamp: Option<([u8; 12], bool)>,
    note: Option<[u8; 12]>,
    guest: bool,
    /// Whether the GPU's translation got the slot's bytes.
    handed: bool,
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// The words the chip finds in its entry of the view `read` names, of a dispatch with `heap` bound and these arguments.
    /// `None` where that is not known: the table is another heap's, or a job of the GPU may still write the entry.
    pub(in crate::native) fn view_words(&self, heap: Option<&Rc<NativeHeap<B>>>, root: &[Option<Root<B>>], read: &FixedReads) -> Option<[u64; 3]> {
        let Some(Some(Root::Table(table, first))) = root.get(usize::from(read.slot)) else { return None };
        // (The program makes the index of a byte offset of 32 bits.)
        let index = (first + read.entry as usize) & (u32::MAX as usize >> 5);
        let settled = self.guest_mode == PrepMode::Off || self.slots.on.get() && !table.handed.borrow().unfinished(index);
        if !settled || index >= table.count || !heap.is_some_and(|h| Rc::ptr_eq(h, table)) { return None; }
        self.backend.argument_words(&table.heap, index)
    }

    /// Whether `read` gets from a view with these words what it would get with a range check: they are inside it, or it is
    /// the null view, whose page of zeros holds them, or none, where a checked read past the end reads the same addresses.
    pub(in crate::native) fn holds(&self, read: &FixedReads, words: Option<[u64; 3]>) -> bool {
        words.is_some_and(|[address, _, size]| {
            let null = || self.null_view().is_ok_and(|n| address == self.backend.gpu_address(&n.buf, n.ptr()));
            size as u32 >= read.bytes || address == 0 || null()
        })
    }

    /// Takes the slots the title told of and, with the switch on, every one the commands of `lists` reach.
    pub(super) fn take_slots(&self, lists: &[&NativeList<B>]) {
        self.early_follow();
        for heap in &*self.heaps.borrow() { heap.handed.borrow_mut().follow(&self.backend); }
        // The traces and the other slot switches look at each table as its command has it.
        let on = super::super::ab::Switch::SlotRuns.enabled(self.slots.mode != PrepMode::Off)
            && self.guest_mode == PrepMode::On
            && self.table_clean
            && (self.slots.pieces || !self.pool_chunks.enabled())
            && super::super::told_slots::mode() == PrepMode::Off
            && !super::super::descriptor_trace::on()
            && !super::super::silent::on()
            && heap_set_trace().is_none();
        self.slots.on.set(on);
        self.begin_typed_once(on);
        if on {
            self.read_slots(lists);
        } else {
            self.slots.again.forget();
            self.claim_queued_guest_views();
            self.read_picked(lists);
        }
        frame_time::pipeline::slots_done();
    }

    /// Whether [`Self::read_heap`] can read `heap`; the slots of any other are read run by run as tables.
    fn reads_heap(&self, heap: &NativeHeap<B>) -> bool {
        self.direct_pool_slots(heap).is_some_and(|e| e.1 == heap.count) && self.quick_mirrors(heap) && self.records_readable(heap)
    }

    fn use_slot_plan(&self, list: &NativeList<B>, gathered: &mut Gathered<B>, picked: &mut let_go_again::Picks<B>) -> bool {
        if list.cmds.is_empty() { return false; }
        let Some(plan) = list.slot_plan.as_ref().filter(|p| p.fits(self, list)) else {
            FALLBACK.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        PLANNED.fetch_add(1, Ordering::Relaxed);
        if self.slots.mode == PrepMode::Verify {
            if !self.plan_agrees(list, plan) {
                MISMATCH.fetch_add(1, Ordering::Relaxed);
                self.slot_differs(format_args!("slot plan differs from command walk"));
            }
            return false;
        }
        plan.visit(list, |heap, h| h.merge(&mut gathered.of(self, heap).2), |_, (root, b)| self.note_picks(root, b, picked));
        true
    }

    #[cfg(test)]
    pub(in crate::native) fn check_slot_plan(&self, list: &NativeList<B>) {
        let plan = list.slot_plan.as_ref().unwrap();
        assert!(plan.fits(self, list));
        assert!(self.plan_agrees(list, plan));
    }

    // Compare before queued views or other segments can hide a missing slot. The scratch walk
    // touches no descriptor memory and records the order of picks instead of reading them.
    fn plan_agrees(&self, list: &NativeList<B>, plan: &slot_plan::Plan) -> bool {
        let scratch = || Gathered { heaps: Vec::new(), last: 0, spare: Vec::new(), check: Some(Vec::new()) };
        let (mut reference, mut candidate) = (scratch(), scratch());
        self.walk_slots(&[list], &mut reference, None, None);
        let mut calls = Vec::new();
        plan.visit(list, |heap, h| h.merge(&mut candidate.of(self, heap).2), |n, (root, binding)| {
            calls.push((n, root.as_ptr() as usize, binding.map(std::ptr::from_ref)));
        });
        reference.check.as_ref() == Some(&calls) && reference.heaps.len() == candidate.heaps.len()
            && reference.heaps.iter().zip(&candidate.heaps).all(|(a, b)| Rc::ptr_eq(&a.0, &b.0) && a.2 == b.2)
    }

    /// The commands then find their tables clean.
    fn read_slots(&self, lists: &[&NativeList<B>]) {
        let _slots = frame_time::stream_timer(Metric::StreamSlots);
        let _prep = Timer::new(Metric::Prep);
        let _time = Timer::new(Metric::SlotTime);
        self.slots.threads.turn();
        let mut spare: Vec<_> = self.slots.wanted.take().into_iter().map(|w| w.1).collect();
        spare.iter_mut().for_each(Wanted::clear);
        let mut gathered = Gathered { heaps: Vec::new(), last: 0, spare, check: None };
        self.slots.declared.borrow_mut().clear();
        self.slots.reach.borrow_mut().forget();
        if self.slots.local() != PrepMode::Off { self.clean_tables.uncovered.set(None); }
        self.claim_queued_guest_views_unless(|heap, slots| {
            let (_, reads, wanted) = gathered.of(self, heap);
            if *reads { slots.iter().for_each(|&i| wanted.add(i..i + 1, TypedPromote::None)); }
            *reads
        });
        let mut picks = let_go_again::Picks::new();
        let mut tables = self.slots.again.begin();
        let commands = if slot_plan::mode().1 && tables.is_none() {
            for &list in lists {
                if !self.use_slot_plan(list, &mut gathered, &mut picks) {
                    self.walk_slots(&[list], &mut gathered, Some(&mut picks), None);
                }
            }
            0
        } else {
            // COVER_AGAIN needs the individual tables of later commands.
            if slot_plan::mode().1 { FALLBACK.fetch_add(lists.iter().filter(|l| !l.cmds.is_empty()).count(), Ordering::Relaxed); }
            self.walk_slots(lists, &mut gathered, Some(&mut picks), tables.as_deref_mut())
        };
        drop(tables);
        self.slots.again.gathered(commands);
        self.read_gathered(lists, gathered, picks);
    }

    fn walk_slots(&self, lists: &[&NativeList<B>], gathered: &mut Gathered<B>, mut picks: Option<&mut let_go_again::Picks<B>>,
                  mut tables: Option<&mut Vec<(u32, u32, Range<u32>)>>) -> u32 {
        let mut commands = 0;
        for (root, binding) in self.table_commands(lists) {
            commands += 1;
            if let Some(picks) = &mut picks {
                self.note_picks(root, binding, picks);
            } else if let Some(check) = &mut gathered.check && slot_plan::picks(binding) {
                check.push((gathered.heaps.len(), root.as_ptr() as usize, binding.map(std::ptr::from_ref)));
            }
            let typed = TypedReads::of(binding);
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else { continue };
                let span = Self::table_span(heap, slot, *first, binding);
                if self.slots.mode == PrepMode::Verify && picks.is_some() {
                    let declared = *first..*first + table_check_count(slot, binding, 0);
                    self.slots.declared.borrow_mut().push((Rc::as_ptr(heap).cast(), declared));
                }
                // Without a binding a command makes a texel buffer of each one it can.
                let typed = if binding.is_none() { TypedPromote::All } else { typed.table(slot, *first) };
                if span.is_empty() { continue; }
                gathered.of(self, heap).2.add(span.clone(), typed);
                if let Some(tables) = &mut tables { tables.push((commands - 1, gathered.last as u32, span.start as u32..span.end as u32)); }
            }
        }
        commands
    }

    fn read_gathered(&self, lists: &[&NativeList<B>], mut gathered: Gathered<B>, picks: let_go_again::Picks<B>) {
        for (heap, slot) in &picks.slots { gathered.of(self, heap).2.add(*slot..slot + 1, TypedPromote::None); }
        let Gathered { mut heaps, spare, .. } = gathered;
        heaps.iter_mut().for_each(|h| h.2.sort());
        let mut rounds = self.begin_rounds(&heaps);
        // A view made here can make an earlier slot stale: then all are looked at again.
        for round in 0..3 {
            if self.slots.local() != PrepMode::Off { self.slots.loss.set(None); }
            frame_time::count(Metric::SlotRounds, u64::from(round != 0));
            let deps = self.batch_dependencies();
            let mut clean = true;
            self.slots.kept.borrow_mut().clear();
            self.slots.hold.reading(deps.memory);
            self.note_held(&heaps);
            for (heap, reads, wanted) in &heaps {
                clean &= if *reads { self.read_heap(heap, wanted) } else { self.read_tables(heap, wanted) };
            }
            if let Some(rounds) = &mut rounds { self.note_round(rounds, &heaps, deps); }
            self.make_picked_again(&picks);
            if !clean && self.slots.local() != PrepMode::Off { self.slots.loss.set(Some(Metric::LateIncomplete)); }
            if self.batch_dependencies() == deps {
                if clean { self.clean_tables.cover(deps); }
                break;
            }
            if clean && (self.hold_read(&heaps, deps, round == 2) || self.cover_read(&heaps, deps)) { break; }
        }
        if let Some(rounds) = &rounds { self.tell_rounds(rounds); }
        self.early_read(lists, &heaps);
        let spare = spare.into_iter().map(|wanted| (std::ptr::null(), wanted));
        self.slots.wanted.replace(heaps.into_iter().map(|h| (Rc::as_ptr(&h.0).cast(), h.2)).chain(spare).collect());
    }

    /// Today's scan over the wanted slots, each run as one table. Whether all are clean now.
    fn read_tables(&self, heap: &Rc<NativeHeap<B>>, wanted: &Wanted) -> bool {
        // Read by each command itself, as it is then.
        if matches!(heap.records.get(), super::super::list::Records::Released) { return false; }
        let mut binding = Binding { table_entries: vec![(0, 0)], ..Binding::default() };
        let mut clean = true;
        wanted.runs(|run| {
            binding.table_entries[0].1 = run.len();
            self.remirror_tables(&[Some(Root::Table(heap.clone(), run.start))], Some(&binding));
            clean &= self.slot_gaps(heap, run, self.batch_dependencies()).is_empty();
        });
        clean
    }

    /// The parts of `run` not known clean.
    fn slot_gaps(&self, heap: &Rc<NativeHeap<B>>, run: Range<usize>, deps: table_clean::Dependencies) -> Vec<(usize, usize)> {
        self.clean_tables.gaps((heap.start, Rc::as_ptr(heap).cast(), run.start, run.end), deps)
    }

    /// Reads the wanted slots of a heap that [`Self::reads_heap`] allows. Whether all are clean now.
    fn read_heap(&self, heap: &Rc<NativeHeap<B>>, wanted: &Wanted) -> bool {
        // The pages looked up for one heap give addresses for all, but each needs its own pool pairs.
        if !self.ensure_pairs_written(heap) { return self.read_tables(heap, wanted); }
        let Some((entries, _)) = self.direct_pool_slots(heap) else { return false };
        let trace = frame_time::streaming_submit();
        let first = self.slots.trace_word.get();
        if trace { self.slots.trace_word.set(first.wrapping_add(wanted.list.len())); }
        let (threads, compare) = self.slots.threads.now(&wanted.list);
        let before = (compare || self.slots.mode == PrepMode::Verify).then(|| self.slot_bytes(heap, wanted));
        #[cfg(test)]
        self.meanwhile();
        let deps = self.batch_dependencies();
        let found = {
            let mut pages = self.slots.pages.borrow_mut();
            pages.follow(&self.memory, deps.memory);
            let light = super::super::ab::Switch::SlotViews.enabled(self.slots.light) && !self.keep_placed_srv;
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            let rows = Rows { entries, addresses: addresses.as_deref(), strides: strides.as_deref() };
            let (handed, windows, mut pure) = (heap.handed.borrow(), self.typed_once.windows(), heap.pure.borrow_mut());
            pure.resize(heap.count.div_ceil(64), 0);
            let (stamps, notes, mut guest) = (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut(), heap.guest.borrow_mut());
            let (images, mut title, mut views) = (heap.images.borrow_mut(), heap.title_views.borrow_mut(), heap.light.borrow_mut());
            views.fit(heap.count);
            guest.sync_promoted_memory(deps.memory);
            let old = before.as_ref().filter(|_| compare).map(|before| (rows.all(&title, before), Instant::now()));
            let looks = threads.then(|| {
                let mut next = first;
                self.slots.threads.lend(&wanted.list, |word, bits| {
                    let held = stamps.word(word) | notes.word(word) | images.of.word(word) | guest.word(word) | views.word(word);
                    let sample = trace && sample_word(next, bits, true);
                    next = next.wrapping_add(1);
                    (held, title.lend(word).expect("`reads_heap` wants dense entries"), sample)
                });
                let shared = slot_threads::Shared {
                    start: heap.start, before: before.as_ref(), rows: &rows, title: &title, pages: &pages, handed: &handed,
                    pure: &pure, typed: &wanted.typed, light, once: windows.is_some(), trace,
                };
                let looks = self.slots.threads.read(&shared, &wanted.list);
                for (look, &(word, _)) in looks.iter().zip(&wanted.list) {
                    title.returned(word as usize, look.titles.as_ref().expect("lent above"));
                }
                looks
            });
            let twice = before.as_ref().zip(old).map(|(before, old)| slot_threads::Twice::back(&rows, &mut title, before, &handed, old));
            let mut scan = Scan {
                host: self, heap, rows, pages: &mut pages, stamps, notes, guest, images, title, pure, views,
                handed, light, named: light && self.slots.names(), windows, deps, found: Found::default(),
                trace, clock: SlotClock::default(),
            };
            let mut own = Look::default();
            for (n, &(word, slots)) in wanted.list.iter().enumerate() {
                let (word, typed) = (word as usize, wanted.typed[word as usize]);
                let sample = trace && match &looks {
                    Some(looks) => looks[n].sample,
                    None => sample_word(first.wrapping_add(n), slots, false),
                };
                if sample { frame_time::count(Metric::SlotSamples, 1); }
                scan.clock.start(sample);
                let look = match &looks {
                    Some(looks) if twice.is_none() => &looks[n],
                    _ => {
                        own.read(heap.start, before.as_ref(), word, slots);
                        scan.clock.end(RAW);
                        if trace { own.same_pure = scan.rows.same_buffers(word, scan.pure[word], &own); }
                        &own
                    }
                };
                scan.read(word, slots, typed, look);
                scan.clock.end(BOOKS);
            }
            if trace { scan.clock.report(); }
            if let (Some(looks), Some(twice), Some(before)) = (&looks, &twice, &before) { scan.compare(looks, &wanted.list, before, twice); }
            scan.found
        };
        if trace {
            frame_time::count(Metric::SlotEmptyBefore, found.empty_before);
            frame_time::count(Metric::SlotUnchanged, found.unchanged);
            frame_time::count(Metric::SlotChanged, found.changed);
            frame_time::count(Metric::SlotNeedView, found.need_view);
        }
        let books = frame_time::slot_timer(Metric::SlotBooks);
        self.finish_direct_overwrites(heap, &found.release, &found.cleanup);
        self.forget_guest_stamps(heap, &found.stale);
        drop(books);
        let failed = self.finish_slots(heap, &found.left, TypedPromote::Slots(&wanted.typed), before.as_ref());
        let books = frame_time::slot_timer(Metric::SlotBooks);
        self.sweep(heap, &mut heap.light.borrow_mut());
        let mut runs = 0;
        if self.batch_dependencies() == deps {
            wanted.runs(|run| {
                runs += 1;
                self.clean_tables.mark((heap.start, Rc::as_ptr(heap).cast(), run.start, run.end), deps);
            });
            for &index in &failed { self.clean_tables.invalidate(heap.start, index, index + 1); }
        }
        drop(books);
        for (metric, n) in [
            (Metric::SlotRuns, runs),
            (Metric::SlotReads, wanted.list.iter().map(|w| u64::from(w.1.count_ones())).sum()),
            (Metric::SlotViews, found.left.len() as u64),
            (Metric::SlotSame, found.same),
            (Metric::SlotUncached, found.long[Long::Uncached as usize]),
            (Metric::SlotMore, found.long[Long::More as usize]),
            (Metric::SlotUntexelled, found.long[Long::Untexelled as usize]),
            (Metric::SlotStrided, found.strided),
            (Metric::TypedOnce, found.typed),
            (Metric::TypedLeft, found.typed_left),
            (Metric::SlotRanges, found.ranges),
            (Metric::SlotEmpty, found.empty),
            (Metric::SlotLight, found.light),
            (Metric::SlotNamed, found.named),
            (Metric::SlotLetGo, found.let_go),
            (Metric::SlotBehind, found.behind),
            (Metric::SlotOvertaken, found.overtaken),
            (Metric::SlotOldImage, found.old_images),
        ] {
            frame_time::count(metric, n);
        }
        if let Some(before) = before.filter(|_| self.slots.mode == PrepMode::Verify) {
            self.verify_heap(heap, wanted, entries, &before, &failed, deps);
            let reached = vec![false; before.len()];
            self.slots.kept.borrow_mut().push((Rc::as_ptr(heap).cast(), before, reached));
        }
        failed.is_empty()
    }

    /// Mirrors the slots `left` as a table's scan does, by their bytes in `before` if it is given. Returns those that failed:
    /// they keep their old view.
    fn finish_slots(&self, heap: &NativeHeap<B>, mut left: &[usize], typed: TypedPromote, before: Option<&SlotBytes>) -> Vec<usize> {
        let books = frame_time::slot_timer(Metric::SlotBooks);
        self.settle_each(heap, left);
        drop(books);
        let mut failed = Vec::new();
        let mut views = self.quick_views.replace(quick_run::Views::new());
        let (mut quick, mut cached) = (self.quick.take(), self.quick_cached.take());
        while !left.is_empty() {
            quick.clear();
            cached.clear();
            views.clear();
            let deps = self.batch_dependencies();
            let (memory, epoch) = (deps.memory, deps.resources);
            let mode = self.quick_run.mode(false);
            let fast = if mode == PrepMode::On { self.remirror_fast.mode(false) } else { PrepMode::Off };
            let saved = (mode != PrepMode::Off && (heap.addresses.borrow().is_some() || heap.strides.borrow().is_some())).then_some(&mut views);
            let lookup = frame_time::slot_timer(Metric::SlotLookup);
            self.classify_changes(heap, left.iter().copied(), deps, &mut quick, Some(&mut cached), saved, |index| {
                let slot = before.and_then(|b| noted(b, index));
                self.scan_record(heap, index, slot.is_none(), slot.map(|s| &s[..]), true)
            });
            drop(lookup);
            let _make = frame_time::slot_timer(Metric::SlotMake);
            let stopped = self.run_quick(heap, &quick, &cached, &views, (memory, epoch), (mode, fast), typed, |(index, record, kind)| {
                let result = self.mirror_quick(heap, index, record, kind, memory, epoch).unwrap_or_else(|| {
                    if self.cache_mirrors {
                        self.mirror_record_typed(heap, index, record, memory, epoch, typed.wants(index))
                    } else {
                        self.mirror(heap.start + index as u64 * 32)
                    }
                });
                match result {
                    Ok(true) => {}
                    Ok(false) if record != [0; 12] && is_freelist_slot(&record, heap.count) => {
                        heap.pending_mirror.borrow_mut().remove(&index);
                    }
                    Ok(false) => drop(heap.pending_mirror.borrow_mut().insert(index, (record, memory, epoch))),
                    Err(e) => {
                        tracing::debug!(error = %e, index, "a table entry was not mirrored at submission");
                        failed.push(index);
                    }
                }
            });
            // A view that made others stale ended the run: the slots after it are looked at again.
            left = stopped.map_or(&[], |next| &left[left.partition_point(|&i| i < next)..]);
        }
        cached.clear();
        views.clear();
        self.quick.replace(quick);
        self.quick_cached.replace(cached);
        self.quick_views.replace(views);
        failed
    }

    #[cfg(test)]
    fn meanwhile(&self) {
        if let Some(run) = &mut *self.slots.meanwhile.borrow_mut() { run(); }
    }

    fn slot_bytes(&self, heap: &NativeHeap<B>, wanted: &Wanted) -> SlotBytes {
        let mut bytes = Vec::new();
        wanted.runs(|run| bytes.extend(run.map(|index| (index, self.read_guest_slot(heap, index, true)))));
        bytes
    }

    /// `verify`: today's scan of the slots just read must change nothing but to stamp the plain buffers. Those stamps go
    /// again, so that the next submission starts from what the switch leaves; where the two differ today's result stays.
    /// Ours read each slot as `before` has it, today's reads the heap, where the title can have written it since.
    /// The slots `failed` are left to each command's own scan, and a view made since may serve them now.
    #[cold]
    fn verify_heap(
        &self, heap: &Rc<NativeHeap<B>>, wanted: &Wanted, entries: *mut [u64; 3], before: &[(usize, Option<GuestSlot>)],
        failed: &[usize], deps: table_clean::Dependencies,
    ) {
        #[cfg(test)]
        self.meanwhile();
        let shown = |index: usize, slot: &Option<GuestSlot>| {
            let views = baremetal_shader::emit::HEAP_VIEWS as usize;
            let state = heap.guest.borrow();
            let (guest, claimed) = (state.word(index / 64) >> (index % 64) & 1 != 0, state.claims(index));
            let late = heap.handed.borrow().unfinished(index);
            // SAFETY: `index` is a slot of the heap, whose entries and two tables hold a row for each.
            unsafe {
                Shown {
                    entry: (!guest && !late).then(|| entries.add(index).read_volatile()),
                    address: heap.addresses.borrow().as_ref().filter(|_| !claimed && !late).map(|p| p.ptr().cast::<[u32; 8]>().add(index).read_volatile()),
                    stride: heap.strides.borrow().as_ref().filter(|_| !claimed && !late && index < views).map(|p| {
                        [index, views + index].map(|at| p.ptr().cast::<u32>().add(at).read_volatile())
                    }),
                    range: heap.title_views.borrow().get(&index).copied(),
                    image: heap.images.borrow_mut().of.get(&index).copied(),
                    stamp: heap.mirrored.borrow().get(&index).map(|s| (s.record, s.direct_pool.is_some())),
                    note: heap.pending_mirror.borrow().get(&index).map(|n| n.0),
                    guest,
                    handed: slot.is_some_and(|s| state.holds(index, &s)),
                }
            }
        };
        let mut light = Vec::new();
        let ours: Vec<_> = before.iter().map(|(index, slot)| {
            let (mut shown, plain) = (shown(*index, slot), heap.is_pure(*index));
            // No command reads it as typed, or the first that does makes a texel buffer of it.
            let untyped = wanted.typed[index / 64] >> (index % 64) & 1 == 0 || heap.typed_pending.borrow().contains(*index);
            let mut views = heap.light.borrow_mut();
            let Some((record, image)) = views.shown(*index) else { return (shown, plain, false, untyped) };
            (shown.stamp, shown.image) = (Some((record, false)), image);
            // Else the writer of a new view is not done, and today's scan only settles the entry.
            let read = slot.is_some_and(|s| s[..12] == record);
            if read {
                views.hide(*index);
                heap.pure.borrow_mut()[index / 64] |= 1 << (index % 64);
                light.push(*index);
            }
            (shown, plain, read, untyped)
        }).collect();
        // As level 1 leaves them to today's code, which then finds a stamp of nothing.
        self.slots.anew.set(true);
        self.finish_slots(heap, &light, TypedPromote::Slots(&wanted.typed), None);
        self.clean_tables.invalidate(heap.start, 0, heap.count);
        let once = self.typed_once.on.replace(false);
        self.read_tables(heap, wanted);
        self.typed_once.on.set(once);
        self.slots.anew.set(false);
        // What the GPU makes of a buffer that today's scan leaves to it: its kernel's rule, on the CPU.
        let (table, first) = (self.memory_table(heap).ok(), addr::pair_index(heap.count as u32, 0));
        // SAFETY: the host wrote all words of the table.
        let words = table.as_ref().map_or(&[][..], |t| unsafe { std::slice::from_raw_parts(t.ptr().cast::<u32>().cast_const(), t.byte_len() / 4) });
        let mut check = GuestCheck::new(words, first, first + addr::active_reserved() as u32);
        let mut translated = |slot: &GuestSlot, ours: &Shown| {
            let v = std::array::from_fn(|i| u32::from_le_bytes(slot[16 + 4 * i..20 + 4 * i].try_into().expect("4 bytes")));
            let (addr, size, stride) = vsharp_range(v);
            let entry = check.check(v, |pair| {
                // SAFETY: a pair is an entry of the heap, past those of the title.
                let [gpu, _, size] = unsafe { entries.add(pair as usize).read_volatile() };
                (gpu, size & 0xffff_ffff)
            });
            Shown {
                entry: entry.ok().map(|(gpu, size)| [gpu, 0, size]),
                address: ours.address.map(|_| [v[0], v[1], v[2], v[3], 0, 0, 0, 0]),
                stride: ours.stride.map(|_| [stride, 0]),
                range: Some((addr, size, None)),
                image: None, stamp: Some(([0; 12], true)), note: None, guest: false, handed: false,
            }
        };
        let mut release = Vec::new();
        // What a view made meanwhile changed, or the title wrote, was not the same to both.
        let same = self.batch_dependencies() == deps;
        for ((mut ours, plain, light, untyped), (index, slot)) in ours.into_iter().zip(before) {
            let (index, mut todays) = (*index, shown(*index, slot));
            // Today's scan leaves the record it read, passes over a slot whose writer is not done, and one of no view can leave
            // nothing.
            let same_slot = slot.as_ref().is_some_and(|slot| {
                let (record, read) = (slot[..12].try_into().expect("12 bytes"), [todays.stamp.map(|s| s.0), todays.note]);
                !guest_descriptors::unpublished_direct(record, Some(slot))
                    && (todays.handed || read.contains(&Some(record)) || read == [None; 2] && !todays.guest && slot[..4] != VIEW_TAG.to_le_bytes())
            });
            // The mark of a slot that the GPU has or has refused goes from the same bytes only while their writer has the check
            // away, but for a direct view that the CPU writes itself.
            let met = ours.guest && !todays.guest && todays.stamp.is_none_or(|s| !s.1) && slot.as_ref().is_some_and(valid_slot);
            let same_slot = same_slot && !met;
            let left = slot.as_ref().filter(|_| plain && todays.handed);
            if let Some(slot) = left { todays = translated(slot, &ours); }
            // `BAREMETAL_TYPED_ONCE` compares the rest of a texel buffer at the first command that reads it. That of a cached view
            // is what such a command would take, where today's scan has made a plain one. Where it has made the view again, it can
            // have another texture of the same texels: the backend lets go of those not asked for. (An image has no address.)
            let mut texels = ours.entry.filter(|entry| entry[1] != 0 && (plain || entry[0] != 0));
            // With `BAREMETAL_TEXELS_STAY` a slot that shows texels and is read again gives them to each slot of the same view that
            // is read after it, and today's scan reads all of them again. Ours may stay plain.
            let others = texels.is_none() && untyped && self.typed_once.stay.on()
                && ours.entry.is_some_and(|entry| entry[0] != 0) && todays.entry.is_some_and(|entry| entry[1] != 0);
            if others { texels = ours.entry; }
            if texels.is_some() {
                let size = if !plain && !others && todays.entry.is_some_and(|entry| entry[1] != 0) { !0 } else { 0xffff_ffff };
                for shown in [&mut ours, &mut todays] { shown.entry = shown.entry.map(|[gpu, _, words]| [gpu, 0, words & size]); }
            }
            // Today's scan gives a named buffer the stamp and the owner of one.
            let named = plain && slot.is_some_and(|s| s[12..16] == [0; 4]);
            // Any plain stamp will do: a slot whose writer is not done keeps the one it had.
            if plain { ours.stamp = Some(slot.filter(|_| named).map_or((todays.stamp.unwrap_or_default().0, true), |s| (std::array::from_fn(|i| s[i]), false))); }
            // Today's scan notes a slot without a view as seen, and first clears what a release or a late job of the GPU
            // left in its entry since.
            let noted = ours.note.is_none() && todays.note.is_some_and(|n| n[..4] != VIEW_TAG.to_le_bytes());
            if noted {
                todays.note = None;
                for shown in [&mut ours, &mut todays] { (shown.entry, shown.address, shown.stride) = (None, None, None); }
            }
            // The signature is from when the cache of views took it in, before a change next to its pages perhaps, or none.
            if let (Some(ours), Some(todays)) = (&mut ours.range, todays.range) && (light || named || ours.2.is_some()) { ours.2 = todays.2; }
            // The cache can have lost the view since.
            if light { heap.light.borrow_mut().unhide(index, ours == todays); }
            if ours == todays {
                if others {
                    frame_time::count(Metric::SlotOthersTexels, 1);
                    self.slots.others_texels.set(self.slots.others_texels.get() + 1);
                }
                if noted { heap.pending_mirror.borrow_mut().remove(&index); }
                if plain || light { heap.mirrored.borrow_mut().remove(&index); }
                if let Some(range) = ours.range.filter(|_| left.is_some()) {
                    heap.guest.borrow_mut().deactivate(index);
                    heap.title_views.borrow_mut().insert(index, range);
                }
                if plain { heap.pure.borrow_mut()[index / 64] |= 1 << (index % 64); }
                // SAFETY: as in `shown`.
                if let Some(entry) = texels.filter(|_| plain || light) { unsafe { entries.add(index).write(entry) }; }
                if light {
                    heap.images.borrow_mut().of.remove(&index);
                    heap.typed_pending.borrow_mut().set(index, false, false);
                }
                if light || named { release.push(index); }
            } else if same && !failed.contains(&index) {
                if !same_slot {
                    frame_time::count(Metric::SlotRewritten, 1);
                    let n = self.slots.rewritten.get() + 1;
                    self.slots.rewritten.set(n);
                    if n <= 64 {
                        tracing::warn!(
                            n, "BAREMETAL_SLOT_RUNS: slot {index} of the heap at {:#x} was written between the scans: {slot:x?}, {ours:x?}, today {todays:x?}",
                            heap.start
                        );
                    }
                    continue;
                }
                let open = heap.handed.borrow().unfinished(index);
                self.slot_differs(format_args!("slot {index} of the heap at {:#x}, GPU job open {open}: {slot:x?}, {ours:x?}, today {todays:x?}", heap.start));
            }
        }
        self.backend.release_entries(&heap.heap, &release);
        self.sweep(heap, &mut heap.light.borrow_mut());
    }

    /// `verify`: whether the tables of a command were all gathered, and whether a slot it is the first to reach, which
    /// today's scan would read now, still is as it was read.
    #[cold]
    pub(super) fn verify_covered(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        // Those the command was found covered under: a title thread can change a mapping right now.
        let Some(deps) = self.clean_tables.covered.get() else { return };
        if self.slots.reach.borrow().keeps == Some(true) { return self.verify_kept(root, binding, deps); }
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else { continue };
            let span = Self::table_span(heap, slot, *first, binding);
            let gaps = self.slot_gaps(heap, span.clone(), deps);
            if !gaps.is_empty() { self.slot_differs(format_args!("slots {gaps:?} of the heap at {:#x} were not read", heap.start)); }
            let mut kept = self.slots.kept.borrow_mut();
            let Some((_, slots, reached)) = kept.iter_mut().find(|k| k.0 == Rc::as_ptr(heap).cast()) else { continue };
            let from = slots.partition_point(|s| s.0 < span.start);
            for ((index, was), reached) in slots[from..].iter().zip(&mut reached[from..]).take_while(|(s, _)| s.0 < span.end) {
                let Some(was) = was.filter(|_| !std::mem::replace(reached, true)) else { continue };
                let now = self.read_guest_slot(heap, *index, true);
                if now == Some(was) { continue; }
                frame_time::count(Metric::SlotRaced, 1);
                let declared = self.slots.declared.borrow().iter().any(|d| d.0 == Rc::as_ptr(heap).cast() && d.1.contains(index));
                if declared { frame_time::count(Metric::SlotRacedUsed, 1); }
                let n = self.slots.raced.get() + 1;
                self.slots.raced.set(n);
                if n <= 16 || declared && n <= 1000 {
                    tracing::warn!(
                        n, declared, table = *first, reads = table_check_count(slot, binding, 0),
                        "BAREMETAL_SLOT_RUNS: raced slot {index} of the heap at {:#x}: {was:x?}, now {now:x?}", heap.start
                    );
                }
            }
        }
        self.remirror_tables(root, binding);
    }

    fn slot_differs(&self, what: std::fmt::Arguments<'_>) {
        frame_time::count(Metric::SlotDiffers, 1);
        let n = self.slots.differs.get() + 1;
        self.slots.differs.set(n);
        #[cfg(test)]
        self.slots.last.replace(what.to_string());
        if n <= 256 { tracing::warn!(n, "BAREMETAL_SLOT_RUNS: {what}"); }
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct_vsharp::tests::{DirectRecording, cbv_vsharp, setup_direct_host, struct_vsharp, write_guest_slot};
    use super::slot_threads::Threads;
    use super::*;
    use crate::descriptor::View;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use PrepMode::{Off, On, Verify};

    #[test]
    fn slot_kinds_partition_wanted_slots_before_overwriting() {
        let mut found = Found::default();
        found.kinds(0b1111, 0b1110, 0b1010);
        found.kinds(1 << 63, 0, 0);
        assert_eq!((found.empty_before, found.unchanged, found.changed), (2, 2, 1));
    }

    /// `0..n`, repeatable by seed.
    pub(super) fn random(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move |n| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 8) % n
        }
    }

    #[test]
    fn the_runs_hold_each_wanted_slot_once_and_the_typed_ones_as_their_tables_say() {
        let mut wanted = Wanted::default();
        for seed in 1..200 {
            let mut random = random(seed);
            let count = 1 + random(9000) as usize;
            wanted.fit(count);
            let (mut slots, mut typed) = (vec![false; count], vec![false; count]);
            for _ in 0..random(12) {
                let start = random(count as u64) as usize;
                let span = start..(start + 1 + random(300) as usize).min(count);
                let promote = match random(3) {
                    0 => TypedPromote::None,
                    1 => TypedPromote::All,
                    _ => TypedPromote::Mask(start, random(u64::MAX)),
                };
                wanted.add(span.clone(), promote);
                for i in span {
                    slots[i] = true;
                    typed[i] |= promote.wants(i);
                }
            }
            wanted.sort();
            let (mut read, mut last) = (vec![false; count], None);
            wanted.runs(|run| {
                assert!(!run.is_empty() && last.is_none_or(|end| end < run.start), "in order and apart");
                last = Some(run.end);
                read[run].fill(true);
            });
            assert_eq!(read, slots);
            for i in (0..count).filter(|&i| slots[i]) {
                assert_eq!(TypedPromote::Slots(&wanted.typed).wants(i), typed[i], "slot {i}");
            }
            wanted.clear();
            assert!(wanted.slots.iter().chain(&wanted.typed).chain(&wanted.words).all(|w| *w == 0) && wanted.list.is_empty());
        }
    }

    pub(super) struct World {
        pub(super) records: Box<[[u32; 8]; 200]>,
        pub(super) host: NativeHost<DirectRecording>,
        pub(super) heap: Rc<NativeHeap<DirectRecording>>,
    }

    /// Resources of the title, with a version as `Rc` for each time one is registered.
    pub(super) const TEXTURES: [usize; 3] = [0x51_0710_0000, 0x51_0720_0000, 0x51_0730_0000];

    impl World {
        /// With the two switches as given.
        pub(super) fn new((mode, light): (PrepMode, bool)) -> Self {
            let mut records = Box::new([[0u32; 8]; 200]);
            let (mut host, heap) = setup_direct_host(&mut records[..]);
            host.slots = SlotRuns::new(mode, light);
            // Its kill switch is tested in typed_once.rs; what these tests expect needs it on.
            host.typed_once.keep_views = true;
            host.memory.mapped(0x7002_0000, 0x2_0000, &pool(2), 0);
            Self { records, host, heap }
        }

        /// With `BAREMETAL_SLOT_NAMED` too.
        pub(super) fn names(mut self) -> Self {
            self.host.slots.named = true;
            self
        }

        /// With the title's pools in pieces of so many title pages, and `BAREMETAL_SLOT_PIECES`.
        pub(super) fn cut(&mut self, pages: u64) {
            self.host.pool_chunks.set_chunk_bytes_for_test(pages << PAGE);
            self.host.slots.pieces = true;
        }

        pub(super) fn record(&self, index: usize, view: &View) { crate::descriptor::record(self.heap.start + index as u64 * 32, view.clone()); }

        /// Whether slot `index` names a view that is no direct record's, and one of a typed buffer.
        fn named_view(&self, index: usize) -> Option<bool> {
            let mut record = [0; 12];
            for (bytes, dword) in record.chunks_exact_mut(4).zip(&self.records[index]) { bytes.copy_from_slice(&dword.to_le_bytes()); }
            crate::descriptor::view_records().get(record).ok().map(|view| matches!(view, View::Placed(..)))
        }

        /// A dispatch over each of `tables`: its first slot, its slots and those read as typed buffers.
        pub(super) fn list(&self, tables: &[(usize, usize, Option<u64>)]) -> NativeList<DirectRecording> {
            let mut list = NativeList::default();
            for &(at, slots, typed) in tables {
                let binding = Binding {
                    table_entries: vec![(0, slots)],
                    typed_buffers: typed.is_some(),
                    typed_buf_masks: typed.map(|mask| std::array::from_fn(|slot| if slot == 0 { mask } else { 0 })),
                    ..Binding::default()
                };
                list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(binding) }));
                list.set_compute_root_table(0, &self.heap, at);
                list.dispatch(1, 1, 1).unwrap();
            }
            list
        }

        /// Entry `index` with all that the host keeps of it. (Not the address of a buffer of this host's own.)
        fn kept(&self, index: usize) -> impl PartialEq + std::fmt::Debug + use<> {
            let (heap, guest) = (&self.heap, self.heap.guest.borrow());
            (
                (self.host.backend.argument_words(&heap.heap, index).map(|w| w[1]), self.shown(index), heap.title_views.borrow().get(&index).copied()),
                [guest.word(index / 64) >> (index % 64) & 1 != 0, guest.promoted(index), heap.is_pure(index), heap.light.borrow().word(index / 64) >> (index % 64) & 1 != 0],
                (heap.mirrored.borrow().get(&index).map(|s| s.record), heap.pending_mirror.borrow().get(&index).map(|n| n.0)),
                heap.images.borrow_mut().of.get(&index).copied(),
            )
        }

        /// The entry the GPU makes of a buffer view.
        pub(super) fn entry_of(&self, v: [u32; 4]) -> [u64; 3] {
            let (addr, size, _) = vsharp_range(v);
            self.host.memory.mapping_at(addr).map_or([0; 3], |m| [m.base as u64 + m.offset + (addr - m.at), 0, size])
        }

        /// The GPU runs its oldest job, if it has one.
        pub(super) fn run_job(&self) -> bool {
            let backend = &self.host.backend;
            let Some(job) = backend.jobs.borrow_mut().as_mut().and_then(VecDeque::pop_front) else { return false };
            let (entries, _) = backend.direct_pool_slots_ptr(&self.heap.heap).unwrap();
            // SAFETY: only this thread uses the heap, and a job names entries of it.
            for entry in job { unsafe { entries.add(entry.index as usize).write(self.entry_of(entry.v)) }; }
            backend.ran.set(backend.ran.get() + 1);
            true
        }

        pub(super) fn submit(&self, tables: &[(usize, usize, Option<u64>)]) {
            self.host.execute(&(), &[&self.list(tables)], &[], &[]).unwrap();
        }

        /// Whether slot `index` holds a view and its writer is done with it; `None` for no view.
        pub(super) fn holds_view(&self, index: usize) -> Option<bool> {
            let slot = self.records[index];
            let mut done = slot;
            write_guest_slot(&mut done, slot[1], slot[2], [slot[4], slot[5], slot[6], slot[7]]);
            if slot[1] == u32::MAX { (slot[0] == VIEW_TAG).then_some(slot == done) } else { self.named_view(index).map(|_| true) }
        }

        /// The key of the texture entry `index` shows.
        fn shown_texture(&self, index: usize) -> Option<usize> {
            let [_, texture, _] = self.host.backend.argument_words(&self.heap.heap, index).unwrap();
            TEXTURES.into_iter().find(|key| texture as usize & !0xff == *key)
        }

        /// Whether entry `index` is a texel buffer, which `write_typed_buffer` marks with a texture of 1.
        pub(super) fn promoted(&self, index: usize) -> bool { self.host.backend.argument_words(&self.heap.heap, index).unwrap()[1] == 1 }

        /// Whether slot `index` holds a direct view that the GPU does not translate.
        fn by_cpu(&self, index: usize) -> bool {
            let guest = self.heap.guest.borrow();
            guest.word(index / 64) >> (index % 64) & 1 != 0 && !guest.claims(index) && !guest.promoted(index)
        }

        pub(super) fn is_typed(&self, index: usize) -> bool {
            let mut tail = [0; 16];
            for (bytes, dword) in tail.chunks_exact_mut(4).zip(&self.records[index][4..]) { bytes.copy_from_slice(&dword.to_le_bytes()); }
            is_typed_candidate_v(&tail)
        }

        fn range(&self, index: usize) -> Option<(u64, u64)> { self.heap.title_views.borrow().get(&index).map(|v| (v.0, v.1)) }

        /// Entry `index` with its rows of the two tables and whether the GPU translates it, and its title range. Not the
        /// range's signature, which a retry left from an older view can add to an entry that stays the same.
        pub(super) fn shown(&self, index: usize) -> (([u64; 3], [u32; 8], u32, bool), Option<(u64, u64)>) {
            let (a, s) = (self.heap.addresses.borrow(), self.heap.strides.borrow());
            // SAFETY: `setup_direct_host` made both tables with a row for each entry.
            let (address, stride) = unsafe {
                (
                    a.as_ref().unwrap().ptr().cast::<[u32; 8]>().add(index).read(),
                    s.as_ref().unwrap().ptr().cast::<u32>().add(index).read(),
                )
            };
            let mut entry = self.host.backend.argument_words(&self.heap.heap, index).unwrap();
            // Above the pools: the null view or a span, buffers of this host's own.
            entry[0] = entry[0].min(1 << 32);
            if self.promoted(index) { entry = [entry[0], 0, entry[2] & 0xffff_ffff]; }
            if entry == [1 << 32, 0, 0] && address == [0; 8] { entry = [0; 3]; }
            // One of an older view can outlive an empty slot with the switch off, and is not used where the GPU translates.
            let (claimed, at) = (self.heap.guest.borrow().claims(index), vsharp_range(address[..4].try_into().unwrap()).0);
            let range = self.range(index).filter(|r| r.0 == at && !claimed);
            ((entry, address, stride, claimed), range)
        }
    }

    pub(super) fn texture_view(key: usize, writes: bool) -> View {
        if writes { View::Unordered(key, 0, None) } else { View::Shader(key, None) }
    }

    /// A buffer of four floats an element.
    pub(super) fn typed_view(at: u64, elements: u32) -> View {
        let (mut res, mut desc) = ([0; 14], [0; 16]);
        res[0] = 1;
        (desc[0], desc[1], desc[6], desc[10], desc[11]) = (2, 1, elements, at as u32, (at >> 32) as u32);
        View::Placed(false, res, desc)
    }

    pub(super) fn pool(id: usize) -> PoolInfo {
        PoolInfo { id, base: 0x2000_0000 * id + 0x1000_0000, len: 0x4_0000, memory_entry: None }
    }

    /// Slots of every kind, tables and mappings changing at random: after each submission a host shows the same with the
    /// switch off, on, changing between the two, and comparing.
    #[test]
    fn every_submission_shows_what_the_scan_of_each_table_shows() {
        let (mut plain, mut named, mut light, mut let_off, mut others, mut apart, mut texelled) = (0, 0, 0, 0, 0, 0, 0);
        let mut in_pieces = 0;
        for seed in 1..=80 {
            let mut random = random(seed);
            let (mut unsure, mut empty, mut texels, mut unread) = ([false; 200], [false; 200], [false; 200], [false; 200]);
            let mut worlds = [(Off, false), (On, true), (Verify, true), (On, false), (On, true)].map(|switches| World::new(switches).names());
            // The last one reads with several threads what the second reads with one: all is the same, also what the rest lets off.
            worlds[4].host.slots.threads = Threads::new([1, 2, 4, 8][seed as usize % 4], false, 1);
            worlds[4].host.slots.threads.after_others.set(true);
            if seed % 2 == 0 { worlds[2].host.slots.threads = Threads::new(4, true, 1); }
            // In every other seed the cache of views is soon full. The first world then clears it, the others keep what is in use.
            if seed % 2 == 0 { worlds.iter_mut().for_each(|w| w.host.mirror_cache_limit = 4); }
            worlds[1..].iter_mut().for_each(|w| w.host.mirror_cache_keep = true);
            // And in every third typed views stay texel buffers.
            if seed % 3 == 0 { worlds[1..].iter_mut().for_each(|w| w.host.typed_once.stay.mode = Verify); }
            // The last ones have their pools in pieces, of one title page or two.
            let pieces = seed > 60;
            if pieces { worlds.iter_mut().for_each(|w| w.cut(1 + seed % 2)); }
            let mut left = [[None; 200]; 4];
            let mut alive = [false; TEXTURES.len()];
            for step in 0..50u32 {
                for (key, alive) in TEXTURES.into_iter().zip(&mut alive) {
                    match random(if *alive { 30 } else { 3 }) {
                        0 if *alive => {
                            for world in &worlds { world.host.release_resource(key); }
                            crate::descriptor::forget(key);
                            *alive = false;
                        }
                        1 => {
                            for world in &worlds {
                                world.host.register_texture(key, &Rc::new(key + step as usize));
                                world.host.remirror_shown(key);
                            }
                            *alive = true;
                        }
                        _ => {}
                    }
                }
                for _ in 0..random(24) {
                    let (index, kind, generation) = (random(200) as usize, random(24), 1 + random(3) as u32);
                    let at = 0x7000_0000 + random(4) * 0x1_0000 + random(256) * 256;
                    // Two title pages at most: which of several spans holds a view of one pool's end is up to a hash map.
                    let longest = if random(4) == 0 { 4000 } else { 180 };
                    let (size, from) = (16 * (1 + random(longest) as u32), random(200) as usize);
                    let stride = [4, 8, 16, 32, 48][random(5) as usize];
                    // Few of the views the host caches, so that most slots that name one are not the first.
                    let few = size as usize / 16 % 3;
                    let view = match kind {
                        11 => View::Constant(at, size),
                        12..=16 if alive[few] => texture_view(TEXTURES[few], kind == 16),
                        _ => typed_view(0x7000_0000 + few as u64 * 0x1_8000, 64),
                    };
                    (texels[index], unread[index]) = (false, true);
                    for world in &mut worlds {
                        let copied = world.records[from];
                        let slot = &mut world.records[index];
                        match kind {
                            0..=3 => write_guest_slot(slot, u32::MAX, generation, cbv_vsharp(at, size)),
                            4 | 5 => write_guest_slot(slot, u32::MAX, generation, struct_vsharp(at, size.div_ceil(stride), stride)),
                            6 => write_guest_slot(slot, u32::MAX, generation, NULL_VSHARP),
                            7 => *slot = [0; 8],
                            8 => *slot = [from as u32, 0, 0, 0, 0, 0, 0, 0],
                            9 => *slot = [0x1234_5678, generation, size, stride, 0, 0, 0, 0],
                            // Its writer is not done.
                            10 => slot[4] ^= 0x100,
                            11..=20 => world.record(index, &view),
                            _ => *slot = copied,
                        }
                    }
                }
                if random(4) == 0 {
                    let (page, id, offset) = (0x7000_0000 + random(4) as usize * 0x1_0000, 1 + random(3) as usize, random(4) as usize * 0x1_0000);
                    let (len, change) = (0x1_0000 * (1 + random(2) as usize), random(8));
                    texels.fill(false);
                    for world in &worlds {
                        match change {
                            0 => world.host.memory.unmapped(page, len),
                            1 => world.host.memory.pool_released(&pool(id)),
                            _ => world.host.memory.mapped(page, len.min(0x4_0000 - offset), &pool(id), offset),
                        }
                    }
                }
                // Code that goes by stamps asks for some entries between two submissions.
                for _ in 0..random(3) {
                    let index = random(200) as usize;
                    if worlds[0].holds_view(index) != Some(true) { continue; }
                    for world in &worlds { let _ = world.host.mirror(world.heap.start + index as u64 * 32); }
                }
                let slots = &mut worlds[3].host.slots;
                (slots.mode, slots.light, slots.named) = [(Off, false, false), (On, false, true), (On, true, false), (On, true, true)][random(4) as usize];
                let tables: Vec<_> = (0..random(8))
                    .map(|_| {
                        let (at, slots) = (random(200) as usize, 1 + random(90) as usize);
                        // Only slots that hold such a view: the note of an older one can outlive it, with the switch off too.
                        let typed = (at..(at + 64).min(200)).filter(|&i| worlds[0].is_typed(i) || worlds[0].named_view(i) == Some(true)).fold(0, |mask, i| mask | 1 << (i - at));
                        (at, slots, (random(3) == 0).then(|| typed & random(u64::MAX)))
                    })
                    .collect();
                for world in &worlds { world.submit(&tables); }
                for index in 0..200 {
                    let shown = [0, 1, 2, 3].map(|n| worlds[n].shown(index));
                    let (view, read) = (worlds[0].holds_view(index), tables.iter().any(|t| (t.0..t.0 + t.1.max(16)).contains(&index)));
                    // Of a slot read without a view the switch also clears the entry and its range, if nothing has cleared the rows
                    // before. With it off the rows can be an older view's.
                    if read { (empty[index], unread[index]) = (view.is_none(), false); }
                    // A texture that was in the slot once and is registered anew can give one that is not read back to the GPU.
                    let words = |n: usize| (shown[n].0.0, shown[n].0.1, shown[n].0.2);
                    let same = (0..4).all(|n| shown[n] == shown[0] || !read && words(n) == words(0) || empty[index] && [[0; 3], words(0).0].contains(&words(n).0) && (shown[n].0.3, shown[n].1) == (false, None));
                    let mut starts = shown.iter().flat_map(|s| [vsharp_range(s.0.1[..4].try_into().unwrap()).0, s.1.map_or(0, |range| range.0)]);
                    // A view that starts in a gap shows the zeros of the null view, or of a longer view's span if one was made
                    // before it: that hangs on the order, and on that of a hash map, with the switch off too. The null view also
                    // leaves a note for which a later mapping writes the slot again, read or not, and files its range. And no
                    // shader may read a slot whose writer is not done. Such a slot counts again once a table reads a view there.
                    // What an entry shows until its view can be made is left over from others.
                    let waits = view.is_some() && worlds.iter().all(|w| w.heap.pending_mirror.borrow().contains_key(&index));
                    let undefined = waits || view == Some(false) || starts.any(|at| at != 0 && worlds[0].host.memory.mapping_at(at).is_none());
                    // What such a view may leave behind besides, by the order it was read in.
                    let noted = [0, 1, 2, 3].map(|n| {
                        let (heap, bit) = (&worlds[n].heap, 1 << (index % 64));
                        (heap.unmapped.borrow().contains_key(&index), heap.guest.borrow().word(index / 64) & bit, heap.typed_pending.borrow().contains(index),
                         (worlds[n].range(index), heap.spanned.borrow().contains_key(&index)))
                    });
                    // By an older range or span a slot may be written again, read or not.
                    let ranges = noted.iter().any(|n| n.3 != noted[0].3);
                    unsure[index] = undefined || ranges || unsure[index] && !(same && noted.iter().all(|n| *n == noted[0]));
                    // A texture registered anew can show its new view early in a slot that it was in before.
                    let skip = undefined || unread[index] || unsure[index] && (!(read && view.is_some()) || shown.iter().all(|s| s.0 == shown[0].0));
                    let_off += u32::from(skip && !same);
                    assert!(same || skip, "seed {seed}, step {step}, slot {index}: {shown:x?}");
                    let (alone, threads) = (worlds[1].kept(index), worlds[4].kept(index));
                    apart += u32::from(threads != alone);
                    assert!(threads == alone || skip, "seed {seed}, step {step}, slot {index}: {threads:x?}, on one thread {alone:x?}");
                    // The scan of a table can take back what a table before it needs, so the switch may show more of them. The GPU
                    // may still run a command that needs one while the slot is read for others.
                    texels[index] |= tables.iter().any(|t| (t.0..t.0 + t.1.clamp(16, 64)).contains(&index) && t.2.is_some_and(|m| m >> (index - t.0) & 1 != 0));
                    if undefined || view.is_none() { texels[index] = false; }
                    let lost = texels[index] && worlds[0].promoted(index) && !worlds.iter().all(|w| w.promoted(index));
                    assert!(!lost, "seed {seed}, step {step}, slot {index} is no texel buffer");
                }
                let pure = (0..200).filter(|&i| worlds[1].heap.is_pure(i)).count();
                *(if pieces { &mut in_pieces } else { &mut plain }) += pure;
                named += (0..200).filter(|&i| worlds[1].heap.is_pure(i) && worlds[1].named_view(i).is_some()).count();
                light += worlds[1].heap.light.borrow().bits().iter().map(|word| word.count_ones()).sum::<u32>();
                for (world, left) in worlds.iter().zip(&mut left) {
                    for (index, left) in left.iter_mut().enumerate() {
                        // The GPU writes an entry it translates before a command reads it, or the title empties the slot first.
                        let entry = world.host.backend.argument_words(&world.heap.heap, index);
                        *left = if world.heap.guest.borrow().claims(index) { entry } else { left.filter(|e| Some(*e) == entry) };
                        let gone = world.shown_texture(index).is_some_and(|key| !world.host.texture_in_use(key));
                        assert!(!gone || left.is_some(), "seed {seed}, step {step}, slot {index}");
                    }
                }
                assert_eq!(worlds[2].host.slots.differs.get(), 0, "seed {seed}, step {step}: {}", worlds[2].host.slots.last.borrow());
                assert_eq!(worlds[2].host.slots.rewritten.get(), 0, "nobody writes between the scans: seed {seed}, step {step}");
                assert_eq!(worlds[2].host.slots.threads.differs.get(), 0, "seed {seed}, step {step}");
                assert!(worlds.iter().all(|w| w.host.typed_once.stay.misfits.get() == 0), "seed {seed}, step {step}");
            }
            others += worlds[4].host.slots.threads.used.get();
            texelled += worlds[2].host.slots.others_texels.get();
        }
        // Others that take but the first share of each list, and leave the rest, still read 50,777 slots.
        assert!(
            plain > 70_000 && named > 5_000 && light > 20_000 && let_off < 5_000 && others > 10_000 && apart < 100 && texelled > 100,
            "of 800,000 slots {plain} were pure, {named} of them named, and {light} light, {let_off} differed and were let off, {others} read by other threads, {apart} otherwise than on one, {texelled} made texel buffers after others by today's scan alone"
        );
        assert!(in_pieces > 20_000, "of 200,000 slots over pieces only {in_pieces} were pure");
    }

    /// `BAREMETAL_SLOT_PIECES`: each view lands in a buffer that holds all of it: that of its piece, one of its own across a
    /// border, one of a piece wrapped later, and none of a pool that was let go.
    #[test]
    fn a_view_of_a_pool_in_pieces_lands_in_the_buffer_of_its_piece() {
        for (mode, pieces) in [(On, false), (On, true), (Verify, true)] {
            let mut world = World::new((mode, true)).names();
            world.cut(1);
            world.host.slots.pieces = pieces;
            world.host.backend.inner.apart.set(true);
            let show = |world: &mut World, views: &[(usize, u64, u32)], pure: &[usize]| {
                for &(index, at, size) in views { write_guest_slot(&mut world.records[index], u32::MAX, index as u32 + 1, cbv_vsharp(at, size)); }
                world.submit(&[(0, 8, None)]);
                for &(index, at, size) in views {
                    let m = world.host.memory.mapping_at(at).unwrap();
                    let host = m.base + (m.offset + at - m.at) as usize;
                    let [gpu, _, shown] = world.host.backend.argument_words(&world.heap.heap, index).unwrap();
                    let wraps = world.host.backend.inner.wraps.borrow();
                    let (from, len) = wraps[(gpu >> 32) as usize - 1];
                    assert_eq!((gpu as u32 as usize, shown), (host, u64::from(size)), "slot {index}");
                    assert!(from <= host && host + size as usize <= from + len, "slot {index}, {host:#x} in {from:#x} + {len:#x}");
                    assert_eq!(world.heap.is_pure(index), pieces && pure.contains(&index), "slot {index}, {mode:?}");
                }
                assert_eq!(world.host.slots.differs.get(), 0, "{}", world.host.slots.last.borrow());
            };
            // Pool 2 lies at 0x7002_0000, two pages of its four. The third view ends in the page that a piece shows of the next
            // one, the fourth beyond.
            world.host.memory.mapped(0x7010_0000, 0x4_0000, &pool(2), 0);
            let whole = [(0, 0x7000_0100, 256), (1, 0x7001_0100, 256), (2, 0x7000_ff00, 0x200), (3, 0x7010_8000, 0x1_c000)];
            show(&mut world, &whole, &[0, 1]);
            let had = |world: &World, id: usize| world.host.pool_chunks.borrow_buffers().unwrap().keys().filter(|key| key.0 == id).count();
            assert_eq!(had(&world, 1), 2);
            let before = had(&world, 2);
            show(&mut world, &[(4, 0x7013_0100, 256)], &[4]);
            assert_eq!(had(&world, 2), before + 1, "a piece wrapped later");
            // A range with a pool of its own is one buffer, whatever piece a view starts in.
            let own = PoolInfo { id: crate::native::memory::own_range::next_id(), ..pool(4) };
            world.host.memory.mapped(0x7020_0000, 0x4_0000, &own, 0);
            show(&mut world, &[(5, 0x7022_0100, 256), (6, 0x7020_ff00, 0x2_0000)], &[5]);
            assert_eq!(had(&world, own.id), 0);
            // The title lets pool 1 go and gives its addresses to another.
            world.host.memory.pool_released(&PoolInfo { id: 1, base: 0x3000_0000, len: 0x2_0000, memory_entry: None });
            world.host.memory.mapped(0x7000_0000, 0x2_0000, &pool(3), 0x1_0000);
            show(&mut world, &whole, &[0, 1]);
            assert_eq!((had(&world, 1), had(&world, 3)), (0, 2));
            // Not written again by the title, but moved with its pages.
            world.host.memory.mapped(0x7000_0000, 0x1_0000, &pool(3), 0x3_0000);
            show(&mut world, &[], &[]);
            assert_eq!(world.host.backend.argument_words(&world.heap.heap, 0).unwrap()[0] as u32, 0x7003_0100);
        }
    }

    /// `BAREMETAL_LOST_WRAPS`: an entry that the read writes itself owns nothing, so the span it showed before must go.
    #[test]
    fn an_entry_written_without_a_stamp_lets_its_old_span_go() {
        for on in [false, true] {
            for emptied in [false, true] {
                let mut world = World::new((On, true)).names();
                world.host.lost_wraps = on.then(Default::default);
                world.host.slots.pieces = on;
                world.heap.spanned.borrow_mut().dropped = on.then(Vec::new);
                world.host.backend.jobs.replace(Some(VecDeque::new()));
                for (page, id) in [(0x7004_0000, 2), (0x7005_0000, 3)] { world.host.memory.mapped(page, 0x1_0000, &pool(id), 0); }
                world.record(0, &View::Constant(0x7004_8000, 0x1_0000));
                write_guest_slot(&mut world.records[1], u32::MAX, 1, struct_vsharp(0x7000_0400, 32, 8));
                world.submit(&[(0, 2, None)]);
                let holds = |world: &World| world.heap.heap.entries.borrow().contains_key(&0);
                assert!(world.heap.spanned.borrow().contains_key(&0) && holds(&world));
                // The slot loses its view outside a submission, or gets one that cannot be made yet.
                if emptied {
                    world.records[0] = [0; 8];
                    assert!(!world.host.mirror(world.heap.start).unwrap());
                } else {
                    world.record(0, &texture_view(TEXTURES[0], false));
                    world.submit(&[(0, 1, None)]);
                }
                world.submit(&[(2, 1, None)]);
                assert!(holds(&world), "the work before may read it");
                write_guest_slot(&mut world.records[0], u32::MAX, 2, cbv_vsharp(0x7000_0400, 256));
                world.submit(&[(0, 1, None)]);
                assert!(world.heap.is_pure(0));
                while world.run_job() {}
                for _ in 0..3 { world.submit(&[(2, 1, None)]); }
                assert_eq!(holds(&world), !on, "emptied: {emptied}");
                assert_eq!(world.shown(0).0.0, [0x3000_0400, 0, 256]);
            }
        }
    }

    #[test]
    fn the_cpu_keeps_the_texel_buffer_of_a_direct_view_that_it_writes_again() {
        let mut world = World::new((Off, false));
        // The GPU of these tests refuses every such view. From then on the CPU writes the entry at each scan.
        for index in [0, 100] { write_guest_slot(&mut world.records[index], u32::MAX, 1, struct_vsharp(0x7000_0400, 32, 8)); }
        world.submit(&[(0, 1, None)]);
        world.submit(&[(0, 1, Some(1)), (0, 1, None), (100, 1, Some(1))]);
        assert!(world.by_cpu(0) && world.promoted(0), "the GPU has yet to run the command that reads it as typed");
        // Slot 100 is refused only now: a texel buffer is not handed to the GPU until a mapping changes.
        world.host.memory.mapped(0x7003_0000, 0x1_0000, &pool(2), 0);
        world.submit(&[(100, 1, None)]);
        assert!(world.by_cpu(100) && world.promoted(100));
        write_guest_slot(&mut world.records[0], u32::MAX, 2, struct_vsharp(0x7000_0400, 64, 8));
        world.submit(&[(0, 1, None)]);
        assert!(!world.promoted(0), "a new view");
    }

    #[test]
    fn a_buffer_read_as_typed_stays_a_texel_buffer_for_later_tables() {
        let mut world = World::new((On, true));
        let register = |world: &World| {
            world.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]));
            world.host.remirror_shown(TEXTURES[0]);
        };
        register(&world);
        world.record(0, &texture_view(TEXTURES[0], false));
        world.submit(&[(0, 1, None)]);
        world.host.release_resource(TEXTURES[0]);
        write_guest_slot(&mut world.records[0], u32::MAX, 1, struct_vsharp(0x7000_0400, 32, 8));
        world.submit(&[(0, 1, Some(1))]);
        assert!(world.promoted(0));
        // The new texture there takes the stamps of all slots that showed the old one.
        register(&world);
        assert!(world.heap.mirrored.borrow().get(&0).is_none());
        world.submit(&[(0, 1, None)]);
        assert!(world.promoted(0), "the GPU may still run the command that reads it as typed");
        write_guest_slot(&mut world.records[0], u32::MAX, 2, struct_vsharp(0x7000_0480, 32, 8));
        world.submit(&[(0, 1, None)]);
        assert!(!world.promoted(0) && world.heap.is_pure(0), "a new view");
    }

    #[test]
    fn a_buffer_that_a_record_names_is_read_as_a_direct_one() {
        let shown = [(Off, false), (On, true), (Verify, true)].map(|switches| {
            let mut world = World::new(switches).names();
            for index in 0..2 { world.record(index, &View::Constant(0x7000_0400, 256)); }
            world.submit(&[(0, 1, None)]);
            assert_eq!(world.shown(0).0.0, [0x3000_0400, 0, 256]);
            assert_eq!(world.heap.is_pure(0), switches.1);
            assert_eq!(world.heap.mirrored.borrow().get(&0).is_none(), switches.1);
            // It goes with the title's pages, read or not.
            world.host.memory.mapped(0x7000_0000, 0x1_0000, &pool(2), 0);
            world.submit(&[(1, 1, None)]);
            let shown = [world.shown(0), world.shown(1)];
            assert_eq!(shown[0].0.0, [0x5000_0400, 0, 256]);
            world.records[1] = [0; 8];
            world.submit(&[(0, 2, None)]);
            assert_eq!(world.host.slots.differs.get(), 0, "{}", world.host.slots.last.borrow());
            // The switch also clears the entry of an empty slot.
            assert!(!switches.1 || world.shown(1).0.0 == [0; 3]);
            (shown, world.shown(0))
        });
        assert!(shown[1] == shown[0] && shown[2] == shown[0], "{shown:x?}");
    }

    /// `BAREMETAL_MIRROR_CACHE_KEEP`: `verify` makes a view again that stayed in a full cache, so it finds a wrong one.
    #[test]
    fn verify_finds_a_wrong_view_that_stayed_in_a_full_cache() {
        for wrong in [false, true] {
            let mut world = World::new((Verify, true));
            (world.host.mirror_cache_limit, world.host.mirror_cache_keep) = (4, true);
            for (index, key) in TEXTURES.into_iter().enumerate() {
                world.host.register_texture(key, &Rc::new(key));
                world.record(index, &texture_view(key, false));
            }
            for index in 3..5 { world.record(index, &typed_view(0x7000_0000 + index as u64 * 1024, 64)); }
            world.submit(&[(0, 4, None)]);
            let [first, second] = [0, 32].map(|at| record_at(world.heap.start + at));
            let other = world.host.mirror_cache.borrow().get(&second).unwrap().clone();
            if wrong { world.host.mirror_cache.borrow_mut().insert(first, other); }
            world.submit(&[(4, 1, None)]);
            assert!(world.host.mirror_cache.borrow().get(&first).unwrap().kept.get(), "it is in use");
            world.records[5] = world.records[0];
            // The light view is looked up again.
            world.host.register_texture(1, &Rc::new(1));
            world.submit(&[(5, 1, None)]);
            assert_eq!((world.host.slots.differs.get(), world.shown_texture(5)), (wrong.into(), Some(TEXTURES[0])), "{}", world.host.slots.last.borrow());
        }
    }

    #[test]
    fn a_texture_that_goes_leaves_the_buffers_named_by_their_address() {
        let mut world = World::new((On, true)).names();
        world.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]));
        world.record(0, &typed_view(0x7000_0000, 64));
        world.submit(&[(0, 1, Some(1))]);
        world.records[1] = world.records[0];
        world.host.release_resource(TEXTURES[0]);
        let made = world.host.typed_views();
        world.submit(&[(0, 2, None)]);
        assert!(world.promoted(0) && world.promoted(1), "one that no command reads as typed shows it too");
        assert_eq!((world.heap.light.borrow().word(0), world.host.typed_views()), (2, made));
        // `verify` makes one that outlived a texture again, so it finds a wrong one in the cache too.
        let mut world = World::new((Verify, true)).names();
        world.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]));
        for (index, at) in [0x7000_0000, 0x7001_0000].into_iter().enumerate() { world.record(index, &typed_view(at, 64)); }
        world.submit(&[(0, 2, None)]);
        let [first, second] = [0, 32].map(|at| record_at(world.heap.start + at));
        let other = world.host.mirror_cache.borrow().get(&second).unwrap().clone();
        world.host.mirror_cache.borrow_mut().insert(first, other);
        world.records[2] = world.records[0];
        world.host.release_resource(TEXTURES[0]);
        world.submit(&[(2, 1, None)]);
        assert_eq!((world.host.slots.differs.get(), world.shown(2).0.0[0]), (1, 0x3000_0000));
        // The one made again can have another texture of the same texels, not one that starts elsewhere in it.
        for (word, change, differs) in [(1, 7, 0), (2, 1 << 32, 1)] {
            let world = World::new((Verify, true)).names();
            world.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]));
            world.record(0, &typed_view(0x7000_0000, 64));
            world.submit(&[(0, 1, Some(1))]);
            let entries = world.host.backend.direct_pool_slots_ptr(&world.heap.heap).unwrap().0;
            // SAFETY: slot 0 has an entry, which only this thread uses.
            unsafe { (*entries)[word] += change };
            world.host.release_resource(TEXTURES[0]);
            world.submit(&[(0, 1, Some(1))]);
            assert_eq!(world.host.slots.differs.get(), differs, "{}", world.host.slots.last.borrow());
        }
    }

    #[test]
    fn verify_knows_a_texel_buffer_that_the_command_makes_again() {
        let mut world = World::new((Verify, true));
        world.record(0, &typed_view(0x7000_0000, 64));
        world.submit(&[(0, 1, Some(1))]);
        world.records[1] = world.records[0];
        world.submit(&[(0, 2, Some(3))]);
        assert_eq!(world.heap.light.borrow().word(0), 2);
        // The new view finds the cache full, which empties it. The mapping cuts off the end of the one that holds the other, which
        // gives its range a new signature.
        world.host.mirror_cache_limit = 1;
        world.host.memory.mapped(0x7001_0000, 0x1_0000, &pool(2), 0);
        world.record(0, &typed_view(0x7000_8000, 64));
        world.submit(&[(0, 2, Some(3))]);
        assert!(world.promoted(1) && world.host.slots.differs.get() == 0, "{}", world.host.slots.last.borrow());
    }

    #[test]
    fn verify_counts_an_entry_that_differs_and_keeps_todays() {
        // The second is one that today's scan leaves to the GPU.
        for view in [cbv_vsharp(0x7000_0400, 256), struct_vsharp(0x7000_0400, 32, 8)] {
            let mut world = World::new((Verify, true));
            write_guest_slot(&mut world.records[0], u32::MAX, 1, view);
            write_guest_slot(&mut world.records[1], u32::MAX, 2, cbv_vsharp(0x7001_0400, 256));
            world.submit(&[(0, 2, None)]);
            assert!(world.host.slots.differs.get() == 0 && world.heap.is_pure(0));
            world.host.slots.pages.borrow_mut().words[0x7000] += 1 << PAGE;
            world.submit(&[(0, 2, None)]);
            assert_eq!(world.host.slots.differs.get(), 1);
            assert_eq!(world.shown(0).0.0, [0x3000_0400, 0, 256]);
        }
    }

    /// The title may write a slot at any time. One that today's scan saw otherwise than ours is no difference, and an entry
    /// that ours left wrong is one.
    #[test]
    fn verify_tells_a_slot_written_between_the_scans_from_a_wrong_entry() {
        type Write = fn(u64);
        fn direct(at: u64, v: [u32; 4]) {
            // SAFETY: `at` is a slot of the test's heap, which only this thread uses.
            write_guest_slot(unsafe { &mut *(at as *mut [u32; 8]) }, u32::MAX, crate::descriptor::direct_guest_gen(v), v);
        }
        let old: Write = |at| direct(at, cbv_vsharp(0x7001_0400, 256));
        let writes: [Write; 7] = [
            |at| direct(at, struct_vsharp(0x7000_0400, 1, 2044)),
            |at| direct(at, NULL_VSHARP),
            |at| crate::descriptor::record(at, texture_view(TEXTURES[0], false)),
            |at| crate::descriptor::record(at, typed_view(0x7000_0000, 64)),
            // SAFETY: as in `direct`.
            |at| unsafe { (at as *mut [u32; 8]).write([0; 8]) },
            // Its writer is not done.
            |at| {
                direct(at, struct_vsharp(0x7000_0800, 1, 2044));
                // SAFETY: as in `direct`.
                unsafe { (at as *mut u32).add(3).write(0) };
            },
            |at| crate::descriptor::record(at, View::Constant(0x7000_0400, 256)),
        ];
        for (first, then) in (0..writes.len()).flat_map(|a| (0..writes.len()).map(move |b| (a, b))) {
            for (fault, names) in [None, Some([0; 3]), Some([0x3001_0400, 0, 256])].into_iter().flat_map(|f| [(f, false), (f, true)]) {
                let mut world = World::new((Verify, true));
                if names { world = world.names(); }
                world.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]));
                let (slots, entries) = (world.heap.start, world.host.backend.direct_pool_slots_ptr(&world.heap.heap).unwrap().0);
                old(slots);
                old(slots + 32);
                world.submit(&[(0, 2, None)]);
                writes[first](slots);
                writes[0](slots + 32);
                world.host.slots.meanwhile.replace(Some(Box::new(move || {
                    writes[then](slots);
                    // SAFETY: as in `direct`; slot 1 has an entry.
                    if let Some(entry) = fault { unsafe { entries.add(1).write(entry) }; }
                })));
                world.submit(&[(0, 2, None)]);
                let (differs, written) = (world.host.slots.differs.get(), world.host.slots.rewritten.get());
                assert_eq!(differs, u64::from(fault.is_some()), "{first} then {then}, {fault:x?}, named {names}: {}", world.host.slots.last.borrow());
                // Today's scan passes over the last, and both leave the entry of the first.
                assert_eq!(written, u64::from(first != then && then != 5), "{first} then {then}, named {names}");
                assert_eq!(world.shown(1).0.0, [0x3000_0400, 0, 2044], "today's result stays");
            }
        }
    }

    /// The title writes the view that is there once more, and today's scan comes while its check is away.
    #[test]
    fn verify_lets_off_a_refused_slot_that_is_being_written_again() {
        let mut world = World::new((Verify, false));
        world.host.typed_once = TypedOnce::new(Off); // else the slot is not refused
        // The GPU of these tests refuses such a view.
        write_guest_slot(&mut world.records[0], 1, 1, struct_vsharp(0x7000_0400, 32, 8));
        for _ in 0..2 { world.submit(&[(0, 1, None)]); }
        assert!(world.by_cpu(0));
        let (check, mut scans) = ((world.heap.start + 12) as *mut u32, 0);
        world.host.slots.meanwhile.replace(Some(Box::new(move || {
            scans += 1;
            // SAFETY: a slot of the test's heap, which only this thread uses.
            if scans == 2 { unsafe { check.write(0) }; }
        })));
        world.submit(&[(0, 1, None)]);
        assert_eq!((world.host.slots.differs.get(), world.host.slots.rewritten.get()), (0, 1), "{}", world.host.slots.last.borrow());
    }

    #[test]
    fn a_slot_written_behind_the_read_is_seen_by_the_next_submission() {
        for (mode, light) in [(On, false), (On, true), (Verify, true)] {
            let mut world = World::new((mode, light));
            write_guest_slot(&mut world.records[0], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
            write_guest_slot(&mut world.records[1], u32::MAX, 1, struct_vsharp(0x7000_0800, 8, 8));
            let list = world.list(&[(0, 2, None)]);
            let tables = world.host.clean_tables.begin(true);
            world.host.take_slots(&[&list]);
            write_guest_slot(&mut world.records[0], u32::MAX, 2, cbv_vsharp(0x7001_0400, 256));
            write_guest_slot(&mut world.records[1], u32::MAX, 2, struct_vsharp(0x7001_0800, 8, 8));
            if mode == Verify {
                for (root, binding) in world.host.table_commands(&[&list, &list]) { world.host.verify_covered(root, binding); }
                assert_eq!(world.host.slots.raced.get(), 2);
            }
            drop(tables);
            world.submit(&[(0, 2, None)]);
            assert_eq!([0, 1].map(|i| world.shown(i).0.0), [[0x3001_0400, 0, 256], [0x3001_0800, 0, 64]], "{mode:?}, {light}");
        }
    }

    /// `BAREMETAL_TARGETS_LET_GO`: its tables name it, or a program takes it from the heap to write it, at an index in a buffer or
    /// at one that is not known.
    #[test]
    fn a_target_let_go_is_there_for_the_submission_that_names_it() {
        let (key, buffer) = (TEXTURES[0], Box::new([7u32, 100, u32::MAX, 0]));
        let mut desc = [0; 10];
        (desc[0], desc[1]) = (28, 4);
        let (read, written) = (View::Shader(key, Some(desc)), View::Unordered(key, 0, Some(desc)));
        // The view in slot 100, the table's first slot, the words that say what the program picks, and whether it is there.
        let cases: [(&View, usize, Option<Vec<(u8, u32, Option<u32>)>>, bool); 8] = [
            (&read, 100, Some(vec![]), true),
            (&View::Shader(key, None), 100, Some(vec![]), true),
            (&written, 100, Some(vec![]), true),
            (&written, 0, Some(vec![]), false),
            (&written, 0, Some(vec![(0, 1, Some(4))]), true),
            (&written, 0, Some(vec![(0, 1, None)]), true),
            (&written, 0, None, true),
            (&read, 0, None, false),
        ];
        // Read for the submission, or by each command itself.
        for ((view, first, picks_written, there), mode) in cases.iter().flat_map(|case| [On, Off].map(|mode| (case.clone(), mode))) {
            let world = World::new((mode, true));
            world.host.take_picked();
            world.host.register_texture(key, &Rc::new(key));
            world.record(1, &View::Constant(buffer.as_ptr() as u64, 16));
            world.record(100, view);
            world.submit(&[(100, 1, None)]);
            assert!(world.heap.shows_texture(key));
            world.host.let_target_go(key, TextureDesc::d2(Format::Rgba8Unorm, 64, 64), None);
            world.submit(&[(0, 1, None)]);
            assert!(world.host.texture_at(key).is_none() && world.shown(100).0.0 == [0; 3], "not named");
            world.record(101, view); // Made while it is gone.
            let (picks, any) = (picks_written.as_ref().is_some_and(|w| !w.is_empty()), picks_written.is_none());
            let mut list = world.list(&[]);
            let binding = Binding { table_entries: vec![(0, 2)], picks_written, ..Binding::default() };
            list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(binding) }));
            list.set_compute_root_table(0, &world.heap, first);
            list.dispatch(1, 1, 1).unwrap();
            world.host.execute(&(), &[&list], &[], &[]).unwrap();
            let shown = [100, 101].map(|slot| world.host.backend.argument_words(&world.heap.heap, slot).unwrap()[1] != 0);
            assert_eq!((world.heap.shows_texture(key), shown), (there, [there, first == 100]), "in the same submission");
            assert_eq!(world.host.take_wanted().contains(&key), there, "the title is told");
            let (keys, unknown) = world.host.take_picked();
            assert_eq!((keys.contains(&key), unknown), (picks, any));
            crate::descriptor::forget(key);
        }
    }

    /// The GPU runs its jobs at any later time. Once none is left, each slot shows what a host shows that has none.
    #[test]
    fn a_late_gpu_job_does_not_bring_an_old_view_back() {
        for seed in 1..=120 {
            let mut random = random(seed);
            // With the switch a buffer does not even count on a job leaving alone what the CPU wrote since.
            let all = seed % 2 == 0;
            let ways = [(On, false), (On, true), (Verify, true), (Off, false)];
            let way = ways[seed as usize / 2 % if all { 4 } else { 3 }];
            let mut worlds = [(Off, false), way].map(|switches| World::new(switches).names());
            worlds[1].host.slots.threads = Threads::new([0, 1, 2, 4, 8][seed as usize % 5], seed % 3 == 0, 1);
            for (key, world) in TEXTURES.into_iter().flat_map(|key| worlds.iter().map(move |w| (key, w))) { world.host.register_texture(key, &Rc::new(key)); }
            worlds[1].host.backend.jobs.replace(Some(VecDeque::new()));
            worlds[1].host.backend.recalls.set(all);
            let mut empty = [false; 200];
            for step in 0..50 {
                for _ in 0..random(24) {
                    let (index, kind, few) = (random(200) as usize, random(if all { 10 } else { 6 }), random(3) as usize);
                    let at = 0x7000_0000 + random(480) * 256;
                    for world in &mut worlds {
                        let slot = &mut world.records[index];
                        match kind {
                            0 | 1 => write_guest_slot(slot, u32::MAX, 1, cbv_vsharp(at, 256)),
                            2 => write_guest_slot(slot, u32::MAX, 1, struct_vsharp(at, 8, 32)),
                            3 | 4 => write_guest_slot(slot, u32::MAX, 1, struct_vsharp(at, 8, 8)),
                            5 => write_guest_slot(slot, u32::MAX, 1, NULL_VSHARP),
                            6 => *slot = [0; 8],
                            7 => world.record(index, &texture_view(TEXTURES[few], false)),
                            8 => world.record(index, &View::Constant(at, 256)),
                            _ => world.record(index, &typed_view(0x7000_0000 + few as u64 * 0x1_8000, 64)),
                        }
                    }
                }
                // Of a shorter table 16 are read.
                let (at, slots) = (random(200) as usize, 16 + random(80) as usize);
                for world in &worlds { world.submit(&[(at, slots, None)]); }
                let late = &worlds[1];
                // The switch clears the entry of a slot read without a view.
                for i in at..(at + slots).min(200) { empty[i] = late.holds_view(i).is_none(); }
                for _ in 0..random(3) { late.run_job(); }
                if step == 49 { while late.run_job() {} }
                if late.host.backend.jobs.borrow().as_ref().unwrap().is_empty() {
                    for i in 0..200 {
                        let (shown, expected) = (late.shown(i).0.0, worlds[0].shown(i).0.0);
                        assert!(shown == expected || empty[i] && shown == [0; 3], "{way:?}, seed {seed}, step {step}, slot {i}: {shown:x?} {expected:x?}");
                    }
                }
            }
            let slots = &worlds[1].host.slots;
            assert_eq!((slots.differs.get(), slots.rewritten.get(), slots.threads.differs.get()), (0, 0, 0));
        }
    }

    /// Not even if the job had read already which entries to leave alone.
    #[test]
    fn a_late_gpu_job_does_not_write_over_the_buffer_after_a_named_one() {
        let mut world = World::new((On, false)).names();
        world.host.typed_once = TypedOnce::new(Off); // else the CPU translates the first view
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        let show = |world: &mut World, direct: Option<[u32; 4]>| {
            world.records[0] = [0; 8];
            match direct {
                Some(v) => write_guest_slot(&mut world.records[0], u32::MAX, 1, v),
                None => world.record(0, &View::Constant(0x7000_0600, 256)),
            }
            world.submit(&[(0, 1, None)]);
            world.heap.is_pure(0)
        };
        assert!(!show(&mut world, Some(struct_vsharp(0x7000_0400, 8, 8))), "the GPU's to translate");
        world.host.slots.light = true;
        assert!(!show(&mut world, None), "that job is not done");
        show(&mut world, Some(cbv_vsharp(0x7000_0800, 256)));
        while world.run_job() {}
        assert_eq!(world.shown(0).0.0, [0x3000_0800, 0, 256]);
        assert!(show(&mut world, None));
    }

    /// A slot the title told of that no table of the submission holds, for shaders that compute the index.
    #[test]
    fn a_queued_slot_is_read_without_a_table() {
        let _direct = crate::descriptor::force_gd_direct(true);
        crate::descriptor::drain_direct_guest_handles(|_| {});
        let world = World::new((On, false));
        let handle = world.heap.start + 150 * 32;
        crate::descriptor::note_shader_visible_view_heap(world.heap.start, 200 * 32);
        assert!(crate::descriptor::try_record_direct_guest_in(handle, &crate::descriptor::View::Constant(0x7000_0500, 256), &world.host.memory));
        world.submit(&[(0, 16, None)]);
        assert_eq!(world.shown(150).0.0, [0x3000_0500, 0, 256]);
        assert!(world.heap.is_pure(150));
    }
}

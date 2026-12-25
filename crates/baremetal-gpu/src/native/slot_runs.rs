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
use baremetal_backend::guest_descriptor::{GuestCompactEntry, NULL_VSHARP, VIEW_TAG, slot_check, vsharp_range};
use baremetal_shader::emit::FixedReads;
use std::cell::{Ref, RefMut};
use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

#[path = "slot_copies.rs"]
mod slot_copies;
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
pub(super) struct SlotRuns {
    pub(super) mode: PrepMode,
    /// `BAREMETAL_SLOT_VIEWS`: slots without a view, those with a cached one and buffers of small strides too.
    light: bool,
    /// `BAREMETAL_SLOT_COPIES`, and the slots of its reads: the next one uses their memory.
    pub(super) copies: bool,
    copied: RefCell<Wanted>,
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
    /// `verify`: the slots of each heap as this submission read them, until the first command that reaches them.
    kept: RefCell<Vec<(*const (), SlotBytes)>>,
    /// `verify`: the slots the shaders of this submission say they read of each table.
    declared: RefCell<Vec<(*const (), Range<usize>)>>,
}

type SlotBytes = Vec<(usize, Option<GuestSlot>)>;

impl SlotRuns {
    pub(super) fn new(mode: PrepMode, light: bool) -> Self {
        Self {
            mode, light, copies: baremetal_core::switches::SLOT_COPIES.on(), copied: RefCell::default(),
            on: Cell::new(false), pages: RefCell::default(), wanted: RefCell::default(), commands: Cell::new(0),
            differs: Cell::new(0),
            #[cfg(test)]
            last: RefCell::default(),
            raced: Cell::new(0), kept: RefCell::default(), declared: RefCell::default(),
        }
    }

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

    /// The GPU address of the title's `size` bytes at `addr`, if one mapping holds them.
    #[inline]
    fn gpu<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, heap: &NativeHeap<B>, addr: u64, size: u64) -> Option<u64> {
        if addr == 0 || size == 0 || size > u64::from(u32::MAX) || addr + size > 1 << 40 { return None; }
        let first = (addr >> PAGE) as usize;
        let mut word = self.words[first];
        if word == 0 { word = self.look_up(host, heap, first); }
        let pages = ((addr + size - 1) >> PAGE) as usize - first + 1;
        if word == NONE || pages > (word & !BASE) as usize { return None; }
        Some((word & BASE) + (addr & 0xffff))
    }

    #[cold]
    fn look_up<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, heap: &NativeHeap<B>, page: usize) -> u64 {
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
        self.words[page]
    }
}

/// The slots wanted of one heap, a bit each, and a bit for each word of those in use; then those words in order.
#[derive(Default)]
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
}

impl<B: DescriptorBackend> Gathered<B> {
    #[inline]
    fn of(&mut self, host: &NativeHost<B>, heap: &Rc<NativeHeap<B>>) -> &mut (Rc<NativeHeap<B>>, bool, Wanted) {
        if !self.heaps.get(self.last).is_some_and(|h| Rc::ptr_eq(&h.0, heap)) {
            self.last = self.heaps.iter().position(|h| Rc::ptr_eq(&h.0, heap)).unwrap_or_else(|| {
                let mut wanted = self.spare.pop().unwrap_or_default();
                wanted.fit(heap.count);
                self.heaps.push((heap.clone(), host.reads_heap(heap), wanted));
                self.heaps.len() - 1
            });
        }
        &mut self.heaps[self.last]
    }
}

/// What a scan leaves to do once the heap's state is no longer borrowed, and its counts.
#[derive(Default)]
struct Found {
    /// Slots that are no plain buffer and may have changed, in order.
    left: Vec<usize>,
    /// Those of them stamped for the same view, and of the others why they are not light.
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
    let_go: u64,
    behind: u64,
    overtaken: u64,
    /// Entries of something else that still counted as showing an image.
    old_images: u64,
}

/// Whether an entry is a texel buffer, as far as it shows that of the view `tail`. The GPU sees a pool at a multiple of its
/// own 16 KiB pages, not of the title's 64 KiB.
#[inline]
fn shows_texels([gpu, texture, size]: [u64; 3], tail: &[u8; 16]) -> bool {
    let (addr, bytes, _) = vsharp_range(std::array::from_fn(|i| u32::from_le_bytes(tail[4 * i..4 * i + 4].try_into().expect("4 bytes"))));
    texture != 0 && size & 0xffff_ffff == bytes && (gpu ^ addr) & 0x3fff == 0
}

/// One heap while its wanted slots are read.
struct Scan<'a, B: DescriptorBackend> {
    host: &'a NativeHost<B>,
    heap: &'a NativeHeap<B>,
    entries: *mut [u64; 3],
    pages: &'a mut PageWords,
    addresses: Ref<'a, Option<Rc<addr::Pages<B>>>>,
    strides: Ref<'a, Option<Rc<addr::Pages<B>>>>,
    stamps: RefMut<'a, super::super::list::MirrorStamps>,
    notes: RefMut<'a, super::super::entries::Entries<super::super::list::PendingMirror>>,
    guest: RefMut<'a, GuestHeap>,
    images: RefMut<'a, super::super::list::Shown>,
    title: RefMut<'a, super::super::list::TitleViews>,
    pure: RefMut<'a, Vec<u64>>,
    views: RefMut<'a, LightViews>,
    handed: Ref<'a, Handed>,
    /// [`SlotRuns::light`].
    light: bool,
    /// With `BAREMETAL_TYPED_ONCE`.
    windows: Option<RefMut<'a, typed_once::Windows<B::Descriptor>>>,
    deps: table_clean::Dependencies,
    found: Found,
}

impl<B: DescriptorBackend> Scan<'_, B> {
    /// Reads the slots `wanted` of the 64 from `64 * word` on, of which shaders read `typed` as typed buffers: writes the
    /// plain buffers and cached views, hands the other buffers to the GPU's translation and lists what else may have changed.
    fn read(&mut self, word: usize, wanted: u64, typed: u64) {
        let (first, tag) = (word * 64, VIEW_TAG.to_le_bytes());
        let base = self.heap.start + first as u64 * 32;
        // SAFETY: a table's span ends within its heap, all of which `reads_heap` found readable.
        let load = |i: usize, half: u64| unsafe { read_volatile_16((base + i as u64 * 32 + half) as *const u8) };
        let mut heads = [[0u8; 16]; 64];
        let (mut checked, mut bits) = (0u64, wanted);
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            heads[i] = load(i, 0);
            checked |= u64::from(heads[i][..4] == tag && heads[i][12..] != [0; 4]) << i;
        }
        // Pairs with the title side's Release between a slot's payload and its check.
        if checked != 0 { std::sync::atomic::fence(Ordering::Acquire); }
        let (stamps, guest, lit) = (self.stamps.word(word), self.guest.word(word), self.views.word(word));
        // The note of an image can outlive its stamp ([`NativeHost::remirror_shown`]).
        let notes = self.notes.word(word) | self.images.of.word(word);
        let mut pure = self.pure[word];
        bits = wanted;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (index, bit, head) = (first + i, 1u64 << i, heads[i]);
            let record = head[..12].try_into().expect("12 bytes");
            if checked & bit == 0 {
                let (view, held) = (head[..4] == tag, (stamps | guest | pure | lit) & bit != 0);
                if !view && self.light {
                    if held || notes & bit != 0 {
                        pure &= !bit;
                        self.empty(index);
                    }
                } else if held || !(record == [0; 12] || is_freelist_slot(&record, self.heap.count)) {
                    self.found.overtaken += u64::from(view && self.handed.unfinished(index));
                    // One that is stamped for the same view stays so: a shader may take it by its index each time.
                    let same = stamps & bit != 0 && self.stamps.get(&index).is_some_and(|s| s.record == record);
                    if view && self.light && !same && self.cached(index, &record, typed & bit != 0, (stamps | notes | guest) & bit != 0) {
                        pure &= !bit;
                    } else {
                        self.found.same += u64::from(same);
                        self.found.left.push(index);
                    }
                }
                continue;
            }
            let tail = load(i, 16);
            if head[12..] != slot_check(&head[4..12], &tail).to_le_bytes() {
                // The writer of a direct record is not done.
                if guest_descriptors::direct_record(&record) { continue; }
                if self.guest.deactivate(index) { self.host.backend.clear_guest_active(&self.heap.heap, index); }
                self.found.left.push(index);
                continue;
            }
            if self.windows.is_some() && is_typed_candidate_v(&tail) && self.small_strides(index, &record, &tail, typed & bit != 0, pure & bit != 0) {
                pure |= bit;
                if (stamps | notes | guest | lit) & bit != 0 { self.forget(index); }
                continue;
            }
            // A command makes a texel buffer of such a view if a shader wants one, and an earlier one may still read it.
            let texels = is_typed_candidate_v(&tail) && (!self.light || typed & bit != 0 || self.texels(index, &tail));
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
                    self.found.left.push(index);
                    continue;
                }
            }
            self.found.strided += 1;
        }
        self.pure[word] = pure;
    }

    /// Whether entry `index` is a texel buffer, as far as it shows that of the view `tail`. Its stamp can be gone since.
    #[inline]
    fn texels(&self, index: usize, tail: &[u8; 16]) -> bool {
        // SAFETY: as in [`Self::write`].
        shows_texels(unsafe { self.entries.add(index).read() }, tail)
    }

    /// Writes entry `index` if its slot is a plain buffer view that one pool mapping holds.
    #[inline]
    fn plain(&mut self, index: usize, tail: &[u8; 16]) -> bool { self.buffer(index, tail, |_, words, _| Some(words)) }

    /// [`Self::plain`] with the entry that `made` gives for the plain one's words and the stride, if it does.
    #[inline]
    fn buffer(&mut self, index: usize, tail: &[u8; 16], made: impl FnOnce(&mut Self, [u64; 3], u32) -> Option<[u64; 3]>) -> bool {
        let bits = u128::from_le_bytes(*tail);
        let v = [bits as u32, (bits >> 32) as u32, (bits >> 64) as u32, (bits >> 96) as u32];
        let (entry, address, stride) = if v == NULL_VSHARP {
            self.title.remove(&index);
            ([0; 3], [0; 8], 0)
        } else {
            let (addr, size, stride) = vsharp_range(v);
            let Some(gpu) = self.pages.gpu(self.host, self.heap, addr, size) else { return false };
            let Some(entry) = made(self, [gpu, 0, size], stride) else { return false };
            // Followed on remaps for shaders that read the entry by a computed index (#1066).
            self.title.insert(index, (addr, size, None));
            self.found.ranges += 1;
            (entry, [v[0], v[1], v[2], v[3], 0, 0, 0, 0], stride)
        };
        self.write(index, entry, &address, [stride, 0]);
        true
    }

    /// Writes entry `index` if the mirror cache has the view `record` of its slot and it can go light. `noted`: something
    /// else is still kept of the entry.
    #[inline]
    fn cached(&mut self, index: usize, record: &[u8; 12], typed: bool, noted: bool) -> bool {
        let id = match self.host.light_view(self.heap, &mut self.views, record, typed, self.deps, self.entries) {
            Ok(id) => id,
            Err(why) => {
                self.found.long[why as usize] += 1;
                return false;
            }
        };
        if noted { self.forget(index); }
        let view = self.views.view(id);
        let (entry, address, strides, title) = (view.entry, view.address, view.strides, view.title);
        match title {
            Some(range) => self.title.insert(index, range),
            None => self.title.remove(&index),
        };
        self.write(index, entry, &address, strides);
        self.views.put(index, id);
        self.found.light += 1;
        true
    }

    #[inline]
    fn write(&mut self, index: usize, entry: [u64; 3], address: &[u32; 8], [stride, image]: [u32; 2]) {
        // SAFETY: `reads_heap` found an entry in this coherent heap storage for each slot of the heap.
        unsafe { self.entries.add(index).write(entry) };
        if let Some(pages) = &*self.addresses { pages.write_at(8 * index, address); }
        if let Some(pages) = &*self.strides { NativeHost::<B>::write_stride_words(pages, index, stride, image); }
    }

    /// The title's slot `index` holds no view: a free-list link, zeros or what is past a table's end. Its entry then shows
    /// nothing, as when the title ends a view that the GPU translated.
    fn empty(&mut self, index: usize) {
        self.found.empty += 1;
        self.forget(index);
        self.title.remove(&index);
        self.write(index, [0; 3], &[0; 8], [0; 2]);
    }

    /// Drops what a stamp, a note, a cached view or the GPU's translation still says of entry `index`.
    fn forget(&mut self, index: usize) {
        self.found.let_go += 1;
        self.views.end(index);
        let (stamp, image) = (self.stamps.remove(&index), self.images.of.contains_key(&index));
        self.found.old_images += u64::from(image && stamp.as_ref().is_none_or(|s| s.quick_buffer));
        if image || stamp.as_ref().is_some_and(|s| s.direct_pool.is_none()) { self.found.release.push(index); }
        if image || stamp.is_some_and(|s| !s.quick_buffer) { self.found.cleanup.push(index); }
        self.notes.remove(&index);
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
        for heap in &*self.heaps.borrow() { heap.handed.borrow_mut().follow(&self.backend); }
        // The traces and the other slot switches look at each table as its command has it.
        let on = super::super::ab::Switch::SlotRuns.enabled(self.slots.mode != PrepMode::Off)
            && self.guest_mode == PrepMode::On
            && self.table_clean
            && !self.pool_chunks.enabled()
            && super::super::told_slots::mode() == PrepMode::Off
            && !super::super::descriptor_trace::on()
            && !super::super::silent::on()
            && heap_set_trace().is_none();
        self.slots.on.set(on);
        self.begin_typed_once(on);
        if on { self.read_slots(lists); } else { self.claim_queued_guest_views(); }
    }

    /// Whether [`Self::read_heap`] can read `heap`; the slots of any other are read run by run as tables.
    fn reads_heap(&self, heap: &NativeHeap<B>) -> bool {
        self.direct_pool_slots(heap).is_some_and(|e| e.1 == heap.count) && self.quick_mirrors(heap) && self.records_readable(heap)
    }

    /// The commands then find their tables clean.
    fn read_slots(&self, lists: &[&NativeList<B>]) {
        let _prep = Timer::new(Metric::Prep);
        let _time = Timer::new(Metric::SlotTime);
        let mut spare: Vec<_> = self.slots.wanted.take().into_iter().map(|w| w.1).collect();
        spare.iter_mut().for_each(Wanted::clear);
        let mut gathered = Gathered { heaps: Vec::new(), last: 0, spare };
        self.slots.declared.borrow_mut().clear();
        self.claim_queued_guest_views_unless(|heap, slots| {
            let (_, reads, wanted) = gathered.of(self, heap);
            if *reads { slots.iter().for_each(|&i| wanted.add(i..i + 1, TypedPromote::None)); }
            *reads
        });
        for (root, binding) in self.table_commands(lists) {
            let typed = TypedReads::of(binding);
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else { continue };
                let span = Self::table_span(heap, slot, *first, binding);
                if self.slots.mode == PrepMode::Verify {
                    let declared = *first..*first + table_check_count(slot, binding, 0);
                    self.slots.declared.borrow_mut().push((Rc::as_ptr(heap).cast(), declared));
                }
                // Without a binding a command makes a texel buffer of each one it can.
                let typed = if binding.is_none() { TypedPromote::All } else { typed.table(slot, *first) };
                if !span.is_empty() { gathered.of(self, heap).2.add(span, typed); }
            }
        }
        let Gathered { mut heaps, spare, .. } = gathered;
        heaps.iter_mut().for_each(|h| h.2.sort());
        // A view made here can make an earlier slot stale: then all are looked at again.
        for _ in 0..3 {
            let deps = self.batch_dependencies();
            let mut clean = true;
            self.slots.kept.borrow_mut().clear();
            for (heap, reads, wanted) in &heaps {
                clean &= if *reads { self.read_heap(heap, wanted) } else { self.read_tables(heap, wanted) };
            }
            if self.batch_dependencies() == deps {
                if clean { self.clean_tables.cover(deps); }
                break;
            }
        }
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
        let before = (self.slots.mode == PrepMode::Verify).then(|| self.slot_bytes(heap, wanted));
        let deps = self.batch_dependencies();
        let found = {
            let mut pages = self.slots.pages.borrow_mut();
            pages.follow(&self.memory, deps.memory);
            let light = super::super::ab::Switch::SlotViews.enabled(self.slots.light) && !self.keep_placed_srv;
            let mut scan = Scan {
                host: self, heap, entries, pages: &mut pages,
                addresses: heap.addresses.borrow(), strides: heap.strides.borrow(),
                stamps: heap.mirrored.borrow_mut(), notes: heap.pending_mirror.borrow_mut(), guest: heap.guest.borrow_mut(),
                images: heap.images.borrow_mut(), title: heap.title_views.borrow_mut(), pure: heap.pure.borrow_mut(), views: heap.light.borrow_mut(),
                handed: heap.handed.borrow(), light, windows: self.typed_once.windows(), deps, found: Found::default(),
            };
            scan.pure.resize(heap.count.div_ceil(64), 0);
            scan.views.fit(heap.count);
            scan.guest.sync_promoted_memory(deps.memory);
            for &(word, slots) in &wanted.list { scan.read(word as usize, slots, wanted.typed[word as usize]); }
            scan.found
        };
        self.finish_direct_overwrites(heap, &found.release, &found.cleanup);
        self.forget_guest_stamps(heap, &found.stale);
        let failed = self.finish_slots(heap, &found.left, TypedPromote::Slots(&wanted.typed));
        self.sweep(heap, &mut heap.light.borrow_mut());
        let mut runs = 0;
        if self.batch_dependencies() == deps {
            wanted.runs(|run| {
                runs += 1;
                self.clean_tables.mark((heap.start, Rc::as_ptr(heap).cast(), run.start, run.end), deps);
            });
            for &index in &failed { self.clean_tables.invalidate(heap.start, index, index + 1); }
        }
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
            (Metric::SlotLetGo, found.let_go),
            (Metric::SlotBehind, found.behind),
            (Metric::SlotOvertaken, found.overtaken),
            (Metric::SlotOldImage, found.old_images),
        ] {
            frame_time::count(metric, n);
        }
        if let Some(before) = before {
            self.verify_heap(heap, wanted, entries, &before, &failed, deps);
            self.slots.kept.borrow_mut().push((Rc::as_ptr(heap).cast(), before));
        }
        failed.is_empty()
    }

    /// Mirrors the slots `left` as a table's scan does. Returns those that failed: they keep their old view.
    fn finish_slots(&self, heap: &NativeHeap<B>, mut left: &[usize], typed: TypedPromote) -> Vec<usize> {
        self.settle_each(heap, left);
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
            self.classify_changes(heap, left.iter().copied(), deps, &mut quick, Some(&mut cached), saved, |index| {
                self.scan_record(heap, index, true, None, true)
            });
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

    fn slot_bytes(&self, heap: &NativeHeap<B>, wanted: &Wanted) -> SlotBytes {
        let mut bytes = Vec::new();
        wanted.runs(|run| bytes.extend(run.map(|index| (index, self.read_guest_slot(heap, index, true)))));
        bytes
    }

    /// `verify`: today's scan of the slots just read must change nothing but to stamp the plain buffers. Those stamps go
    /// again, so that the next submission starts from what the switch leaves; where the two differ today's result stays.
    /// The slots `failed` are left to each command's own scan, and a view made since may serve them now.
    #[cold]
    fn verify_heap(
        &self, heap: &Rc<NativeHeap<B>>, wanted: &Wanted, entries: *mut [u64; 3], before: &[(usize, Option<GuestSlot>)],
        failed: &[usize], deps: table_clean::Dependencies,
    ) {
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
            let mut views = heap.light.borrow_mut();
            let Some((record, image)) = views.shown(*index) else { return (shown, plain, false) };
            (shown.stamp, shown.image) = (Some((record, false)), image);
            // Else the writer of a new view is not done, and today's scan only settles the entry.
            let read = slot.is_some_and(|s| s[..12] == record);
            if read {
                views.hide(*index);
                heap.pure.borrow_mut()[index / 64] |= 1 << (index % 64);
                light.push(*index);
            }
            (shown, plain, read)
        }).collect();
        // As level 1 leaves them to today's code, which then finds a stamp of nothing.
        self.finish_slots(heap, &light, TypedPromote::Slots(&wanted.typed));
        self.clean_tables.invalidate(heap.start, 0, heap.count);
        let once = self.typed_once.on.replace(false);
        self.read_tables(heap, wanted);
        self.typed_once.on.set(once);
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
        for ((mut ours, plain, light), (index, slot)) in ours.into_iter().zip(before) {
            let (index, mut todays) = (*index, shown(*index, slot));
            let left = slot.as_ref().filter(|_| plain && todays.handed);
            if let Some(slot) = left { todays = translated(slot, &ours); }
            // `BAREMETAL_TYPED_ONCE` compares the rest of a texel buffer at the first command that reads it.
            let texels = ours.entry.filter(|entry| plain && entry[1] != 0);
            if texels.is_some() {
                for shown in [&mut ours, &mut todays] { shown.entry = shown.entry.map(|[gpu, _, size]| [gpu, 0, size & 0xffff_ffff]); }
            }
            // Any plain stamp will do: a slot whose writer is not done keeps the one it had.
            if plain { ours.stamp = Some((todays.stamp.unwrap_or_default().0, true)); }
            // Today's scan notes a slot without a view as seen, and first clears what a release or a late job of the GPU
            // left in its entry since.
            let noted = ours.note.is_none() && todays.note.is_some_and(|n| n[..4] != VIEW_TAG.to_le_bytes());
            if noted {
                todays.note = None;
                for shown in [&mut ours, &mut todays] { (shown.entry, shown.address, shown.stride) = (None, None, None); }
            }
            if light {
                // Its range has the signature from when the cache of views took it in. The cache can have lost the view since.
                if let (Some(ours), Some(todays)) = (&mut ours.range, todays.range) { ours.2 = todays.2; }
                heap.light.borrow_mut().unhide(index, ours == todays);
            }
            if ours == todays {
                if noted { heap.pending_mirror.borrow_mut().remove(&index); }
                if plain || light { heap.mirrored.borrow_mut().remove(&index); }
                if let Some(range) = ours.range.filter(|_| left.is_some()) {
                    heap.guest.borrow_mut().deactivate(index);
                    heap.title_views.borrow_mut().insert(index, range);
                }
                if plain { heap.pure.borrow_mut()[index / 64] |= 1 << (index % 64); }
                // SAFETY: as in `shown`.
                if let Some(entry) = texels { unsafe { entries.add(index).write(entry) }; }
                if light {
                    heap.images.borrow_mut().of.remove(&index);
                    release.push(index);
                }
            } else if same && !failed.contains(&index) && self.read_guest_slot(heap, index, true) == *slot {
                // The same goes for its texel buffer, which the command then makes again.
                if light && heap.typed_pending.borrow().contains(index)
                    && ours.entry.is_some_and(|[gpu, _, size]| Shown { entry: Some([gpu, 0, size & 0xffff_ffff]), ..ours } == todays) { continue; }
                let open = heap.handed.borrow().unfinished(index);
                self.slot_differs(format_args!("slot {index} of the heap at {:#x}, GPU job open {open}: {ours:?}, today {todays:?}", heap.start));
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
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else { continue };
            let span = Self::table_span(heap, slot, *first, binding);
            let gaps = self.slot_gaps(heap, span.clone(), deps);
            if !gaps.is_empty() { self.slot_differs(format_args!("slots {gaps:?} of the heap at {:#x} were not read", heap.start)); }
            let mut kept = self.slots.kept.borrow_mut();
            let Some((_, slots)) = kept.iter_mut().find(|k| k.0 == Rc::as_ptr(heap).cast()) else { continue };
            let from = slots.partition_point(|s| s.0 < span.start);
            for (index, was) in slots[from..].iter_mut().take_while(|s| s.0 < span.end) {
                let Some(was) = was.take() else { continue };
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
    use super::*;
    use crate::descriptor::View;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use PrepMode::{Off, On, Verify};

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
            host.memory.mapped(0x7002_0000, 0x2_0000, &pool(2), 0);
            Self { records, host, heap }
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

        /// The entry the GPU makes of a buffer view.
        fn entry_of(&self, v: [u32; 4]) -> [u64; 3] {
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
        fn promoted(&self, index: usize) -> bool { self.host.backend.argument_words(&self.heap.heap, index).unwrap()[1] == 1 }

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
        let (mut plain, mut light, mut let_off) = (0, 0, 0);
        for seed in 1..=60 {
            let mut random = random(seed);
            let (mut unsure, mut empty, mut texels, mut unread) = ([false; 200], [false; 200], [false; 200], [false; 200]);
            let mut worlds = [(Off, false), (On, true), (Verify, true), (On, false)].map(World::new);
            // In every other seed the cache of views is soon full, which clears it.
            if seed % 2 == 0 { worlds.iter_mut().for_each(|w| w.host.mirror_cache_limit = 4); }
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
                (slots.mode, slots.light) = [(Off, false), (On, false), (On, true)][random(3) as usize];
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
                    // The scan of a table can take back what a table before it needs, so the switch may show more of them. The GPU
                    // may still run a command that needs one while the slot is read for others.
                    texels[index] |= tables.iter().any(|t| (t.0..t.0 + t.1.clamp(16, 64)).contains(&index) && t.2.is_some_and(|m| m >> (index - t.0) & 1 != 0));
                    if undefined || view.is_none() { texels[index] = false; }
                    let lost = texels[index] && worlds[0].promoted(index) && !worlds.iter().all(|w| w.promoted(index));
                    assert!(!lost, "seed {seed}, step {step}, slot {index} is no texel buffer");
                }
                plain += (0..200).filter(|&i| worlds[1].heap.is_pure(i)).count();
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
            }
        }
        assert!(plain > 65_000 && light > 10_000 && let_off < 5_000, "of 600,000 slots {plain} were pure and {light} light, {let_off} differed and were let off");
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

    /// The GPU runs its jobs at any later time. Once none is left, each slot shows what a host shows that has none.
    #[test]
    fn a_late_gpu_job_does_not_bring_an_old_view_back() {
        for seed in 1..=120 {
            let mut random = random(seed);
            // With the switch a buffer does not even count on a job leaving alone what the CPU wrote since.
            let all = seed % 2 == 0;
            let ways = [(On, false), (On, true), (Verify, true), (Off, false)];
            let way = ways[seed as usize / 2 % if all { 4 } else { 3 }];
            let mut worlds = [(Off, false), way].map(World::new);
            for (key, world) in TEXTURES.into_iter().flat_map(|key| worlds.iter().map(move |w| (key, w))) { world.host.register_texture(key, &Rc::new(key)); }
            worlds[1].host.backend.jobs.replace(Some(VecDeque::new()));
            worlds[1].host.backend.recalls.set(all);
            let mut empty = [false; 200];
            for step in 0..50 {
                for _ in 0..random(24) {
                    let (index, kind, few) = (random(200) as usize, random(if all { 9 } else { 6 }), random(3) as usize);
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
            assert_eq!(worlds[1].host.slots.differs.get(), 0);
        }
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

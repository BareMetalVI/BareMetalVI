//! `BAREMETAL_TYPED_ONCE`: the entry of a buffer that shaders read as typed, written once a submission.
//!
//! The read at the start of a submission ([`super`]) leaves a buffer of small strides to the GPU's translation, and every
//! command whose shaders read it as typed then makes a texel buffer of it. That needs a texture, which the back end shares
//! among all views that start in the same 256 elements ([`window`]): which one a view shows hangs on its address alone. So
//! the read writes the entry itself where it knows the window's texture, and the commands find nothing left to do. A
//! window it does not know is left to them, and learnt from the entry they write.
//!
//! Such an entry is a pure one ([`NativeHeap::pure`]) with a texture in it: it is written whenever it is read, and code
//! that goes by stamps finds one that matches no slot. In mid-submission that code leaves it to the GPU again, which would
//! make it plain under the commands that read it as typed: see [`NativeHost::keep_texels`]. It does not own the texture.
//! [`Windows`] does, for as long as the back end would keep it for itself, and as an entry or the GPU may still use it.
use super::*;
use crate::descriptor::{is_direct_guest_record, is_direct_guest_uav_record};
use baremetal_backend::guest_descriptor::valid_slot;

#[path = "texels_stay.rs"]
mod texels_stay;

/// So many windows make a turn: several times what a frame uses.
const TURN: usize = 16384;
/// The textures let go of at once.
const LET_GO: usize = 64;

/// Where the shared texture of typed views starts for the GPU, and its elements as a power of two above the bytes of one.
type Window = (u64, u32);

/// The window of a view of `size` bytes at `gpu`, and the last word of its entry: the rule of `texbuf_window` in the Metal
/// back end. `None` for a view that gets a texture of its own.
fn window(gpu: u64, size: u64, stride: u32) -> Option<(Window, u64)> {
    let (elem, bits) = (stride.trailing_zeros(), 8 + stride.trailing_zeros());
    let (start, past) = (gpu >> bits << bits, gpu & ((1 << bits) - 1));
    if past & u64::from(stride - 1) != 0 || size >> elem == 0 {
        return None;
    }
    let skip = past >> elem;
    let width = (skip + (size >> elem)).next_power_of_two().max(256);
    (width <= 1 << 26).then_some((
        (start, width.trailing_zeros() << 8 | stride),
        size | skip << 32,
    ))
}

fn dwords(tail: &[u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(tail[4 * i..4 * i + 4].try_into().expect("4 bytes")))
}

/// The switch, with the textures known.
pub(in crate::native) struct TypedOnce<D> {
    mode: PrepMode,
    /// Whether this submission goes the new way.
    pub(super) on: Cell<bool>,
    windows: RefCell<Windows<D>>,
    /// `verify`: the slots of this submission that were compared.
    compared: RefCell<CacheSet<(u64, usize)>>,
    differs: Cell<u64>,
    /// The slots [`NativeHost::keep_texels`] has found in this submission, by the start of their heap, how many were lost so
    /// far, and when their readers were last named.
    found: RefCell<Vec<(u64, usize)>>,
    lost: Cell<u64>,
    named: Cell<Option<Instant>>,
    /// When slots of [`NativeHost::typed_plain`] were last told.
    told: Cell<Option<Instant>>,
    /// `BAREMETAL_KEEP_TYPED_VIEWS`, and the entries of this submission that it keeps, or would.
    pub(super) keep_views: bool,
    views: RefCell<Vec<(u64, usize)>>,
    pub(in crate::native) stay: texels_stay::TexelsStay,
}

impl<D> TypedOnce<D> {
    pub(in crate::native) fn new(mode: PrepMode) -> Self {
        let windows = Windows {
            hot: CacheMap::default(),
            cold: CacheMap::default(),
            gone: VecDeque::new(),
            turn: TURN,
        };
        Self {
            mode,
            on: Cell::new(false),
            windows: RefCell::new(windows),
            compared: RefCell::default(),
            differs: Cell::new(0),
            found: RefCell::default(),
            lost: Cell::new(0),
            named: Cell::new(None),
            told: Cell::new(None),
            keep_views: baremetal_core::switches::KEEP_TYPED_VIEWS.on(),
            views: RefCell::default(),
            stay: texels_stay::TexelsStay::new(PrepMode::read(
                &baremetal_core::switches::TEXELS_STAY,
            )),
        }
    }

    fn keeps_views(&self) -> bool {
        super::super::super::ab::Switch::KeepTypedViews.enabled(self.keep_views)
    }

    /// Notes that entry `index` of the heap at `start` shows a typed view that is written again, for
    /// [`NativeHost::keep_typed_views`]. Whether it stays typed.
    pub(in crate::native) fn keeps_view(&self, start: u64, index: usize) -> bool {
        self.views.borrow_mut().push((start, index));
        self.keeps_views() || self.stay.on()
    }

    pub(in crate::native) fn verifies(&self) -> bool {
        self.on.get() && self.mode == PrepMode::Verify
    }

    /// A command whose shaders read typed buffers found none left to make.
    #[inline]
    pub(in crate::native) fn count_skipped(&self) {
        if self.on.get() {
            frame_time::count(Metric::TypedSkipped, 1);
        }
    }

    /// `verify`: counts a difference and names the first ones.
    #[cold]
    fn differ(&self, what: impl FnOnce() -> String) {
        frame_time::count(Metric::TypedDiffers, 1);
        let n = self.differs.get() + 1;
        self.differs.set(n);
        if n <= 16 {
            tracing::warn!(n, "BAREMETAL_TYPED_ONCE=verify: {}", what());
        }
    }

    /// For the read of a submission that goes the new way.
    pub(super) fn windows(&self) -> Option<RefMut<'_, Windows<D>>> {
        self.on.get().then(|| self.windows.borrow_mut())
    }

    /// The textures over the released `pools`, to go with their buffers, and those on their way out.
    pub(in crate::native) fn release(&self, pools: &[usize]) -> Vec<D> {
        let Windows {
            hot, cold, gone, ..
        } = &mut *self.windows.borrow_mut();
        let over = |_: &Window, kept: &mut Kept<D>| pools.contains(&kept.pool);
        gone.drain(..)
            .flat_map(|g| g.1)
            .chain(
                hot.extract_if(over)
                    .chain(cold.extract_if(over))
                    .map(|w| w.1.entry),
            )
            .collect()
    }
}

/// The texture of a window.
struct Kept<D> {
    /// Its word in an entry.
    texture: u64,
    /// The title's pool it lies over.
    pool: usize,
    /// Holds it.
    entry: D,
}

/// The textures of windows, in two generations as the back end keeps its own.
pub(super) struct Windows<D> {
    /// Those used since the last turn, and those used only between it and the one before.
    hot: CacheMap<Window, Kept<D>>,
    cold: CacheMap<Window, Kept<D>>,
    /// Those of earlier turns, with the work that may still read them.
    gone: VecDeque<(Option<u64>, Vec<D>)>,
    turn: usize,
}

impl<D> Windows<D> {
    fn texture(&mut self, window: Window) -> Option<u64> {
        if let Some(kept) = self.hot.get(&window) {
            return Some(kept.texture);
        }
        let kept = self.cold.remove(&window)?;
        let texture = kept.texture;
        self.hot.insert(window, kept);
        Some(texture)
    }

    /// The entry of the typed view `record` of `size` bytes at `gpu`, if it shares a texture that is known.
    fn entry(
        &mut self,
        record: &[u8; 12],
        (gpu, size, stride): (u64, u64, u32),
    ) -> Option<[u64; 3]> {
        let shared = is_direct_guest_record(record) && !is_direct_guest_uav_record(record);
        let (window, last) = window(gpu, size, stride).filter(|_| shared)?;
        Some([gpu, self.texture(window)?, last])
    }
}

impl<B: DescriptorBackend> Scan<'_, B> {
    /// Writes entry `index` for a buffer of small strides, as a texel buffer if a shader of this submission reads it as one
    /// (`wanted`). Whether it did: else the GPU and the commands do.
    pub(super) fn small_strides(
        &mut self,
        index: usize,
        record: &[u8; 12],
        tail: &[u8; 16],
        wanted: bool,
        pure: bool,
    ) -> bool {
        // An unfinished job would write over it, as in [`Self::read`].
        let written = (pure || !self.handed.unfinished(index))
            && self.buffer(index, tail, |scan, plain, stride| {
                if wanted {
                    return scan.windows.as_mut()?.entry(record, (plain[0], plain[2], stride));
                }
                scan.rows.unread(index, plain, pure)
            });
        if wanted {
            *if written {
                &mut self.found.typed
            } else {
                &mut self.found.typed_left
            } += 1;
        }
        written
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// At the start of a submission, whose slots are read once if `runs`.
    pub(super) fn begin_typed_once(&self, runs: bool) {
        let once = &self.typed_once;
        once.on.set(
            runs && super::super::super::ab::Switch::TypedOnce.enabled(once.mode != PrepMode::Off),
        );
        if once.on.get() {
            self.turn_windows(&mut once.windows.borrow_mut());
        }
        once.compared.borrow_mut().clear();
    }

    /// Lets go of the windows unused for a turn. The commands of the earlier submissions are in command buffers by now, and
    /// this one's read is still to come.
    fn turn_windows(&self, windows: &mut Windows<B::Descriptor>) {
        if windows.hot.len() >= windows.turn {
            let mut old = std::mem::replace(&mut windows.cold, std::mem::take(&mut windows.hot));
            // The entry of a slot no table has reached since can still show one, for a shader that goes by its index.
            let mut textures: CacheMap<u64, Window> = old
                .iter()
                .map(|(&window, kept)| (kept.texture, window))
                .collect();
            for (entries, count) in self
                .heaps
                .borrow()
                .iter()
                .filter_map(|heap| self.direct_pool_slots(heap))
            {
                for index in 0..count {
                    // SAFETY: an entry of this coherent heap storage.
                    let [_, texture, _] = unsafe { entries.add(index).read_volatile() };
                    if texture == 0 {
                        continue;
                    }
                    windows.hot.extend(
                        textures
                            .remove(&texture)
                            .and_then(|window| old.remove_entry(&window)),
                    );
                }
            }
            windows.gone.push_back((
                self.backend.work_mark(),
                old.into_values().map(|kept| kept.entry).collect(),
            ));
        }
        // A few at a time: thousands freed at once would hold up a frame.
        let Some((mark, entries)) = windows.gone.front_mut() else {
            return;
        };
        if mark.is_none_or(|mark| self.backend.work_done(mark)) {
            entries.truncate(entries.len().saturating_sub(LET_GO));
            if entries.is_empty() {
                windows.gone.pop_front();
            }
        }
    }

    /// Before the GPU is given the slots of `heap` to translate, which it does before all commands of this submission: the
    /// texel buffers among them that one of these commands reads. Something had changed since the read, and a later command
    /// has looked at them again. With the switch on they are made again, now that no command is left to do so: the title's
    /// threads map pages at any time, also between two looks of one scan. Else they are lost to this submission, as ever.
    pub(in crate::native) fn keep_texels(&self, heap: &NativeHeap<B>) {
        let once = &self.typed_once;
        if !self.slots.on.get() || !heap.guest.borrow().has_typed_candidates(0, None) {
            return;
        }
        let gathered = self.slots.wanted.borrow();
        let of_heap = gathered
            .iter()
            .find(|wanted| wanted.0 == std::ptr::from_ref(heap).cast());
        let (Some((_, wanted)), Some((entries, _))) = (of_heap, self.direct_pool_slots(heap))
        else {
            return;
        };
        let mut found = Vec::new();
        for &(word, _) in &wanted.list {
            let (word, guest) = (word as usize, heap.guest.borrow());
            guest.typed_candidates_in(word, wanted.typed[word], |index, slot| {
                // SAFETY: an entry of this coherent heap storage.
                let entry = unsafe { entries.add(index).read_volatile() };
                if shows_texels(entry, slot[16..].try_into().expect("16 bytes")) {
                    found.push(index);
                }
            });
        }
        let (memory, epoch) = (self.memory.generation(), self.resources_epoch.get());
        for index in found {
            if once.on.get() {
                self.promote_direct_guest_typed_range(heap, index..index + 1, None, memory, epoch);
            }
            once.found.borrow_mut().push((heap.start, index));
            if heap.guest.borrow().promoted(index) {
                frame_time::count(Metric::TypedKept, 1);
                continue;
            }
            frame_time::count(Metric::TypedLost, 1);
            once.lost.set(once.lost.get() + 1);
            if once.verifies() {
                once.differ(|| format!("slot {index} of the heap at {:#x} becomes plain under a command that reads it as typed", heap.start));
            }
        }
    }

    /// Once all commands of a submission are prepared: counts the typed views that were written again under them, and makes
    /// the texel buffers of those that had none at hand.
    pub(in crate::native) fn keep_typed_views(&self) {
        self.check_texels();
        let once = &self.typed_once;
        let mut views = once.views.take();
        if views.is_empty() {
            return;
        }
        views.sort_unstable();
        views.dedup();
        let gathered = self.slots.on.get().then(|| self.slots.wanted.borrow());
        let heaps = self.heaps.borrow().clone();
        for heap in &heaps {
            let read = gathered.as_ref().and_then(|gathered| {
                let of_heap = |wanted: &&(_, Wanted)| wanted.0 == Rc::as_ptr(heap).cast();
                gathered.iter().find(of_heap).map(|wanted| &wanted.1.typed)
            });
            let from = views.partition_point(|view| view.0 < heap.start);
            for &(_, index) in views[from..].iter().take_while(|view| view.0 == heap.start) {
                let plain = || heap.typed_pending.borrow().contains(index);
                if plain() && once.keeps_views() {
                    let first = Binding {
                        typed_buffers: true,
                        typed_buf_masks: Some(std::array::from_fn(|slot| u64::from(slot == 0))),
                        ..Binding::default()
                    };
                    let table = [Some(Root::Table(heap.clone(), index))];
                    self.materialize_typed_buffers(&table, Some(&first), None);
                }
                let reads = |typed: &Vec<u64>| {
                    typed
                        .get(index / 64)
                        .is_some_and(|bits| bits >> (index % 64) & 1 != 0)
                };
                if read.is_some_and(|typed| !reads(typed)) {
                    frame_time::count(Metric::TypedViewPast, 1);
                    continue;
                }
                once.found.borrow_mut().push((heap.start, index));
                if plain() {
                    once.lost.set(once.lost.get() + 1);
                    frame_time::count(Metric::TypedViewLost, 1);
                } else {
                    frame_time::count(Metric::TypedViewKept, 1);
                }
            }
        }
    }

    /// Once a submission is ready to run: the slots that its commands read as typed and that show no texels, though their
    /// view could. It goes by what the slots are now, so it also finds one that the counts of the two above know nothing of.
    /// `verify` asks the entries themselves as well, and so does the caller if it is to `look`.
    fn typed_plain(&self, look: bool) -> Vec<(u64, usize)> {
        let mut found = Vec::new();
        if !self.slots.on.get() {
            return found;
        }
        let (gathered, heaps) = (self.slots.wanted.borrow(), self.heaps.borrow().clone());
        for heap in &heaps {
            let of_heap = |wanted: &&(_, Wanted)| wanted.0 == Rc::as_ptr(heap).cast();
            let Some((_, wanted)) = gathered.iter().find(of_heap) else {
                continue;
            };
            let entries = self
                .direct_pool_slots(heap)
                .filter(|_| look || self.typed_once.verifies());
            let (guest, pending) = (heap.guest.borrow(), heap.typed_pending.borrow());
            for &(word, _) in &wanted.list {
                let (word, typed) = (word as usize, wanted.typed[word as usize]);
                let mut plain = typed & pending.word(word);
                // What the GPU writes is plain, whatever the entry shows now.
                guest.typed_candidates_in(word, typed, |index, _| {
                    plain |= u64::from(guest.claims(index)) << (index % 64);
                });
                let mut rest = typed & !plain;
                while let (true, Some((entries, _))) = (rest != 0, entries) {
                    let index = word * 64 + rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    // SAFETY: an entry of this coherent heap storage.
                    let [_, texture, size] = unsafe { entries.add(index).read_volatile() };
                    if texture == 0
                        && size != 0
                        && heap.is_pure(index)
                        && self
                            .read_direct_guest_slot(heap, index)
                            .is_some_and(|slot| {
                                is_typed_candidate_v(slot[16..].try_into().expect("16 bytes"))
                            })
                    {
                        plain |= 1 << (index % 64);
                    }
                }
                while plain != 0 {
                    found.push((heap.start, word * 64 + plain.trailing_zeros() as usize));
                    plain &= plain - 1;
                }
            }
        }
        found.sort_unstable();
        found
    }

    /// Counts the slots of [`Self::typed_plain`]: those a shader says it reads, which are faults, and the others. A program of
    /// several stages counts as reading the whole span of every bound table as typed. The title may give what is past a
    /// table's end to another list by now, and a table that no stage reads may be one that an earlier pipeline used.
    pub(in crate::native) fn count_typed_plain(
        &self,
        lists: &[&NativeList<B>],
        look: bool,
    ) -> (u64, u64) {
        let plain = self.typed_plain(look);
        if plain.is_empty() {
            return (0, 0);
        }
        // Of each, whether a shader says it reads it, and one that does or could.
        let mut readers = vec![(false, String::new()); plain.len()];
        for (root, binding) in self.table_commands(lists) {
            let typed = TypedReads::of(binding);
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else {
                    continue;
                };
                let span = Self::table_span(heap, slot, *first, binding);
                let named = table_check_count(slot, binding, 0);
                let from = plain.partition_point(|&at| at < (heap.start, span.start));
                let within = plain.iter().zip(&mut readers).skip(from);
                for (&(_, index), reader) in
                    within.take_while(|(at, _)| **at < (heap.start, span.end))
                {
                    let says = index < first + named;
                    let reads = binding.is_none() || typed.table(slot, *first).wants(index);
                    if reads && !reader.0 && (says || reader.1.is_empty()) {
                        let name = binding.map_or("?", |b| &b.name);
                        *reader = (says, format!("{name} entry {} of {named}", index - first));
                    }
                }
            }
        }
        let read = readers.iter().filter(|reader| reader.0).count() as u64;
        let beyond = plain.len() as u64 - read;
        frame_time::count(Metric::TypedPlain, read);
        frame_time::count(Metric::TypedBeyond, beyond);
        let lately = |at: Instant| at.elapsed().as_secs() == 0;
        if frame_time::enabled() && !self.typed_once.told.get().is_some_and(lately) {
            self.typed_once.told.set(Some(Instant::now()));
            // Those that count first.
            let mut slots: Vec<_> = plain.iter().zip(&readers).collect();
            slots.sort_by_key(|(_, reader)| !reader.0);
            let slots: Vec<_> = slots
                .iter()
                .take(8)
                .map(|(at, reader)| format!("{}: {}", reader.1, self.plain_slot(**at)))
                .collect();
            tracing::info!(
                read,
                beyond,
                ?slots,
                "slots that show no texels to a command that reads them as typed"
            );
        }
        (read, beyond)
    }

    /// What a slot of [`Self::typed_plain`] is, for the log: why it is plain, its entry, the view this was written for as
    /// far as it is known, and what the title holds there now.
    fn plain_slot(&self, (start, index): (u64, usize)) -> String {
        let Some((heap, _)) = self.heap_at(start) else {
            return "gone".into();
        };
        let entry = self.backend.argument_words(&heap.heap, index);
        let was = heap.addresses.borrow().as_ref().map(|pages| {
            // SAFETY: the row of a slot of this heap.
            let row = unsafe { pages.ptr().cast::<[u32; 8]>().add(index).read_volatile() };
            [row[0], row[1], row[2], row[3]]
        });
        let now = self.read_direct_guest_slot(&heap, index).map(|slot| {
            let dword = |i: usize| slot[4 * i..4 * i + 4].try_into().expect("4 bytes");
            std::array::from_fn::<u32, 8, _>(|i| u32::from_le_bytes(dword(i)))
        });
        let why = if heap.typed_pending.borrow().contains(index) {
            "waits"
        } else if heap.guest.borrow().claims(index) {
            "left to the GPU"
        } else {
            match (was, now) {
                (Some(was), Some(now)) if was == now[4..] => "written plain",
                (Some(_), Some(_)) => "written by the title since",
                _ => "plain",
            }
        };
        format!("slot {index} {why}, shows {entry:x?} for {was:x?}, now {now:x?}")
    }

    /// Names the programs that read the slots found by the first two above, once a second at most.
    pub(in crate::native) fn name_typed_readers(&self, lists: &[&NativeList<B>]) {
        let once = &self.typed_once;
        let mut found = once.found.take();
        let lately = |at: Instant| at.elapsed().as_secs() == 0;
        if found.is_empty() || !frame_time::enabled() || once.named.get().is_some_and(lately) {
            return;
        }
        once.named.set(Some(Instant::now()));
        found.sort_unstable();
        found.dedup();
        let mut programs = std::collections::BTreeMap::new();
        for cmd in lists.iter().flat_map(|list| &list.cmds) {
            let (kind, root, binding) = match cmd {
                Cmd::Dispatch { root, pso, .. } => ("dispatch", root, pso.binding.as_ref()),
                Cmd::Draw { root, binding, .. } => ("draw", root, binding.as_deref()),
                _ => continue,
            };
            let (Some(binding), typed) = (binding, TypedReads::of(binding)) else {
                continue;
            };
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else {
                    continue;
                };
                let span = Self::table_span(heap, slot, *first, Some(binding));
                let from = found.partition_point(|&at| at < (heap.start, span.start));
                let slots = found[from..]
                    .iter()
                    .take_while(|&&at| at < (heap.start, span.end))
                    .filter(|at| typed.table(slot, *first).wants(at.1))
                    .count();
                if slots != 0 {
                    let pixel = binding.ps.as_ref().map(|ps| ps.name.clone());
                    *programs
                        .entry((kind, binding.name.clone(), pixel))
                        .or_insert(0) += slots;
                }
            }
        }
        let lost = once.lost.get();
        tracing::info!(
            slots = found.len(),
            lost,
            ?programs,
            "typed buffers that a later command looked at again"
        );
    }

    /// Keeps the texture of the read-only typed view that a command has just written in entry `index`, if others can share it.
    pub(in crate::native) fn learn_window(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        (addr, size, stride): (u64, u64, u32),
    ) {
        if !self.typed_once.on.get() {
            return;
        }
        let Some([gpu, texture, last]) = self.backend.argument_words(&heap.heap, index) else {
            return;
        };
        let Some((window, _)) = window(gpu, size, stride).filter(|window| window.1 == last) else {
            return;
        };
        let mut windows = self.typed_once.windows.borrow_mut();
        if windows.texture(window).is_some() {
            return;
        }
        // Not over a buffer of the host's own: that can go at any time.
        let Some(pool) = self
            .direct_pool_run(heap, addr, size, addr + size)
            .and_then(|_| self.memory.mapping_at(addr))
            .map(|m| m.pool)
        else {
            return;
        };
        let entry = self.backend.capture_descriptor(&heap.heap, index);
        // At the end of its pool a texture is cut short.
        let whole = self
            .backend
            .typed_texture(&entry)
            .is_some_and(|t| t.2 >= 1 << (window.1 >> 8));
        if whole {
            windows.hot.insert(
                window,
                Kept {
                    texture,
                    pool,
                    entry,
                },
            );
        }
    }

    /// `verify`, before a command makes the texel buffers it still lacks in `range`, of which its shaders read those in
    /// `mask`: what it would write over an entry that the read has written must be the same. Then the read's stays, else
    /// today's.
    #[cold]
    pub(in crate::native) fn verify_typed_once(
        &self,
        heap: &NativeHeap<B>,
        range: Range<usize>,
        mask: Option<u64>,
        (memory, epoch): (u64, u64),
    ) {
        let once = &self.typed_once;
        let Some((entries, _)) = self.direct_pool_slots(heap).filter(|_| once.verifies()) else {
            return;
        };
        for index in range.clone() {
            let read = mask.is_none_or(|mask| {
                mask.checked_shr((index - range.start) as u32).unwrap_or(0) & 1 != 0
            });
            if !read
                || !heap.is_pure(index)
                || !once.compared.borrow_mut().insert((heap.start, index))
            {
                continue;
            }
            // SAFETY: `index` is a slot of the heap, whose entries and two tables hold a row for each.
            let shown = || unsafe {
                (
                    entries.add(index).read_volatile(),
                    heap.addresses
                        .borrow()
                        .as_ref()
                        .map(|p| p.ptr().cast::<[u32; 8]>().add(index).read_volatile()),
                    heap.strides
                        .borrow()
                        .as_ref()
                        .map(|p| p.ptr().cast::<u32>().add(index).read_volatile()),
                )
            };
            let slot = self.read_guest_slot(heap, index, true);
            let Some(slot) = slot.filter(valid_slot) else {
                continue;
            };
            let (head, tail) = (
                slot[..16].try_into().expect("16 bytes"),
                slot[16..].try_into().expect("16 bytes"),
            );
            let ours = shown();
            // Of another kind, or written by the title since the read.
            let v = ours
                .1
                .map(|row| <[u32; 4]>::try_from(&row[..4]).expect("4 dwords"));
            let slot_v = dwords(&tail);
            if !is_typed_candidate_v(&tail) || v.is_some_and(|v| v != slot_v) {
                continue;
            }
            heap.guest
                .borrow_mut()
                .claim_verified_slot_parts(index, head, tail, PrepMode::On);
            self.promote_direct_guest_typed_range(heap, index..index + 1, None, memory, epoch);
            frame_time::count(Metric::TypedCompared, 1);
            let mut todays = shown();
            // One the command cannot make is the GPU's to write, as a plain one.
            if !heap.guest.borrow().promoted(index) {
                todays.0 = [ours.0[0], 0, ours.0[2] & 0xffff_ffff];
            }
            // The back end can have forgotten the texture and made the same again.
            if todays.0[1] != ours.0[1] && todays.0[1] != 0 {
                let (_, size, stride) = vsharp_range(slot_v);
                let windows = once.windows.borrow();
                let kept = window(ours.0[0], size, stride)
                    .and_then(|(window, _)| windows.hot.get(&window))
                    .filter(|kept| kept.texture == ours.0[1]);
                let made = self
                    .backend
                    .typed_texture(&self.backend.capture_descriptor(&heap.heap, index));
                if made.is_some()
                    && kept.is_some_and(|kept| self.backend.typed_texture(&kept.entry) == made)
                {
                    todays.0[1] = ours.0[1];
                }
            }
            if todays == ours {
                heap.mirrored.borrow_mut().remove(&index);
                heap.guest
                    .borrow_mut()
                    .claim_non_guest(index, VIEW_TAG, PrepMode::On);
                self.backend.release_entries(&heap.heap, &[index]);
                // SAFETY: as above.
                unsafe { entries.add(index).write(ours.0) };
                continue;
            }
            heap.pure.borrow_mut()[index / 64] &= !(1 << (index % 64));
            heap.title_views.borrow_mut().remove(&index);
            once.differ(|| {
                format!(
                    "slot {index} of the heap at {:#x}: {ours:x?}, today {todays:x?}",
                    heap.start
                )
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::direct_vsharp::tests::{
        DirectRecording, Texel, Texels, cbv_vsharp, struct_vsharp, write_guest_slot,
    };
    use super::super::slot_threads::Threads;
    use super::super::tests::{TEXTURES, World, pool, random, texture_view, typed_view};
    use super::*;
    use crate::descriptor::{DIRECT_GUEST_UAV_INDEX, View};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use PrepMode::{Off, On, Verify};
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_backend::resources::Topology;
    use std::sync::atomic::AtomicBool;

    /// A host with the switch as given, whose GPU runs a submission when told to, over a back end that remembers `limit`
    /// textures, each shared by the views that start in the same `window` elements.
    fn world(mode: PrepMode, limit: usize, window: u64) -> World {
        let mut world = World::new((On, false));
        world.host.typed_once = TypedOnce::new(mode);
        world
            .host
            .backend
            .texels
            .replace(Some(Texels::new(limit, window)));
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        world.host.backend.recalls.set(true);
        world
    }

    /// Submits commands. The mark after which the GPU has run them.
    fn submit(world: &World, tables: &[(usize, usize, Option<u64>)]) -> u64 {
        world.submit(tables);
        if let Some(jobs) = &mut *world.host.backend.jobs.borrow_mut() {
            jobs.push_back(Vec::new());
        }
        world.host.backend.work_mark().unwrap_or(0)
    }

    fn finish(world: &World, mark: u64) {
        while !world.host.backend.work_done(mark) {
            assert!(world.run_job());
        }
    }

    fn made(world: &World) -> usize {
        world
            .host
            .backend
            .texels
            .borrow()
            .as_ref()
            .unwrap()
            .made
            .len()
    }

    /// The texture of entry word `texture`, if it still lives.
    fn living(world: &World, texture: u64) -> Option<Rc<Texel>> {
        world.host.backend.texels.borrow().as_ref().unwrap().made[texture as usize - 1].upgrade()
    }

    fn texture_at(world: &World, index: usize) -> u64 {
        world
            .host
            .backend
            .argument_words(&world.heap.heap, index)
            .unwrap()[1]
    }

    /// A view in window `n` of the first pool.
    fn view(n: u64) -> [u32; 4] {
        struct_vsharp(0x7000_0000 + n * 1024 + 64, 32, 4)
    }

    /// Maps a pool that the GPU sees off the title's 64 KiB pages, by two of its own.
    fn map_shifted(world: &World) -> u64 {
        let shifted = PoolInfo {
            base: pool(4).base + 0x8000,
            ..pool(4)
        };
        world.host.memory.mapped(0x7005_0000, 0x1_0000, &shifted, 0);
        0x7005_0000
    }

    /// Has a command read `v` from slot `index` as typed.
    fn show(world: &mut World, index: usize, v: [u32; 4]) -> u64 {
        write_guest_slot(&mut world.records[index], u32::MAX, 1, v);
        submit(world, &[(index, 1, Some(1))])
    }

    #[test]
    fn a_window_that_comes_back_still_has_its_texture() {
        let mut world = world(On, 4, 256);
        show(&mut world, 0, view(0));
        assert!(!world.heap.is_pure(0), "the command makes the first");
        show(&mut world, 1, view(0));
        assert!(world.heap.is_pure(1) && texture_at(&world, 1) == 1);
        // Then no entry shows it, and the back end forgets it.
        for index in [0, 1] {
            write_guest_slot(
                &mut world.records[index],
                u32::MAX,
                2,
                cbv_vsharp(0x7000_0400, 256),
            );
        }
        submit(&world, &[(0, 2, None)]);
        for n in 1..=8 {
            let mark = show(&mut world, 2, view(n));
            finish(&world, mark);
        }
        assert_eq!(made(&world), 9);
        show(&mut world, 0, view(0));
        assert!(
            world.heap.is_pure(0) && texture_at(&world, 0) == 1 && made(&world) == 9,
            "made anew"
        );
        assert!(living(&world, 1).is_some());
    }

    /// The buffer of a view over two pools is made for the second command, which has the third read its table again.
    #[test]
    fn a_table_read_again_leaves_what_an_earlier_command_found() {
        for (mode, hold) in [(On, Off), (Verify, Off), (On, On), (Verify, On)] {
            let mut world = world(mode, 8, 256);
            world.host.slots.hold.mode = hold;
            show(&mut world, 0, view(0));
            world.host.memory.mapped(0x7001_0000, 0x1_0000, &pool(3), 0);
            let over_two = struct_vsharp(0x7000_ff00, 128, 4);
            write_guest_slot(&mut world.records[100], u32::MAX, 1, over_two);
            let mark = submit(&world, &[(0, 1, Some(1)), (100, 1, Some(1)), (0, 1, None)]);
            // With `BAREMETAL_COVER_HOLD` it does not: the entry stays as it was read.
            assert_eq!(world.heap.is_pure(0), hold != Off, "{hold:?}");
            assert!(living(&world, texture_at(&world, 0)).is_some());
            finish(&world, mark);
            assert_eq!(texture_at(&world, 0), 1, "the GPU wrote over it");
            assert_eq!(world.host.typed_once.differs.get(), 0);
        }
    }

    /// A later submission does not read it as typed while the GPU still runs the one that does.
    #[test]
    fn a_texel_buffer_is_known_as_one_wherever_the_gpu_sees_its_pool() {
        for mode in [Off, On, Verify] {
            let mut world = world(mode, 8, 256);
            world.host.slots = SlotRuns::new(On, true);
            let shifted = map_shifted(&world);
            show(&mut world, 0, struct_vsharp(shifted + 64, 32, 4));
            assert!(!world.heap.is_pure(0), "the command makes the first");
            submit(&world, &[(0, 1, None)]);
            assert_ne!(texture_at(&world, 0), 0, "{mode:?}: taken from the first");
        }
    }

    /// A title thread maps pages all the while, so also between any two looks of a scan. Each time the second command looks at
    /// the slots of the first again.
    #[test]
    fn a_title_thread_that_maps_pages_takes_no_typed_buffer() {
        for (mode, hold) in [(Off, Off), (On, Off), (Verify, Off), (Off, On), (On, On), (Verify, On)] {
            let mut world = world(mode, 64, 256);
            world.host.slots.hold.mode = hold;
            let shifted = map_shifted(&world);
            for index in 0..8 {
                let pool = if index % 2 == 0 { 0x7000_0000 } else { shifted };
                let view = struct_vsharp(pool + index as u64 * 1024 + 64, 32, 4);
                write_guest_slot(&mut world.records[index], u32::MAX, 1, view);
            }
            // And one with a record of its own.
            world.record(8, &typed_view(0x7000_8000, 64));
            world.host.typed_once.keep_views = mode != Off;
            let (memory, done) = (world.host.memory.clone(), AtomicBool::new(false));
            let (mut plain, mut counted) = (0, 0);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    // Ends by itself should a submission panic.
                    for _ in 0..50_000_000 {
                        if done.load(Ordering::Relaxed) {
                            break;
                        }
                        memory.mapped(0x7003_0000, 0x1_0000, &pool(2), 0);
                    }
                });
                for n in 0..100_000 {
                    if n >= 500 && (mode != Off || hold != Off || plain != 0) {
                        break;
                    }
                    let mark = submit(&world, &[(0, 9, Some(0x1ff)), (0, 9, None)]);
                    counted += world.host.typed_plain(true).len() as u64;
                    finish(&world, mark);
                    plain += (0..9)
                        .filter(|&index| texture_at(&world, index) == 0)
                        .count() as u64;
                }
                done.store(true, Ordering::Relaxed);
            });
            let once = &world.host.typed_once;
            assert_eq!(once.lost.get(), plain, "{mode:?}: not all were counted");
            assert_eq!(counted, plain, "{mode:?}: not all were seen");
            // Held slots are not looked at again, so none is lost either way.
            let lost = mode == Off && hold == Off;
            assert_eq!(plain != 0, lost, "{mode:?}, {hold:?}: {plain} were lost");
            assert_eq!(once.differs.get(), 0);
        }
    }

    /// A program of several stages has no mask of what it reads as typed: that is all of every bound table, also the slots
    /// past its end and a table that no stage reads, which the title writes for another list meanwhile.
    #[test]
    fn a_slot_that_no_shader_says_it_reads_is_no_fault() {
        for mode in [Off, On, Verify] {
            let mut world = world(mode, 64, 256);
            let buffer = cbv_vsharp(0x7000_0400, 256);
            for (index, v) in [
                (0, view(0)),
                (1, buffer),
                (5, buffer),
                (16, buffer),
                (33, buffer),
            ] {
                write_guest_slot(&mut world.records[index], u32::MAX, 1, v);
            }
            let binding = Binding {
                table_entries: vec![(0, 2)],
                typed_buffers: true,
                ..Binding::default()
            };
            let mut list = NativeList::default();
            list.set_compute_pipeline(&Rc::new(ComputePso {
                pso: (),
                threads: [1; 3],
                binding: Some(binding),
            }));
            list.set_compute_root_table(0, &world.heap, 0);
            list.set_compute_root_table(1, &world.heap, 32);
            list.dispatch(1, 1, 1).unwrap();
            let counted = |world: &World| world.host.count_typed_plain(&[&list], true);
            world.host.execute(&(), &[&list], &[], &[]).unwrap();
            assert_eq!(counted(&world), (0, 0), "{mode:?}");
            for index in [5, 16, 33] {
                write_guest_slot(&mut world.records[index], u32::MAX, 2, view(1));
            }
            assert_eq!(counted(&world), (0, 2), "{mode:?}");
            let told = world.host.plain_slot((world.heap.start, 5));
            assert!(told.contains("written by the title since"), "{told}");
            write_guest_slot(&mut world.records[1], u32::MAX, 2, view(1));
            assert_eq!(
                counted(&world),
                (1, 2),
                "{mode:?}: a shader says it reads that one"
            );
        }
    }

    /// Prepares the commands of `lists` as a submission does, with a page of pool `id` mapped at `at` before each but the first.
    /// How many there are.
    fn prepare(
        world: &World,
        lists: &[&NativeList<DirectRecording>],
        at: usize,
        id: usize,
    ) -> usize {
        let _tables = world.host.clean_tables.begin(true);
        world.host.take_slots(lists);
        let mut commands = 0;
        for (root, binding) in world.host.table_commands(lists) {
            if commands != 0 {
                world.host.memory.mapped(at, 0x1_0000, &pool(id), 0);
            }
            commands += 1;
            world.host.remirror_tables(root, binding);
            world.host.materialize_typed_buffers(root, binding, None);
        }
        world.host.keep_typed_views();
        commands
    }

    fn written_view(at: u32, elements: u32) -> View {
        let (mut resource, mut desc) = ([0; 14], [0; 16]);
        resource[0] = 1;
        (desc[0], desc[1], desc[4], desc[10]) = (2, 1, elements, at);
        View::Placed(true, resource, desc)
    }

    /// The first command reads or writes slot 5 as a typed buffer. The second has its table below, of which 16 entries are read, and
    /// a page mapped between the two has it read them again.
    #[test]
    fn a_typed_view_stays_one_under_an_earlier_command_when_a_page_is_mapped() {
        for view in [typed_view(0x7000_0000, 64), written_view(0x7000_0000, 64)] {
            // Elsewhere; the same and another page under the view.
            for (at, id) in [(0x7003_0000, 2), (0x7000_0000, 1), (0x7000_0000, 2)] {
                for (keeps, light) in [(true, true), (true, false), (false, true)] {
                    let mut world = World::new((On, light));
                    world.host.typed_once.keep_views = keeps;
                    world.host.typed_once.stay.mode = Off; // it keeps them too
                    world.record(5, &view);
                    // The same bytes in an entry that no command reads as typed.
                    world.record(6, &view);
                    prepare(
                        &world,
                        &[&world.list(&[(5, 1, Some(1)), (0, 1, None)])],
                        at,
                        id,
                    );
                    assert_eq!(texture_at(&world, 5) != 0, keeps, "{at:#x} {id}");
                    assert_eq!(world.host.typed_once.lost.get(), u64::from(!keeps));
                    assert_eq!(world.host.typed_once.found.borrow().len(), 1);
                    // A command that reads the bytes as they are finds the same ones in both.
                    let [typed, plain] = [5, 6].map(|index| {
                        world
                            .host
                            .backend
                            .argument_words(&world.heap.heap, index)
                            .unwrap()
                    });
                    assert_eq!([typed[0], 0, typed[2] & 0xffff_ffff], plain, "{at:#x} {id}");
                }
            }
        }
    }

    /// The frame that had no sea: a page was mapped before every command. A dispatch wrote the patches as a typed buffer and a
    /// draw read others so, each with a command behind it that had the slot in its table.
    #[test]
    fn a_dispatch_and_a_draw_keep_their_typed_views() {
        for keeps in [true, false] {
            let mut world = World::new((On, true));
            world.host.typed_once.keep_views = keeps;
            world.host.typed_once.stay.mode = Off; // it keeps them too
            world.record(25, &written_view(0x7000_0000, 64));
            world.record(12, &typed_view(0x7000_4000, 64));
            let mut draw = NativeList::default();
            draw.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
            draw.set_graphics_binding(Some(Rc::new(Binding {
                table_entries: vec![(0, 1)],
                typed_buffers: true,
                typed_buf_masks: Some(std::array::from_fn(|slot| u64::from(slot == 0))),
                ..Binding::default()
            })));
            draw.set_graphics_root_table(0, &world.heap, 12);
            draw.set_render_targets(&[Rc::new(0)], None);
            draw.draw_instanced(3, 1, 0, 0).unwrap();
            let (first, last) = (
                world.list(&[(25, 1, Some(1)), (20, 1, None)]),
                world.list(&[(5, 1, None)]),
            );
            assert_eq!(prepare(&world, &[&first, &draw, &last], 0x7003_0000, 2), 4);
            for index in [25, 12] {
                assert_eq!(texture_at(&world, index) != 0, keeps, "{index}");
            }
            assert_eq!(world.host.typed_once.lost.get(), if keeps { 0 } else { 2 });
        }
    }

    #[test]
    fn a_typed_view_stays_one_when_a_texture_that_was_in_its_slot_is_made_again() {
        for switches in [(Off, false), (On, false), (On, true)] {
            let mut world = World::new(switches).names();
            world.host.typed_once.stay.mode = On;
            let register = |world: &World| {
                world.host.register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]));
                world.host.remirror_shown(TEXTURES[0]);
            };
            register(&world);
            world.record(0, &texture_view(TEXTURES[0], false));
            world.submit(&[(0, 1, None)]);
            world.host.release_resource(TEXTURES[0]);
            world.record(0, &typed_view(0x7000_0000, 64));
            world.submit(&[(0, 1, Some(1))]);
            // Entries in the light form get their stamp back from their view. This one has only the stamp.
            world.host.settle(&world.heap, 0..1);
            assert_ne!(texture_at(&world, 0), 0, "{switches:?}");
            register(&world);
            assert_ne!(texture_at(&world, 0), 0, "{switches:?}: the GPU may still run the command that reads it as typed");
            world.record(0, &typed_view(0x7000_4000, 64));
            world.submit(&[(0, 1, None)]);
            assert_eq!(texture_at(&world, 0), 0, "{switches:?}: a new view");
        }
    }

    #[test]
    fn a_typed_view_stays_one_until_the_title_writes_another() {
        let mut world = World::new((On, true));
        world.host.typed_once.keep_views = true;
        world.record(5, &typed_view(0x7000_0000, 64));
        world.submit(&[(5, 1, Some(1))]);
        world.host.memory.mapped(0x7003_0000, 0x1_0000, &pool(2), 0);
        world.submit(&[(0, 1, None)]);
        assert!(
            texture_at(&world, 5) != 0,
            "the GPU may still run the command that reads it as typed"
        );
        world.record(5, &typed_view(0x7000_4000, 64));
        world.submit(&[(0, 1, None)]);
        assert_eq!(texture_at(&world, 5), 0, "a new view");
    }

    /// The submission before is still at work with what its entries showed, while the slots are read again for the next one:
    /// views, tables, pages and the cache of views change at random. An entry whose slot and page stay the same must not be
    /// without its texels at any step, whether the next submission reads it as typed or not.
    #[test]
    fn an_entry_read_again_keeps_its_texels_while_the_next_submission_is_prepared() {
        for mode in [Off, Verify] {
            let (mut kept, mut lost) = (0, 0);
            for seed in 1..=60 {
                let mut random = random(seed);
                let mut world = World::new((On, seed % 2 == 0));
                world.host.typed_once.stay.mode = mode;
                if seed % 3 == 0 {
                    world.host.mirror_cache_limit = 2;
                }
                let map = |world: &World, random: &mut dyn FnMut(u64) -> u64| {
                    let (page, id) = (random(4) as usize, 1 + random(8) as usize / 7);
                    let at = 0x7000_0000 + page * 0x1_0000;
                    let memory = &world.host.memory;
                    memory.mapped(at, 0x1_0000, &pool(id), page * 0x1_0000);
                };
                // The slots with a view that no table has reached yet.
                let mut new = [false; 24];
                for step in 0..60 {
                    let shown = |world: &World| {
                        let entry =
                            |index| world.host.backend.argument_words(&world.heap.heap, index);
                        std::array::from_fn::<_, 24, _>(|i| (world.records[i], entry(i).unwrap()))
                    };
                    let mut before = shown(&world);
                    for _ in 0..random(4) {
                        let at = 0x7000_0000 + random(3) * 0x1_0000;
                        let view = match random(4) {
                            0 => written_view(at as u32, 64),
                            _ => typed_view(at, 64),
                        };
                        let index = random(24) as usize;
                        world.record(index, &view);
                        new[index] = true;
                    }
                    if random(3) != 0 {
                        map(&world, &mut random);
                    }
                    let tables: Vec<_> = (0..1 + random(4))
                        .map(|_| {
                            let typed = random(3) != 0;
                            (random(24) as usize, 8, typed.then(|| random(256)))
                        })
                        .collect();
                    let unread = new;
                    let mut look = |world: &World, what: &str| {
                        let now = shown(world);
                        for (index, (was, now)) in before.iter().zip(&now).enumerate() {
                            if unread[index] || was.1[0] != now.1[0] || was.1[1] == 0 {
                                continue;
                            }
                            *if now.1[1] != 0 { &mut kept } else { &mut lost } += 1;
                            assert!(
                                mode == Off || now.1[1] != 0,
                                "seed {seed}, step {step}, {what}: slot {index} is {now:x?}"
                            );
                        }
                        before = now;
                    };
                    let list = world.list(&tables);
                    let _tables = world.host.clean_tables.begin(true);
                    world.host.take_slots(&[&list]);
                    look(&world, "slots read");
                    for (root, binding) in world.host.table_commands(&[&list]) {
                        world.host.remirror_tables(root, binding);
                        look(&world, "tables read");
                        world.host.materialize_typed_buffers(root, binding, None);
                        look(&world, "command prepared");
                        if random(3) == 0 {
                            map(&world, &mut random);
                        }
                    }
                    world.host.keep_typed_views();
                    look(&world, "submission prepared");
                    assert_eq!(world.host.typed_once.stay.misfits.get(), 0);
                    for &(at, ..) in &tables {
                        new[at..(at + 16).min(24)].fill(false);
                    }
                }
            }
            assert!(kept > 5_000, "{mode:?}: {kept}");
            assert_eq!(lost != 0, mode == Off, "{mode:?}: {lost} of {kept}");
        }
    }

    #[test]
    fn texels_go_with_the_view_and_the_page_that_they_were_made_for() {
        let mut world = world(Off, 8, 256);
        world.host.typed_once.stay.mode = Verify;
        let entry = |world: &World| {
            let backend = &world.host.backend;
            backend.argument_words(&world.heap.heap, 5).unwrap()
        };
        world.record(5, &typed_view(0x7000_0000, 64));
        submit(&world, &[(5, 1, Some(1))]);
        let old = entry(&world);
        assert_eq!((old[0], old[1]), (0x3000_0000, 1));
        // The same view, first for a command that reads bytes and then as typed, over another page: the texels of that one.
        for (mask, id) in [(None, 2), (Some(1), 1), (Some(1), 2)] {
            world
                .host
                .memory
                .mapped(0x7000_0000, 0x1_0000, &pool(id), 0);
            submit(&world, &[(5, 1, mask)]);
            let now = entry(&world);
            assert_eq!(now[0], pool(id).base as u64);
            assert_eq!(living(&world, now[1]).unwrap().start, now[0]);
        }
        // Another view of the same bytes, and one of others. Neither has texels until a command makes them.
        for view in [written_view(0x7000_0000, 64), typed_view(0x7000_4000, 32)] {
            world.record(5, &view);
            let list = world.list(&[(5, 1, Some(1))]);
            {
                let _tables = world.host.clean_tables.begin(true);
                world.host.take_slots(&[&list]);
            }
            assert_eq!(texture_at(&world, 5), 0);
            submit(&world, &[(5, 1, Some(1))]);
            assert_ne!(texture_at(&world, 5), 0);
        }
        assert_eq!(world.host.typed_once.stay.misfits.get(), 0);
        // An entry that something else wrote over is told.
        world.host.memory.mapped(0x7003_0000, 0x1_0000, &pool(2), 0);
        let list = world.list(&[(5, 1, Some(1))]);
        let _tables = world.host.clean_tables.begin(true);
        world.host.take_slots(&[&list]);
        let backend = &world.host.backend;
        backend.write_descriptor(&world.heap.heap, 5, &(old, None));
        world.host.keep_typed_views();
        assert_eq!(world.host.typed_once.stay.misfits.get(), 1);
    }

    #[test]
    fn a_texture_outlives_the_commands_that_read_it() {
        let mut world = world(On, 4, 256);
        world.host.typed_once.windows.borrow_mut().turn = 2;
        for _ in 0..3 {
            let mark = show(&mut world, 0, view(0));
            finish(&world, mark);
        }
        // Empties the host's own cache of such entries.
        world.host.memory.mapped(0x7003_0000, 0x1_0000, &pool(2), 0);
        let last = show(&mut world, 0, view(0));
        assert!(world.heap.is_pure(0));
        for n in 1..=12 {
            show(&mut world, 0, view(n));
        }
        assert!(
            !world
                .host
                .typed_once
                .windows
                .borrow()
                .hot
                .contains_key(&window(0x3000_0040, 128, 4).unwrap().0)
        );
        assert!(
            living(&world, 1).is_some(),
            "the GPU has not run its command yet"
        );
        finish(&world, last);
        for n in 13..=16 {
            let mark = show(&mut world, 0, view(n));
            finish(&world, mark);
        }
        assert!(living(&world, 1).is_none(), "nothing needs it any more");
    }

    #[test]
    fn a_texture_goes_with_the_pool_it_lies_over() {
        let mut world = world(On, 0, 256);
        show(&mut world, 0, view(0));
        show(&mut world, 1, struct_vsharp(0x7002_0040, 32, 4));
        world.host.memory.mapped(0x7002_0000, 0x2_0000, &pool(3), 0);
        world.host.memory.pool_released(&pool(2));
        // Its last command is still to run.
        let last = submit(&world, &[(0, 2, Some(3))]);
        assert!(living(&world, 2).is_some());
        finish(&world, last);
        submit(&world, &[(0, 2, Some(3))]);
        assert!(living(&world, 2).is_none() && living(&world, 1).is_some());
        assert_eq!(
            living(&world, texture_at(&world, 1)).map(|texel| texel.start),
            Some(0x7000_0000)
        );
    }

    #[test]
    fn verify_counts_an_entry_that_differs_and_keeps_todays() {
        let mut world = world(Verify, 4, 256);
        for index in [0, 1] {
            show(&mut world, index, view(index as u64));
        }
        let both = [(0, 2, Some(3))];
        submit(&world, &both);
        assert!(
            world.host.typed_once.differs.get() == 0
                && world.heap.is_pure(0)
                && world.heap.is_pure(1)
        );
        // The first window with the texture of the second.
        let mut windows = world.host.typed_once.windows.borrow_mut();
        let second = windows
            .hot
            .extract_if(|_, kept| kept.texture == 2)
            .next()
            .unwrap()
            .1;
        *windows.hot.values_mut().next().unwrap() = second;
        drop(windows);
        submit(&world, &both);
        assert_eq!(world.host.typed_once.differs.get(), 1);
        assert_eq!([0, 1].map(|index| texture_at(&world, index)), [1, 2]);
    }

    /// The words of entry `index` that every shader reads, and its texture with the view's first element in it. Of a view over
    /// two pools, for which each host makes a buffer of its own, only what does not hang on the buffer's address.
    fn shown(world: &World, index: usize) -> ([u64; 2], Option<(Rc<Texel>, u64)>) {
        let [gpu, texture, last] = world
            .host
            .backend
            .argument_words(&world.heap.heap, index)
            .unwrap();
        let texel = (texture != 0).then(|| {
            living(world, texture)
                .unwrap_or_else(|| panic!("entry {index} shows a texture that went"))
        });
        if gpu >> 32 != 0 {
            let texel = texel.map(|texel| {
                Rc::new(Texel {
                    start: 0,
                    width: 0,
                    ..*texel
                })
            });
            return (
                [gpu & 0xfff, last & 0xffff_ffff],
                texel.map(|texel| (texel, 0)),
            );
        }
        (
            [gpu, last & 0xffff_ffff],
            texel.map(|texel| (texel, last >> 32)),
        )
    }

    /// What a submission may still read.
    struct Reads {
        mark: u64,
        /// The textures its entries showed, for a shader that goes by the index.
        textures: Vec<u64>,
        /// Its typed slots, by their version.
        typed: Vec<(usize, u32, ([u64; 2], u64))>,
    }

    /// Slots, tables and pools change at random, and the GPU is behind. With the switch on, comparing and changing, what a
    /// submission reads as typed shows at once what it shows with the switch off, the rest once the GPU has translated it.
    /// And neither a texture goes nor a typed entry changes that a command may still read.
    #[test]
    fn every_submission_shows_the_typed_views_of_todays_way() {
        let (mut once, mut left, mut gone) = (0, 0, 0);
        for seed in 1..=60 {
            let mut random = random(seed);
            // Also back ends with another rule than [`window`]: a texture for each view, and larger windows.
            let window = [0, 512, 256, 256][seed as usize % 4];
            let mut worlds = [Off, On, Verify, On].map(|mode| world(mode, 3, window));
            // Here each entry is right at once.
            worlds[0].host.backend.jobs.replace(None);
            // With and without the short way for other views.
            worlds[1].host.slots = SlotRuns::new(On, seed % 3 == 0);
            worlds[2].host.slots = SlotRuns::new(Verify, seed % 3 == 0);
            worlds[1].host.slots.threads = Threads::new([0, 1, 2, 4, 8][seed as usize % 5], false, 1);
            worlds[2].host.slots.threads = Threads::new([0, 4][seed as usize % 2], true, 1);
            for world in &worlds {
                world.host.typed_once.windows.borrow_mut().turn =
                    if seed % 2 == 0 { 6 } else { 60 };
                world.host.memory.mapped(0x7000_0000, 0x4_0000, &pool(2), 0);
            }
            let mut reads: [Vec<Reads>; 4] = Default::default();
            let (mut versions, mut torn) = ([0u32; 200], [false; 200]);
            for step in 0..60 {
                for _ in 0..random(16) {
                    let (index, kind, from) =
                        (random(200) as usize, random(17), random(200) as usize);
                    let (stride, generation) =
                        ([4, 8, 16][random(3) as usize], 1 + random(3) as u32);
                    // Few places, so that windows come back. The last is cut short in half of the pages, and a view there can end
                    // in the next page, which another pool can hold.
                    let (block, most) = [(0, 600), (0x1000, 600), (0x1_0000 - 768 * stride, 900)]
                        [random(3) as usize];
                    let past = random(16) * if random(8) == 0 { 4 } else { stride };
                    let (at, count) = (
                        0x7000_0000 + random(4) * 0x1_0000 + block + past,
                        1 + random(most) as u32,
                    );
                    versions[index] += 1;
                    for world in &mut worlds {
                        let copied = world.records[from];
                        let slot = &mut world.records[index];
                        match kind {
                            0..=7 => write_guest_slot(
                                slot,
                                u32::MAX,
                                generation,
                                struct_vsharp(at, count, stride as u32),
                            ),
                            8 => write_guest_slot(
                                slot,
                                DIRECT_GUEST_UAV_INDEX,
                                generation,
                                struct_vsharp(at, count, stride as u32),
                            ),
                            9 => write_guest_slot(
                                slot,
                                u32::MAX,
                                generation,
                                cbv_vsharp(at & !0xff, 256),
                            ),
                            10 => write_guest_slot(
                                slot,
                                u32::MAX,
                                generation,
                                struct_vsharp(at, 1 + count / 8, 32),
                            ),
                            11 => write_guest_slot(slot, u32::MAX, generation, NULL_VSHARP),
                            12 => *slot = [0; 8],
                            // Its writer is not done.
                            13 => slot[4] ^= 0x100,
                            _ => *slot = copied,
                        }
                    }
                }
                // Every page stays mapped: what a view of a hole shows is not the same in any two runs.
                let (page, id, offset, change) = (
                    random(4) as usize,
                    2 + random(3) as usize,
                    random(4) as usize,
                    random(16),
                );
                if change < 4 {
                    versions.iter_mut().for_each(|version| *version += 1);
                }
                for memory in worlds.iter().map(|world| &world.host.memory) {
                    match change {
                        0..=2 => memory.mapped(
                            0x7000_0000 + page * 0x1_0000,
                            0x1_0000,
                            &pool(id),
                            offset * 0x1_0000,
                        ),
                        3 => {
                            memory.mapped(0x7000_0000, 0x4_0000, &pool(id % 3 + 2), 0);
                            memory.pool_released(&pool(id));
                        }
                        _ => {}
                    }
                }
                if random(4) == 0 {
                    worlds[3].host.typed_once.mode = [Off, On][random(2) as usize];
                }
                let tables: Vec<_> = (0..random(6))
                    .map(|_| {
                        let (at, slots) = (random(200) as usize, 1 + random(90) as usize);
                        let typed = (at..(at + 64).min(200))
                            .filter(|&i| worlds[0].is_typed(i))
                            .fold(0, |mask, i| mask | 1 << (i - at));
                        (
                            at,
                            slots,
                            (random(3) != 0).then(|| typed & random(u64::MAX)),
                        )
                    })
                    .collect();
                // Of a shorter table 16 are read.
                let read = |index: usize| {
                    tables
                        .iter()
                        .filter(move |t| (t.0..t.0 + t.1.max(16)).contains(&index))
                };
                let typed = |index: usize| {
                    read(index).any(|t| {
                        index - t.0 < 64 && t.2.is_some_and(|mask| mask >> (index - t.0) & 1 != 0)
                    })
                };
                // No shader may read a slot whose writer is not done, nor what it then shows until a table reads a view there.
                for (index, torn) in torn.iter_mut().enumerate() {
                    let view = worlds[0].holds_view(index);
                    let again = view == Some(true) && read(index).next().is_some();
                    *torn = view == Some(false) || *torn && !again;
                }
                let runs = random(4);
                for (n, (world, reads)) in worlds.iter().zip(&mut reads).enumerate() {
                    let what = format!("seed {seed}, step {step}, world {n}");
                    let mut now = Reads {
                        mark: submit(world, &tables),
                        textures: Vec::new(),
                        typed: Vec::new(),
                    };
                    for index in 0..200 {
                        let typed = typed(index);
                        if torn[index] || !typed && world.heap.handed.borrow().unfinished(index) {
                            continue;
                        }
                        let (ours, todays) = (shown(world, index), shown(&worlds[0], index));
                        if ours.1.is_some() {
                            now.textures.push(texture_at(world, index));
                        }
                        if world.holds_view(index) != Some(true) {
                            continue;
                        }
                        assert!(
                            !typed || ours == todays,
                            "{what}, slot {index}: {ours:x?}, today {todays:x?}"
                        );
                        assert!(
                            read(index).next().is_none() || ours.0 == todays.0,
                            "{what}, slot {index}: {ours:x?}, today {todays:x?}"
                        );
                        if let Some((_, first)) = ours.1.filter(|_| typed) {
                            now.typed.push((index, versions[index], (ours.0, first)));
                        }
                        if n == 1 && typed {
                            *if world.heap.is_pure(index) {
                                &mut once
                            } else {
                                &mut left
                            } += 1;
                        }
                    }
                    reads.push(now);
                    reads.retain(|reads| !world.host.backend.work_done(reads.mark));
                    for before in &*reads {
                        for &texture in &before.textures {
                            assert!(
                                living(world, texture).is_some(),
                                "{what}: texture {texture} went"
                            );
                        }
                        for &(index, version, was) in &before.typed {
                            let now = shown(world, index);
                            assert!(
                                versions[index] != version
                                    || (now.0, now.1.clone().map_or(u64::MAX, |texel| texel.1))
                                        == was,
                                "{what}, slot {index} changed: {now:x?}, was {was:x?}"
                            );
                        }
                    }
                    for _ in 0..runs {
                        world.run_job();
                    }
                }
                assert_eq!(
                    worlds[2].host.typed_once.differs.get(),
                    0,
                    "seed {seed}, step {step}"
                );
                assert_eq!(
                    worlds[2].host.slots.differs.get(),
                    0,
                    "seed {seed}, step {step}: {}",
                    worlds[2].host.slots.last.borrow()
                );
                assert_eq!(worlds[2].host.slots.threads.differs.get(), 0, "seed {seed}, step {step}");
            }
            gone += worlds[1]
                .host
                .backend
                .texels
                .borrow()
                .as_ref()
                .unwrap()
                .made
                .iter()
                .filter(|texel| texel.strong_count() == 0)
                .count();
        }
        assert!(
            once > 5_000 && gone > 1_000,
            "{once} typed slots were written once and {left} left, {gone} textures went"
        );
    }
}

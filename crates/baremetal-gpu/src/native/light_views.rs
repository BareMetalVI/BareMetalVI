//! `BAREMETAL_SLOT_VIEWS`: heap entries that show a view of the mirror cache with nothing else kept of each.
//!
//! The tables of a frame name some 1,800 image and typed buffer views in 22,000 slots, nearly all new ones of the title's
//! ring. For each the host stamped the entry, noted its image and counted it among the owners of the texture, and dropped
//! all that when the ring came round. Of a light entry it keeps a bit and the number of its view. The view owns the
//! texture once, in an entry past those of the title, and lists the entries that show it. Code that asks more of an entry
//! settles it first: then it is as [`NativeHost::cached_mirror`] leaves one.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]
use super::table_clean::Dependencies;
use super::*;
use std::ops::Range;

/// Says that the entries asked about are not light: all they show is in [`super::super::list::Images`].
#[derive(Clone, Copy)]
pub(in crate::native) struct NotLight(());

/// Why a view that is not stamped yet goes the long way.
#[derive(Clone, Copy)]
pub(super) enum Long {
    /// The mirror cache has none.
    Uncached,
    /// It has more to an entry than a light one keeps.
    More,
    /// A shader reads it as a typed buffer, and the texel buffer is not made yet.
    Untexelled,
    Other,
}

/// The light entries of a heap and their views.
#[derive(Default)]
pub(in crate::native) struct LightViews {
    /// A bit for each light entry.
    bits: Vec<u64>,
    /// Its view.
    of: Vec<u32>,
    views: Vec<Option<LightView>>,
    free: Vec<u32>,
    /// Views whose last entry went: [`NativeHost::sweep`] frees them.
    idle: Vec<u32>,
    /// The latest view of each of the title's view numbers.
    latest: Vec<u32>,
    images: CacheMap<usize, Vec<u32>>,
    /// The textures of views that got their first entry, for [`NativeHeap::take_fresh`].
    fresh: Vec<usize>,
}

pub(super) struct LightView {
    record: [u8; 12],
    stamp: Rc<MirrorStamp>,
    /// When it was last found current.
    checked: Dependencies,
    /// What a shader finds: the heap entry and the words of the two tables.
    pub(super) entry: [u64; 3],
    pub(super) address: [u32; 8],
    pub(super) strides: [u32; 2],
    pub(super) title: Option<TitleView>,
    image: Option<usize>,
    /// Whether it is for shaders that read a typed buffer.
    typed: bool,
    /// How many entries show it: all are in `entries`, some more than once and among others that did.
    count: usize,
    entries: Vec<u32>,
}

impl LightViews {
    pub(super) fn fit(&mut self, count: usize) {
        self.bits.resize(count.div_ceil(64), 0);
        self.of.resize(count, 0);
    }

    pub(in crate::native) fn take_fresh(&mut self) -> Vec<usize> { std::mem::take(&mut self.fresh) }

    /// Which of the 64 entries from `64 * word` on are light.
    #[inline]
    pub(super) fn word(&self, word: usize) -> u64 { self.bits.get(word).copied().unwrap_or(0) }

    #[cfg(test)]
    pub(super) fn bits(&self) -> &[u64] { &self.bits }

    #[inline]
    fn holds(&self, index: usize) -> bool { self.word(index / 64) >> (index % 64) & 1 != 0 }

    pub(super) fn view(&self, id: u32) -> &LightView { self.views[id as usize].as_ref().expect("a view in use") }

    pub(super) fn shows_record(&self, index: usize, record: &[u8]) -> bool {
        self.holds(index) && self.view(self.of[index]).record == record
    }

    /// Entry `index` shows view `id`.
    #[inline]
    pub(super) fn put(&mut self, index: usize, id: u32) {
        if self.holds(index) {
            if self.of[index] == id { return; }
            self.end(index);
        }
        self.bits[index / 64] |= 1 << (index % 64);
        self.of[index] = id;
        let view = self.views[id as usize].as_mut().expect("a view in use");
        view.count += 1;
        if view.count == 1 { self.fresh.extend(view.image); }
        view.entries.push(index as u32);
        if view.entries.len() > 64 + 2 * view.count {
            // Each once: its bit is away while the rest are looked at.
            let (bits, of) = (&mut self.bits, &self.of);
            view.entries.retain(|&i| {
                let (word, bit) = (&mut bits[i as usize / 64], 1 << (i % 64));
                let shows = of[i as usize] == id && *word & bit != 0;
                if shows { *word &= !bit; }
                shows
            });
            for &i in &view.entries { bits[i as usize / 64] |= 1 << (i % 64); }
        }
    }

    /// Entry `index` is not light any more. Its view, if it was.
    #[inline]
    pub(super) fn end(&mut self, index: usize) -> Option<u32> {
        if !self.holds(index) { return None; }
        self.bits[index / 64] &= !(1 << (index % 64));
        let id = self.of[index];
        let view = self.views[id as usize].as_mut().expect("a view in use");
        view.count -= 1;
        if view.count == 0 { self.idle.push(id); }
        Some(id)
    }

    /// The record and image of light entry `index`.
    #[cold]
    pub(super) fn shown(&self, index: usize) -> Option<([u8; 12], Option<usize>)> {
        self.holds(index).then(|| self.view(self.of[index])).map(|view| (view.record, view.image))
    }

    /// `verify`: light entry `index` counts as not light until [`Self::unhide`].
    #[cold]
    pub(super) fn hide(&mut self, index: usize) { self.bits[index / 64] &= !(1 << (index % 64)); }

    #[cold]
    pub(super) fn unhide(&mut self, index: usize, light: bool) {
        self.bits[index / 64] |= 1 << (index % 64);
        if !light { self.end(index); }
    }

    /// Whether a light entry shows title texture `key`.
    pub(in crate::native) fn shows(&self, key: usize) -> bool {
        self.images.get(&key).is_some_and(|ids| ids.iter().any(|&id| self.view(id).count != 0))
    }

    /// The light entries that show title texture `key`, some more than once.
    fn entries_of(&self, key: usize) -> Vec<usize> {
        let ids = self.images.get(&key).into_iter().flatten();
        ids.flat_map(|&id| self.view(id).entries.iter().map(move |&i| (i as usize, id))).filter(|&(i, id)| self.holds(i) && self.of[i] == id).map(|e| e.0).collect()
    }
}

/// The bits of `slots` in the word of the 64 from `64 * word` on, one of those they are in.
#[inline]
pub(super) fn bits_in(slots: &Range<usize>, word: usize) -> u64 {
    let mut bits = !0;
    if word == slots.start / 64 { bits &= !0 << (slots.start % 64); }
    if word == (slots.end - 1) / 64 { bits &= !0 >> (63 - (slots.end - 1) % 64); }
    bits
}

impl<B: GraphicsBackend> NativeHeap<B> {
    /// For a mode that keeps every entry from being light.
    pub(super) fn never_light(&self) -> NotLight {
        debug_assert!(self.light.borrow().bits.iter().all(|word| *word == 0));
        NotLight(())
    }

    /// The entry of the backend's heap that owns the texture entry `index` shows: of a light entry, its view's.
    pub(in crate::native) fn owner(&self, index: usize) -> usize {
        let light = self.light.borrow();
        if light.holds(index) { self.pin(light.of[index]).expect("made with one") } else { index }
    }

    /// The entry past those of the title and of the pools that owns what view `id` shows.
    pub(super) fn pin(&self, id: u32) -> Option<usize> {
        let pin = self.count + addr::active_reserved() + id as usize;
        (addr::fits(self.count) && pin + 1 < baremetal_shader::emit::NULL_BUFFER_VIEW as usize).then_some(pin)
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// From here on this host reads slots in runs and makes light entries.
    #[cfg(test)]
    pub(in crate::native) fn make_light(&mut self) {
        self.set_guest_mode_on_for_tests();
        self.slots = slot_runs::SlotRuns::new(PrepMode::On, true);
    }

    /// The light view of `record` for a slot that shaders read as a typed buffer or not, if there is one.
    #[inline]
    pub(super) fn light_view(&self, heap: &NativeHeap<B>, light: &mut LightViews, record: &[u8; 12], typed: bool, deps: Dependencies, entries: *mut [u64; 3]) -> Result<u32, Long> {
        let (number, _) = mirror_cache::MirrorCacheMap::<B::Descriptor>::direct_key(record).ok_or(Long::Other)?;
        let known = light.latest.get(number).copied();
        if let Some(id) = known
            && let Some(Some(view)) = light.views.get(id as usize)
            && view.checked == deps && view.record == *record
        {
            return (typed || !view.typed).then_some(id).ok_or(Long::Other);
        }
        self.check_light_view(heap, light, (number, known), record, typed, deps, entries)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_light_view(
        &self, heap: &NativeHeap<B>, light: &mut LightViews, (number, known): (usize, Option<u32>), record: &[u8; 12],
        typed: bool, deps: Dependencies, entries: *mut [u64; 3],
    ) -> Result<u32, Long> {
        let cache = self.mirror_cache.borrow();
        let c = cache.get(record).filter(|c| c.kind == heap.kind).ok_or(Long::Uncached)?;
        if c.has_aux { return Err(Long::More); }
        if !self.cached_entry_current(c, deps.memory, deps.resources) { return Err(Long::Other); }
        self.observe_cached_record(c, *record);
        let (entry, typed) = match c.typed.get() {
            Some((entry, _)) if typed => (entry, true),
            _ if c.pending == (false, false) => (&c.entry, false),
            None if typed => return Err(Long::Untexelled),
            _ => return Err(Long::Other),
        };
        if let Some(id) = known
            && let Some(Some(view)) = light.views.get_mut(id as usize)
            && Rc::ptr_eq(&view.stamp, &c.stamp) && view.typed == typed
        {
            view.checked = deps;
            return Ok(id);
        }
        if c.image.is_some() && !self.backend.is_whole_texture(entry) { return Err(Long::Other); }
        let id = light.free.last().copied().unwrap_or(light.views.len() as u32);
        let pin = heap.pin(id).ok_or(Long::Other)?;
        if light.free.pop().is_none() { light.views.push(None); }
        {
            // Its words are read below, and copied.
            #[cfg(target_os = "macos")]
            let _why = because(Why::Aside);
            self.backend.write_descriptor(&heap.heap, pin, entry);
        }
        light.views[id as usize] = Some(LightView {
            record: *record, stamp: c.stamp.clone(), checked: deps,
            // SAFETY: `pin` is an entry of this heap, written just now.
            entry: unsafe { entries.add(pin).read() },
            address: c.address, strides: [c.stride, c.image_word], title: c.title, image: c.image, typed, count: 0, entries: Vec::new(),
        });
        if number >= light.latest.len() { light.latest.resize((number + 1).next_power_of_two(), u32::MAX); }
        light.latest[number] = id;
        if let Some(key) = c.image { light.images.entry(key).or_default().push(id); }
        Ok(id)
    }

    /// Leaves none of the entries `slots` light or pure: called before the code that goes by stamps looks at them.
    #[inline]
    pub(in crate::native) fn settle(&self, heap: &NativeHeap<B>, slots: Range<usize>) -> NotLight {
        Self::stamp_pure(heap, slots.clone());
        let words = slots.start / 64..slots.end.div_ceil(64);
        if words.clone().any(|word| heap.light.borrow().word(word) & bits_in(&slots, word) != 0) {
            let light = &mut *heap.light.borrow_mut();
            for word in words {
                let mut bits = light.word(word) & bits_in(&slots, word);
                while bits != 0 {
                    self.settle_entry(heap, light, word * 64 + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
            self.sweep(heap, light);
        }
        NotLight(())
    }

    /// [`Self::settle`] for each of `indices`.
    pub(in crate::native) fn settle_each(&self, heap: &NativeHeap<B>, indices: &[usize]) -> NotLight {
        for &index in indices { self.settle(heap, index..index + 1); }
        NotLight(())
    }

    /// [`Self::settle`] for the entries that show title texture `key`.
    pub(super) fn settle_shown(&self, heap: &NativeHeap<B>, key: usize) -> NotLight {
        let light = &mut *heap.light.borrow_mut();
        for index in light.entries_of(key) { self.settle_entry(heap, light, index); }
        self.sweep(heap, light);
        NotLight(())
    }

    /// The title texture entry `index` shows now, if any.
    pub(in crate::native) fn shows_at(&self, heap: &NativeHeap<B>, index: usize) -> Option<usize> {
        let settled = self.settle(heap, index..index + 1);
        heap.images.borrow(settled).of.get(&index).copied()
    }

    /// [`NativeHeap::listed`] over all heaps.
    pub(in crate::native) fn listed(&self) -> u64 {
        self.heaps.borrow().iter().map(|h| h.listed() as u64).sum()
    }

    fn settle_entry(&self, heap: &NativeHeap<B>, light: &mut LightViews, index: usize) {
        let Some(id) = light.end(index) else { return };
        let (view, pin) = (light.view(id), heap.pin(id).expect("made with one"));
        self.backend.write_descriptor(&heap.heap, index, &self.backend.capture_descriptor(&heap.heap, pin));
        heap.shows(index, view.image);
        let mut stamp = (*view.stamp).clone();
        stamp.memory = view.checked.memory;
        heap.mark_mirrored(index, stamp);
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::SlotSettled, 1);
    }

    /// Frees the views that no entry shows any more.
    pub(super) fn sweep(&self, heap: &NativeHeap<B>, light: &mut LightViews) {
        while let Some(id) = light.idle.pop() {
            // It can be listed twice, or shown again.
            let Some(view) = light.views[id as usize].take_if(|view| view.count == 0) else { continue };
            if let Some(key) = view.image
                && let std::collections::hash_map::Entry::Occupied(mut ids) = light.images.entry(key)
            {
                ids.get_mut().retain(|&i| i != id);
                if ids.get().is_empty() { ids.remove(); }
            }
            self.backend.release_entries(&heap.heap, &[heap.pin(id).expect("made with one")]);
            light.free.push(id);
        }
    }
}

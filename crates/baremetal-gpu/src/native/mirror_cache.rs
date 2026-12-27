//! Content-addressed mirrors. Only successful decoding publishes an entry; replay retains the
//! backend allocation and reproduces the host's auxiliary tables and lifetime tracking too.
use super::*;

pub(super) use super::super::command_verify::PrepMode;
pub use baremetal_backend::guest_descriptor::{GuestCompactJob, GuestFeedback, GuestJob};

/// Native descriptor snapshots, kept here so the platform-neutral backend API need not change.
/// A snapshot owns everything needed to replay the entry after its original slot is overwritten.
/// Batched descriptor-heap write sink opened across consecutive `quick_run_prefix` entries.
pub trait HeapWriteSink<B: DescriptorBackend + ?Sized> {
    fn write_descriptor(&mut self, index: usize, entry: &B::Descriptor);
    fn write_buffer_words(&mut self, index: usize, buffer: &B::Buffer, words: [u64; 3], size: u32);
    fn write_buffer(&mut self, index: usize, buffer: &B::Buffer, ptr: *const u8, size: u32);
}

/// Default pass-through [`HeapWriteSink`] for backends without a specialized batch writer.
pub struct DirectHeapWriter<'a, B: DescriptorBackend + ?Sized> {
    backend: &'a B,
    heap: &'a B::Heap,
}

impl<'a, B: DescriptorBackend + ?Sized> DirectHeapWriter<'a, B> {
    #[inline]
    pub fn new(backend: &'a B, heap: &'a B::Heap) -> Self {
        Self { backend, heap }
    }
}

impl<B: DescriptorBackend + ?Sized> HeapWriteSink<B> for DirectHeapWriter<'_, B> {
    #[inline]
    fn write_descriptor(&mut self, index: usize, entry: &B::Descriptor) {
        self.backend.write_descriptor(self.heap, index, entry);
    }

    #[inline]
    fn write_buffer_words(&mut self, index: usize, buffer: &B::Buffer, words: [u64; 3], size: u32) {
        self.backend.write_buffer_words(self.heap, index, buffer, words, size);
    }

    #[inline]
    fn write_buffer(&mut self, index: usize, buffer: &B::Buffer, ptr: *const u8, size: u32) {
        self.backend.write_buffer(self.heap, index, buffer, ptr, size);
    }
}

pub trait DescriptorBackend: GraphicsBackend {
    fn trace_placed_request(&self, _desc: &TextureDesc) {}

    fn retire_placed(&self, texture: std::rc::Rc<Self::Texture>) {
        drop(texture);
    }

    type Descriptor;
    type HeapWriter<'a>: HeapWriteSink<Self>
    where
        Self: 'a;

    fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a>;
    /// Collects completed feedback before the host stages this submission's slots.
    fn take_guest_feedback(&self, _heap: &Self::Heap) -> GuestFeedback {
        GuestFeedback::default()
    }

    /// Queues translation for the next submission and returns any immediate CPU fallbacks.
    fn translate_guest(&self, _heap: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
        job.entries.iter().map(|entry| entry.index).collect()
    }

    /// Queues compact translation for validated GPU-owned slots. Returns `None` when the backend
    /// only supports the full [`GuestJob`] path.
    fn translate_guest_compact(
        &self,
        _heap: &Self::Heap,
        _job: &GuestCompactJob<'_, Self::Buffer>,
    ) -> Option<Vec<u32>> {
        None
    }

    /// Releases backend ownership of overwritten slots without clearing argument words.
    fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
        for &index in indices {
            self.clear_entry(heap, index);
        }
    }

    /// Raw coherent slot storage `(ptr, count)` when pool residency sets allow direct CPU writes
    /// of single-pool buffer V# descriptors without routing through `GuestHeap`.
    fn direct_pool_slots_ptr(&self, _heap: &Self::Heap) -> Option<(*mut [u64; 3], usize)> {
        None
    }

    /// Clears a slot's backend guest-active bit after a direct CPU write overwrites a GPU-staged slot.
    fn clear_guest_active(&self, _heap: &Self::Heap, _index: usize) {}

    /// Raw argument words, where the backend exposes the descriptor layout used by batch check.
    fn argument_words(&self, _heap: &Self::Heap, _index: usize) -> Option<[u64; 3]> {
        None
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor;

    /// Entry `index` got the words of entry `owner` by a store in the heap's memory (`BAREMETAL_MARK_UNREADY`).
    fn words_copied(&self, _heap: &Self::Heap, _index: usize, _owner: impl FnOnce() -> usize) {}

    /// Whether `entry` shows a texture with memory of its own, not a buffer's.
    fn is_whole_texture(&self, _entry: &Self::Descriptor) -> bool {
        true
    }

    /// The texture `entry` shows a typed buffer view in: its buffer, where it starts there, its elements and their format.
    fn typed_texture(&self, _entry: &Self::Descriptor) -> Option<(usize, usize, usize, usize)> {
        None
    }

    /// Whether each of `textures` holds only zeros, once a thread has read them. No answer where that is not known.
    fn look_for_zeros<'a>(&self, _textures: impl Iterator<Item = &'a Self::Texture>) -> std::sync::mpsc::Receiver<Vec<bool>>
    where
        Self::Texture: 'a,
    {
        std::sync::mpsc::channel().1
    }

    /// What each of `textures` holds, once a thread has packed it; `None` for one that is not worth it. No answer where that
    /// cannot be done.
    fn pack_textures<'a>(&self, _textures: impl Iterator<Item = &'a Self::Texture>) -> std::sync::mpsc::Receiver<Vec<Option<Packed>>>
    where
        Self::Texture: 'a,
    {
        std::sync::mpsc::channel().1
    }

    /// Fills `texture`, which no work names yet. Whether `packed` fits it.
    fn unpack_texture(&self, _packed: &Packed, _texture: &Self::Texture) -> bool {
        false
    }

    /// Whether `texture` still holds what was packed.
    fn holds_packed(&self, _packed: &Packed, _texture: &Self::Texture) -> bool {
        false
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor);
}

#[cfg(target_os = "macos")]
impl HeapWriteSink<baremetal_metal::metal::Metal> for baremetal_metal::gfx::HeapWriteBatch<'_> {
    #[inline]
    fn write_descriptor(&mut self, index: usize, entry: &baremetal_metal::gfx::Descriptor) {
        baremetal_metal::gfx::HeapWriteBatch::write_descriptor(self, index, entry);
    }

    #[inline]
    fn write_buffer_words(
        &mut self,
        index: usize,
        buffer: &baremetal_metal::metal::Buffer,
        words: [u64; 3],
        size: u32,
    ) {
        baremetal_metal::gfx::HeapWriteBatch::write_buffer_words(self, index, buffer, words, size);
    }

    #[inline]
    fn write_buffer(
        &mut self,
        index: usize,
        buffer: &baremetal_metal::metal::Buffer,
        ptr: *const u8,
        size: u32,
    ) {
        baremetal_metal::gfx::HeapWriteBatch::write_buffer(self, index, buffer, ptr, size);
    }
}

#[cfg(target_os = "macos")]
impl DescriptorBackend for baremetal_metal::metal::Metal {
    fn trace_placed_request(&self, desc: &TextureDesc) {
        self.trace_placed_match(desc);
    }

    fn retire_placed(&self, texture: std::rc::Rc<Self::Texture>) {
        self.retire_placed_texture(texture);
    }

    type Descriptor = baremetal_metal::gfx::Descriptor;
    type HeapWriter<'a> = baremetal_metal::gfx::HeapWriteBatch<'a>;

    #[inline]
    fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
        baremetal_metal::metal::Metal::begin_heap_writes(self, heap)
    }
    fn argument_words(&self, heap: &Self::Heap, index: usize) -> Option<[u64; 3]> {
        Some(heap.argument_words(index))
    }
    fn take_guest_feedback(&self, heap: &Self::Heap) -> GuestFeedback {
        baremetal_metal::metal::Metal::take_guest_feedback(self, heap)
    }
    fn translate_guest(&self, heap: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
        baremetal_metal::metal::Metal::translate_guest(self, heap, job)
    }
    fn translate_guest_compact(
        &self,
        heap: &Self::Heap,
        job: &GuestCompactJob<'_, Self::Buffer>,
    ) -> Option<Vec<u32>> {
        Some(baremetal_metal::metal::Metal::translate_guest_compact(self, heap, job))
    }
    fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
        baremetal_metal::metal::Metal::release_entries(self, heap, indices);
    }
    fn direct_pool_slots_ptr(&self, heap: &Self::Heap) -> Option<(*mut [u64; 3], usize)> {
        baremetal_metal::metal::Metal::direct_pool_slots_ptr(self, heap)
    }
    fn clear_guest_active(&self, heap: &Self::Heap, index: usize) {
        baremetal_metal::metal::Metal::clear_guest_active(self, heap, index);
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
        heap.capture_descriptor(index)
    }
    #[inline]
    fn words_copied(&self, heap: &Self::Heap, index: usize, owner: impl FnOnce() -> usize) {
        heap.words_copied(index, owner);
    }
    fn typed_texture(&self, entry: &Self::Descriptor) -> Option<(usize, usize, usize, usize)> {
        entry.typed_texture()
    }
    fn is_whole_texture(&self, entry: &Self::Descriptor) -> bool {
        entry.is_whole_texture()
    }
    fn look_for_zeros<'a>(&self, textures: impl Iterator<Item = &'a Self::Texture>) -> std::sync::mpsc::Receiver<Vec<bool>> {
        baremetal_metal::gfx::look_for_zeros(textures)
    }
    fn pack_textures<'a>(&self, textures: impl Iterator<Item = &'a Self::Texture>) -> std::sync::mpsc::Receiver<Vec<Option<Packed>>> {
        baremetal_metal::gfx::pack_textures(textures)
    }
    fn unpack_texture(&self, packed: &Packed, texture: &Self::Texture) -> bool {
        baremetal_metal::gfx::unpack_texture(packed, texture)
    }
    fn holds_packed(&self, packed: &Packed, texture: &Self::Texture) -> bool {
        baremetal_metal::gfx::holds_packed(packed, texture)
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
        self.write_descriptor(heap, index, entry);
    }
}

pub(super) const CACHE_LIMIT: usize = 8192;
/// What so many frames did not use goes when the cache is full (`BAREMETAL_MIRROR_CACHE_KEEP`).
pub(super) const KEPT_FRAMES: u64 = 4;
/// The index is made anew once it has noted this many times what the cache holds at most (`BAREMETAL_MIRROR_INDEX_TRIM`).
pub(super) const INDEX_ROUNDS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) enum Miss {
    Cold, Evicted, Stale, Uncacheable, Disabled,
    /// It has the plain form of a view that is to stay a texel buffer ([`NativeHost::texels_stay`]).
    Untexelled,
}

#[cfg(target_os = "macos")]
impl Miss {
    pub(super) fn metric(self) -> Metric {
        match self {
            Miss::Cold => Metric::MissCold, Miss::Evicted => Metric::MissEvicted,
            Miss::Stale | Miss::Untexelled => Metric::MissStale, Miss::Uncacheable => Metric::MissUncacheable,
            Miss::Disabled => Metric::MissDisabled,
        }
    }
}

/// Count on every exit, including failed resolution; a successful direct buffer can select
/// bypass after resolution reveals that it needed neither a span nor an alias validation.
pub(super) struct MissCounter {
    pub reason: Cell<Miss>,
    #[cfg(target_os = "macos")]
    kind: Option<Metric>,
}
impl Drop for MissCounter {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(kind) = self.kind {
            frame_time::count(self.reason.get().metric(), 1);
            frame_time::count(kind, 1);
        }
    }
}

#[derive(Default)]
pub(super) struct MirrorCacheIndex {
    /// Resource key -> cached records whose single dependency is that key.
    by_res: CacheMap<usize, Vec<[u8; 12]>>,
    /// Non-`fixed_null` cached records with `stamp.resources == None` (global epoch / samplers / address-only).
    multi: Vec<[u8; 12]>,
    /// Cached records carrying `c.span.is_some()`.
    spanned: Vec<[u8; 12]>,
    /// Cached records depending on pool-table mappings (`!fixed_null && !memory_independent`).
    mem_dep: Vec<[u8; 12]>,
    /// Entries noted since it was last empty. One that is cached again is noted again, and nothing takes the old note out
    /// before the cache is full: standing still it never is, and the lists grew by 25 MB a minute.
    noted: usize,
}

impl MirrorCacheIndex {
    /// Every note in the lists, those of one record more than once too.
    pub(super) fn notes(&self) -> usize {
        self.by_res.values().map(Vec::len).sum::<usize>() + self.multi.len() + self.spanned.len() + self.mem_dep.len()
    }

    /// Notes each entry of `cache` once, and nothing else.
    fn renew<E>(&mut self, cache: &MirrorCacheMap<E>) {
        self.clear();
        cache.each(|record, c| self.record_entry(record, c));
    }

    /// The notes, each once: the list, the resource in the first one, the record.
    fn distinct(&self) -> std::collections::HashSet<(u8, usize, [u8; 12])> {
        let lists = [(1, &self.multi), (2, &self.spanned), (3, &self.mem_dep)];
        let by_res = self.by_res.iter().flat_map(|(&r, l)| l.iter().map(move |&record| (0, r, record)));
        by_res.chain(lists.into_iter().flat_map(|(n, l)| l.iter().map(move |&record| (n, 0, record)))).collect()
    }

    fn clear(&mut self) {
        self.noted = 0;
        self.by_res.clear();
        self.multi.clear();
        self.spanned.clear();
        self.mem_dep.clear();
    }

    fn record_entry<E>(&mut self, record: [u8; 12], c: &CachedMirror<E>) {
        self.noted += 1;
        if !c.stamp.fixed_null {
            match c.stamp.resources {
                #[cfg(target_os = "macos")]
                Some(NO_RESOURCE) => {}
                Some((r, _)) => self.by_res.entry(r).or_default().push(record),
                None => self.multi.push(record),
            }
            if !c.stamp.memory_independent {
                self.mem_dep.push(record);
            }
        }
        if c.span.is_some() {
            self.spanned.push(record);
        }
    }
}

enum DirectSlot<E> {
    Vacant,
    Removed,
    Live(u32, Rc<CachedMirror<E>>),
}

/// Direct-indexed mirror cache keyed by `[VIEW_TAG, view_index, generation]` for O(1) lookups.
///
/// Almost every cached descriptor record carries `VIEW_TAG` and a dense `view_index` well below
/// `DIRECT_LIMIT` (strictly below `DIRECT_GUEST_UAV_INDEX = 0xFFFF_FFFD`). Storing those entries
/// in a flat `Vec` indexed by `view_index` replaces per-entry 12-byte hashing with one bounds
/// check and one `u32` generation compare, falling back to `overflow` only for sentinel indices
/// or generation collisions.
pub(super) struct MirrorCacheMap<E> {
    direct: Vec<DirectSlot<E>>,
    live_direct: Vec<u32>,
    direct_len: usize,
    overflow: CacheMap<[u8; 12], Rc<CachedMirror<E>>>,
}

impl<E> Default for MirrorCacheMap<E> {
    fn default() -> Self {
        Self {
            direct: Vec::new(),
            live_direct: Vec::new(),
            direct_len: 0,
            overflow: CacheMap::default(),
        }
    }
}

impl<E> MirrorCacheMap<E> {
    /// Upper bound on direct-indexed view slots (strictly below `DIRECT_GUEST_UAV_INDEX = 0xFFFF_FFFD`).
    const DIRECT_LIMIT: usize = 262_144;
    const TAG_BYTES: [u8; 4] = baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes();

    #[inline(always)]
    pub(super) fn direct_key(record: &[u8; 12]) -> Option<(usize, u32)> {
        if record[0..4] != Self::TAG_BYTES {
            return None;
        }
        let idx = u32::from_le_bytes([record[4], record[5], record[6], record[7]]) as usize;
        if idx >= Self::DIRECT_LIMIT {
            return None;
        }
        let ver = u32::from_le_bytes([record[8], record[9], record[10], record[11]]);
        Some((idx, ver))
    }

    #[inline(always)]
    fn make_record(idx: u32, ver: u32) -> [u8; 12] {
        let mut r = [0u8; 12];
        r[0..4].copy_from_slice(&Self::TAG_BYTES);
        r[4..8].copy_from_slice(&idx.to_le_bytes());
        r[8..12].copy_from_slice(&ver.to_le_bytes());
        r
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.direct_len + self.overflow.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.direct_len == 0 && self.overflow.is_empty()
    }

    #[inline]
    pub(super) fn get(&self, record: &[u8; 12]) -> Option<&Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(record) {
            if let Some(DirectSlot::Live(g, v)) = self.direct.get(idx)
                && *g == ver
            {
                return Some(v);
            }
            if self.overflow.is_empty() {
                return None;
            }
        }
        self.overflow.get(record)
    }

    #[inline]
    pub(super) fn get_mut(&mut self, record: &[u8; 12]) -> Option<&mut Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(record) {
            if matches!(self.direct.get(idx), Some(DirectSlot::Live(g, _)) if *g == ver) {
                return match &mut self.direct[idx] {
                    DirectSlot::Live(_, v) => Some(v),
                    _ => unreachable!(),
                };
            }
            if self.overflow.is_empty() {
                return None;
            }
        }
        self.overflow.get_mut(record)
    }

    #[inline]
    pub(super) fn contains_key(&self, record: &[u8; 12]) -> bool {
        self.get(record).is_some()
    }

    pub(super) fn insert(
        &mut self,
        record: [u8; 12],
        value: Rc<CachedMirror<E>>,
    ) -> Option<Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(&record) {
            if idx >= self.direct.len() {
                let next_len = (idx + 1).next_power_of_two().clamp(1024, Self::DIRECT_LIMIT);
                self.direct.resize_with(next_len, || DirectSlot::Vacant);
            }
            match &mut self.direct[idx] {
                DirectSlot::Live(g, slot) if *g == ver => {
                    return Some(std::mem::replace(slot, value));
                }
                slot @ DirectSlot::Live(..) => {
                    let prev = std::mem::replace(slot, DirectSlot::Live(ver, value));
                    let DirectSlot::Live(old_ver, old_val) = prev else { unreachable!() };
                    self.overflow.insert(Self::make_record(idx as u32, old_ver), old_val);
                    return self.overflow.remove(&record);
                }
                slot @ DirectSlot::Removed => {
                    *slot = DirectSlot::Live(ver, value);
                    self.direct_len += 1;
                    return self.overflow.remove(&record);
                }
                slot @ DirectSlot::Vacant => {
                    *slot = DirectSlot::Live(ver, value);
                    self.live_direct.push(idx as u32);
                    self.direct_len += 1;
                    return self.overflow.remove(&record);
                }
            }
        }
        self.overflow.insert(record, value)
    }

    pub(super) fn remove(&mut self, record: &[u8; 12]) -> Option<Rc<CachedMirror<E>>> {
        if let Some((idx, ver)) = Self::direct_key(record) {
            if matches!(self.direct.get(idx), Some(DirectSlot::Live(g, _)) if *g == ver) {
                let prev = std::mem::replace(&mut self.direct[idx], DirectSlot::Removed);
                self.direct_len -= 1;
                let DirectSlot::Live(_, v) = prev else { unreachable!() };
                return Some(v);
            }
            if self.overflow.is_empty() {
                return None;
            }
        }
        self.overflow.remove(record)
    }

    fn each(&self, mut f: impl FnMut([u8; 12], &CachedMirror<E>)) {
        for &idx in &self.live_direct {
            if let DirectSlot::Live(ver, c) = &self.direct[idx as usize] { f(Self::make_record(idx, *ver), c); }
        }
        self.overflow.iter().for_each(|(record, c)| f(*record, c));
    }

    /// Drops the entries that `keep` says no to.
    fn retain(&mut self, mut keep: impl FnMut([u8; 12], &CachedMirror<E>) -> bool) {
        self.live_direct.retain(|&idx| {
            let slot = &mut self.direct[idx as usize];
            let kept = matches!(slot, DirectSlot::Live(ver, c) if keep(Self::make_record(idx, *ver), c));
            if !kept { *slot = DirectSlot::Vacant; }
            kept
        });
        self.direct_len = self.live_direct.len();
        self.overflow.retain(|record, c| keep(*record, c));
    }
}

pub(super) struct CachedMirror<E> {
    pub(super) stamp: Rc<MirrorStamp>,
    /// Latest pool-table generation this cached entry is known valid for. Updated in place by
    /// `refresh_spans` when an unrelated pool remap leaves this entry's backing range untouched.
    pub(super) memory: Cell<u64>,
    /// The frame that last used it.
    pub(super) used: Cell<u64>,
    /// It stayed when the cache was full, so `BAREMETAL_SLOT_RUNS=verify` makes it again.
    pub(super) kept: Cell<bool>,
    pub(super) kind: HeapKind,
    pub(super) entry: E,
    pub(super) typed: std::cell::OnceCell<(E, bool)>,
    pub(super) pending: (bool, bool),
    pub(super) has_aux: bool,
    pub(super) span: Option<SpanRef>,
    pub(super) title: Option<super::super::list::TitleView>,
    pub(super) image: Option<usize>,
    pub(super) twin_uav: Option<usize>,
    pub(super) twin_srv: Option<usize>,
    pub(super) depth_srv: Option<usize>,
    pub(super) stride: u32,
    /// The image metadata word (`descriptors::image_word`).
    pub(super) image_word: u32,
    pub(super) address: [u32; 8],
    pub(super) sampler_words: [u32; 4],
}

impl<E> CachedMirror<E> {
    pub(super) fn current_memory(&self, memory: u64) -> bool {
        self.stamp.fixed_null || self.stamp.memory_independent || self.memory.get() == memory
    }

    pub(super) fn revalidate_memory(
        &self,
        memory: u64,
        own_same: bool,
        pool_touched: impl Fn(&(u64, u64)) -> bool,
    ) -> bool {
        if self.stamp.fixed_null || self.stamp.memory_independent || self.memory.get() == memory {
            return true;
        }
        if !own_same {
            return false;
        }
        if let Some(((addr, len), _)) = self.span {
            if !pool_touched(&(addr as u64, len as u64)) {
                self.memory.set(memory);
                return true;
            }
            return false;
        }
        if let Some((addr, len, _)) = self.title
            && !pool_touched(&(addr, len))
        {
            self.memory.set(memory);
            return true;
        }
        false
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// A successful quick write clears this state and publishes its stamp last. General mirrors
    /// remove or replace the stamp before installing any of it. Promotion needs a pending bit,
    /// which a quick buffer never sets. The stamp stays valid for cleanup across record changes.
    #[inline]
    pub(super) fn skip_quick_buffer_cleanup(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        if self.quick_buffer_cleanup == PrepMode::Off
            || !heap.mirrored.borrow().get(&index).is_some_and(|s| s.quick_buffer)
        {
            return false;
        }
        if self.quick_buffer_cleanup == PrepMode::On {
            return true;
        }
        #[cfg(target_os = "macos")]
        {
            frame_time::count(Metric::QuickBufferCleanupCompared, 1);
            if !self.quick_buffer_metadata_empty(heap, index) {
                frame_time::count(Metric::QuickBufferCleanupMismatch, 1);
            }
        }
        false
    }

    #[cfg(any(target_os = "macos", test))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn quick_buffer_metadata_empty(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        !heap.spanned.borrow().contains_key(&index)
            && !heap.unmapped.borrow().contains_key(&index)
            && !heap.shows_own_at(index)
            && !heap.twin_uavs.borrow().contains_key(&index)
            && !heap.twin_srvs.borrow().contains_key(&index)
            && !heap.depth_srvs.borrow().contains_key(&index)
            && !heap.typed_pending.borrow().has_slot_metadata(index)
            && self.shows_at(heap, index).is_none()
    }

    #[inline]
    pub(super) fn pool_mapping_signature(&self, mapping: &Mapping, generation: u64) -> Option<u64> {
        if !self.follow_pool_views {
            return None;
        }
        if self.pool_map_signature == PrepMode::On {
            return Some(PoolTable::single_mapping_signature(mapping));
        }
        let old = self.memory.signature(mapping.at, mapping.len);
        if self.pool_map_signature == PrepMode::Verify && generation == self.memory.generation() {
            #[cfg(target_os = "macos")]
            {
                frame_time::count(Metric::PoolMapSignatureCompared, 1);
                if old != Some(PoolTable::single_mapping_signature(mapping)) {
                    frame_time::count(Metric::PoolMapSignatureMismatch, 1);
                }
            }
        }
        old
    }

    /// Eviction/release must let cached allocations go too, even if the record is never read
    /// again. Multi-resource stamps use the global epoch and cannot outlive any release.
    pub(super) fn forget_cached_resource(&self, key: usize) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let mut idx = self.mirror_cache_index.borrow_mut();
        if let Some(records) = idx.by_res.remove(&key) {
            for record in records {
                if cache.remove(&record).is_some() {
                    self.note_cache_removal(record, false);
                }
            }
        }
        for record in idx.multi.drain(..) {
            if cache.remove(&record).is_some() {
                self.note_cache_removal(record, false);
            }
        }
    }

    pub(super) fn forget_stale_spans(&self) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let spans = self.spans.borrow();
        let mut idx = self.mirror_cache_index.borrow_mut();
        idx.spanned.retain(|&record| {
            let Some(c) = cache.get(&record) else {
                return false;
            };
            let stale = c
                .span
                .is_some_and(|(key, version)| spans.get(&key).is_none_or(|s| s.version != version));
            if stale {
                cache.remove(&record);
                self.note_cache_removal(record, false);
                false
            } else {
                true
            }
        });
    }

    pub(super) fn revalidate_memory_cache(
        &self,
        generation: u64,
        own_same: bool,
        pool_touched: impl Fn(&(u64, u64)) -> bool,
    ) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let mut idx = self.mirror_cache_index.borrow_mut();
        idx.mem_dep.retain(|&record| {
            let Some(c) = cache.get(&record) else {
                return false;
            };
            if c.revalidate_memory(generation, own_same, &pool_touched) {
                true
            } else {
                cache.remove(&record);
                self.note_cache_removal(record, false);
                false
            }
        });
    }

    pub(super) fn purge_memory_cache(&self, generation: u64) {
        let mut cache = self.mirror_cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let mut idx = self.mirror_cache_index.borrow_mut();
        idx.mem_dep.retain(|&record| {
            let Some(c) = cache.get(&record) else {
                return false;
            };
            if c.current_memory(generation) {
                true
            } else {
                cache.remove(&record);
                self.note_cache_removal(record, false);
                false
            }
        });
    }

    pub(super) fn cached_mirror(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        promote_typed: bool,
        again: bool,
    ) -> Result<(), Miss> {
        if !self.cache_mirrors { return Err(Miss::Disabled); }
        let mut cache = self.mirror_cache.borrow_mut();
        let Some(c) = cache.get_mut(&record) else {
            return Err(self.mirror_misses.borrow().get(&record).copied().unwrap_or(Miss::Cold));
        };
        if c.kind != heap.kind || !self.cached_entry_current(c, memory, epoch)
            || c.span.is_some_and(|(key, version)| self.spans.borrow().get(&key).is_none_or(|s| s.version != version))
        {
            self.note_cache_removal(record, false);
            cache.remove(&record);
            return Err(Miss::Stale);
        }
        self.observe_cached_record(c, record);
        if again && c.pending.0 && c.typed.get().is_none() && self.texels_stay(heap, index) { return Err(Miss::Untexelled); }
        let promote_typed = promote_typed || again && c.pending.0 && self.stays_typed(heap, index);
        let direct_typed = if promote_typed && let Some((entry, typed)) = c.typed.get() {
            self.backend.write_descriptor(&heap.heap, index, entry);
            self.typed_views.set(self.typed_views.get() + u64::from(*typed));
            true
        } else {
            self.backend.write_descriptor(&heap.heap, index, &c.entry);
            false
        };
        if let Some(pages) = &*heap.addresses.borrow() {
            pages.write_at(8 * index, &c.address);
        }
        if let Some(pages) = &*heap.strides.borrow() {
            Self::write_stride_words(pages, index, c.stride, c.image_word);
        }
        if heap.kind == HeapKind::Sampler
            && let Some(pages) = &*heap.sampler_words.borrow()
        {
            pages.write_at(4 * index, &c.sampler_words);
        }
        let mut any_view = false;
        if let Some(span) = c.span {
            heap.spanned.borrow_mut().insert(index, span);
            any_view = true;
        }
        if let Some(title) = c.title {
            heap.title_views.borrow_mut().insert(index, title);
        } else {
            let mut title = heap.title_views.borrow_mut();
            if !title.is_empty() { title.remove(&index); }
        }
        if let Some(key) = c.twin_uav {
            heap.twin_uavs.borrow_mut().insert(index, key);
            any_view = true;
        }
        if let Some(key) = c.twin_srv {
            heap.twin_srvs.borrow_mut().insert(index, key);
            any_view = true;
        }
        if let Some(key) = c.depth_srv {
            heap.depth_srvs.borrow_mut().insert(index, key);
            any_view = true;
        }
        if any_view {
            heap.mark_slot_has_view(index);
        }
        heap.shows(index, c.image);
        {
            let mut tp = heap.typed_pending.borrow_mut();
            if !direct_typed && (c.pending.0 || c.pending.1) {
                tp.set(index, c.pending.0, c.pending.1);
            } else if tp.has_slot_metadata(index) {
                tp.set(index, false, false);
            }
        }
        let mut st = (*c.stamp).clone();
        st.memory = memory;
        heap.mark_mirrored(index, st);
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        Ok(())
    }

    pub(super) fn cache_mirror(&self, heap: &NativeHeap<B>, index: usize, stamp: &Rc<MirrorStamp>, view: &crate::descriptor::View) {
        if !self.cache_mirrors { return; }
        self.observe_cache_record(stamp.record);
        let pending = heap.typed_pending.borrow();
        let span = heap.spanned.borrow().get(&index).copied();
        let twin_uav = heap.twin_uavs.borrow().get(&index).copied();
        let twin_srv = heap.twin_srvs.borrow().get(&index).copied();
        let depth_srv = heap.depth_srvs.borrow().get(&index).copied();
        let c = Rc::new(CachedMirror {
            memory: Cell::new(stamp.memory),
            used: Cell::new(crate::frame::current()),
            kept: Cell::new(false),
            stamp: stamp.clone(),
            kind: heap.kind,
            entry: self.backend.capture_descriptor(&heap.heap, index),
            typed: std::cell::OnceCell::new(),
            pending: (pending.contains(index), pending.is_explicit(index)),
            has_aux: span.is_some() || twin_uav.is_some() || twin_srv.is_some() || depth_srv.is_some(),
            span,
            title: heap.title_views.borrow().get(&index).copied(),
            image: self.shows_at(heap, index),
            twin_uav,
            twin_srv,
            depth_srv,
            stride: self.stride_word(Some(view)),
            image_word: self.image_word(view),
            address: self.address_words(Some(view)),
            sampler_words: Self::sampler_word_entry(Some(view)),
        });
        let mut cache = self.mirror_cache.borrow_mut();
        let mut idx = self.mirror_cache_index.borrow_mut();
        // A fixed bound on retained allocations as well as CPU metadata.
        if cache.len() >= self.mirror_cache_limit {
            let full = cache.len();
            // To make again what is in use took 8 ms of one frame, every 8 s of a drive.
            let keep = self.mirror_cache_keep;
            #[cfg(target_os = "macos")]
            let keep = super::super::ab::Switch::MirrorCacheKeep.enabled(keep);
            let mut room = if keep { self.mirror_cache_limit / 4 * 3 } else { 0 };
            let now = crate::frame::current();
            idx.clear();
            cache.retain(|record, c| {
                let kept = room > 0 && now.wrapping_sub(c.used.get()) <= KEPT_FRAMES;
                if kept {
                    room -= 1;
                    c.kept.set(true);
                    idx.record_entry(record, c);
                } else if self.trace_mirrors {
                    self.mirror_misses.borrow_mut().insert(record, Miss::Evicted);
                }
                kept
            });
            #[cfg(target_os = "macos")]
            {
                frame_time::count(Metric::CacheEvictions, (full - cache.len()) as u64);
                frame_time::count(Metric::CacheKept, cache.len() as u64);
            }
        }
        self.mirror_misses.borrow_mut().remove(&stamp.record);
        idx.record_entry(stamp.record, &c);
        cache.insert(stamp.record, c);
        if self.mirror_index_trim != PrepMode::Off && idx.noted > INDEX_ROUNDS * self.mirror_cache_limit {
            let old = (self.mirror_index_trim == PrepMode::Verify).then(|| idx.distinct());
            idx.renew(&cache);
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::MirrorIndexTrims, 1);
            // What the old lists did not name would have outlived its resource or its mapping.
            let wrong = old.map_or(0, |old| idx.distinct().difference(&old).count());
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::MirrorIndexWrong, wrong as u64);
            #[cfg(not(target_os = "macos"))]
            let _ = wrong;
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::maximum(Metric::CacheEntriesMax, cache.len() as u64); }
    }

    #[inline]
    pub(super) fn observe_cached_record(&self, c: &CachedMirror<B::Descriptor>, record: [u8; 12]) {
        let frame = crate::frame::current();
        if c.used.replace(frame) != frame { self.observe_cache_record(record); }
    }

    pub(super) fn observe_cache_record(&self, record: [u8; 12]) {
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            let frame = crate::frame::current();
            let mut working = self.cache_working.borrow_mut();
            if working.0 != frame { working.0 = frame; working.1.clear(); }
            if working.1.insert(record) { frame_time::count(Metric::CacheWorking, 1); }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = record;
    }

    pub(super) fn note_cache_removal(&self, record: [u8; 12], keep: bool) {
        #[cfg(target_os = "macos")]
        if !keep && self.trace_mirrors { self.mirror_misses.borrow_mut().insert(record, Miss::Stale); }
        #[cfg(not(target_os = "macos"))]
        let _ = (record, keep);
    }

    pub(super) fn miss_counter(&self, reason: Miss, decoded: Option<&Decoded>, view: Option<&crate::descriptor::View>, nothing: Nothing) -> MissCounter {
        #[cfg(target_os = "macos")]
        let kind = (self.trace_mirrors || nothing.no_resource()).then(|| match decoded {
            Some(Decoded::Buffer { addr: 0, .. }) => Metric::MissNull,
            Some(Decoded::Buffer { .. }) if matches!(view, Some(crate::descriptor::View::Constant(..))) => Metric::MissConstant,
            Some(Decoded::Buffer { .. }) if view.is_some_and(|v| typed_buffer(v, &self.resources.borrow()).is_some()) => Metric::MissTyped,
            Some(Decoded::Buffer { .. }) => Metric::MissBuffer,
            Some(Decoded::Image { .. }) => Metric::MissImage,
            Some(Decoded::Sampler { .. }) => Metric::MissSampler,
            None => nothing.metric(),
        });
        #[cfg(not(target_os = "macos"))]
        let _ = (view, nothing);
        MissCounter {
            reason: Cell::new(if reason == Miss::Cold && decoded.is_none() { Miss::Uncacheable } else { reason }),
            #[cfg(target_os = "macos")]
            kind,
        }
    }

    /// Whether entry `index`, about to be written for the typed view that it has already, stays a texel buffer: if it is one,
    /// for a command prepared before or still on the GPU. The command that now looks at it need not read it as typed.
    pub(super) fn stays_typed(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.backend.argument_words(&heap.heap, index).is_some_and(|words| words[1] != 0) && self.typed_once.keeps_view(heap.start, index)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (heap, index);
            false
        }
    }

    /// `BAREMETAL_TEXELS_STAY`: [`Self::stays_typed`], whether the texel buffer is at hand or not and also for a submission that
    /// will read the view as typed. The plain form until its command is prepared is what an earlier submission would read.
    #[inline]
    pub(super) fn texels_stay(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.typed_once.stay.on() && self.backend.argument_words(&heap.heap, index).is_some_and(|words| words[0] != 0 && words[1] != 0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (heap, index);
            false
        }
    }

    /// Entry `index` was written for `record` as the texel buffer it was. Whether the mirror cache may take it so for every slot
    /// with this view. Where it has the plain form (`miss`) that one gets the texel buffer beside it instead.
    pub(super) fn kept_texels(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], read: bool, miss: Miss, cacheable: bool) -> bool {
        #[cfg(target_os = "macos")]
        if self.typed_once.stay.on() {
            let plain = miss == Miss::Untexelled;
            // These two were written plain before.
            if read || plain { self.typed_once.stay.note(heap.start, index, record, self.memory.generation()); }
            if plain && cacheable { self.cache_typed(heap, index, record, true); }
            return cacheable && !plain;
        }
        let _ = (heap, index, record, read, miss, cacheable);
        false
    }

    pub(super) fn cached_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        if !self.cache_mirrors { return false; }
        let cache = self.mirror_cache.borrow();
        let Some(c) = cache.get(&record) else { return false };
        if !self.cached_entry_current(c, memory, epoch) { return false; }
        let Some((entry, typed)) = c.typed.get() else { return false };
        self.backend.write_descriptor(&heap.heap, index, entry);
        self.typed_views.set(self.typed_views.get() + u64::from(*typed));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        true
    }

    pub(super) fn cache_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], typed: bool) {
        if self.cache_mirrors && let Some(c) = self.mirror_cache.borrow().get(&record) {
            let _ = c.typed.set((self.backend.capture_descriptor(&heap.heap, index), typed));
        }
    }

    /// Four console GFX10 sampler words (`SQ_IMG_SAMP_WORD0..3`) for `view`, or zeros for any
    /// empty or non-sampler slot.
    pub(super) fn sampler_word_entry(view: Option<&crate::descriptor::View>) -> [u32; 4] {
        use crate::descriptor::View;
        match view {
            Some(View::ConsoleSampler(w)) => {
                crate::sampler::encode_gfx10_words(&crate::sampler::console_fields(w))
            }
            Some(View::Sampler(w)) => {
                crate::sampler::encode_gfx10_words(&crate::sampler::d3d12_fields(w))
            }
            _ => [0; 4],
        }
    }

    /// Shared zeroed 32 KiB companion sampler-words table for shaders executed without a bound
    /// sampler heap.
    fn empty_sampler_words(&self) -> Result<Rc<super::addr::Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if c.sampler_words.is_none() {
            let bytes = (baremetal_shader::emit::HEAP_SAMPLERS as usize) * 16;
            c.sampler_words = Some(Rc::new(super::addr::Pages::new(&self.backend, bytes)?));
        }
        Ok(c.sampler_words.clone().expect("made above"))
    }

    /// The companion sampler-words table of sampler `heap` (the translator's root SRV `t3` in
    /// `MEMORY_SPACE`, four dwords per sampler-heap slot, 32 KiB for `HEAP_SAMPLERS` entries).
    /// Lazily allocated on first use from current heap records and kept current by mirroring.
    fn sampler_words(&self, heap: &NativeHeap<B>) -> Result<Rc<super::addr::Pages<B>>, String> {
        if let Some(made) = &*heap.sampler_words.borrow() {
            return Ok(made.clone());
        }
        let count = (baremetal_shader::emit::HEAP_SAMPLERS as usize).max(heap.count);
        let pages = Rc::new(super::addr::Pages::new(&self.backend, count * 16)?);
        self.each_view(heap, |index, view| {
            pages.write_at(4 * index, &Self::sampler_word_entry(Some(view)));
        });
        *heap.sampler_words.borrow_mut() = Some(pages.clone());
        Ok(pages)
    }

    /// What a shader that reads samplers' console words as data is given after the view addresses:
    /// the companion sampler-words table of the bound sampler heap (or a zeroed 32 KiB fallback
    /// when no sampler heap is bound).
    pub(super) fn sampler_word_args(
        &self,
        heap: Option<&Rc<NativeHeap<B>>>,
        p: &mut super::Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
    ) -> Result<(), String> {
        let table = match heap {
            Some(h) => self.sampler_words(h)?,
            None => self.empty_sampler_words()?,
        };
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        Ok(())
    }
}

#[cfg(test)]
mod mirror_cache_map_tests {
    use super::*;

    fn dummy_entry(record: [u8; 12], tag: u32) -> Rc<CachedMirror<u32>> {
        Rc::new(CachedMirror {
            stamp: Rc::new(MirrorStamp {
                record,
                memory: 1,
                fixed_null: false,
                memory_independent: true,
                quick_buffer: false,
                direct_pool: None,
                resources: None,
                epoch: Cell::new(1),
            }),
            memory: Cell::new(1),
            used: Cell::new(0),
            kept: Cell::new(false),
            kind: HeapKind::Resource,
            entry: tag,
            typed: std::cell::OnceCell::new(),
            pending: (false, false),
            has_aux: false,
            span: None,
            title: None,
            image: None,
            twin_uav: None,
            twin_srv: None,
            depth_srv: None,
            stride: 0,
            image_word: 0,
            address: [0; 8],
            sampler_words: [0; 4],
        })
    }

    #[test]
    fn direct_index_handles_dense_views_gen_collisions_sentinels_and_clear() {
        let mut map = MirrorCacheMap::<u32>::default();
        let r1 = MirrorCacheMap::<u32>::make_record(42, 1);
        let r1_gen2 = MirrorCacheMap::<u32>::make_record(42, 2);
        let sentinel = MirrorCacheMap::<u32>::make_record(0xFFFF_FFFD, 1);
        let foreign = [0xAA; 12];

        assert!(map.is_empty());
        map.insert(r1, dummy_entry(r1, 10));
        map.insert(sentinel, dummy_entry(sentinel, 20));
        map.insert(foreign, dummy_entry(foreign, 30));
        assert_eq!(map.len(), 3);
        assert_eq!(map.get(&r1).unwrap().entry, 10);
        assert_eq!(map.get(&sentinel).unwrap().entry, 20);
        assert_eq!(map.get(&foreign).unwrap().entry, 30);

        // Generation collision on same view_index keeps both live without losing older entry.
        map.insert(r1_gen2, dummy_entry(r1_gen2, 11));
        assert_eq!(map.len(), 4);
        assert_eq!(map.get(&r1).unwrap().entry, 10);
        assert_eq!(map.get(&r1_gen2).unwrap().entry, 11);

        // Repeated remove + re-insert on the same index must not grow `live_direct`.
        let live_before = map.live_direct.len();
        for g in 3..10u32 {
            let rec = MirrorCacheMap::<u32>::make_record(42, g);
            assert!(map.remove(&MirrorCacheMap::<u32>::make_record(42, g - 1)).is_some());
            map.insert(rec, dummy_entry(rec, g));
        }
        assert_eq!(map.live_direct.len(), live_before);
        assert_eq!(map.len(), 4);

        // The entry of an older generation lies beside the direct ones.
        map.retain(|_, c| [9, 10, 30].contains(&c.entry));
        assert_eq!((map.len(), map.live_direct.len()), (3, 1));
        assert!(map.get(&sentinel).is_none());
        for (record, entry) in [(r1, 10), (foreign, 30), (MirrorCacheMap::<u32>::make_record(42, 9), 9)] {
            assert_eq!(map.get(&record).unwrap().entry, entry);
        }

        map.retain(|_, _| false);
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert!(map.get(&r1).is_none());
        assert!(map.get(&sentinel).is_none());
    }
}

//! Direct coherent CPU translation of single-pool guest buffer V# descriptors.
//!
//! When the backend keeps all pool buffers resident via residency sets and exposes its coherent
//! resource-heap slot storage (`DescriptorBackend::direct_pool_slots_ptr`), valid single-pool
//! guest buffer V# slots can be written directly into the shared heap buffer during table scan
//! and direct-handle drain without going through `GuestHeap` (`last`, `va_index`, `dirty_list`,
//! compact snapshot sort, `refuse_guest_slots`, Metal staging, or `encode_guest`).

use super::*;
use baremetal_backend::guest_descriptor::{NULL_VSHARP, VIEW_TAG, slot_check, vsharp_range};
#[cfg(target_os = "macos")]
use baremetal_backend::guest_descriptor::valid_slot;

#[derive(Clone, Copy, Default)]
struct MruEntry { va_start: u64, va_end: u64, gpu_delta: u64, generation: u64, valid: bool }

/// 8-entry pool MRU mapping single-pool, single-2 GiB-chunk VA ranges to GPU address deltas.
#[derive(Default)]
pub(super) struct DirectPoolMru {
    entries: [MruEntry; 8],
    next: usize,
}

impl DirectPoolMru {
    #[inline]
    fn lookup(&self, addr: u64, end: u64, generation: u64) -> Option<u64> {
        for e in &self.entries {
            if e.valid && e.generation == generation && addr >= e.va_start && end <= e.va_end {
                return Some(addr.wrapping_add(e.gpu_delta));
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, va_start: u64, va_end: u64, gpu_delta: u64, generation: u64) {
        for e in &mut self.entries {
            if e.valid && e.generation == generation && e.va_start == va_start && e.va_end == va_end {
                e.gpu_delta = gpu_delta;
                return;
            }
        }
        let slot = self.next;
        self.next = (slot + 1) & 7;
        self.entries[slot] = MruEntry { va_start, va_end, gpu_delta, generation, valid: true };
    }
}

#[inline]
fn record_of(head: [u8; 16]) -> [u8; 12] {
    head[..12].try_into().expect("12 bytes")
}

/// Deferred host metadata updates accumulated while `heap.mirrored` is immutably borrowed during
/// a tiled table scan (`classify_changes_tiled_guest`).
pub(super) struct DirectVsharpBatch<'a, B: DescriptorBackend> {
    slots_ptr: *mut [u64; 3],
    slot_count: usize,
    pairs_ready: bool,
    addresses: std::cell::Ref<'a, Option<Rc<addr::Pages<B>>>>,
    strides: std::cell::Ref<'a, Option<Rc<addr::Pages<B>>>>,
    stamps: Vec<(usize, MirrorStamp)>,
    release: Vec<usize>,
    cleanup: Vec<usize>,
    pending_clear: Vec<usize>,
}

impl<'a, B: DescriptorBackend> DirectVsharpBatch<'a, B> {
    #[inline]
    pub(super) fn new(host: &NativeHost<B>, heap: &'a NativeHeap<B>, slots_ptr: *mut [u64; 3], slot_count: usize) -> Self {
        let stamps = host.direct_stamps.take();
        debug_assert!(stamps.is_empty(), "a scan left its stamps behind");
        Self {
            slots_ptr,
            slot_count,
            pairs_ready: false,
            addresses: heap.addresses.borrow(),
            strides: heap.strides.borrow(),
            stamps,
            release: Vec::new(),
            cleanup: Vec::new(),
            pending_clear: Vec::new(),
        }
    }

    /// Handles a candidate guest slot directly when possible; returns `None` if handled.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn claim_tile_slot(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        head: [u8; 16],
        tail_ptr: *const u8,
        prev_stamp: Option<&MirrorStamp>,
        has_pending_at_index: bool,
        guest_state: &mut GuestHeap,
        dependencies: table_clean::Dependencies,
    ) -> Option<(GuestClaim, Option<[u8; 16]>)> {
        // SAFETY: caller verified `index < heap.count`, readability, and tile Acquire fence.
        let tail = unsafe { read_volatile_16(tail_ptr) };
        self.claim_parts(
            host, heap, index, head, tail, prev_stamp, has_pending_at_index, guest_state,
            dependencies.memory, dependencies.resources,
        )
        .map(|c| (c, Some(tail)))
    }

    /// Handles an already-loaded 32-byte guest slot (e.g. from `mirror_expected_batch`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn claim_loaded_slot(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        slot: [u8; 32],
        guest_state: &mut GuestHeap,
        memory: u64,
        resources: u64,
    ) -> Option<GuestClaim> {
        let head: [u8; 16] = slot[..16].try_into().expect("16 bytes");
        let tail: [u8; 16] = slot[16..].try_into().expect("16 bytes");
        let mirrored = heap.mirrored.borrow();
        let prev = mirrored.get(&index);
        let has_pending = heap.pending_mirror.borrow().contains_key(&index);
        self.claim_parts(host, heap, index, head, tail, prev, has_pending, guest_state, memory, resources)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn claim_parts(
        &mut self,
        host: &NativeHost<B>,
        heap: &NativeHeap<B>,
        index: usize,
        head: [u8; 16],
        tail: [u8; 16],
        prev_stamp: Option<&MirrorStamp>,
        has_pending_at_index: bool,
        guest_state: &mut GuestHeap,
        memory: u64,
        resources: u64,
    ) -> Option<GuestClaim> {
        let record = record_of(head);
        let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        if check != slot_check(&head[4..12], &tail) {
            if guest_descriptors::direct_record(&record) {
                return None;
            }
            if guest_state.deactivate(index) {
                host.backend.clear_guest_active(&heap.heap, index);
            }
            // The view of a texture keeps the check of the buffer that was there, which can have been a texel buffer.
            return Some(guest_state.claim_non_guest(index, VIEW_TAG, PrepMode::On));
        }
        if prev_stamp.is_some_and(|s| {
            s.direct_pool == Some(tail) && s.record == record && host.stamp_current(s, memory, resources)
        }) {
            return None;
        }
        if index < self.slot_count
            && let Some(stamp) = host.try_write_direct_vsharp(
                heap, self.slots_ptr, &mut self.pairs_ready, index, record, tail,
                self.addresses.as_deref(), self.strides.as_deref(), memory, resources,
            )
        {
            if guest_state.deactivate(index) {
                host.backend.clear_guest_active(&heap.heap, index);
            }
            guest_state.claim_non_guest(index, VIEW_TAG, PrepMode::On);
            if let Some(prev) = prev_stamp && prev.direct_pool.is_none() {
                self.release.push(index);
                if !prev.quick_buffer { self.cleanup.push(index); }
            }
            if has_pending_at_index { self.pending_clear.push(index); }
            self.stamps.push((index, stamp));
            return None;
        }
        Some(guest_state.claim_verified_slot_parts(index, head, tail, host.guest_mode))
    }

    pub(super) fn finish(mut self, host: &NativeHost<B>, heap: &NativeHeap<B>) {
        drop((self.addresses, self.strides));
        if !self.stamps.is_empty() {
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::MirrorDirect, self.stamps.len() as u64);
            let mut mirrored = heap.mirrored.borrow_mut();
            for (index, stamp) in self.stamps.drain(..) { mirrored.insert(index, stamp); }
        }
        // A heap filled at once while loading must not leave its list behind (80 bytes a stamp).
        if self.stamps.capacity() <= 1 << 16
            && super::super::ab::Switch::SmallCuts.enabled(host.small_cuts != PrepMode::Off)
        {
            #[cfg(target_os = "macos")]
            baremetal_metal::frame_time::maximum(baremetal_metal::frame_time::Metric::StampsKept, self.stamps.capacity() as u64);
            host.direct_stamps.replace(self.stamps);
        }
        if !self.pending_clear.is_empty() {
            let mut pending = heap.pending_mirror.borrow_mut();
            for index in self.pending_clear { pending.remove(&index); }
        }
        host.finish_direct_overwrites(heap, &self.release, &self.cleanup);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    #[inline]
    pub(super) fn direct_pool_slots(&self, heap: &NativeHeap<B>) -> Option<(*mut [u64; 3], usize)> {
        if self.guest_mode != PrepMode::On || !self.guest_heap(heap) { return None; }
        let (ptr, count) = self.backend.direct_pool_slots_ptr(&heap.heap)?;
        Some((ptr, count.min(heap.count)))
    }

    #[inline]
    pub(super) fn ensure_pairs_written(&self, heap: &NativeHeap<B>) -> bool {
        let (epoch, want) = { let c = self.contract.borrow(); (c.pairs.epoch, c.pairs.keys.len() + 1) };
        heap.pairs.get() == (epoch, want) || self.write_pairs(heap).is_ok()
    }

    #[inline]
    fn direct_pool_stamp(record: [u8; 12], tail: [u8; 16], memory: u64, epoch: u64, fixed_null: bool) -> MirrorStamp {
        MirrorStamp {
            record, memory, fixed_null, memory_independent: false,
            quick_buffer: true, direct_pool: Some(tail), resources: None, epoch: Cell::new(epoch),
        }
    }

    /// Gives the entries of `slots` in [`NativeHeap::pure`] a stamp that matches no slot: called before the code that goes by
    /// stamps looks at them.
    #[inline]
    pub(super) fn stamp_pure(heap: &NativeHeap<B>, slots: std::ops::Range<usize>) {
        let mut pure = heap.pure.borrow_mut();
        for word in slots.start / 64..slots.end.div_ceil(64).min(pure.len()) {
            let mut bits = pure[word] & light_views::bits_in(&slots, word);
            pure[word] &= !bits;
            while bits != 0 {
                let index = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                heap.mirrored.borrow_mut().insert(index, Self::direct_pool_stamp([0xff; 12], [0; 16], u64::MAX, u64::MAX, false));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn try_write_direct_vsharp(
        &self,
        heap: &NativeHeap<B>,
        slots_ptr: *mut [u64; 3],
        pairs_ready: &mut bool,
        index: usize,
        record: [u8; 12],
        tail: [u8; 16],
        addresses: Option<&addr::Pages<B>>,
        strides: Option<&addr::Pages<B>>,
        memory: u64,
        epoch: u64,
    ) -> Option<MirrorStamp> {
        let v = [
            u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]),
            u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]),
            u32::from_le_bytes([tail[8], tail[9], tail[10], tail[11]]),
            u32::from_le_bytes([tail[12], tail[13], tail[14], tail[15]]),
        ];
        // Keep structured views that can be promoted on the GuestHeap path, and any view of an entry that an unfinished job
        // would write over: the next job writes it after that one.
        #[cfg(target_os = "macos")]
        if guest_descriptors::is_typed_candidate_v(&tail) || self.slots.on.get() && heap.handed.borrow().unfinished(index) {
            return None;
        }
        if v == NULL_VSHARP {
            // SAFETY: caller bounded `index < slot_count <= heap.count` in coherent heap storage.
            unsafe { slots_ptr.add(index).write([0, 0, 0]) };
            if let Some(pages) = addresses { pages.write_at(8 * index, &[0; 8]); }
            if let Some(pages) = strides { Self::write_stride_words(pages, index, 0, 0); }
            heap.title_views.borrow_mut().remove(&index);
            return Some(Self::direct_pool_stamp(record, tail, memory, epoch, true));
        }
        let (addr, size, stride) = vsharp_range(v);
        if addr == 0 || size == 0 || size > u64::from(u32::MAX) { return None; }
        let end = addr.checked_add(size)?;
        if end > (1u64 << 40) || ((end - 1) >> 16) - (addr >> 16) >= 2048 { return None; }
        if !*pairs_ready {
            if !self.ensure_pairs_written(heap) { return None; }
            *pairs_ready = true;
        }
        let hit = self.direct_pool_mru.borrow().lookup(addr, end, memory);
        let gpu_addr = match hit {
            Some(gpu) => gpu,
            None => self.resolve_direct_pool_gpu(heap, addr, size, end, memory)?,
        };
        // SAFETY: caller bounded `index < slot_count <= heap.count` in coherent heap storage.
        unsafe { slots_ptr.add(index).write([gpu_addr, 0, size]) };
        if let Some(pages) = addresses { pages.write_at(8 * index, &[v[0], v[1], v[2], v[3], 0, 0, 0, 0]); }
        if let Some(pages) = strides { Self::write_stride_words(pages, index, stride, 0); }
        // Bindless slots may never appear in a root table. Follow their VA on remaps (#1066).
        heap.title_views.borrow_mut().insert(index, (addr, size, None));
        Some(Self::direct_pool_stamp(record, tail, memory, epoch, false))
    }

    fn resolve_direct_pool_gpu(
        &self,
        heap: &NativeHeap<B>,
        addr: u64,
        size: u64,
        end: u64,
        memory: u64,
    ) -> Option<u64> {
        let (va_start, va_end, gpu_delta) = self.direct_pool_run(heap, addr, size, end)?;
        self.direct_pool_mru.borrow_mut().insert(va_start, va_end, gpu_delta, memory);
        Some(addr.wrapping_add(gpu_delta))
    }

    /// The title range around `[addr, end)` that one pool buffer holds, and what to add to its addresses for the GPU's.
    pub(super) fn direct_pool_run(&self, heap: &NativeHeap<B>, addr: u64, size: u64, end: u64) -> Option<(u64, u64, u64)> {
        let m = self.memory.mapping_at(addr)?;
        if end > m.at.saturating_add(m.len) { return None; }
        let pool_at = m.offset.checked_add(addr - m.at)?;
        let pool_end = pool_at.checked_add(size)?;
        if pool_end > m.pool_len { return None; }
        let chunk_bytes = if self.pool_chunks.enabled() { self.pool_chunks.chunk_bytes() } else { addr::CHUNK };
        let chunk = pool_at / chunk_bytes;
        if (pool_end - 1) / chunk_bytes != chunk { return None; }
        let chunk_start = chunk * chunk_bytes;
        let lo_pool = m.offset.max(chunk_start);
        let hi_pool = m.offset.saturating_add(m.len).min(chunk_start.saturating_add(chunk_bytes)).min(m.pool_len);
        if lo_pool >= hi_pool { return None; }
        let va_start = m.at + (lo_pool - m.offset);
        let va_end = m.at + (hi_pool - m.offset);
        let key = addr::PairKey { pool: m.pool, base: m.base, len: m.pool_len, chunk };
        // Use the allocation held resident by the pair, including with chunked pools (#1066).
        let (buf, _, _) = self.pair_buffer(&key).ok()?;
        self.pool_chunks.note_mapping_addr(&m, addr);
        let registered = self.contract.borrow_mut().pairs.pair(key).is_some();
        if !registered || !self.ensure_pairs_written(heap) {
            return None;
        }
        let gpu_lo = self.backend.gpu_address(&buf, (m.base + lo_pool as usize) as *const u8);
        if gpu_lo == 0 { return None; }
        Some((va_start, va_end, gpu_lo.wrapping_sub(va_start)))
    }

    pub(super) fn finish_direct_overwrites(&self, heap: &NativeHeap<B>, release: &[usize], cleanup: &[usize]) {
        self.cleanup_overwritten_views(heap, cleanup);
        if !release.is_empty() { self.backend.release_entries(&heap.heap, release); }
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn claim_direct_guest_handles_coherent(
        &self,
        heap: &NativeHeap<B>,
        indices: &[usize],
        readable: bool,
        slots_ptr: *mut [u64; 3],
        slot_count: usize,
        candidates: &mut Vec<(usize, [u8; 16])>,
        stale: &mut Vec<usize>,
    ) {
        let (memory, epoch) = (self.memory.generation(), self.resources_epoch.get());
        let view_tag = VIEW_TAG.to_le_bytes();
        let mut pairs_ready = false;
        let (mut release, mut cleanup) = (Vec::new(), Vec::new());
        if readable {
            candidates.clear();
            for &index in indices {
                // SAFETY: `readable` covers `0..heap.count` and `index < heap.count`.
                let head = unsafe { read_volatile_16((heap.start + index as u64 * 32) as *const u8) };
                if head[..4] != view_tag || head[12..16] == [0; 4] { continue; }
                candidates.push((index, head));
            }
            if candidates.is_empty() { return; }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        {
            let (mut guest, mut mirrored, mut pending) = (
                heap.guest.borrow_mut(), heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut(),
            );
            let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
            guest.sync_promoted_memory(memory);
            let has_pending = !pending.is_empty();
            let mut apply = |index: usize, head: [u8; 16], tail: [u8; 16]| {
                let record = record_of(head);
                if mirrored.get(&index).is_some_and(|s| {
                    s.direct_pool == Some(tail) && s.record == record && self.stamp_current(s, memory, epoch)
                }) { return; }
                if index < slot_count
                    && let Some(stamp) = self.try_write_direct_vsharp(
                        heap, slots_ptr, &mut pairs_ready, index, record, tail,
                        addresses.as_deref(), strides.as_deref(), memory, epoch,
                    )
                {
                    if guest.deactivate(index) { self.backend.clear_guest_active(&heap.heap, index); }
                    guest.claim_non_guest(index, VIEW_TAG, PrepMode::On);
                    if let Some(prev) = mirrored.insert(index, stamp) && prev.direct_pool.is_none() {
                        release.push(index);
                        if !prev.quick_buffer { cleanup.push(index); }
                    }
                    if has_pending { pending.remove(&index); }
                    return;
                }
                if guest.claim_verified_slot_parts(index, head, tail, PrepMode::On) == GuestClaim::Guest {
                    if mirrored.contains_key(&index) {
                        guest.mark_dirty(index);
                        stale.push(index);
                    } else if has_pending && pending.get(&index).is_some() {
                        stale.push(index);
                    }
                }
            };
            if readable {
                for &(index, head) in candidates.iter() {
                    // SAFETY: `readable` covers the 32-byte slot and batch Acquire fence ran.
                    let tail = unsafe { read_volatile_16((heap.start + index as u64 * 32 + 16) as *const u8) };
                    let check = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
                    if check == slot_check(&head[4..12], &tail) { apply(index, head, tail); }
                }
            } else {
                for &index in indices {
                    let Some(slot) = self.read_guest_slot(heap, index, false) else { continue; };
                    if valid_slot(&slot) {
                        apply(index, slot[..16].try_into().unwrap(), slot[16..].try_into().unwrap());
                    }
                }
            }
        }
        self.finish_direct_overwrites(heap, &release, &cleanup);
        self.forget_guest_stamps(heap, stale);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use super::super::mirror_tests::{RecordedBuffer, Recording};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_backend::backend::{ComputeBackend, RootLayout, Submission};
    use baremetal_backend::guest_descriptor::{
        CONSTANT_DWORD3, GuestCompactEntry, GuestCompactJob, VIEW_TAG, buffer_dword3, checked_words,
    };
    use baremetal_backend::resources::{Format, ResourceBackend, SamplerDesc, TextureDesc, ViewDesc};

    pub(in super::super) struct DirectHeap {
        slots: Box<[[u64; 3]]>,
        pub(in super::super) entries: RefCell<HashMap<usize, (usize, u32)>>,
        released: RefCell<Vec<usize>>,
        cleared_guest_active: RefCell<Vec<usize>>,
    }

    impl DirectHeap {
        fn new(count: usize) -> Self {
            Self {
                slots: vec![[0u64; 3]; count].into_boxed_slice(),
                entries: RefCell::new(HashMap::new()),
                released: RefCell::new(Vec::new()),
                cleared_guest_active: RefCell::new(Vec::new()),
            }
        }
    }

    /// The texture a typed view shows: where it starts for the GPU, its elements and their format.
    #[derive(Debug, PartialEq)]
    pub(in super::super) struct Texel {
        pub(in super::super) start: u64,
        pub(in super::super) width: u64,
        pub(in super::super) format: Format,
        pub(in super::super) writable: bool,
    }

    /// The textures of typed views, as with Metal: neighbours can share one, and it lives as long as something holds it: the
    /// back end itself, a captured descriptor, or a heap entry and the work before that went.
    #[derive(Default)]
    pub(in super::super) struct Texels {
        /// The views that start in the same so many elements share one (0: each has its own).
        window: u64,
        /// Those the back end made or used last, `limit` at most, with their entry word.
        kept: Vec<(u64, Rc<Texel>)>,
        limit: usize,
        shown: HashMap<usize, Rc<Texel>>,
        retired: Vec<(u64, Rc<Texel>)>,
        /// Every one made, in order: the first has the entry word 1.
        pub(in super::super) made: Vec<std::rc::Weak<Texel>>,
    }

    impl Texels {
        pub(in super::super) fn new(limit: usize, window: u64) -> Self { Self { limit, window, ..Self::default() } }

        /// The texture for a typed view, with its entry word.
        fn texture(&mut self, texel: Texel) -> (u64, Rc<Texel>) {
            let kept = match self.kept.iter().position(|kept| *kept.1 == texel) {
                Some(at) => self.kept.remove(at),
                None => {
                    let texel = Rc::new(texel);
                    self.made.push(Rc::downgrade(&texel));
                    (self.made.len() as u64, texel)
                }
            };
            self.kept.push(kept.clone());
            if self.kept.len() > self.limit { self.kept.remove(0); }
            kept
        }
    }

    #[derive(Default)]
    pub(in super::super) struct DirectRecording {
        pub(in super::super) inner: Recording,
        compact_calls: Cell<usize>,
        guest_calls: Cell<usize>,
        /// `Some`: a GPU that takes its translation jobs. These have not run yet.
        pub(in super::super) jobs: RefCell<Option<std::collections::VecDeque<Vec<GuestCompactEntry>>>>,
        /// How many have.
        pub(in super::super) ran: Cell<u64>,
        /// When the GPU ended all it has run.
        pub(in super::super) ended: Cell<f64>,
        /// Whether a job leaves alone what the CPU wrote since it was made, as with Metal.
        pub(in super::super) recalls: Cell<bool>,
        /// `None`: every typed view shows the texture 1.
        pub(in super::super) texels: RefCell<Option<Texels>>,
    }

    impl DirectRecording {
        fn recall(&self, index: usize) {
            let mut jobs = self.jobs.borrow_mut();
            for job in jobs.iter_mut().flatten().filter(|_| self.recalls.get()) { job.retain(|e| e.index as usize != index); }
        }

        /// Entry `index` holds `texel` from now on. The work before still reads what it held.
        fn holds(&self, index: usize, texel: Option<Rc<Texel>>) {
            let Some(texels) = &mut *self.texels.borrow_mut() else { return };
            let old = match texel {
                Some(texel) => texels.shown.insert(index, texel),
                None => texels.shown.remove(&index),
            };
            texels.retired.retain(|r| !self.work_done(r.0));
            texels.retired.extend(self.work_mark().map(|mark| mark + 1).zip(old));
        }

        /// The texture word of the entry of a typed view, which entry `index` holds from now on, and the view's first element in
        /// that texture. None for a view that starts inside an element.
        fn texel(&self, index: usize, gpu: u64, size: u64, format: Format, writable: bool) -> (u64, u64) {
            let elem = format.block().1 as u64;
            let window = self.texels.borrow().as_ref().map_or(256, |texels| texels.window);
            let from = |align: u64| (gpu / align * align, (gpu % align + size) / elem);
            let (mut start, used) = from(window.max(1) * elem);
            // As if a buffer ended every 128 KiB.
            let mut width = used.next_power_of_two().max(window).min((0x2_0000 - start % 0x2_0000) / elem);
            if writable || window == 0 || width < used { (start, width) = from(16); }
            let texel = Texel { start, width, format, writable };
            let made = self.texels.borrow_mut().as_mut().map(|texels| (gpu % elem == 0).then(|| texels.texture(texel)));
            match made {
                None => (1, (gpu - start) / elem),
                Some(None) => (0, 0),
                Some(Some((number, texel))) => {
                    self.holds(index, Some(texel));
                    (number, (gpu - start) / elem)
                }
            }
        }
    }

    impl ComputeBackend for DirectRecording {
        type Queue = ();
        type Fence = std::cell::Cell<u64>;
        type Buffer = RecordedBuffer;
        type Pipeline = ();
        type Heap = DirectHeap;
        fn create_queue(&self) -> Result<(), String> { self.inner.create_queue() }
        fn create_fence(&self, v: u64) -> Result<Self::Fence, String> { self.inner.create_fence(v) }
        fn wrap_title_memory(&self, p: *mut u8, n: usize) -> Result<RecordedBuffer, String> {
            self.inner.wrap_title_memory(p, n)
        }
        fn wrap_title_memory_tracked(
            &self,
            p: *mut u8,
            n: usize,
            released: Arc<AtomicBool>,
        ) -> Result<RecordedBuffer, String> {
            self.inner.wrap_title_memory_tracked(p, n, released)
        }
        fn wrap_title_span(
            &self,
            n: usize,
            pieces: &[(usize, *mut u8, usize)],
        ) -> Result<(RecordedBuffer, *mut u8), String> {
            self.inner.wrap_title_span(n, pieces)
        }
        fn host_buffer(&self, n: usize) -> Result<(RecordedBuffer, *mut u8), String> {
            self.inner.host_buffer(n)
        }
        fn gpu_address(&self, b: &RecordedBuffer, p: *const u8) -> u64 {
            self.inner.gpu_address(b, p)
        }
        fn create_compute_pipeline(&self, _: &[u8]) -> Result<(), String> { unreachable!() }
        fn create_compute_pipeline_with(&self, _: &[u8], _: &RootLayout) -> Result<(), String> {
            unreachable!()
        }
        fn submit(&self, _: &(), _: &Submission<'_, Self>) -> Result<(), String> { Ok(()) }
        fn signal(&self, f: &Self::Fence, v: u64) { self.inner.signal(f, v) }
        fn completed(&self, f: &Self::Fence) -> u64 { self.inner.completed(f) }
        fn wait(&self, f: &Self::Fence, v: u64, timeout: u64) -> bool {
            self.inner.wait(f, v, timeout)
        }
        fn work_mark(&self) -> Option<u64> { self.jobs.borrow().as_ref().map(|jobs| self.ran.get() + jobs.len() as u64) }
        fn work_done(&self, mark: u64) -> bool { self.ran.get() >= mark }
        fn unfinished(&self, marks: std::ops::Range<u64>) -> usize {
            (marks.start.max(self.ran.get())..marks.end.min(self.work_mark().unwrap_or(0))).count()
        }
        fn last_end(&self, _: std::ops::Range<u64>) -> Option<f64> { Some(self.ended.get()) }
    }

    impl ResourceBackend for DirectRecording {
        type Texture = usize;
        type Sampler = SamplerDesc;
        fn create_heap(&self, _: HeapKind, count: usize) -> Result<Self::Heap, String> {
            Ok(DirectHeap::new(count))
        }
        fn heap_address(&self, h: &Self::Heap, i: usize) -> u64 {
            h.slots.as_ptr() as u64 + i as u64 * 24
        }
        fn write_buffer(&self, h: &Self::Heap, i: usize, b: &RecordedBuffer, p: *const u8, n: u32) {
            self.recall(i);
            self.holds(i, None);
            let gpu = self.gpu_address(b, p);
            h.entries.borrow_mut().insert(i, (gpu as usize, n));
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([gpu, 0, u64::from(n)]) };
            }
        }
        fn buffer_words(&self, b: &RecordedBuffer, p: *const u8, n: u32) -> Option<[u64; 3]> {
            Some([self.gpu_address(b, p), 0, u64::from(n)])
        }
        fn write_buffer_words(&self, h: &Self::Heap, i: usize, _: &RecordedBuffer, w: [u64; 3], n: u32) {
            self.recall(i);
            self.holds(i, None);
            h.entries.borrow_mut().insert(i, (w[0] as usize, n));
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write(w) };
            }
        }
        fn write_typed_buffer(
            &self,
            h: &Self::Heap,
            i: usize,
            b: &RecordedBuffer,
            p: *const u8,
            n: u32,
            format: Format,
            writable: bool,
        ) -> bool {
            self.write_buffer(h, i, b, p, n);
            let gpu = self.gpu_address(b, p);
            let (texture, skip) = self.texel(i, gpu, u64::from(n), format, writable);
            // SAFETY: as in `write_buffer`.
            if i < h.slots.len() { unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([gpu, texture, u64::from(n) | skip << 32]) }; }
            true
        }
        fn write_texture(&self, h: &Self::Heap, i: usize, t: &usize, _: f32) {
            self.recall(i);
            self.holds(i, None);
            h.entries.borrow_mut().insert(i, (*t, 1));
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([0, *t as u64, 1]) };
            }
        }
        fn write_sampler(&self, h: &Self::Heap, i: usize, _: &SamplerDesc, _: f32) {
            h.entries.borrow_mut().insert(i, (0, 0));
        }
        fn clear_entry(&self, h: &Self::Heap, i: usize) {
            self.recall(i);
            self.holds(i, None);
            h.entries.borrow_mut().remove(&i);
            if i < h.slots.len() {
                // SAFETY: test owns heap exclusively during single-threaded unit tests.
                unsafe { (h.slots.as_ptr() as *mut [u64; 3]).add(i).write([0, 0, 0]) };
            }
        }
        fn create_texture(&self, desc: &TextureDesc) -> Result<usize, String> {
            self.inner.create_texture(desc)
        }
        fn create_texture_view(&self, t: &usize, view: &ViewDesc) -> Result<usize, String> {
            self.inner.create_texture_view(t, view)
        }
        fn create_texture_over_memory(
            &self,
            b: &RecordedBuffer,
            p: *const u8,
            d: &TextureDesc,
            r: usize,
        ) -> Result<usize, String> {
            self.inner.create_texture_over_memory(b, p, d, r)
        }
        fn linear_alignment(&self, f: Format) -> usize { self.inner.linear_alignment(f) }
        fn upload_texture(&self, t: &usize, mip: usize, slice: usize, texels: &[u8], r: usize, s: usize) {
            self.inner.upload_texture(t, mip, slice, texels, r, s)
        }
        fn read_texture(&self, t: &usize, m: usize, s: usize, out: &mut [u8], r: usize, sl: usize) {
            self.inner.read_texture(t, m, s, out, r, sl)
        }
        fn create_sampler(&self, desc: &SamplerDesc) -> Result<SamplerDesc, String> {
            self.inner.create_sampler(desc)
        }
    }

    impl GraphicsBackend for DirectRecording {
        type RenderPipeline = ();
        fn create_render_pipeline(&self, _: &RenderPipelineDesc<'_>) -> Result<(), String> {
            unreachable!()
        }
        fn submit_passes(&self, _: &(), _: &PassSubmission<'_, Self>) -> Result<(), SubmitFailure> {
            Ok(())
        }
    }

    impl DescriptorBackend for DirectRecording {
        type Descriptor = ([u64; 3], Option<Rc<Texel>>);
        type HeapWriter<'a> = crate::native::host::DirectHeapWriter<'a, Self>;
        fn begin_heap_writes<'a>(&'a self, heap: &'a Self::Heap) -> Self::HeapWriter<'a> {
            crate::native::host::DirectHeapWriter::new(self, heap)
        }
        fn translate_guest(&self, _: &Self::Heap, job: &GuestJob<'_, Self::Buffer>) -> Vec<u32> {
            if !job.entries.is_empty() {
                self.guest_calls.set(self.guest_calls.get() + 1);
            }
            job.entries.iter().map(|e| e.index).collect()
        }
        fn translate_guest_compact(
            &self,
            _: &Self::Heap,
            job: &GuestCompactJob<'_, Self::Buffer>,
        ) -> Option<Vec<u32>> {
            if !job.entries.is_empty() {
                self.compact_calls.set(self.compact_calls.get() + 1);
            }
            if let Some(jobs) = &mut *self.jobs.borrow_mut() {
                jobs.push_back(job.entries.to_vec());
                return Some(Vec::new());
            }
            Some(job.entries.iter().map(|e| e.index).collect())
        }
        fn release_entries(&self, heap: &Self::Heap, indices: &[usize]) {
            let mut entries = heap.entries.borrow_mut();
            let mut released = heap.released.borrow_mut();
            for &i in indices {
                self.holds(i, None);
                entries.remove(&i);
                released.push(i);
            }
        }
        fn direct_pool_slots_ptr(&self, heap: &Self::Heap) -> Option<(*mut [u64; 3], usize)> {
            Some((heap.slots.as_ptr() as *mut [u64; 3], heap.slots.len()))
        }
        fn clear_guest_active(&self, heap: &Self::Heap, index: usize) {
            self.recall(index);
            heap.cleared_guest_active.borrow_mut().push(index);
        }
        fn argument_words(&self, heap: &Self::Heap, index: usize) -> Option<[u64; 3]> {
            heap.slots.get(index).copied()
        }
        fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
            (heap.slots[index], self.texels.borrow().as_ref().and_then(|t| t.shown.get(&index).cloned()))
        }
        fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
            self.recall(index);
            self.holds(index, entry.1.clone());
            // SAFETY: test owns heap exclusively during single-threaded unit tests.
            unsafe { (heap.slots.as_ptr() as *mut [u64; 3]).add(index).write(entry.0) };
        }
        fn typed_texture(&self, entry: &Self::Descriptor) -> Option<(usize, usize, usize, usize)> {
            // One that shows every view.
            let Some(texel) = &entry.1 else { return (entry.0[1] == 1).then_some((0, 0, usize::MAX, 0)) };
            Some((0, texel.start as usize, texel.width as usize, texel.format as usize))
        }
    }

    pub(in super::super) fn write_guest_slot(dst: &mut [u32; 8], id: u32, generation: u32, v: [u32; 4]) {
        let [check, ..] = checked_words([id, generation], v);
        *dst = [VIEW_TAG, id, generation, check, v[0], v[1], v[2], v[3]];
    }

    pub(in super::super) fn cbv_vsharp(addr: u64, size: u32) -> [u32; 4] {
        [
            addr as u32,
            ((addr >> 32) as u32) & 0xffff,
            size / 16,
            CONSTANT_DWORD3,
        ]
    }

    pub(in super::super) fn struct_vsharp(addr: u64, count: u32, stride: u32) -> [u32; 4] {
        [
            addr as u32,
            (((addr >> 32) as u32) & 0xffff) | ((stride & 0x3fff) << 16),
            count,
            buffer_dword3(false),
        ]
    }

    pub(in super::super) fn setup_direct_host(
        records: &mut [[u32; 8]],
    ) -> (NativeHost<DirectRecording>, Rc<NativeHeap<DirectRecording>>) {
        let mut host = NativeHost::new(DirectRecording::default());
        host.guest_mode = PrepMode::On;
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 0x2_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        let start = records.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, records.len()).unwrap();
        let addr_pages = Rc::new(addr::Pages::new(&host.backend, records.len() * 32).unwrap());
        let stride_pages = Rc::new(
            addr::Pages::new(&host.backend, baremetal_shader::emit::HEAP_VIEWS as usize * 8)
                .unwrap(),
        );
        *heap.addresses.borrow_mut() = Some(addr_pages);
        *heap.strides.borrow_mut() = Some(stride_pages);
        (host, heap)
    }

    #[test]
    fn direct_vsharp_writes_coherent_slot_addresses_and_strides_with_zero_guest_heap() {
        for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
            check_direct_vsharp_writes(mode);
        }
    }

    fn check_direct_vsharp_writes(mode: PrepMode) {
        let mut records = [[0u32; 8]; 16];
        let (mut host, heap) = setup_direct_host(&mut records);
        host.quick_run = quick_run::Switch::new(PrepMode::On);
        host.remirror_fast = quick_run::Switch::new(mode);

        let v_cbv = cbv_vsharp(0x7000_0400, 256);
        let v_srv = struct_vsharp(0x7000_1000, 10, 32);
        write_guest_slot(&mut records[0], u32::MAX, 11, v_cbv);
        write_guest_slot(&mut records[1], u32::MAX, 22, v_srv);
        write_guest_slot(&mut records[2], u32::MAX, 33, NULL_VSHARP);

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        host.translate_guests();

        assert_eq!(host.backend.compact_calls.get(), 0, "no compact GPU guest job needed");
        assert_eq!(host.backend.guest_calls.get(), 0, "no full GPU guest job needed");
        assert!(!heap.guest.borrow().has_active_or_fallback(), "GuestHeap untouched");
        assert_eq!(heap.heap.slots[0], [0x3000_0400, 0, 256]);
        assert_eq!(heap.heap.slots[1], [0x3000_1000, 0, 320]);
        assert_eq!(heap.heap.slots[2], [0, 0, 0]);

        // Verify addresses and strides tables match translate_guest's exact words.
        let addr_pages = heap.addresses.borrow();
        let addr_ptr = addr_pages.as_ref().unwrap().ptr().cast::<u32>();
        let got_addr0: [u32; 8] = unsafe { std::slice::from_raw_parts(addr_ptr, 8).try_into().unwrap() };
        let got_addr1: [u32; 8] = unsafe { std::slice::from_raw_parts(addr_ptr.add(8), 8).try_into().unwrap() };
        let got_addr2: [u32; 8] = unsafe { std::slice::from_raw_parts(addr_ptr.add(16), 8).try_into().unwrap() };
        assert_eq!(got_addr0, [v_cbv[0], v_cbv[1], v_cbv[2], v_cbv[3], 0, 0, 0, 0]);
        assert_eq!(got_addr1, [v_srv[0], v_srv[1], v_srv[2], v_srv[3], 0, 0, 0, 0]);
        assert_eq!(got_addr2, [0; 8]);

        let stride_pages = heap.strides.borrow();
        let stride_ptr = stride_pages.as_ref().unwrap().ptr().cast::<u32>();
        assert_eq!(unsafe { *stride_ptr.add(0) }, 4, "CBV stride is 4");
        assert_eq!(unsafe { *stride_ptr.add(1) }, 32, "structured SRV stride is element size");
        assert_eq!(unsafe { *stride_ptr.add(2) }, 0, "null V# stride is 0");

        // Re-scanning unchanged slots hits direct_pool stamps with zero rewrites.
        unsafe { (heap.heap.slots.as_ptr() as *mut [u64; 3]).add(0).write([0x9999, 0, 1]) };
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(
            heap.heap.slots[0],
            [0x9999, 0, 1],
            "unchanged direct_pool stamp skips rewrite"
        );
    }

    /// `BAREMETAL_SMALL_CUTS`: scans that share one stamp list leave the same stamps and slots as scans with
    /// a list each, and hand the list on empty.
    #[test]
    fn scans_sharing_a_stamp_list_leave_what_scans_with_their_own_do() {
        let scans = |cuts: PrepMode| {
            let mut records = [[0u32; 8]; 16];
            let (mut host, heap) = setup_direct_host(&mut records);
            host.small_cuts = cuts;
            let mut left = Vec::new();
            for (scan, slots) in [(0, 16), (1, 5), (2, 16), (3, 1)] {
                for i in 0..slots {
                    let at = 0x7000_0000 + (scan * 16 + i) * 256;
                    write_guest_slot(&mut records[i as usize], u32::MAX, (scan * 16 + i) as u32, cbv_vsharp(at, 256));
                }
                let binding = Binding { table_entries: vec![(0, 16)], ..Binding::default() };
                host.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
                assert!(host.direct_stamps.borrow().is_empty());
                assert_eq!(host.direct_stamps.borrow().capacity() > 0, cuts != PrepMode::Off);
                let stamps: Vec<_> = (0..16).map(|i| heap.mirrored.borrow().get(&i).cloned()).collect();
                assert!(stamps.iter().all(|s| s.as_ref().is_some_and(|s| s.direct_pool.is_some())));
                // Not the null views behind the heap: their buffer lies elsewhere in each host.
                left.push((stamps, heap.heap.slots[..16].to_vec()));
                assert!(left.len() == 1 || left[left.len() - 2] != left[left.len() - 1], "scan {scan} read no slot again");
            }
            left
        };
        assert_eq!(scans(PrepMode::Off), scans(PrepMode::On));
    }

    #[test]
    fn direct_vsharp_remap_invalidates_stamp_and_rewrites_new_pool_gpu_address() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        write_guest_slot(&mut records[0], u32::MAX, 41, cbv_vsharp(0x7000_0200, 128));
        write_guest_slot(&mut records[1], u32::MAX, 42, NULL_VSHARP);

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 2)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[0], [0x3000_0200, 0, 128]);
        assert_eq!(heap.heap.slots[1], [0, 0, 0]);

        // Remap the same VA range to a new pool.
        let pool2 = PoolInfo {
            id: 2,
            base: 0x5000_0000,
            len: 0x2_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7000_0000, pool2.len, &pool2, 0);
        // Sentinel on null slot proves fixed_null stays current across pool remap.
        unsafe { (heap.heap.slots.as_ptr() as *mut [u64; 3]).add(1).write([0x7777, 0, 0]) };

        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[0], [0x5000_0200, 0, 128]);
        assert_eq!(heap.heap.slots[1], [0x7777, 0, 0], "fixed_null survives remap");
    }

    #[test]
    fn gd_direct_late_tables_include_the_inline_words() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        heap.addresses.borrow_mut().take();
        heap.strides.borrow_mut().take();
        let v = struct_vsharp(0x7000_0400, 8, 32);
        write_guest_slot(&mut records[3], u32::MAX, 1, v);
        let handle = heap.start + 3 * 32;
        assert!(host.mirror_expected_batch(&[(heap.clone(), 3, handle, true, record_at(handle))]).is_empty());
        let addresses = host.view_addresses(&heap).unwrap();
        let strides = host.view_strides(&heap).unwrap();
        assert_eq!(unsafe { *addresses.ptr().cast::<[u32; 4]>().add(6) }, v);
        assert_eq!(unsafe { *strides.ptr().cast::<u32>().add(3) }, 32);
        assert_eq!(heap.heap.slots[3], [0x3000_0400, 0, 256]);
    }

    #[test]
    fn gd_direct_bindless_slot_is_retranslated_after_pool_remap() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let v = cbv_vsharp(0x7000_0400, 256);
        write_guest_slot(&mut records[3], u32::MAX, 1, v);
        let handle = heap.start + 3 * 32;
        assert!(host.mirror_expected_batch(&[(heap.clone(), 3, handle, true, record_at(handle))]).is_empty());
        host.follow_title_pages();
        assert_eq!(heap.heap.slots[3], [0x3000_0400, 0, 256]);

        host.memory.unmapped(0x7000_0000, 0x2_0000);
        host.follow_title_pages();
        host.translate_guests();
        assert_eq!(heap.heap.slots[3][2], 0);
        let addresses = host.view_addresses(&heap).unwrap();
        let strides = host.view_strides(&heap).unwrap();
        assert_eq!(unsafe { *addresses.ptr().cast::<[u32; 4]>().add(6) }, v);
        assert_eq!(unsafe { *strides.ptr().cast::<u32>().add(3) }, 4);

        let pool = PoolInfo { id: 2, base: 0x5000_0000, len: 0x2_0000, memory_entry: None };
        host.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        host.follow_title_pages();
        host.translate_guests();
        assert_eq!(heap.heap.slots[3], [0x5000_0400, 0, 256]);
    }

    #[test]
    fn gd_direct_coherent_slot_uses_the_resident_chunk_pair() {
        let mut records = [[0u32; 8]; 16];
        let (mut host, heap) = setup_direct_host(&mut records);
        host.pool_chunks.set_chunk_bytes_for_test(addr::PAGE);
        let handle = heap.start;
        write_guest_slot(&mut records[0], u32::MAX, 1, cbv_vsharp(0x7001_0100, 256));
        assert!(host.mirror_expected_batch(&[(heap.clone(), 0, handle, true, record_at(handle))]).is_empty());
        assert_eq!(heap.heap.slots[0], [0x3001_0100, 0, 256]);
        assert!(host.contract.borrow().pairs.keys.iter().flatten().any(|key| key.chunk == 1));
        assert!(host.buffers.borrow().is_empty(), "the coherent slot uses the pair's chunk allocation");
    }

    #[test]
    fn gd_direct_coherent_stamp_requires_matching_vsharp() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let pool = PoolInfo { id: 2, base: 0x5000_0000, len: 0x2_0000, memory_entry: None };
        host.memory.mapped(0x7e7b_0000, 0x1_0000, &pool, 0);
        host.memory.mapped(0x8132_0000, 0x1_0000, &pool, 0x1_0000);
        let handle = heap.start;
        let first = [0x7e7b_0180, 16 << 16, 0x1ba, CONSTANT_DWORD3];
        let second = [0x8132_8dc0, 16 << 16, 0x2cb, CONSTANT_DWORD3];
        let generation = crate::descriptor::direct_guest_gen(first);
        assert_eq!(crate::descriptor::direct_guest_gen(second), generation);
        write_guest_slot(&mut records[0], u32::MAX, generation, first);
        let record = record_at(handle);
        assert!(host.mirror_expected_batch(&[(heap.clone(), 0, handle, true, record)]).is_empty());
        assert_eq!(heap.heap.slots[0], [0x5000_0180, 0, 0x1ba0]);

        write_guest_slot(&mut records[0], u32::MAX, generation, second);
        assert_eq!(record_at(handle), record);
        assert!(host.mirror_expected_batch(&[(heap.clone(), 0, handle, true, record)]).is_empty());
        assert_eq!(heap.heap.slots[0], [0x5001_8dc0, 0, 0x2cb0]);
    }

    #[test]
    fn gd_direct_incomplete_publication_keeps_the_active_guest_slot() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding { table_entries: vec![(0, 1)], ..Binding::default() };
        write_guest_slot(&mut records[0], u32::MAX, 1, cbv_vsharp(0x9000_0000, 256));
        host.remirror_tables(&roots, Some(&binding));
        assert!(heap.guest.borrow().has_active_or_fallback());

        let check = records[0][3];
        for invalid in [0, check ^ 2] {
            records[0][3] = invalid;
            host.remirror_tables(&roots, Some(&binding));
            assert!(heap.guest.borrow().has_active_or_fallback());
            assert!(heap.heap.cleared_guest_active.borrow().is_empty());
        }
    }

    #[test]
    fn gd_direct_coherent_typed_uav_can_still_be_promoted() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        write_guest_slot(&mut records[0], u32::MAX - 1, 1, struct_vsharp(0x7000_0400, 8, 16));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            typed_buffers: true,
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        host.materialize_typed_buffers(&roots, Some(&binding), None);
        assert_eq!(host.typed_views.get(), 1);
        host.translate_guests();
        assert_eq!(heap.heap.slots[0], [0x3000_0400, 1, 128]);
    }

    #[test]
    fn direct_vsharp_overwriting_texture_slot_releases_old_dense_entry() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        // Seed slot 3 with a non-direct texture stamp & backend entry.
        host.backend.write_texture(&heap.heap, 3, &0xdead_beef, 0.0);
        heap.mark_mirrored(
            3,
            MirrorStamp {
                record: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                memory: host.memory.generation(),
                fixed_null: false,
                memory_independent: true,
                quick_buffer: false,
                direct_pool: None,
                resources: None,
                epoch: Cell::new(host.resources_epoch.get()),
            },
        );
        assert!(heap.heap.entries.borrow().contains_key(&3));

        // Overwrite slot 3 with a direct-guest CBV.
        write_guest_slot(&mut records[3], u32::MAX, 55, cbv_vsharp(0x7000_0800, 64));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 4)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));

        assert_eq!(heap.heap.slots[3], [0x3000_0800, 0, 64]);
        assert_eq!(*heap.heap.released.borrow(), vec![3], "old texture ref released");
        assert!(!heap.heap.entries.borrow().contains_key(&3));

        // Overwriting slot 3 again with another direct-guest CBV needs zero release_entries.
        heap.heap.released.borrow_mut().clear();
        write_guest_slot(&mut records[3], u32::MAX, 56, cbv_vsharp(0x7000_0900, 128));
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[3], [0x3000_0900, 0, 128]);
        assert!(heap.heap.released.borrow().is_empty());
    }

    #[test]
    fn direct_vsharp_falls_back_cleanly_for_unmapped_and_multipool_ranges() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        // Map a second pool immediately adjacent to pool 1.
        let pool2 = PoolInfo {
            id: 2,
            base: 0x4000_0000,
            len: 0x1_0000,
            memory_entry: None,
        };
        host.memory.mapped(0x7002_0000, pool2.len, &pool2, 0);

        // Slot 0: multi-pool span crossing 0x7002_0000.
        write_guest_slot(&mut records[0], u32::MAX, 61, cbv_vsharp(0x7001_ff80, 256));
        // Slot 1: unmapped VA.
        write_guest_slot(&mut records[1], u32::MAX, 62, cbv_vsharp(0x9000_0000, 256));
        // Slot 2: valid single-pool CBV in pool 2.
        write_guest_slot(&mut records[2], u32::MAX, 63, cbv_vsharp(0x7002_0100, 64));

        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 3)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));

        // Slot 2 was written immediately via the direct coherent path; slots 0 and 1 fell back
        // to GuestHeap for standard span / fallback handling.
        assert_eq!(heap.heap.slots[2], [0x4000_0100, 0, 64]);
        assert!(heap.mirrored.borrow().get(&2).is_some_and(|s| s.direct_pool.is_some()));
        assert!(heap.mirrored.borrow().get(&0).is_none());
        assert!(heap.mirrored.borrow().get(&1).is_none());
        assert!(heap.guest.borrow().has_active_or_fallback(), "fallback slots claimed by GuestHeap");

        host.translate_guests();
        // Multi-pool slot 0 gets stitched by mirror_direct_guest_fallback on macOS; unmapped slot 1 stays 0.
        assert_eq!(heap.heap.slots[1], [0, 0, 0]);
    }

    #[test]
    fn direct_vsharp_overwriting_active_guest_heap_slot_clears_backend_guest_active() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);

        // Start with an unmapped slot so GuestHeap claims slot 0.
        write_guest_slot(&mut records[0], u32::MAX, 71, cbv_vsharp(0x9000_0000, 256));
        let roots = [Some(Root::Table(heap.clone(), 0))];
        let binding = Binding {
            table_entries: vec![(0, 1)],
            ..Binding::default()
        };
        host.remirror_tables(&roots, Some(&binding));
        assert!(heap.guest.borrow().has_active_or_fallback());

        // Now overwrite slot 0 with a valid single-pool CBV -> must deactivate GuestHeap and
        // notify the backend via clear_guest_active.
        write_guest_slot(&mut records[0], u32::MAX, 72, cbv_vsharp(0x7000_0300, 128));
        host.remirror_tables(&roots, Some(&binding));
        assert_eq!(heap.heap.slots[0], [0x3000_0300, 0, 128]);
        assert!(!heap.guest.borrow().has_active_or_fallback());
        assert_eq!(*heap.heap.cleared_guest_active.borrow(), vec![0]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_vsharp_claim_direct_guest_handles_writes_coherently_with_zero_guest_jobs() {
        use crate::descriptor::View;

        let _gd = crate::descriptor::force_gd_direct(true);
        crate::descriptor::drain_direct_guest_handles(|_| {});
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        crate::descriptor::note_shader_visible_view_heap(heap.start, (records.len() * 32) as u64);

        // Push the same handle twice and a second distinct handle via lock-free direct-guest path.
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 4 * 32,
            &View::Constant(0x7000_0500, 256),
            &host.memory,
        ));
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 4 * 32,
            &View::Constant(0x7000_0500, 256),
            &host.memory,
        ));
        assert!(crate::descriptor::try_record_direct_guest_in(
            heap.start + 5 * 32,
            &View::Constant(0x7000_1200, 512),
            &host.memory,
        ));

        // Drain without scanning a bound table.
        host.claim_queued_guest_views();
        host.translate_guests();

        assert_eq!(host.backend.compact_calls.get(), 0);
        assert_eq!(host.backend.guest_calls.get(), 0);
        assert!(!heap.guest.borrow().has_active_or_fallback());
        assert_eq!(heap.heap.slots[4], [0x3000_0500, 0, 256]);
        assert_eq!(heap.heap.slots[5], [0x3000_1200, 0, 512]);
        assert!(heap.mirrored.borrow().get(&4).is_some_and(|s| s.direct_pool.is_some()));
        assert!(heap.mirrored.borrow().get(&5).is_some_and(|s| s.direct_pool.is_some()));
        crate::descriptor::drain_direct_guest_handles(|_| {});
    }

    /// `remirror_shown` takes the stamp of an image but not its note, so that a buffer the title has there by now is written
    /// as over nothing: the release of the texture must leave it alone.
    #[test]
    fn a_released_texture_does_not_clear_a_buffer_in_its_old_slot() {
        const KEY: usize = 0x51_0740_0000;
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        host.register_texture(KEY, &Rc::new(KEY));
        for index in 0..4 {
            let handle = heap.start + index * 32;
            crate::descriptor::record(handle, crate::descriptor::View::Shader(KEY, None));
            assert_eq!(host.mirror(handle), Ok(true));
        }
        let read = || host.remirror_tables(&[Some(Root::Table(heap.clone(), 0))], Some(&Binding { table_entries: vec![(0, 4)], ..Binding::default() }));
        // One that the CPU writes, one that the GPU translates, and one that a view the host keeps follows.
        write_guest_slot(&mut records[0], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
        write_guest_slot(&mut records[1], u32::MAX, 1, struct_vsharp(0x7000_1000, 8, 8));
        write_guest_slot(&mut records[2], u32::MAX, 1, cbv_vsharp(0x7000_0400, 256));
        host.register_texture(KEY, &Rc::new(KEY + 1));
        host.remirror_shown(KEY);
        read();
        crate::descriptor::record(heap.start + 2 * 32, crate::descriptor::View::Constant(0x7000_0800, 512));
        read();
        host.release_resource(KEY);
        assert_eq!(heap.heap.slots[0], [0x3000_0400, 0, 256]);
        assert!(heap.guest.borrow().claims(1) && heap.heap.slots[1] != [0; 3]);
        assert_eq!(heap.heap.slots[2], [0x3000_0800, 0, 512]);
        assert_eq!(heap.heap.slots[3], [0; 3]);
        assert_eq!(*heap.heap.released.borrow(), [0, 1], "neither keeps the texture");
        crate::descriptor::forget(KEY);
    }

    /// The host's mark of a texel buffer goes with it: a slot that kept it would not get the same buffer again, nor lose the
    /// texture when that is released.
    #[test]
    fn a_texture_over_a_texel_buffer_takes_its_mark() {
        const KEY: usize = 0x51_0750_0000;
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        host.register_texture(KEY, &Rc::new(KEY));
        let read = |typed_buffers| {
            let roots = [Some(Root::Table(heap.clone(), 0))];
            let binding = Binding { table_entries: vec![(0, 1)], typed_buffers, ..Binding::default() };
            host.remirror_tables(&roots, Some(&binding));
            host.materialize_typed_buffers(&roots, Some(&binding), None);
            host.backend.argument_words(&heap.heap, 0).unwrap()
        };
        write_guest_slot(&mut records[0], u32::MAX, 1, struct_vsharp(0x7000_0400, 8, 16));
        // It starts at element 64 of its texture.
        let (slot, buffer) = (records[0], [0x3000_0400, 1, 64 << 32 | 128]);
        for _ in 0..2 {
            records[0] = slot;
            assert_eq!(read(true), buffer);
            crate::descriptor::record(heap.start, crate::descriptor::View::Shader(KEY, None));
            assert_eq!(records[0][3], slot[3], "the old check stays");
            assert_ne!(read(false), buffer);
        }
        host.release_resource(KEY);
        assert_eq!(heap.heap.slots[0], [0; 3]);
        crate::descriptor::forget(KEY);
    }

    #[test]
    fn direct_vsharp_mirror_expected_batch_writes_coherently_with_zero_guest_jobs() {
        let mut records = [[0u32; 8]; 16];
        let (host, heap) = setup_direct_host(&mut records);
        write_guest_slot(&mut records[3], 1, 1, cbv_vsharp(0x7000_0800, 1024));
        let want: [u8; 12] = unsafe { *(records[3].as_ptr() as *const [u8; 12]) };
        let handle = heap.start + 3 * 32;
        let failed = host.mirror_expected_batch(&[(heap.clone(), 3, handle, true, want)]);
        assert!(failed.is_empty());
        assert_eq!(host.backend.compact_calls.get(), 0);
        assert_eq!(host.backend.guest_calls.get(), 0);
        assert!(!heap.guest.borrow().has_active_or_fallback());
        assert_eq!(heap.heap.slots[3], [0x3000_0800, 0, 1024]);
        assert!(heap.mirrored.borrow().get(&3).is_some_and(|s| s.direct_pool.is_some()));
    }
}

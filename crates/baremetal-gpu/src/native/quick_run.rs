//! Ordered table mirrors with heap state borrowed across consecutive quick entries.
use super::mirror_cache::{HeapWriteSink as _, PrepMode};
use super::*;

type Classified = (usize, [u8; 12], Quick);
pub(super) type Views = Vec<(usize, crate::descriptor::View)>;
type TableWords = ([u32; 8], u32);

pub(super) struct Switch {
    mode: PrepMode,
    differences: Cell<u64>,
}

impl Switch {
    pub(super) fn new(mode: PrepMode) -> Self {
        Self {
            mode,
            differences: Cell::new(0),
        }
    }

    pub(super) fn mode(&self, descriptor_trace: bool) -> PrepMode {
        // These traces inspect the old slot through the ordered mirror callback.
        if self.mode != PrepMode::Off && (descriptor_trace || super::super::silent::on()) {
            PrepMode::Off
        } else {
            self.mode
        }
    }

    #[cfg(test)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn differences(&self) -> u64 {
        self.differences.get()
    }
}

struct Buffer<Buf> {
    buf: Rc<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    words: Option<[u64; 3]>,
    pool_way: Option<usize>,
}

/// Per-table filter telling `run_quick` which heap indices may promote cached `TypedBuffer` views.
#[derive(Clone, Copy)]
pub(super) enum TypedPromote {
    None,
    All,
    Mask(usize, u64),
}

impl TypedPromote {
    #[inline]
    pub(super) fn wants(self, index: usize) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Mask(base, bits) => index.checked_sub(base).is_some_and(|o| o < 64 && (bits >> o) & 1 != 0),
        }
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn run_quick(
        &self,
        heap: &NativeHeap<B>,
        mut entries: &[Classified],
        cached_hits: &[Rc<mirror_cache::CachedMirror<B::Descriptor>>],
        views: &Views,
        deps: (u64, u64),
        mode: PrepMode,
        promote_typed: TypedPromote,
        mut ordered: impl FnMut(Classified),
    ) -> Option<usize> {
        while let Some(&(_, _, kind)) = entries.first() {
            if mode == PrepMode::On && !matches!(kind, Quick::General) {
                let n = self.quick_run_prefix(heap, entries, cached_hits, views, deps, promote_typed);
                if n != 0 && self.resources_epoch.get() != deps.1 {
                    return Some(entries[n - 1].0 + 1);
                }
                entries = &entries[n..];
            }
            let Some(&entry) = entries.first() else { break };
            let expected = (mode == PrepMode::Verify)
                .then(|| self.predict_quick(heap, entry, views, deps))
                .flatten();
            ordered(entry);
            if let Some((generation, expected)) = expected
                && generation == self.memory.generation()
            {
                self.compare_quick(heap, entry.0, expected);
            }
            if self.resources_epoch.get() != deps.1 {
                return Some(entry.0 + 1);
            }
            entries = &entries[1..];
        }
        None
    }

    fn quick_run_prefix(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        cached_hits: &[Rc<mirror_cache::CachedMirror<B::Descriptor>>],
        views: &Views,
        (memory, epoch): (u64, u64),
        promote_typed: TypedPromote,
    ) -> usize {
        let (mut mirrored, mut pending) =
            (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut());
        let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
        let mut title = heap.title_views.borrow_mut();
        let (mut typed, mut images) = (heap.typed_pending.borrow_mut(), heap.images.borrow_mut());
        let (mut spanned, mut unmapped) = (heap.spanned.borrow_mut(), heap.unmapped.borrow_mut());
        let mut own = heap.own_buffers.borrow_mut();
        let (mut uavs, mut srvs, mut depth) = (
            heap.twin_uavs.borrow_mut(),
            heap.twin_srvs.borrow_mut(),
            heap.depth_srvs.borrow_mut(),
        );
        let mut slot_views = heap.slot_has_views.borrow_mut();
        const LIVE_SPANNED: u8 = 1 << 0;
        const LIVE_UNMAPPED: u8 = 1 << 1;
        const LIVE_OWN: u8 = 1 << 2;
        const LIVE_UAVS: u8 = 1 << 3;
        const LIVE_SRVS: u8 = 1 << 4;
        const LIVE_DEPTH: u8 = 1 << 5;
        let mut live_views: u8 = (u8::from(!spanned.is_empty()) * LIVE_SPANNED)
            | (u8::from(!unmapped.is_empty()) * LIVE_UNMAPPED)
            | (u8::from(!own.of.is_empty()) * LIVE_OWN)
            | (u8::from(!uavs.is_empty()) * LIVE_UAVS)
            | (u8::from(!srvs.is_empty()) * LIVE_SRVS)
            | (u8::from(!depth.is_empty()) * LIVE_DEPTH);
        let mut has_pending = !pending.is_empty();
        #[inline(always)]
        fn take_slot_view_bit(bits: &mut [u64], index: usize) -> bool {
            let word_idx = index >> 6;
            if let Some(word) = bits.get_mut(word_idx) {
                let mask = 1u64 << (index & 63);
                if (*word & mask) != 0 {
                    *word &= !mask;
                    return true;
                }
            }
            false
        }
        #[inline(always)]
        fn set_slot_view_bit(bits: &mut Vec<u64>, index: usize) {
            let word_idx = index >> 6;
            if word_idx >= bits.len() {
                bits.resize(word_idx + 1, 0);
            }
            bits[word_idx] |= 1u64 << (index & 63);
        }
        let tables = |index, kind| {
            if addresses.is_some() || strides.is_some() {
                let (address, stride) = self.quick_table_words(index, kind, views);
                if let Some(pages) = &*addresses {
                    pages.write_at(8 * index, &address);
                }
                if let Some(pages) = &*strides {
                    Self::write_stride_words(pages, index, stride, 0);
                }
            }
        };
        let mut pool = self.last_pool.borrow_mut();
        let pool_chunks = self.pool_chunks.borrow_buffers();
        let cache = (self.entry_mode.get() == EntryMode::On).then(|| self.entry_cache.borrow());
        let mut writer = self.backend.begin_heap_writes(&heap.heap);
        let freed_views = crate::descriptor::freed_views();
        let mut processed = 0;
        let mut local_entry_hits = 0u64;
        #[cfg(target_os = "macos")]
        let mut local_pool_last = 0u64;
        #[cfg(target_os = "macos")]
        let mut local_mirror_cached = 0u64;
        for &(index, record, kind) in entries {
            match kind {
                Quick::Cached(hit_idx) => {
                    // Already validated and captured in `classify_changes` under the exact same
                    // `(memory, epoch)` and `spans` versions — zero second hash lookup!
                    let c = &cached_hits[hit_idx as usize];
                    self.observe_cache_record(record);
                    let mut st = (*c.stamp).clone();
                    st.memory = memory;
                    let clean = !mirrored.insert(index, st).is_some_and(|s| s.quick_buffer);
                    if clean && live_views != 0 && take_slot_view_bit(&mut slot_views, index) {
                        if live_views & LIVE_SPANNED != 0 {
                            spanned.remove(&index);
                            if spanned.is_empty() { live_views &= !LIVE_SPANNED; }
                        }
                        if live_views & LIVE_UNMAPPED != 0 {
                            unmapped.remove(&index);
                            if unmapped.is_empty() { live_views &= !LIVE_UNMAPPED; }
                        }
                        if live_views & LIVE_OWN != 0 {
                            own.of.remove(&index);
                            if own.of.is_empty() { live_views &= !LIVE_OWN; }
                        }
                        if live_views & LIVE_UAVS != 0 {
                            uavs.remove(&index);
                            if uavs.is_empty() { live_views &= !LIVE_UAVS; }
                        }
                        if live_views & LIVE_SRVS != 0 {
                            srvs.remove(&index);
                            if srvs.is_empty() { live_views &= !LIVE_SRVS; }
                        }
                        if live_views & LIVE_DEPTH != 0 {
                            depth.remove(&index);
                            if depth.is_empty() { live_views &= !LIVE_DEPTH; }
                        }
                    }
                    let direct_typed = if promote_typed.wants(index) && let Some((entry, is_typed)) = c.typed.get() {
                        writer.write_descriptor(index, entry);
                        self.typed_views
                            .set(self.typed_views.get() + u64::from(*is_typed));
                        true
                    } else {
                        writer.write_descriptor(index, &c.entry);
                        false
                    };
                    if let Some(pages) = &*addresses {
                        pages.write_at(8 * index, &c.address);
                    }
                    if let Some(pages) = &*strides {
                        Self::write_stride_words(pages, index, c.stride, c.image_word);
                    }
                    let mut added_view = false;
                    if let Some(span) = c.span {
                        spanned.insert(index, span);
                        live_views |= LIVE_SPANNED;
                        added_view = true;
                    }
                    if let Some(tv) = c.title {
                        title.insert(index, tv);
                    } else if !title.is_empty() {
                        title.remove(&index);
                    }
                    if let Some(key) = c.twin_uav {
                        uavs.insert(index, key);
                        live_views |= LIVE_UAVS;
                        added_view = true;
                    }
                    if let Some(key) = c.twin_srv {
                        srvs.insert(index, key);
                        live_views |= LIVE_SRVS;
                        added_view = true;
                    }
                    if let Some(key) = c.depth_srv {
                        depth.insert(index, key);
                        live_views |= LIVE_DEPTH;
                        added_view = true;
                    }
                    if added_view {
                        set_slot_view_bit(&mut slot_views, index);
                    }
                    match c.image {
                        Some(key) => {
                            if images.of.insert(index, key) != Some(key) {
                                let list = images.entries.entry(key).or_default();
                                if list.last() != Some(&index) {
                                    list.push(index);
                                }
                            }
                        }
                        None if clean && !images.of.is_empty() => {
                            images.of.remove(&index);
                        }
                        None => {}
                    }
                    if !direct_typed && (c.pending.0 || c.pending.1) {
                        typed.set(index, c.pending.0, c.pending.1);
                    } else if typed.has_slot_metadata(index) {
                        typed.set(index, false, false);
                    }
                    if has_pending {
                        pending.remove(&index);
                        has_pending = !pending.is_empty();
                    }
                    #[cfg(target_os = "macos")]
                    {
                        local_mirror_cached += 1;
                    }
                }
                Quick::Buffer {
                    addr,
                    size,
                    key,
                    constant,
                    ..
                } => {
                    let Some(buffer) =
                        self.quick_buffer(record, addr, size, &pool, pool_chunks.as_deref(), cache.as_deref(), freed_views)
                    else {
                        // Let the ordered path drain releases or resolve a new pool or span
                        // once these borrows have been dropped.
                        break;
                    };
                    if let Some(way) = buffer.pool_way
                        && way != 0
                    {
                        pool.hits.swap(0, way);
                    }
                    if buffer.pool_way.is_none() {
                        local_entry_hits += 1;
                    } else {
                        #[cfg(target_os = "macos")]
                        {
                            local_pool_last += 1;
                        }
                    }
                    let clean = !mirrored
                        .insert(index, self.quick_stamp(record, memory, epoch, key))
                        .is_some_and(|s| s.quick_buffer);
                    if clean && live_views != 0 && take_slot_view_bit(&mut slot_views, index) {
                        if live_views & LIVE_SPANNED != 0 {
                            spanned.remove(&index);
                            if spanned.is_empty() { live_views &= !LIVE_SPANNED; }
                        }
                        if live_views & LIVE_UNMAPPED != 0 {
                            unmapped.remove(&index);
                            if unmapped.is_empty() { live_views &= !LIVE_UNMAPPED; }
                        }
                        if live_views & LIVE_OWN != 0 {
                            own.of.remove(&index);
                            if own.of.is_empty() { live_views &= !LIVE_OWN; }
                        }
                        if live_views & LIVE_UAVS != 0 {
                            uavs.remove(&index);
                            if uavs.is_empty() { live_views &= !LIVE_UAVS; }
                        }
                        if live_views & LIVE_SRVS != 0 {
                            srvs.remove(&index);
                            if srvs.is_empty() { live_views &= !LIVE_SRVS; }
                        }
                        if live_views & LIVE_DEPTH != 0 {
                            depth.remove(&index);
                            if depth.is_empty() { live_views &= !LIVE_DEPTH; }
                        }
                    }
                    tables(index, kind);
                    if let Some(sig) = buffer.sig {
                        title.insert(index, (addr, u64::from(size), Some(sig)));
                    } else if !title.is_empty() {
                        title.remove(&index);
                    }
                    // Raw backend writes only touch the backend heap.
                    if let Some(words) = buffer.words {
                        writer.write_buffer_words(index, &buffer.buf, words, size);
                    } else {
                        writer.write_buffer(index, &buffer.buf, buffer.ptr, size);
                    }
                    if clean {
                        if typed.has_slot_metadata(index) {
                            typed.set(index, false, false);
                        }
                        if !images.of.is_empty() {
                            images.of.remove(&index);
                        }
                    }
                    if has_pending {
                        pending.remove(&index);
                        has_pending = !pending.is_empty();
                    }
                    self.count_quick(record, None, constant);
                }
                Quick::Nothing { kind: reason, .. }
                    if record[..4] != baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes()
                        || !(self.cache_mirrors && self.mirror_cache.borrow().contains_key(&record)) =>
                {
                    let previous = mirrored.remove(&index);
                    let prev_pending = if record != [0; 12]
                        && super::is_freelist_slot(&record, heap.count)
                    {
                        let old = pending.remove(&index);
                        has_pending = !pending.is_empty();
                        old
                    } else {
                        has_pending = true;
                        pending.insert(index, (record, memory, epoch))
                    };
                    if live_views != 0
                        && !previous.as_ref().is_some_and(|s| s.quick_buffer)
                        && take_slot_view_bit(&mut slot_views, index)
                    {
                        if live_views & LIVE_SPANNED != 0 {
                            spanned.remove(&index);
                            if spanned.is_empty() { live_views &= !LIVE_SPANNED; }
                        }
                        if live_views & LIVE_UNMAPPED != 0 {
                            unmapped.remove(&index);
                            if unmapped.is_empty() { live_views &= !LIVE_UNMAPPED; }
                        }
                        if live_views & LIVE_OWN != 0 {
                            own.of.remove(&index);
                            if own.of.is_empty() { live_views &= !LIVE_OWN; }
                        }
                        if live_views & LIVE_UAVS != 0 {
                            uavs.remove(&index);
                            if uavs.is_empty() { live_views &= !LIVE_UAVS; }
                        }
                        if live_views & LIVE_SRVS != 0 {
                            srvs.remove(&index);
                            if srvs.is_empty() { live_views &= !LIVE_SRVS; }
                        }
                        if live_views & LIVE_DEPTH != 0 {
                            depth.remove(&index);
                            if depth.is_empty() { live_views &= !LIVE_DEPTH; }
                        }
                    }
                    let zero_nothing = matches!(reason, Nothing::Empty | Nothing::Foreign);
                    let already_zeroed = previous.is_none()
                        && zero_nothing
                        && prev_pending.is_some_and(|(old_record, ..)| {
                            old_record[..4] != baremetal_backend::guest_descriptor::VIEW_TAG.to_le_bytes()
                        });
                    if !already_zeroed {
                        tables(index, kind);
                    }
                    self.count_quick(record, Some(reason), false);
                }
                _ => break,
            }
            processed += 1;
            if self.resources_epoch.get() != epoch {
                break;
            }
        }
        drop(writer);
        if local_entry_hits != 0 {
            self.entry_hits.set(self.entry_hits.get() + local_entry_hits);
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            if processed != 0 {
                frame_time::count(Metric::Mirrors, processed as u64);
            }
            if local_mirror_cached != 0 {
                frame_time::count(Metric::MirrorCached, local_mirror_cached);
            }
            if local_entry_hits != 0 {
                frame_time::count(Metric::EntryCacheHits, local_entry_hits);
            }
            if local_pool_last != 0 {
                frame_time::count(Metric::PoolLast, local_pool_last);
            }
        }
        processed
    }

    #[inline]
    fn quick_buffer(
        &self,
        record: [u8; 12],
        addr: u64,
        size: u32,
        pool: &PoolHits<B::Buffer>,
        pool_chunks: Option<&baremetal_core::fast_hash::HashMap<(usize, usize, usize), Rc<B::Buffer>>>,
        cache: Option<&EntryCache<B::Buffer>>,
        freed_views: u64,
    ) -> Option<Buffer<B::Buffer>> {
        if self.entry_mode.get() == EntryMode::Verify
            || self.quick_buffer_cleanup == PrepMode::Verify
        {
            return None;
        }
        let generation = self.memory.generation();
        if generation != self.release_generation.get() {
            return None;
        }
        if cache.is_some_and(|c| {
            c.generation != generation
                || c.freed_views != freed_views
                || c.map.len() >= ENTRY_CACHE_LIMIT
        }) {
            return None;
        }

        // When counting cache hits and pool searches, keep their original lookup order.
        #[cfg(target_os = "macos")]
        let mapping_first = cache.is_none() || !self.trace_mirrors;
        #[cfg(not(target_os = "macos"))]
        let mapping_first = true;
        if mapping_first && pool.generation == generation {
            let end = addr.checked_add(u64::from(size.max(1)))?;
            for (way, hit) in pool.hits.iter().enumerate() {
                let Some((mapping, buf, buf_start, buf_end, sig)) = hit else {
                    continue;
                };
                if !(mapping.at <= addr && end <= mapping.at.saturating_add(mapping.len)) {
                    continue;
                }
                let ptr_u = mapping.base + mapping.offset as usize + (addr - mapping.at) as usize;
                let need_end = ptr_u.saturating_add(size.max(1) as usize);
                let hit_buf = if ptr_u >= *buf_start && need_end <= *buf_end {
                    buf.clone()
                } else if let Some(chunks) = pool_chunks
                    && let Some(chunk_buf) = self.pool_chunks.lookup_cached(
                        chunks,
                        mapping.pool,
                        mapping.base,
                        mapping.pool_len as usize,
                        ptr_u,
                        size,
                    )
                {
                    chunk_buf
                } else {
                    continue;
                };
                // A buffer at an unaligned mapping edge can fit while its followed pages cross
                // the edge. Let the ordered resolver compute that signature.
                let sig = if !self.follow_pool_views || size == 0 {
                    None
                } else {
                    let (base, end) = Self::alias_range(addr, u64::from(size))?;
                    if base < mapping.at || end > mapping.at.saturating_add(mapping.len) {
                        return None;
                    }
                    *sig
                };
                let ptr = ptr_u as *const u8;
                let words = cache.and_then(|_| self.backend.buffer_words(&hit_buf, ptr, size));
                return Some(Buffer {
                    buf: hit_buf,
                    ptr,
                    sig,
                    words,
                    pool_way: Some(way),
                });
            }
        }

        let ticket = u64::from_ne_bytes(record[4..].try_into().expect("8 bytes"));
        let hit = cache?
            .map
            .get(&ticket)
            .filter(|h| h.addr == addr && h.size == size)?;
        Some(Buffer {
            buf: hit.buf.upgrade()?,
            ptr: hit.ptr,
            sig: hit.sig,
            words: Some(hit.words),
            pool_way: None,
        })
    }

    #[inline]
    fn quick_table_words(&self, index: usize, kind: Quick, views: &Views) -> TableWords {
        match kind {
            Quick::Buffer {
                words: Some(words), ..
            }
            | Quick::Nothing {
                words: Some(words), ..
            } => words,
            _ => {
                // Only undecoded views need the saved description. Read object metadata after
                // releasing the view-record lock, as in mirror_quick_with.
                let view = views
                    .binary_search_by_key(&index, |(i, _)| *i)
                    .ok()
                    .map(|i| &views[i].1);
                (self.address_words(view), self.stride_word(view))
            }
        }
    }

    pub(super) fn quick_stamp(
        &self,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        key: Option<usize>,
    ) -> MirrorStamp {
        MirrorStamp {
            record,
            memory,
            fixed_null: false,
            memory_independent: false,
            quick_buffer: true,
            direct_pool: false,
            resources: key.map(|key| (key, self.resource_version(key))),
            epoch: Cell::new(epoch),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Slot {
    backend: Option<[u64; 3]>,
    address: Option<[u32; 8]>,
    stride: Option<[u32; 2]>,
    stamp: Option<MirrorStamp>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    fn predict_quick(
        &self,
        heap: &NativeHeap<B>,
        (index, record, kind): Classified,
        views: &Views,
        (memory, epoch): (u64, u64),
    ) -> Option<(u64, Slot)> {
        let generation = self.memory.generation();
        let (backend, stamp) = match kind {
            Quick::Buffer {
                addr, size, key, ..
            } => {
                let cache =
                    (self.entry_mode.get() == EntryMode::On).then(|| self.entry_cache.borrow());
                let pool_chunks = self.pool_chunks.borrow_buffers();
                let b = self.quick_buffer(
                    record,
                    addr,
                    size,
                    &self.last_pool.borrow(),
                    pool_chunks.as_deref(),
                    cache.as_deref(),
                    crate::descriptor::freed_views(),
                )?;
                let words = b
                    .words
                    .or_else(|| self.backend.buffer_words(&b.buf, b.ptr, size));
                (words, Some(self.quick_stamp(record, memory, epoch, key)))
            }
            Quick::Nothing { .. }
                if !self.cache_mirrors || !self.mirror_cache.borrow().contains_key(&record) =>
            {
                (self.backend.argument_words(&heap.heap, index), None)
            }
            _ => return None,
        };
        let address = heap.addresses.borrow().is_some();
        let stride =
            heap.strides.borrow().is_some() && index < baremetal_shader::emit::HEAP_VIEWS as usize;
        let words = (address || stride).then(|| self.quick_table_words(index, kind, views));
        Some((
            generation,
            Slot {
                backend,
                address: words.filter(|_| address).map(|w| w.0),
                stride: words.filter(|_| stride).map(|w| [w.1, 0]),
                stamp,
            },
        ))
    }

    fn compare_quick(&self, heap: &NativeHeap<B>, index: usize, expected: Slot) {
        let views = baremetal_shader::emit::HEAP_VIEWS as usize;
        let read = |pages: &Pages<B>, at: usize| {
            // SAFETY: the table allocates these slots, and the CPU stores them as aligned dwords.
            unsafe { pages.ptr().cast::<u32>().add(at).read_volatile() }
        };
        let actual = Slot {
            backend: expected
                .backend
                .and_then(|_| self.backend.argument_words(&heap.heap, index)),
            address: heap
                .addresses
                .borrow()
                .as_ref()
                .map(|p| std::array::from_fn(|i| read(p, 8 * index + i))),
            stride: heap
                .strides
                .borrow()
                .as_ref()
                .filter(|_| index < views)
                .map(|p| [read(p, index), read(p, views + index)]),
            stamp: heap.mirrored.borrow().get(&index).cloned(),
        };
        if expected != actual {
            let differences = self.quick_run.differences.get() + 1;
            self.quick_run.differences.set(differences);
            if differences <= 64 {
                tracing::warn!(
                    differences,
                    heap = heap.start,
                    index,
                    ?expected,
                    ?actual,
                    "BAREMETAL_QUICK_RUN: descriptor mirror differs"
                );
            }
        }
    }
}

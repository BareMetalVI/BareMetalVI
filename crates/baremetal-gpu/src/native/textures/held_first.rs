//! `BAREMETAL_BAKE_HELD_FIRST`: what the scan of a submission's own lists found is kept, with a
//! hash of all it read, for those of the lists that have to wait ([`Title::submit_synced`] files
//! it). Without it the next submission reads each of them a second time to have those hashes
//! ([`Title::scan_held_in`]).
use super::*;
use crate::native::ab;
use crate::native::host::{NativeHost, read_volatile_16};
use std::sync::OnceLock;

/// The mode for the next submission. It needs the cache of `BAREMETAL_BAKE_HELD_ONCE`, and the
/// hash that the fast scan takes of a buffer while it reads it.
pub(in crate::native) fn mode() -> FastMode {
    static LAUNCH: OnceLock<FastMode> = OnceLock::new();
    let launch = *LAUNCH.get_or_init(|| FastMode::read(&baremetal_core::switches::BAKE_HELD_FIRST));
    let able = held_once().is_some() && HeldHashMode::from_switch() == HeldHashMode::Fast;
    if !able || !ab::Switch::BakeHeldFirst.enabled(launch != FastMode::Off) {
        FastMode::Off
    } else if launch == FastMode::Verify {
        FastMode::Verify
    } else {
        FastMode::On
    }
}

/// Entries of a table heap that a scan read: which, as sets of 64, and the sum of their hashes.
/// An entry read twice counts twice in both.
pub(in crate::native) struct Entries<B: PresentBackend + DescriptorBackend> {
    heap: Rc<NativeHeap<B>>,
    read: Vec<(u32, u64)>,
    sum: u64,
}

/// The hash of entry `at` by its first 16 bytes: its record, and the check word that stands for
/// the rest of a buffer's. The hashes of many are added up, so each has to be mixed well by
/// itself: the last steps are splitmix64's.
#[inline]
pub(super) fn entry_hash(at: usize, head: [u8; 16]) -> u64 {
    let head = u128::from_le_bytes(head);
    let h = fold(fold(at as u64, head as u64), (head >> 64) as u64);
    let h = (h ^ h >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let h = (h ^ h >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ h >> 31
}

/// The sum of the hashes that the entries `bits` of the 64 of `set` have now.
fn sum<B: PresentBackend + DescriptorBackend>(
    host: &NativeHost<B>,
    heap: &NativeHeap<B>,
    set: usize,
    mut bits: u64,
) -> u64 {
    let readable = host.records_readable_heap(heap);
    let step = NativeHost::<B>::step_bytes(heap.kind);
    let mut sum = 0u64;
    while bits != 0 {
        let at = set * 64 + bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let handle = (heap.start + at as u64 * step) as *const u8;
        let head = if readable {
            // SAFETY: the heap's whole range is readable, and `note` keeps `at` inside it.
            unsafe { read_volatile_16(handle) }
        } else {
            let mut head = [0; 16];
            crate::native::safe_read(handle, &mut head);
            head
        };
        sum = sum.wrapping_add(entry_hash(at, head));
    }
    sum
}

/// Files the entries `bits` of `set`, which `heap` has, with the `sum` of their hashes.
pub(super) fn add<B: PresentBackend + DescriptorBackend>(
    first: &mut Vec<Entries<B>>,
    heap: &Rc<NativeHeap<B>>,
    set: usize,
    bits: u64,
    sum: u64,
) {
    let known = first.iter().rposition(|e| Rc::ptr_eq(&e.heap, heap));
    let known = known.unwrap_or_else(|| {
        first.push(Entries {
            heap: heap.clone(),
            read: Vec::new(),
            sum: 0,
        });
        first.len() - 1
    });
    let entries = &mut first[known];
    entries.sum = entries.sum.wrapping_add(sum);
    match entries.read.last_mut() {
        Some((last, had)) if *last as usize == set && *had & bits == 0 => *had |= bits,
        _ => entries.read.push((set as u32, bits)),
    }
}

/// Notes what the entries `at..end` of `heap` hold, without those that `only` (a bit each, for
/// up to 64) leaves out.
pub(super) fn note<B: PresentBackend + DescriptorBackend>(
    host: &NativeHost<B>,
    first: &mut Vec<Entries<B>>,
    heap: &Rc<NativeHeap<B>>,
    at: usize,
    end: usize,
    only: Option<u64>,
) {
    let (mut from, end) = (at, end.min(heap.count));
    while from < end {
        let set = from >> 6;
        let to = end.min((set + 1) << 6);
        let all = u64::MAX >> (64 - (to - from));
        let bits = (all & only.map_or(u64::MAX, |m| m >> (from - at))) << (from & 63);
        add(first, heap, set, bits, sum(host, heap, set, bits));
        from = to;
    }
}

/// The heap of `first` that has its entry at `handle`, and which that is.
pub(super) fn entry_at<B: PresentBackend + DescriptorBackend>(
    first: &[Entries<B>],
    handle: u64,
) -> Option<(Rc<NativeHeap<B>>, usize)> {
    first.iter().rev().find_map(|Entries { heap, .. }| {
        let step = NativeHost::<B>::step_bytes(heap.kind);
        let at = (handle.checked_sub(heap.start)? / step) as usize;
        (at < heap.count).then(|| (heap.clone(), at))
    })
}

impl<B: PresentBackend + DescriptorBackend> Entries<B> {
    /// Whether all of them still hold the same.
    pub(super) fn unchanged(&self, host: &NativeHost<B>) -> bool {
        let count = self.read.iter().map(|r| u64::from(r.1.count_ones()));
        ft::count(Metric::HeldRevalRecordCount, count.sum());
        let now = self.read.iter().fold(0u64, |now, &(set, bits)| {
            now.wrapping_add(sum(host, &self.heap, set as usize, bits))
        });
        now == self.sum
    }
}

impl<B: PresentBackend + DescriptorBackend> HeapDrawScan<B> {
    /// From here on the scan notes what it reads, for [`Self::noted`].
    pub(in crate::native) fn note_reads(&mut self) {
        // A hit in it is not noted.
        self.raw_view_cache.clear();
        self.bufs = Some(Vec::new());
        self.deps = Some(HeldDeps {
            records: Vec::new(),
            words: Vec::new(),
            hash_mode: HeldHashMode::Fast,
            pool_gen: self.memory.generation(),
            first: Some(Vec::new()),
        });
    }

    /// What the scan has found and read since [`Self::note_reads`]; it goes on without notes.
    pub(in crate::native) fn noted(&mut self) -> Option<HeldScan<B>> {
        let (deps, bufs) = self.deps.take().zip(self.bufs.take())?;
        let parts = [
            (&self.draws, Work::Draws),
            (&self.dispatches, Work::Dispatches),
        ];
        let found = parts
            .iter()
            .flat_map(|(part, work)| part.heaps.iter().map(move |slot| (slot, *work)))
            .filter_map(|(s, work)| {
                Some((
                    s.heap.clone()?,
                    s.indices.clone(),
                    s.pipeline.clone(),
                    s.draws,
                    work,
                ))
            })
            .collect();
        Some(HeldScan {
            found,
            fp: 0,
            bufs,
            deps,
        })
    }

    /// `verify`: counts what the plain scan of the same lists found and this one did not. Where
    /// something it read has changed since, only as a race: the next check finds that change.
    pub(in crate::native) fn check_noted(&self, title: &Title<B>, plain: &Self) {
        let missed =
            named_offlock::missed(&self.found_sorted_by_work(), &plain.found_sorted_by_work())
                .count();
        let Some((deps, bufs)) = self
            .deps
            .as_ref()
            .zip(self.bufs.as_ref())
            .filter(|_| missed != 0)
        else {
            return;
        };
        let raced = !title.held_unchanged(
            bufs,
            deps,
            &mut HashMap::default(),
            &mut HashMap::default(),
            &mut Vec::new(),
            true,
            &mut MapCache::default(),
            &mut HashMap::default(),
        );
        ft::count(
            if raced {
                Metric::BakeHeldRace
            } else {
                Metric::BakeScanFastMismatch
            },
            1,
        );
        tracing::warn!(
            missed,
            raced,
            "BAREMETAL_BAKE_HELD_FIRST=verify: the scan that is kept missed what the plain one found"
        );
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// One scan of `lists`, of one submission, that notes what it reads. `scan` is scratch.
    pub(super) fn scan_together(
        &self,
        scan: &mut HeapDrawScan<B>,
        lists: &[&Rc<NativeList<B>>],
    ) -> HeldScan<B> {
        scan.clear_reuse_keep_caches();
        scan.note_reads();
        // The caller's scan opens the mirror scope when it absorbs this.
        scan.since = Some(std::time::Instant::now());
        for list in lists {
            scan.visit_native_list(self, list);
        }
        scan.noted().expect("noted from the start")
    }

    /// What the buffers of `kept` name that no longer hold what its scan read there. Nothing else
    /// is read because of what is in a buffer, so the rest of `kept` still stands.
    pub(super) fn changed_buffers(
        &self,
        kept: &HeldScan<B>,
        map_cache: &mut MapCache,
        buf: &mut Vec<u8>,
        mut hashed: Option<&mut HashMap<(u64, usize, bool), HeldHash>>,
    ) -> HeapFound<B> {
        let _timer = ft::Timer::new(Metric::HeldRevalBufs);
        let memory = self.host.memory();
        let mut bytes = 0;
        let mut changed = kept.bufs.iter().collect::<Vec<_>>();
        changed.retain(|b| {
            bytes += b.len as u64;
            let mapped = resolve_linear(&memory, map_cache, b.addr, b.len as u64);
            let now = if let Some((_, ptr)) = mapped {
                hash_ptr_fast(ptr, b.len)
            } else {
                let n = read_buffer(&memory, buf, b.addr, b.len, b.fallback);
                HeldHashMode::Fast.bytes(&buf[..n])
            };
            if let Some(hashed) = &mut hashed {
                hashed.insert((b.addr, b.len, b.fallback), now);
            }
            now.used != b.hash.used
        });
        ft::count(Metric::HeldRevalBytes, bytes);
        ft::count(Metric::BakeHeldChangedBufs, changed.len() as u64);
        if changed.is_empty() {
            return Vec::new();
        }
        let search = |(heap, _, name, _, work): &(Rc<NativeHeap<B>>, _, Rc<str>, _, _)| {
            let (mut indices, mut seen) = (Vec::new(), Vec::new());
            for b in &changed {
                let n = read_buffer(&memory, buf, b.addr, b.len, b.fallback);
                scan_slice_words(&buf[..n], heap.count, &mut indices, &mut seen);
            }
            (heap.clone(), indices, name.clone(), 0, *work)
        };
        kept.found.iter().map(search).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::named_offlock::{Prepared, Recording};
    use super::*;
    use crate::native::host::mirror_tests::Recording as Backend;
    use crate::native::list::{ComputePso, View as RootView};
    use crate::native::memory::{PoolInfo, PoolObserver};

    /// Two lists of one submission wait. What its scan found, under the lock or by the scan
    /// thread, stands for both until a heap slot or an index word it read changes. Then both are
    /// scanned again, once. A buffer that changes is searched alone.
    #[test]
    fn waiting_lists_are_scanned_again_only_once_something_read_for_them_changed() {
        let leak = |words: usize| Box::leak(vec![0u32; words].into_boxed_slice()).as_mut_ptr();
        for (early, change) in [false, true]
            .into_iter()
            .flat_map(|e| (0..4).map(move |c| (e, c)))
        {
            let memory = std::sync::Arc::new(PoolTable::default());
            let mut title = Title::new(Backend::default(), memory.clone());
            let (pool, va, index) = (leak(0x4000), 0x4_0000_0000, leak(1));
            let info = PoolInfo {
                id: 1,
                base: pool as usize,
                len: 0x1_0000,
                memory_entry: None,
            };
            memory.pool_created(&info);
            memory.mapped(va, 0x1_0000, &info, 0);
            let put = |at: *mut u32, value: u32| {
                // SAFETY: a word of one of the leaked buffers above.
                unsafe { at.write_volatile(value) }
            };
            // Root buffers of the two lists, one in the table, and an index word.
            put(pool, 3);
            put(pool.wrapping_add(0x2000 / 4), 9);
            put(pool.wrapping_add(0x4000 / 4), 7);
            put(index, 5);
            let heap = title
                .host
                .heap(HeapKind::Resource, leak(32 * 8) as u64, 32)
                .unwrap();
            crate::descriptor::record(heap.start, View::Constant(va as u64 + 0x4000, 256));
            crate::descriptor::record(heap.start + 32, View::Shader(12, None));
            title.host.register_buffer(12, index as u64, 4);
            memory.named_buffers.update(12, Some((index as u64, 4)));
            let list = |root: u64| {
                let mut list = NativeList::default();
                list.set_heaps(Some(&heap), None);
                list.set_compute_pipeline(&Rc::new(ComputePso {
                    pso: (),
                    threads: [1; 3],
                    binding: Some(Binding {
                        heap: true,
                        views: vec![(0, RootView::Cbv)],
                        texture_indices: vec![StageTextureIndex {
                            table: 1,
                            entry: 1,
                            constants: 2,
                            dword: 0,
                            mask: u32::MAX,
                            byte_offset: 0,
                            base_view: None,
                            stride: 0,
                            wide: false,
                        }],
                        ..Binding::default()
                    }),
                }));
                list.set_compute_root_view(0, root);
                list.set_compute_root_table(1, &heap, 0);
                list.set_compute_root_constants(2, &[0]);
                list.dispatch(1, 1, 1).unwrap();
                list
            };
            let lists = [list(va as u64), list(va as u64 + 0x2000)];

            let [mut plain, mut scan] =
                [(); 2].map(|_| HeapDrawScan::new_fast(memory.clone(), true));
            scan.note_reads();
            for list in &lists {
                plain.visit_native_list(&title, list);
                scan.visit_native_list(&title, list);
            }
            assert_eq!(scan.found_sorted_by_work(), plain.found_sorted_by_work());
            let mut first = scan.noted().unwrap();
            assert!(scan.noted().is_none());
            // What another scan read has no notes here.
            scan.note_reads();
            scan.absorb(&title, &Vec::new());
            assert!(scan.noted().is_none());
            if early {
                let read = Prepared::scan(&memory, true, false, |visit| {
                    for cmd in lists.iter().flat_map(|l| &l.cmds) {
                        Recording::record(cmd, visit);
                    }
                });
                first = read.unwrap().keep(&title, first.found).unwrap();
            }
            let first = Rc::new(first);
            title.held_first = Some(first.clone());
            title.wait_queue(1, 10, 0, 1);
            title.submit_synced(1, lists.map(|l| (l, vec![])).into());
            assert!(title.held_first.is_none());

            let mut held = || {
                let mut scan = HeapDrawScan::new_fast(memory.clone(), true);
                title.scan_held_in(&mut scan, Some(false), None, HeldHashMode::Fast);
                let mut kept = title.held_scanned.values().map(|e| e.2.clone());
                let one = kept.next().unwrap();
                assert!(kept.all(|scan| Rc::ptr_eq(&scan, &one)), "both share it");
                (scan.found().0, one)
            };
            let (found, kept) = held();
            assert_eq!(found, [0, 3, 5, 7, 9]);
            assert!(Rc::ptr_eq(&kept, &first), "not scanned again");
            let (now, stands) = match change {
                0 => {
                    put(pool.wrapping_add(0x2ffc / 4), 11);
                    (vec![0, 3, 5, 7, 9, 11], true)
                }
                1 => {
                    put(pool.wrapping_add(0x4000 / 4), 13);
                    (vec![0, 3, 5, 7, 9, 13], true)
                }
                2 => {
                    put(index, 6);
                    (vec![0, 3, 6, 7, 9], false)
                }
                _ => {
                    crate::descriptor::record(heap.start, View::Constant(va as u64 + 0x5000, 256));
                    (vec![0, 3, 5, 9], false)
                }
            };
            let (found, again) = held();
            assert_eq!(found, now, "early {early}, change {change}");
            assert_eq!(Rc::ptr_eq(&again, &first), stands);
            let (found, kept) = held();
            assert_eq!(found, now);
            assert!(Rc::ptr_eq(&kept, &again), "kept in turn");
        }
    }
}

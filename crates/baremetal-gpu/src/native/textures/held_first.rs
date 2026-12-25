//! `BAREMETAL_BAKE_HELD_FIRST`: what the scan of a submission's own lists found is kept, with a
//! hash of all it read, for those of the lists that have to wait ([`Title::submit_synced`] files
//! it). Without it the next submission reads each of them a second time to have those hashes
//! ([`Title::scan_held_in`]).
use super::*;
use crate::native::ab;
use crate::native::host::{NativeHost, read_volatile_16};
use baremetal_backend::guest_descriptor::valid_slot;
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
#[derive(Default)]
pub(super) struct Read {
    sets: Vec<(u32, u64)>,
    sum: u64,
    /// How many of them count with their second half too ([`Self::slot`]).
    tails: u64,
}

/// Entry numbers from here on stand for the second 16 bytes of an entry, others for the first.
const TAILS: usize = 1 << 37;

pub(in crate::native) struct Entries<B: PresentBackend + DescriptorBackend> {
    heap: Rc<NativeHeap<B>>,
    read: Read,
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

/// The sum of the hashes that the entries `bits` of the 64 of `set` have now. `readable`: the
/// whole heap can be read in place.
fn sum<B: PresentBackend + DescriptorBackend>(
    heap: &NativeHeap<B>,
    readable: bool,
    set: usize,
    mut bits: u64,
) -> u64 {
    let step = NativeHost::<B>::step_bytes(heap.kind);
    let mut sum = 0u64;
    while bits != 0 {
        let at = set * 64 + bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let half = (at / TAILS) as u64 * 16;
        let handle = (heap.start + (at % TAILS) as u64 * step + half) as *const u8;
        let head = if readable {
            // SAFETY: the heap's whole range is readable, and `at`, which a scan read, inside it.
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

impl Read {
    /// Files entry `at` by the `head` that the scan goes by, never by another load of it. The title
    /// may empty a table just then and write the same views again: a note from before that would
    /// still hold afterwards, without the buffers that the scan did not see.
    #[inline]
    pub(super) fn entry(&mut self, at: usize, head: [u8; 16]) {
        self.sum = self.sum.wrapping_add(entry_hash(at, head));
        let (set, bit) = ((at >> 6) as u32, 1 << (at & 63));
        match self.sets.last_mut() {
            Some((last, had)) if *last == set && *had & bit == 0 => *had |= bit,
            _ => self.sets.push((set, bit)),
        }
    }

    /// [`Self::entry`] of a whole slot. A buffer's record that its check word does not fit is mostly
    /// an old one, left in the 16 bytes between a new table and the title's data behind it, which
    /// covers its second half. The scan goes by that half too, so it counts. The same goes for a
    /// slot that the title is just writing: the finished one differs from it.
    pub(super) fn slot(&mut self, at: usize, slot: &[u8; 32]) {
        self.entry(at, slot[..16].try_into().expect("16 bytes"));
        if is_direct_guest(slot[..12].try_into().expect("12 bytes")) && !valid_slot(slot) {
            self.entry(at + TAILS, slot[16..].try_into().expect("16 bytes"));
            self.tails += 1;
        }
    }

    /// Adds what another thread read of the same heap.
    pub(super) fn append(&mut self, mut other: Self) {
        self.sum = self.sum.wrapping_add(other.sum);
        self.sets.append(&mut other.sets);
        self.tails += other.tails;
    }
}

/// The notes that `first` has on `heap`.
pub(super) fn of<'a, B: PresentBackend + DescriptorBackend>(
    first: &'a mut Vec<Entries<B>>,
    heap: &Rc<NativeHeap<B>>,
) -> &'a mut Read {
    let known = first.iter().rposition(|e| Rc::ptr_eq(&e.heap, heap));
    let known = known.unwrap_or_else(|| {
        first.push(Entries {
            heap: heap.clone(),
            read: Read::default(),
        });
        first.len() - 1
    });
    &mut first[known].read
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
        let Read {
            sets,
            sum: was,
            tails,
        } = &self.read;
        let count = sets.iter().map(|r| u64::from(r.1.count_ones()));
        ft::count(Metric::HeldRevalRecordCount, count.sum());
        let readable = host.records_readable_heap(&self.heap);
        let now = sets.iter().fold(0u64, |now, &(set, bits)| {
            now.wrapping_add(sum(&self.heap, readable, set as usize, bits))
        });
        let same = now == *was;
        ft::count(Metric::BakeHeldTails, if same { *tails } else { 0 });
        same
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

impl<B: PresentBackend + DescriptorBackend> HeldScan<B> {
    /// [`Self::reads`], and whether all of it holds the same now.
    #[cfg(test)]
    pub(in crate::native) fn notes(&self, title: &Title<B>) -> (HashSet<(u64, usize)>, bool) {
        let same = title.held_unchanged_for_tests(&self.bufs, &self.deps);
        (self.reads(), same)
    }

    /// All that its notes cover, by address and length: table entries, index words, buffers. Not
    /// the second halves: one that the title puts data into later only takes a buffer away.
    fn reads(&self) -> HashSet<(u64, usize)> {
        let entries = self.deps.first.iter().flatten().flat_map(|e| {
            let step = NativeHost::<B>::step_bytes(e.heap.kind);
            let sets = e.read.sets.iter().flat_map(|&(set, bits)| {
                let some = (0..64).filter(move |k| bits >> k & 1 != 0);
                some.map(move |k| u64::from(set) * 64 + k)
            });
            let heads = sets.filter(|&at| at < TAILS as u64);
            heads.map(move |at| (e.heap.start + at * step, step as usize))
        });
        let words = self.deps.words.iter().map(|w| (w.0, 4));
        let bufs = self.bufs.iter().map(|b| (b.addr, b.len));
        entries.chain(words).chain(bufs).collect()
    }
}

/// `Title::held_scanned`.
type Cache<B> = HashMap<usize, (std::rc::Weak<NativeList<B>>, u64, Rc<HeldScan<B>>, u32)>;

/// Those of `held` whose result in `cache` is `scan`.
pub(super) fn sharing<'a, B: PresentBackend + DescriptorBackend>(
    held: &'a [Rc<NativeList<B>>],
    cache: &Cache<B>,
    scan: &Rc<HeldScan<B>>,
) -> Vec<&'a Rc<NativeList<B>>> {
    let result = |list: &Rc<_>| cache.get(&(Rc::as_ptr(list) as usize));
    let shares = |list: &&Rc<_>| result(list).is_some_and(|e| Rc::ptr_eq(&e.2, scan));
    held.iter().filter(shares).collect()
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// `verify`: scans `lists` again the way `kept` was made. How many textures that finds which
    /// neither `kept` nor `more`, its changed buffers, named, and whether what the title has
    /// written meanwhile explains them and all that was read without a note in `kept`.
    pub(super) fn check_kept(
        &self,
        scan: &mut HeapDrawScan<B>,
        lists: &[&Rc<NativeList<B>>],
        kept: &HeldScan<B>,
        more: &HeapFound<B>,
    ) -> Option<(u64, bool)> {
        let textures = |found: &HeapFound<B>| -> HashSet<(u64, usize)> {
            let of = found
                .iter()
                .flat_map(|f| f.1.iter().map(move |&i| (f.0.start, i)));
            of.collect()
        };
        let (mut known, noted) = (textures(&kept.found), kept.reads());
        known.extend(textures(more));
        let mut again = || {
            let now = self.scan_together(scan, lists);
            let (mut missed, mut unnoted) = (textures(&now.found), now.reads());
            missed.retain(|t| !known.contains(t));
            unnoted.retain(|r| !noted.contains(r));
            (missed, unnoted)
        };
        let (mut missed, mut unnoted) = again();
        if missed.is_empty() && unnoted.is_empty() {
            return None;
        }
        let (mut maps, mut buf) = (MapCache::default(), Vec::new());
        let same = self.held_unchanged(
            &[],
            &kept.deps,
            &mut HashMap::default(),
            &mut HashMap::default(),
            &mut buf,
            true,
            &mut maps,
            &mut HashMap::default(),
        );
        let later = textures(&self.changed_buffers(kept, &mut maps, &mut buf));
        // What was written and taken back before that look is gone in a third scan.
        let third = again();
        missed.retain(|t| !later.contains(t) && third.0.contains(t));
        unnoted.retain(|r| third.1.contains(r));
        let raced = !same || missed.is_empty() && unnoted.is_empty();
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if !raced && LOGGED.fetch_add(1, Relaxed) < 64 {
            tracing::warn!(
                textures = missed.len(),
                unnoted = unnoted.len(),
                read = ?unnoted.iter().take(6).collect::<Vec<_>>(),
                lists = lists.len(),
                "BAREMETAL_BAKE_HELD_FIRST=verify: a kept scan lacks textures or notes"
            );
        }
        Some((missed.len() as u64, raced))
    }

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
    ///
    /// `verify` reports a note that was left out, before and after what it is about changes. With
    /// that note, the change is only a race.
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

            let held = |title: &mut Title<Backend>| {
                let mut scan = HeapDrawScan::new_fast(memory.clone(), true);
                title.scan_held_in(&mut scan, Some(false), None, HeldHashMode::Fast);
                let mut kept = title.held_scanned.values().map(|e| e.2.clone());
                let one = kept.next().unwrap();
                assert!(kept.all(|scan| Rc::ptr_eq(&scan, &one)), "both share it");
                (scan.found().0, one)
            };
            let (found, kept) = held(&mut title);
            assert_eq!(found, [0, 3, 5, 7, 9]);
            assert!(Rc::ptr_eq(&kept, &first), "not scanned again");

            let waiting: Vec<_> = title.held.segments().cloned().collect();
            let lists: Vec<_> = waiting.iter().collect();
            let mut scan = HeapDrawScan::new_fast(memory.clone(), true);
            let whole = title.scan_together(&mut scan, &lists);
            let mut lacks = title.scan_together(&mut scan, &lists);
            match change {
                0 => lacks.bufs.retain(|b| b.addr != va as u64 + 0x2000),
                1 => lacks.bufs.retain(|b| b.addr != va as u64 + 0x4000),
                2 => lacks.deps.words.clear(),
                _ => {
                    let read = &mut lacks.deps.first.as_mut().unwrap()[0].read;
                    read.sets.iter_mut().for_each(|set| set.1 &= !1);
                    read.sum = read.sum.wrapping_sub(sum(&heap, true, 0, 1));
                }
            }
            let check = |title: &Title<Backend>, scan: &mut _, kept| {
                title.check_kept(scan, &lists, kept, &Vec::new())
            };
            assert_eq!(check(&title, &mut scan, &whole), None);
            assert_eq!(check(&title, &mut scan, &lacks), Some((0, false)));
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
                    put(pool.wrapping_add(0x5000 / 4), 15);
                    crate::descriptor::record(heap.start, View::Constant(va as u64 + 0x5000, 256));
                    (vec![0, 3, 5, 9, 15], false)
                }
            };
            let raced = check(&title, &mut scan, &whole);
            assert!(raced.is_some_and(|(_, raced)| raced), "change {change}");
            assert_eq!(check(&title, &mut scan, &lacks), Some((1, false)));

            let (found, again) = held(&mut title);
            assert_eq!(found, now, "early {early}, change {change}");
            assert_eq!(Rc::ptr_eq(&again, &first), stands);
            let (found, kept) = held(&mut title);
            assert_eq!(found, now);
            assert!(Rc::ptr_eq(&kept, &again), "kept in turn");
        }
    }
}

//! `BAREMETAL_BAKE_HELD_FIRST`: what the scan of a submission's own lists found is kept, with a
//! hash of all it read, for those of the lists that have to wait ([`Title::submit_synced`] files
//! it). Without it the next submission reads each of them a second time to have those hashes
//! ([`Title::scan_held_in`]).
use super::*;
use crate::native::ab;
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

impl<B: PresentBackend + DescriptorBackend> HeapDrawScan<B> {
    /// From here on the scan notes what it reads, for [`Self::noted`].
    pub(in crate::native) fn note_reads(&mut self) {
        self.bufs = Some(Vec::new());
        self.deps = Some(HeldDeps {
            records: Vec::new(),
            words: Vec::new(),
            hash_mode: HeldHashMode::Fast,
            pool_gen: self.memory.generation(),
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
            first: true,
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

#[cfg(test)]
mod tests {
    use super::named_offlock::{Prepared, Recording};
    use super::*;
    use crate::native::host::mirror_tests::Recording as Backend;
    use crate::native::list::{ComputePso, View as RootView};
    use crate::native::memory::{PoolInfo, PoolObserver};

    /// Two lists of one submission wait. What its scan found, under the lock or by the scan
    /// thread, stands for both until a buffer, a heap slot or an index word it read changes.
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
            title.held_first = Some(Rc::new(first));
            title.wait_queue(1, 10, 0, 1);
            title.submit_synced(1, lists.map(|l| (l, vec![])).into());
            assert!(title.held_first.is_none());

            let mut held = || {
                let mut scan = HeapDrawScan::new_fast(memory.clone(), true);
                title.scan_held_in(&mut scan, Some(false), None, HeldHashMode::Fast);
                let own = title.held_scanned.values().filter(|e| e.2.first).count();
                (scan.found().0, own)
            };
            assert_eq!(held(), (vec![0, 3, 5, 7, 9], 2), "not scanned again");
            let now = match change {
                0 => {
                    put(pool.wrapping_add(0x2ffc / 4), 11);
                    vec![0, 3, 5, 7, 9, 11]
                }
                1 => {
                    put(pool.wrapping_add(0x4000 / 4), 13);
                    vec![0, 3, 5, 9, 13]
                }
                2 => {
                    put(index, 6);
                    vec![0, 3, 6, 7, 9]
                }
                _ => {
                    crate::descriptor::record(heap.start, View::Constant(va as u64 + 0x5000, 256));
                    vec![0, 3, 5, 9]
                }
            };
            assert_eq!(held(), (now.clone(), 0), "early {early}, change {change}");
            assert_eq!(held(), (now, 0));
        }
    }
}

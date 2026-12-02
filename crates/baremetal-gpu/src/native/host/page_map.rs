//! Publishes a page table for the pool table snapshot that a submission reads.

use super::*;

impl<B: DescriptorBackend> NativeHost<B> {
    /// The page table for this heap's view indices and the current pool generation.
    pub(in crate::native) fn memory_table(
        &self,
        heap: &NativeHeap<B>,
    ) -> Result<Rc<Pages<B>>, String> {
        self.memory_table_with_incremental(
            heap,
            baremetal_core::switches::PAGE_MAP_INCREMENTAL.on(),
        )
    }

    pub(super) fn memory_table_with_incremental(
        &self,
        heap: &NativeHeap<B>,
        incremental: bool,
    ) -> Result<Rc<Pages<B>>, String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for title memory views",
                heap.count
            ));
        }
        let mut cached = heap.table.borrow_mut();
        if let Some(table) = &*cached
            && table.generation == self.memory.generation()
            && table.image.is_some() == incremental
        {
            return Ok(table.pages.clone());
        }
        #[cfg(target_os = "macos")]
        let _timer =
            baremetal_metal::frame_time::Timer::new(baremetal_metal::frame_time::Metric::PageMap);
        #[cfg(target_os = "macos")]
        let _memory_table = Timer::counted(Metric::MemoryTable, Metric::MemoryTables);
        let first = heap.count as u32;
        let pairs = &mut self.contract.borrow_mut().pairs;
        let table = if incremental {
            let delta = cached
                .as_ref()
                .and_then(|t| Some((t.generation, t.image.as_ref()?)))
                .filter(|(_, image)| image.pair_epoch == pairs.epoch)
                .and_then(|(generation, image)| {
                    let (generation, changes) = self.memory.page_changes_since(generation)?;
                    Some((generation, changes, image))
                });
            let (generation, image) = match delta {
                Some((generation, changes, _)) if changes.is_empty() => {
                    let table = cached.as_mut().expect("delta has a cached image");
                    table.generation = generation;
                    return Ok(table.pages.clone());
                }
                Some((generation, changes, previous)) => {
                    let mut image = previous.clone();
                    image.update(&changes, pairs, first);
                    (generation, image)
                }
                None => {
                    let (generation, maps) = self.memory.page_mappings();
                    (generation, addr::PageImage::build(&maps, pairs, first))
                }
            };
            let pages = Rc::new(image.upload(&self.backend, first)?);
            addr::CachedPageTable {
                generation,
                pages,
                image: Some(image),
            }
        } else {
            let (generation, maps) = self.mapping_list();
            let words = addr::build(&maps, pairs, first);
            let pages = Rc::new(Pages::new(&self.backend, words.len() * 4)?);
            pages.write(&words);
            addr::CachedPageTable {
                generation,
                pages,
                image: None,
            }
        };
        let pages = table.pages.clone();
        // Existing submissions retain the Pages buffer they bound and its existing pool leases.
        *cached = Some(table);
        Ok(pages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use crate::native::vertex_tests::Capture;

    const PAGE: usize = addr::PAGE as usize;
    const REGION: usize = 1 << 28;

    fn pool(id: usize) -> PoolInfo {
        PoolInfo {
            id,
            base: id * addr::CHUNK as usize * 2,
            len: addr::CHUNK as usize + 4 * PAGE,
            memory_entry: None,
        }
    }

    struct Compare {
        full: NativeHost<Capture>,
        delta: NativeHost<Capture>,
        full_heap: Rc<NativeHeap<Capture>>,
        delta_heap: Rc<NativeHeap<Capture>>,
    }

    impl Compare {
        fn new() -> Self {
            let full = NativeHost::new(Capture::default());
            let delta = NativeHost::new(Capture::default());
            let full_heap = full.heap(HeapKind::Resource, 0x1000, 13).unwrap();
            let delta_heap = delta.heap(HeapKind::Resource, 0x1000, 13).unwrap();
            Self {
                full,
                delta,
                full_heap,
                delta_heap,
            }
        }

        fn apply(&self, edit: impl Fn(&PoolTable)) {
            for host in [&self.full, &self.delta] {
                edit(&host.memory());
            }
        }

        fn check(&self) -> Rc<Pages<Capture>> {
            let full = self
                .full
                .memory_table_with_incremental(&self.full_heap, false)
                .unwrap();
            let delta = self
                .delta
                .memory_table_with_incremental(&self.delta_heap, true)
                .unwrap();
            assert_eq!(full.words().len(), delta.words().len());
            assert!(full.words() == delta.words(), "GPU page-table words differ");
            assert_eq!(
                self.full.contract.borrow().pairs.keys,
                self.delta.contract.borrow().pairs.keys
            );
            assert_eq!(
                self.full.contract.borrow().pairs.epoch,
                self.delta.contract.borrow().pairs.epoch
            );
            self.full.write_pairs(&self.full_heap).unwrap();
            self.delta.write_pairs(&self.delta_heap).unwrap();
            // The null view belongs to each backend. Real descriptors must bind the same range.
            let writes = |host: &NativeHost<Capture>| {
                host.backend
                    .buffer_writes
                    .borrow()
                    .iter()
                    .copied()
                    .filter(|write| write.3 != 0)
                    .collect::<Vec<_>>()
            };
            assert_eq!(writes(&self.full), writes(&self.delta));
            assert!(
                self.delta.maps.borrow().is_none(),
                "the enabled path avoids the full mapping list"
            );
            delta
        }
    }

    #[test]
    fn incremental_page_map_matches_full_words_and_views() {
        let compare = Compare::new();
        let a = pool(1);
        let b = pool(2);
        let c = pool(3);
        let start = REGION * 4;
        let later = REGION * 8;
        let chunk = addr::CHUNK as usize;
        compare.apply(|memory| {
            memory.mapped(start, 4 * PAGE, &a, chunk - PAGE);
            memory.mapped(later, PAGE, &a, 0);
        });
        let first = compare.check();
        let first_words = first.words().to_vec();
        let image = || {
            let table = compare.delta_heap.table.borrow();
            table.as_ref().unwrap().image.as_ref().unwrap().clone()
        };
        let previous = image();

        // Overwrite a partial page in an existing run, then add a block before the old blocks.
        compare.apply(|memory| {
            memory.mapped(start + PAGE / 4, PAGE, &b, 0);
            memory.mapped(REGION, PAGE, &c, 0);
        });
        let edited = compare.check();
        assert!(!Rc::ptr_eq(&first, &edited));
        let current = image();
        assert!(current.shares_block_at(&previous, later as u64));
        assert!(!current.shares_block_at(&previous, start as u64));
        assert!(
            first.words() == first_words,
            "a published table changed after a remap"
        );
        assert_eq!(addr::lookup(edited.words(), start as u64), None);
        assert_eq!(addr::lookup(edited.words(), (start + PAGE) as u64), None);
        assert!(addr::lookup(edited.words(), (start + 2 * PAGE) as u64).is_some());

        compare.apply(|memory| {
            memory.unmapped(REGION, PAGE);
            memory.mapped(start, 2 * PAGE, &c, chunk);
            memory.mapped(later, PAGE, &c, PAGE);
        });
        let edited = compare.check();
        assert!(addr::lookup(edited.words(), start as u64).is_some());
        assert_eq!(addr::lookup(edited.words(), REGION as u64), None);

        // A generation with no changed pages keeps the same published buffer.
        compare.apply(|memory| memory.pool_created(&pool(4)));
        assert!(Rc::ptr_eq(&edited, &compare.check()));

        compare.apply(|memory| memory.pool_released(&a));
        for host in [&compare.full, &compare.delta] {
            host.forget_released();
        }
        let released = compare.check();
        assert_eq!(
            addr::lookup(released.words(), (start + 2 * PAGE) as u64),
            None
        );
    }

    #[test]
    fn incremental_page_map_recovers_after_history_gap() {
        let compare = Compare::new();
        let a = pool(1);
        let b = pool(2);
        compare.apply(|memory| memory.mapped(REGION, PAGE, &a, 0));
        let stale = compare.check();
        let generation = compare.delta.memory().generation();
        compare.apply(|memory| {
            memory.mapped(REGION, PAGE, &b, PAGE);
            for _ in 0..16_384 {
                memory.unmapped(REGION + PAGE, PAGE);
            }
        });
        assert!(
            compare
                .delta
                .memory()
                .page_changes_since(generation)
                .is_none()
        );
        let current = compare.check();
        assert_ne!(
            addr::lookup(stale.words(), REGION as u64),
            addr::lookup(current.words(), REGION as u64)
        );
    }

    #[test]
    fn incremental_page_map_rebuilds_when_released_pairs_make_room() {
        let compare = Compare::new();
        let last = REGION + (addr::PAIRS - 1) * PAGE;
        compare.apply(|memory| {
            for n in 0..addr::PAIRS {
                memory.mapped(REGION + n * PAGE, PAGE, &pool(n + 1), 0);
            }
        });
        assert_eq!(addr::lookup(compare.check().words(), last as u64), None);
        compare.apply(|memory| memory.pool_released(&pool(1)));
        for host in [&compare.full, &compare.delta] {
            host.forget_released();
        }
        let current = compare.check();
        assert_eq!(
            addr::lookup(current.words(), last as u64),
            Some((addr::pair_index(13, 1), 0))
        );
    }
}

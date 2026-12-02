//! Parallel raw argument writes. Only disjoint slot stripes go to workers.
//! Allocation ownership, residency, and Metal objects stay on the submit thread.
use super::*;

pub(super) const MIN_PARALLEL: usize = 4096;

impl Heap {
    pub fn argument_allocation(&self, index: usize) -> Option<usize> {
        self.entry_resource(index)
            .map(|resource| resource.as_ptr().cast::<()>() as usize)
    }

    pub fn argument_words(&self, index: usize) -> [u64; 3] {
        assert!(index < self.count);
        // SAFETY: the checked slot is live and the title excludes writes during use.
        unsafe {
            self.buf()
                .contents()
                .as_ptr()
                .cast::<[u64; 3]>()
                .add(index)
                .read_volatile()
        }
    }
}

impl Metal {
    pub fn buffer_allocation_identity(&self, buffer: &Buffer) -> usize {
        let allocation = ProtocolObject::<dyn MTLResource>::from_ref(&*buffer.buf);
        std::ptr::from_ref(allocation).cast::<()>() as usize
    }

    pub(super) fn bind_dense_buffer(
        &self,
        heap: &Heap,
        index: usize,
        allocation: &ProtocolObject<dyn MTLResource>,
        id: usize,
        mut dense: std::cell::RefMut<'_, crate::dense::Dense<Res, TextureObject>>,
    ) {
        // The dense table retains a pool once and counts each slot that names it.
        let mut made = false;
        let change = dense.set(
            index,
            Some(id),
            || {
                made = true;
                allocation.retain()
            },
            None,
        );
        heap.typed_views.set(dense.typed());
        let retired_views = dense.retired_views();
        let full = dense.retired() + retired_views > RETIRED_OBJECTS;
        drop(dense);
        heap.note_entry(index, false, change.added || change.retired);
        if heap.trace_mirrors && !made {
            frame_time::count(Metric::BufferRetained, 1);
        }
        if heap.set.is_some() {
            if change.added || change.retired {
                heap.dirty.set(true);
            }
            if retired_views > 0 {
                heap.views_dirty.set(true);
            }
            if (change.retired || retired_views > 0) && full {
                if heap.dirty.get() {
                    heap.commit_set(self);
                } else {
                    heap.flush_retired_views(self);
                }
            }
        }
    }

    pub(super) fn write_raw_batch(&self, heap: &Heap, entries: &[BufferEntry<Rc<Buffer>>]) {
        const MIN_PARALLEL: usize = 4096;
        static WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let workers = || *WORKERS
            .get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(6)));
        let twin = if heap.fast_buffers
            && heap.dense.is_some()
            && !entries.is_empty()
            && super::descriptor_twin::mode() == super::descriptor_twin::Mode::On
        {
            super::descriptor_twin::Twin::new(self, entries)
        } else {
            None
        };
        if !heap.fast_buffers
            || heap.dense.is_none()
            || (twin.is_none() && (entries.len() < MIN_PARALLEL || workers() == 1))
        {
            for e in entries {
                self.write_buffer(heap, e.index, &e.buffer, e.address, e.size);
            }
            return;
        }

        let workers = workers();
        assert_eq!(heap.kind, HeapKind::Resource);
        assert!(entries.windows(2).all(|w| w[0].index < w[1].index));
        assert!(entries.last().is_some_and(|e| e.index < heap.count));
        let dense = heap.dense.as_ref().expect("dense heap");
        let twin_encoder = twin.as_ref().map(super::descriptor_twin::Twin::encoder);
        let encode = |index, ordered| twin_encoder.as_ref().map_or(ordered, |twin| twin(index));
        let writes: Vec<_> = entries
            .iter()
            .map(|e| {
                let allocation = ProtocolObject::from_ref(&*e.buffer.buf);
                let id = self.buffer_allocation_identity(&e.buffer);
                let state = dense.borrow_mut();
                let same = state.is_raw(e.index, id);
                if !same {
                    self.bind_dense_buffer(heap, e.index, allocation, id, state);
                }
                let words = if twin.is_some() {
                    [0; 3]
                } else {
                    [self.gpu_address(&e.buffer, e.address), 0, u64::from(e.size)]
                };
                (e.index, words, same)
            })
            .collect();
        let base = heap.buf().contents().as_ptr().cast::<[u64; 3]>();
        let (written, same, null) = if writes.len() < MIN_PARALLEL || workers == 1 {
            Slots(base).write(&writes, 0, &encode)
        } else {
            std::thread::scope(|scope| {
                let len = writes.len().div_ceil(workers);
                let mut stripes = writes.chunks(len).enumerate();
                let mut tasks = Vec::new();
                for (stripe_index, stripe) in stripes.by_ref().take(workers - 1) {
                    let slots = Slots(base);
                    let encode = &encode;
                    tasks
                        .push(scope.spawn(move || slots.write(stripe, stripe_index * len, encode)));
                }
                let sum = stripes.next().map_or((0, 0, 0), |(index, stripe)| {
                    Slots(base).write(stripe, index * len, &encode)
                });
                tasks.into_iter().fold(sum, |(w, s, n), task| {
                    let (written, same, null) = task.join().expect("raw descriptor worker");
                    (w + written, s + same, n + null)
                })
            })
        };
        if twin.is_some() {
            frame_time::count(Metric::DescriptorTwinPublished, entries.len() as u64);
        }
        self.count(|c| c.entry_writes += written);
        if heap.trace_mirrors {
            frame_time::count(Metric::EntrySame, entries.len() as u64 - written);
            frame_time::count(Metric::BufferFast, same);
            frame_time::count(Metric::MirrorNull, null);
            frame_time::count(Metric::MirrorBuffer, written - null);
        }
    }
}

struct Slots(*mut [u64; 3]);

// SAFETY: write_raw_batch holds the backing allocation through the scoped join, checks bounds
// and assigns each slot to only one worker. The submit thread and title exclude external writes.
unsafe impl Send for Slots {}

impl Slots {
    fn write(
        self,
        stripe: &[(usize, [u64; 3], bool)],
        offset: usize,
        encode: &impl Fn(usize, [u64; 3]) -> [u64; 3],
    ) -> (u64, u64, u64) {
        let (mut written, mut same, mut null) = (0, 0, 0);
        for (row, &(index, ordered, same_allocation)) in stripe.iter().enumerate() {
            let words = encode(offset + row, ordered);
            // SAFETY: every index in this stripe is live and exclusive to this worker.
            let slot = unsafe { self.0.add(index) };
            same += u64::from(same_allocation);
            // SAFETY: the slot is aligned and valid for both reads and writes.
            if !same_allocation || unsafe { slot.read_volatile() } != words {
                // SAFETY: this worker owns the checked slot for the duration of the write.
                unsafe { slot.write_volatile(words) };
                written += 1;
                null += u64::from(words[2] == 0);
            }
        }
        (written, same, null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_raw_buffer_entries_match_single_writes_and_keep_their_allocations() {
        let metal = Metal::new().unwrap().with_heap_sets();
        let count = 4096;
        let batch = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let scalar = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let (first, first_at) = metal.host_buffer(4096).unwrap();
        let (second, second_at) = metal.host_buffer(4096).unwrap();
        let (first, second) = (Rc::new(first), Rc::new(second));

        for offset in [0, 16] {
            let entries: Vec<_> = (0..count)
                .map(|index| {
                    let (buffer, address) = if index % 2 == 0 {
                        (&first, first_at)
                    } else {
                        (&second, second_at)
                    };
                    BufferEntry {
                        index,
                        buffer: buffer.clone(),
                        address: address.wrapping_add(offset),
                        size: if index % 3 == 0 { 0 } else { 32 },
                    }
                })
                .collect();
            metal.write_buffer_batch(&batch, &entries);
            for e in entries {
                metal.write_buffer(&scalar, e.index, &e.buffer, e.address, e.size);
                assert_eq!(
                    batch.argument_words(e.index),
                    scalar.argument_words(e.index)
                );
            }
            assert_eq!(batch.allocation_counts(), scalar.allocation_counts());
            batch.commit_set(&metal);
            scalar.commit_set(&metal);
            assert_eq!(batch.committed(), scalar.committed());
        }
    }
}

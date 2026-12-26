//! How far a program may read from a root address on, where the pools are in pieces (`BAREMETAL_POOL_CHUNKS`).
//!
//! A root view has no length, but the title's buffer that holds its address has one. Vertex and mesh programs look each
//! access up in the page table, which shows only the pieces that work has named; compute programs read through a view
//! that ends with the piece. Named by its address alone, a buffer that goes on into another piece read as zeros there,
//! without a sign.

use super::super::interval_index::{IntervalIndex, SpatialHandle};
use super::super::memory::PoolTable;
use super::{CacheMap, DescriptorBackend, NativeHeap, NativeHost, addr};
#[cfg(target_os = "macos")]
use super::{Metric, frame_time};
use std::ops::Range;

/// A longer one is a heap, which says nothing about a single address.
const LONGEST: u64 = 256 << 20;

struct Buffer {
    place: SpatialHandle,
    range: Range<u64>,
    /// All its pieces are named.
    named: bool,
}

/// The title's buffers by object and by address, kept only where the pools are in pieces.
#[derive(Default)]
pub(super) struct RootBuffers {
    buffers: CacheMap<usize, Buffer>,
    by_address: IntervalIndex<usize>,
    /// The state of the pool table that [`Buffer::named`] goes by.
    generation: u64,
}

impl RootBuffers {
    /// Object `key` is a buffer at `place` (address, length), or none any more.
    pub(super) fn set(&mut self, key: usize, place: Option<(u64, u64)>) {
        if let Some(old) = self.buffers.remove(&key) {
            self.by_address.remove(old.place);
        }
        if let Some((start, len)) = place.filter(|p| p.1 <= LONGEST) {
            let range = start..start.saturating_add(len);
            let place = self.by_address.insert(range.start, range.end, key);
            self.buffers.insert(
                key,
                Buffer {
                    place,
                    range,
                    named: false,
                },
            );
        }
    }

    /// The buffer that holds address `a`; of several the one that goes on the farthest.
    fn holding(&mut self, a: u64) -> Option<&mut Buffer> {
        let (buffers, mut farthest) = (&mut self.buffers, None);
        self.by_address
            .for_each_overlapping(&[(a as usize, a as usize + 1)], |key| {
                farthest = farthest.max(Some((buffers[&key].range.end, key)));
            });
        let found = farthest.and_then(|(_, key)| buffers.get_mut(&key));
        #[cfg(target_os = "macos")]
        if found.is_none() {
            frame_time::count(Metric::RootUnknown, 1);
        }
        found
    }

    /// The parts of named buffers whose pages lie elsewhere since the last call, as (address, length). Only those: the
    /// table changes up to hundreds of times a picture, and a buffer may have thousands of pages.
    fn moved(&mut self, memory: &PoolTable) -> Vec<(u64, u64)> {
        let (now, mut moved) = (memory.generation(), Vec::new());
        if self.generation == now {
            return moved;
        }
        if let Some(changed) = memory.changed_since(self.generation) {
            for (from, to) in changed {
                self.by_address.for_each_overlapping(&[(from, to)], |key| {
                    let Buffer { range, named, .. } = &self.buffers[&key];
                    let from = range.start.max(from as u64);
                    if *named {
                        moved.push((from, range.end.min(to as u64) - from));
                    }
                });
            }
        } else {
            self.buffers.values_mut().for_each(|b| b.named = false);
        }
        self.generation = now;
        moved
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Names the pieces that a program may read from root address `a` on, for the page table.
    /// shortcut: the address alone if the title told of no such buffer; `root_unknown` counts those, and must stay 0.
    pub(super) fn name_root_data(&self, a: u64) {
        let mut roots = self.root_buffers.borrow_mut();
        self.note_guest_ranges(roots.moved(&self.memory).into_iter());
        let data = match roots.holding(a) {
            Some(b) if b.named => return,
            Some(b) => {
                b.named = true;
                b.range.clone()
            }
            None => a..a + 1,
        };
        drop(roots);
        self.note_guest_ranges(std::iter::once((a, 1)));
        let named = self.pool_chunks.table_generation(0);
        self.note_guest_ranges(std::iter::once((data.start, data.end - data.start)));
        #[cfg(target_os = "macos")]
        if self.pool_chunks.table_generation(0) != named {
            frame_time::count(Metric::RootAcross, 1);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = named;
    }

    /// The root view for `a` in mapping `m`, if the buffer that holds it goes on past the piece's view.
    /// shortcut: not for a buffer whose pages are scattered in the pool. A view of a whole pool does not show it either:
    /// past the first run the program reads other memory. `root_scattered` counts those.
    pub(in crate::native) fn long_root_view(
        &self,
        heap: &NativeHeap<B>,
        m: &addr::Mapping,
        a: u64,
    ) -> Option<(u32, u32)> {
        let data = self.root_buffers.borrow_mut().holding(a)?.range.clone();
        if self
            .memory
            .resolve(data.start, data.end - data.start)
            .is_none()
        {
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::RootScattered, 1);
            return None;
        }
        let (pairs, piece) = (
            &mut self.contract.borrow_mut().pairs,
            self.pool_chunks.chunk_bytes(),
        );
        let view = addr::long_root_view(m, pairs, heap.count as u32, a, &data, piece)?;
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::RootLong, 1);
        Some(view)
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror_tests::Recording;
    use super::super::{HeapKind, Prep, RootArgs};
    use super::*;
    use crate::native::list::{Binding, Root};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_shader::RootType;
    use baremetal_shader::emit::UserData;
    use std::rc::Rc;

    const PIECE: u64 = 8 << 20;
    const VA: u64 = 0x23_5000_0000;

    /// Four pieces of a pool at `VA`.
    fn world() -> (NativeHost<Recording>, Rc<NativeHeap<Recording>>, PoolInfo) {
        let mut h = NativeHost::new(Recording::default());
        h.pool_chunks.set_chunk_bytes_for_test(PIECE);
        let pool = PoolInfo {
            id: 88,
            base: 0x3000_0000,
            len: 4 * PIECE as usize,
            memory_entry: None,
        };
        h.memory.pool_created(&pool);
        h.memory.mapped(VA as usize, pool.len, &pool, 0);
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        (h, heap, pool)
    }

    /// Prepares a draw whose program looks root view `a` up, and says which of `at` it finds in the page table.
    fn found(
        h: &NativeHost<Recording>,
        heap: &Rc<NativeHeap<Recording>>,
        a: u64,
        at: &[u64],
    ) -> Vec<bool> {
        let word = |dword| UserData {
            index: dword,
            slot: 0,
            root: RootType::Descriptor,
            dword,
        };
        let b = Binding {
            dwords: 4,
            user_data: vec![word(0), word(1)],
            memory: true,
            ..Binding::default()
        };
        let mut p = Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: (0, 0),
            vertex: (0, 0),
            index: None,
            blit: (0, 0),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            untracked_resources: false,
            root_cbv_reads: (0, 0),
        };
        let root = [Some(Root::View(a))];
        h.translated_args(
            &root,
            &b,
            Some(heap),
            [1; 3],
            None,
            &mut p,
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .unwrap();
        let table = h.memory_table(heap).unwrap();
        // SAFETY: the buffer holds that many words, and nobody writes them meanwhile.
        let words =
            unsafe { std::slice::from_raw_parts(table.ptr().cast::<u32>(), table.byte_len() / 4) };
        at.iter()
            .map(|&at| addr::lookup(words, at).is_some())
            .collect()
    }

    /// The data of a mesh go on past the piece that its root address lies in, and later the title maps other pages there.
    #[test]
    fn a_root_address_names_all_of_its_buffer() {
        let (h, heap, pool) = world();
        let (a, end) = (VA + PIECE - 0x2_0000, VA + PIECE + 0x2_0000);
        h.register_buffer(7, a, end - a);
        let next = VA + 2 * PIECE;
        assert_eq!(
            found(&h, &heap, a + 0x100, &[a, end - 4, next]),
            [true, true, false]
        );
        h.memory.mapped(
            (end - 0x1_0000) as usize,
            0x1_0000,
            &pool,
            3 * PIECE as usize,
        );
        assert_eq!(
            found(&h, &heap, a + 0x100, &[a, end - 4, next]),
            [true, true, false]
        );
        // Another buffer at the same place, a longer one.
        h.register_buffer(7, a, 2 * PIECE);
        assert_eq!(found(&h, &heap, a + 0x100, &[a, end - 4, next]), [true; 3]);
    }

    /// The view that a compute program reads a root address through shows all of the buffer, too.
    #[test]
    fn a_root_view_shows_all_of_its_buffer() {
        let (h, heap, pool) = world();
        let shown = |a: u64, end: u64| {
            let (view, offset) = h.root_view(&heap, a);
            h.write_pairs(&heap).unwrap();
            let (ptr, size) = heap.heap.borrow()[&(view as usize)];
            assert_eq!(
                ptr + offset as usize,
                pool.base + (a - VA) as usize,
                "{a:#x}"
            );
            assert!(
                u64::from(offset) + (end - a) <= u64::from(size),
                "{a:#x} to {end:#x} in {size:#x} from {offset:#x} on"
            );
            view
        };
        let short = shown(VA + 0x100, VA + 0x200);
        let (a, end) = (VA + PIECE - 0x3_0000, VA + PIECE + 0x4_0000);
        h.register_buffer(7, a, end - a);
        let long = shown(a + 0x100, end);
        assert_eq!(
            shown(end - 0x100, end),
            long,
            "one view for the whole buffer"
        );
        h.register_buffer(8, VA + 0x100, 0x100);
        assert_eq!(
            shown(VA + 0x100, VA + 0x200),
            short,
            "in its piece as before"
        );
    }
}

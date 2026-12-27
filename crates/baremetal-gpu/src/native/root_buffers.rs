//! How far a program may read from a root address on, where the pools are in pieces (`BAREMETAL_POOL_CHUNKS`).
//!
//! A root view has no length, but the title's buffer that holds its address has one. Vertex and mesh programs look each
//! access up in the page table, which shows only the pieces that work has named; compute programs read through a view
//! that ends with the piece. Named by its address alone, a buffer that goes on into another piece read as zeros there,
//! without a sign.
//!
//! For its streamed meshes the title makes no buffer at all: it passes the address. Each lies in a stretch of mapped title
//! memory of its own with holes around it, and `BAREMETAL_ROOT_STRETCH` shows a program that stretch.

use super::super::interval_index::{IntervalIndex, SpatialHandle};
use super::super::memory::PoolTable;
use super::super::pool_marks::{ROOT, picture};
use super::{CacheMap, DescriptorBackend, NativeHeap, NativeHost, addr};
#[cfg(target_os = "macos")]
use super::{Metric, frame_time};
use std::collections::BTreeMap;
use std::ops::Range;

/// A longer one is a heap, which says nothing about a single address.
const LONGEST: u64 = 256 << 20;

/// With ROOT_STRETCH, an address in no buffer or short stretch shows this much of the pool,
/// as pieces of 8 MiB do. The 16 GB drives of 26 December have 5,000 such a picture.
const AROUND: u64 = 8 << 20;

struct Buffer {
    place: SpatialHandle,
    range: Range<u64>,
    /// All its pieces are named.
    named: bool,
    /// The picture its pages were last marked in, where they are counted ([`super::super::pool_marks`]).
    marked: u32,
}

/// Mapped title memory without a hole ([`PoolTable::stretch`]).
struct Stretch {
    end: u64,
    /// As in [`Buffer`].
    named: bool,
    marked: u32,
    /// The picture its pieces were last looked at in, for the trace.
    looked: u32,
}

/// The title's buffers by object and by address, kept only where the pools are in pieces.
#[derive(Default)]
pub(super) struct RootBuffers {
    buffers: CacheMap<usize, Buffer>,
    by_address: IntervalIndex<usize>,
    /// `BAREMETAL_ROOT_STRETCH`.
    pub(super) show_stretches: bool,
    /// Those that root addresses in no buffer lie in, by start, none longer than [`LONGEST`]. They do not overlap.
    stretches: BTreeMap<u64, Stretch>,
    /// The state of the pool table that [`Buffer::named`] and the stretches go by.
    generation: u64,
}

impl RootBuffers {
    pub(super) fn from_env() -> Self {
        Self {
            show_stretches: baremetal_core::switches::ROOT_STRETCH.on(),
            ..Self::default()
        }
    }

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
                    marked: 0,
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
        farthest.and_then(|(_, key)| buffers.get_mut(&key))
    }

    /// The stretch of title memory that holds `a`, if it is not longer than [`LONGEST`]: then it is a pool with many
    /// things in it, which says nothing about a single address.
    fn stretch(&mut self, memory: &PoolTable, a: u64) -> Option<(Range<u64>, &mut Stretch)> {
        let start = match self.stretches.range(..=a).next_back() {
            Some((&start, s)) if a < s.end => start,
            _ => {
                let Range { start, end } = memory.stretch(a, LONGEST)?;
                self.stretches.insert(
                    start,
                    Stretch {
                        end,
                        named: false,
                        marked: 0,
                        looked: 0,
                    },
                );
                start
            }
        };
        self.stretches.get_mut(&start).map(|s| (start..s.end, s))
    }

    /// Forgets the stretches that a change of `[from, to)` may have made shorter, longer or other memory.
    fn forget_stretches(&mut self, from: u64, to: u64) {
        while let Some((&start, _)) = self
            .stretches
            .range(..=to)
            .next_back()
            .filter(|(_, s)| s.end >= from)
        {
            self.stretches.remove(&start);
        }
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
                self.forget_stretches(from as u64, to as u64);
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
            self.stretches.clear();
        }
        self.generation = now;
        moved
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Names the pieces that a program may read from root address `a` on, for the page table.
    /// shortcut: if the title told of no such buffer, the piece it lies in, or [`AROUND`] it with `BAREMETAL_ROOT_STRETCH`
    /// where it lies in no stretch, so data over the border read as zeros; `root_unknown` counts those addresses.
    pub(super) fn name_root_data(&self, a: u64) {
        let mut roots = self.known_roots();
        let data = match roots.holding(a) {
            Some(b) if b.named && (self.pool_chunks.marks.is_none() || b.marked == picture()) => {
                return;
            }
            Some(b) => {
                (b.named, b.marked) = (true, picture());
                b.range.clone()
            }
            None => {
                if let Some((range, s)) = self.unknown_root(&mut roots, a) {
                    if s.named && (self.pool_chunks.marks.is_none() || s.marked == picture()) {
                        return;
                    }
                    (s.named, s.marked) = (true, picture());
                    range
                } else {
                    if let Some(m) = self.memory.mapping_at(a) {
                        self.pool_chunks.note_mapping_addr(&m, a);
                        if !roots.show_stretches {
                            return;
                        }
                        let around = (m.offset + (a - m.at)) & !(AROUND - 1);
                        self.named_as(ROOT, || {
                            self.pool_chunks.note_touched(
                                m.pool,
                                m.pool_len as usize,
                                around as usize,
                                AROUND as usize,
                            )
                        });
                    }
                    return;
                }
            }
        };
        drop(roots);
        self.note_guest_ranges(std::iter::once((a, 1)));
        let named = self.pool_chunks.table_generation(0);
        self.named_as(ROOT, || {
            self.note_guest_ranges(std::iter::once((data.start, data.end - data.start)))
        });
        #[cfg(target_os = "macos")]
        if self.pool_chunks.table_generation(0) != named {
            frame_time::count(Metric::RootAcross, 1);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = named;
    }

    /// The title's buffers, with the pieces of those named whose pages lie elsewhere by now named again.
    fn known_roots(&self) -> std::cell::RefMut<'_, RootBuffers> {
        let mut roots = self.root_buffers.borrow_mut();
        self.named_as(ROOT, || {
            self.note_guest_ranges(roots.moved(&self.memory).into_iter())
        });
        roots
    }

    /// Counts `a`, an address in no buffer that the title told of. Its stretch, with `BAREMETAL_ROOT_STRETCH`.
    fn unknown_root<'a>(
        &self,
        roots: &'a mut RootBuffers,
        a: u64,
    ) -> Option<(Range<u64>, &'a mut Stretch)> {
        let (show, marks) = (roots.show_stretches, &self.pool_chunks.marks);
        let mut found = if show || marks.is_some() {
            roots.stretch(&self.memory, a)
        } else {
            None
        };
        if let Some(marks) = marks {
            let unnamed = match &mut found {
                Some((range, s)) if s.looked != picture() => {
                    s.looked = picture();
                    self.pool_chunks.unnamed(
                        &self
                            .memory
                            .pool_ranges(range.start, range.end - range.start),
                    )
                }
                _ => Vec::new(),
            };
            let range = found.as_ref().map(|(range, _)| range);
            marks.unknown_root(
                self.memory.mapping_at(a).map_or(0, |m| m.pool),
                a,
                range,
                unnamed,
            );
        }
        let found = found.filter(|_| show);
        #[cfg(target_os = "macos")]
        frame_time::count(
            if found.is_some() {
                Metric::RootStretch
            } else {
                Metric::RootUnknown
            },
            1,
        );
        found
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
        let mut roots = self.root_buffers.borrow_mut();
        if roots.show_stretches {
            drop(roots);
            roots = self.known_roots();
        }
        let told = roots.holding(a).map(|b| b.range.clone());
        let show = roots.show_stretches;
        let known = told
            .clone()
            .or_else(|| self.unknown_root(&mut roots, a).map(|(range, _)| range));
        drop(roots);
        let whole = known.filter(|d| {
            let whole = self.memory.resolve(d.start, d.end - d.start).is_some();
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::RootScattered, u64::from(!whole));
            whole
        });
        let data = match whole {
            Some(data) => data,
            None if told.is_some() || !show => return None,
            None => {
                let start = a.checked_sub((m.offset + (a - m.at)) % AROUND)?;
                start..start + AROUND + addr::PAGE
            }
        };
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
        h.root_buffers.borrow_mut().show_stretches = false;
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

    /// The title passes the address of a streamed mesh and makes no buffer: 256 KiB of memory with holes around them, half
    /// in one piece of the pool and half in the next.
    fn streamed(
        show: bool,
    ) -> (
        NativeHost<Recording>,
        Rc<NativeHeap<Recording>>,
        PoolInfo,
        Range<u64>,
    ) {
        let (h, heap, pool) = world();
        h.root_buffers.borrow_mut().show_stretches = show;
        let mesh = VA + PIECE - 0x2_0000..VA + PIECE + 0x2_0000;
        h.memory
            .unmapped((mesh.start - 0x1_0000) as usize, 0x1_0000);
        h.memory.unmapped(mesh.end as usize, 0x1_0000);
        (h, heap, pool, mesh)
    }

    #[test]
    fn a_root_address_in_no_buffer_names_the_mapped_memory_around_it() {
        let (h, heap, _, mesh) = streamed(false);
        assert_eq!(
            found(&h, &heap, mesh.start + 0x100, &[mesh.start, mesh.end - 4]),
            [true, false],
            "today"
        );
        let (h, heap, pool, mesh) = streamed(true);
        let (a, half) = (mesh.start + 0x100, 0x2_0000);
        let at = [mesh.start, mesh.end - 4, mesh.end, VA + 2 * PIECE];
        assert_eq!(found(&h, &heap, a, &at), [true, true, false, false]);
        // Its second half goes, and comes back on other pages.
        h.memory.unmapped((VA + PIECE) as usize, half);
        assert_eq!(found(&h, &heap, a, &at), [true, false, false, false]);
        h.memory
            .mapped((VA + PIECE) as usize, half, &pool, 3 * PIECE as usize);
        assert_eq!(found(&h, &heap, a, &at), [true, true, false, false]);
        // It grows by a page of a piece that nobody has named.
        h.memory
            .mapped(mesh.end as usize, 0x1_0000, &pool, 2 * PIECE as usize);
        assert_eq!(found(&h, &heap, a, &at), [true, true, true, true]);
        // All of it goes.
        h.memory.unmapped(mesh.start as usize, 0x5_0000);
        assert_eq!(found(&h, &heap, a, &at), [false, false, false, true]);
    }

    #[test]
    fn a_root_view_in_no_buffer_shows_the_mapped_memory_around_it() {
        let (h, heap, pool, mesh) = streamed(true);
        let shown = |a: u64| {
            let (view, offset) = h.root_view(&heap, a);
            h.write_pairs(&heap).unwrap();
            let (ptr, size) = heap.heap.borrow()[&(view as usize)];
            assert_eq!(ptr + offset as usize, pool.base + (a - VA) as usize);
            u64::from(size - offset)
        };
        assert_eq!(shown(mesh.start + 0x100), mesh.end - mesh.start - 0x100);
        // Pages that do not follow each other in the pool: no view shows them, so the piece as before.
        h.memory
            .mapped((VA + PIECE) as usize, 0x2_0000, &pool, 3 * PIECE as usize);
        assert_eq!(shown(mesh.start + 0x100), 0x2_0000 + addr::PAGE - 0x100);
    }

    #[test]
    fn without_stretch_an_unknown_root_names_only_its_piece() {
        let (mut h, heap, _) = world();
        h.root_buffers.borrow_mut().show_stretches = false;
        let piece = 1 << 20;
        h.pool_chunks.set_chunk_bytes_for_test(piece);
        let a = VA + piece + 0x100;
        assert_eq!(
            found(&h, &heap, a, &[VA, a, VA + 2 * piece]),
            [false, true, false]
        );
        assert!(
            h.long_root_view(&heap, &h.memory.mapping_at(a).unwrap(), a)
                .is_none()
        );
    }

    /// With stretch on, even a mapping too long to be a buffer shows 8 MiB around the address.
    #[test]
    fn an_unknown_root_address_shows_as_much_whatever_the_size_of_the_pieces() {
        for piece in [8 << 20, 2 << 20, 1 << 20] {
            let (mut h, _, pool) = world();
            h.root_buffers.borrow_mut().show_stretches = true;
            for i in 1..=8 {
                h.memory
                    .mapped(VA as usize + i * pool.len, pool.len, &pool, 0);
            }
            h.pool_chunks.set_chunk_bytes_for_test(piece);
            h.contract.borrow_mut().pairs = addr::Pairs::with_limit(addr::pairs_for(piece));
            let heap = h.heap(HeapKind::Resource, 0x2000, 8).unwrap();
            let a = VA + AROUND + (5 << 20) + 0x100;
            let at = [
                VA + AROUND - 4,
                VA + AROUND,
                a,
                VA + 2 * AROUND - 4,
                VA + 2 * AROUND,
            ];
            assert_eq!(
                found(&h, &heap, a, &at),
                [false, true, true, true, false],
                "{piece:#x}"
            );
            let (view, offset) = h.root_view(&heap, a);
            h.write_pairs(&heap).unwrap();
            let (ptr, size) = heap.heap.borrow()[&(view as usize)];
            assert_eq!(
                (ptr, offset),
                (pool.base + AROUND as usize, 0x50_0100),
                "{piece:#x}"
            );
            assert_eq!(u64::from(size), AROUND + addr::PAGE, "{piece:#x}");
        }
    }
}

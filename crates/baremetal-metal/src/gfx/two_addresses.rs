//! `two_addresses` on the `frame time:` line: compute dispatches that use title memory through
//! another GPU address than the one it was last written through (#1237).
//!
//! Two no-copy buffers over the same pages are one memory at two GPU addresses, and the GPU's
//! cache goes by the address (`one_address.rs` in `baremetal-gpu`). With the title's pools in
//! pieces (`BAREMETAL_POOL_CHUNKS`) a range over the border of two pieces has a buffer of its
//! own, so its pages lie in that buffer and in the pieces. On an M4 (macOS 27.2), 65,536 words
//! stored through one buffer and loaded through another over the same pages were the old ones in
//! 40 of 40 runs behind a memory barrier, a new encoder, a new command buffer and a plain event,
//! and in none behind the wait for a shared event or a wait on the CPU.
//!
//! This only counts, and only while the frame line is written: each dispatch whose views are
//! known ranges of buffers (`HeapAccess::ranges`, root constant buffers, indirect arguments).
// shortcut: draws are not looked at, nor programs that reach memory through the page table or
// views the host cannot bound, and a wait for a shared event between the two uses is not seen:
// a count says the two addresses met, not that old bytes were read.

use crate::backend::{ComputeBackend, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;

/// The address each byte of title memory was last written through, as the GPU address its
/// first byte would have (GPU address minus place in memory): start, then (end, address).
#[derive(Default)]
pub(super) struct Latest(BTreeMap<u64, (u64, u64)>);

/// More ranges than this are forgotten: the count then starts again.
const MOST: usize = 1 << 16;

impl Latest {
    /// Whether some byte of `memory` was last written through another address than `gpu`
    /// (that of `memory`'s first byte).
    pub(super) fn another(&self, memory: &Range<u64>, gpu: u64) -> bool {
        let from = gpu.wrapping_sub(memory.start);
        let before = self
            .0
            .range(..memory.start)
            .next_back()
            .filter(|(_, v)| v.0 > memory.start);
        let inside = self.0.range(memory.start..memory.end);
        before
            .into_iter()
            .chain(inside)
            .any(|(_, &(_, written))| written != from)
    }

    /// `memory` is written through `gpu`.
    pub(super) fn write(&mut self, memory: &Range<u64>, gpu: u64) {
        if memory.is_empty() {
            return;
        }
        if self.0.len() > MOST {
            self.0.clear();
        }
        // What overlaps is cut to what lies outside.
        let first = self
            .0
            .range(..memory.start)
            .next_back()
            .filter(|(_, v)| v.0 > memory.start)
            .map(|(s, _)| *s);
        let cut: Vec<u64> = first
            .into_iter()
            .chain(self.0.range(memory.start..memory.end).map(|(s, _)| *s))
            .collect();
        for start in cut {
            let (end, from) = self.0.remove(&start).unwrap_or_default();
            if start < memory.start {
                self.0.insert(start, (memory.start, from));
            }
            if end > memory.end {
                self.0.insert(memory.end, (end, from));
            }
        }
        self.0
            .insert(memory.start, (memory.end, gpu.wrapping_sub(memory.start)));
    }

    /// One dispatch's uses, reads before writes: whether any met another address.
    pub(super) fn dispatch(&mut self, uses: &[(Range<u64>, u64, bool)]) -> bool {
        let met = uses
            .iter()
            .any(|(memory, gpu, _)| self.another(memory, *gpu));
        for (memory, gpu, _) in uses.iter().filter(|u| u.2) {
            self.write(memory, *gpu);
        }
        met
    }
}

thread_local! {
    /// Of the thread that plans compute passes.
    static LATEST: RefCell<Latest> = RefCell::default();
}

/// The uses of `d` that are known ranges of title memory: (memory, GPU address, written).
fn uses(metal: &Metal, d: &Dispatch<'_, Metal>) -> Vec<(Range<u64>, u64, bool)> {
    let pools = &metal.compute_pool_ranges;
    let mut out = Vec::new();
    let access = d.heap_access;
    out.extend(
        access
            .root_cbv_reads
            .iter()
            .filter_map(|&(gpu, len)| Some((pools.resolve_clamped(gpu, len)?, gpu, false))),
    );
    if let Some(heap) = d.heaps.resource.filter(|_| d.pipeline.2) {
        for range in access
            .ranges
            .iter()
            .filter(|r| r.start <= r.end && r.end <= heap.count)
        {
            for index in range.start..range.end {
                let Some([gpu, 0, size]) = heap.effective_argument_words(index) else {
                    continue;
                };
                out.extend(
                    pools
                        .resolve(gpu, size)
                        .map(|memory| (memory, gpu, range.writes)),
                );
            }
        }
    }
    let records = d
        .indirect
        .map(|(b, at)| (b, at, 12))
        .into_iter()
        .chain(d.count.map(|(b, at, _)| (b, at, 4)));
    out.extend(records.filter_map(|(buffer, at, len)| {
        let gpu = metal.gpu_address(buffer, at);
        Some((pools.resolve(gpu, len)?, gpu, false))
    }));
    out
}

/// Counts the dispatches of a compute pass that met another address.
pub(super) fn count<T>(metal: &Metal, active: &[(&Dispatch<'_, Metal>, T)]) {
    if !frame_time::enabled() {
        return;
    }
    let met = LATEST.with_borrow_mut(|latest| {
        active
            .iter()
            .filter(|(d, _)| latest.dispatch(&uses(metal, d)))
            .count()
    });
    if met != 0 {
        frame_time::count(Metric::TwoAddresses, met as u64);
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    /// A piece at GPU address 0x1_0000 over memory 0x8000.., and a buffer over its border at
    /// 0x9_0000 over memory 0x8800..
    const PIECE: u64 = 0x1_0000 - 0x8000;
    const ACROSS: u64 = 0x9_0000 - 0x8800;

    #[test]
    fn a_read_through_the_address_of_the_last_write_is_no_meeting() {
        let mut latest = Latest::default();
        assert!(!latest.dispatch(&[(0x8900..0x8A00, 0x8900 + PIECE, true)]));
        assert!(!latest.dispatch(&[(0x8900..0x8A00, 0x8900 + PIECE, false)]));
        assert!(!latest.dispatch(&[(0x8980..0x8990, 0x8980 + PIECE, false)]));
        // Memory nothing wrote yet, through either.
        assert!(!latest.dispatch(&[(0x8A00..0x8B00, 0x8A00 + ACROSS, false)]));
    }

    #[test]
    fn a_read_through_another_buffer_over_the_same_pages_is_counted() {
        let mut latest = Latest::default();
        latest.dispatch(&[(0x8900..0x8A00, 0x8900 + PIECE, true)]);
        assert!(latest.dispatch(&[(0x8900..0x8A00, 0x8900 + ACROSS, false)]));
        // Any byte of it will do, at either end.
        assert!(latest.dispatch(&[(0x8800..0x8901, 0x8800 + ACROSS, false)]));
        assert!(latest.dispatch(&[(0x89FF..0x9000, 0x89FF + ACROSS, false)]));
        assert!(!latest.dispatch(&[(0x8800..0x8900, 0x8800 + ACROSS, false)]));
        assert!(!latest.dispatch(&[(0x8A00..0x9000, 0x8A00 + ACROSS, false)]));
    }

    #[test]
    fn a_later_write_makes_its_own_address_the_current_one() {
        let mut latest = Latest::default();
        latest.dispatch(&[(0x8900..0x8A00, 0x8900 + PIECE, true)]);
        // Written through the other one in the middle: counted once, as a write over old lines.
        assert!(latest.dispatch(&[(0x8940..0x8980, 0x8940 + ACROSS, true)]));
        assert!(!latest.dispatch(&[(0x8940..0x8980, 0x8940 + ACROSS, false)]));
        assert!(latest.dispatch(&[(0x8940..0x8980, 0x8940 + PIECE, false)]));
        // The rest is still the piece's.
        assert!(!latest.dispatch(&[(0x8900..0x8940, 0x8900 + PIECE, false)]));
        assert!(!latest.dispatch(&[(0x8980..0x8A00, 0x8980 + PIECE, false)]));
        assert!(latest.dispatch(&[(0x8980..0x8A00, 0x8980 + ACROSS, false)]));
        assert_eq!(latest.0.len(), 3);
    }

    #[test]
    fn a_dispatch_reads_before_it_writes() {
        let mut latest = Latest::default();
        latest.dispatch(&[(0x8900..0x8A00, 0x8900 + PIECE, true)]);
        // It reads through the other buffer what it also writes through the piece again.
        assert!(latest.dispatch(&[
            (0x8900..0x8A00, 0x8900 + PIECE, true),
            (0x8900..0x8A00, 0x8900 + ACROSS, false)
        ]));
    }

    /// Two no-copy buffers over the same pages, through the host's own submissions: words stored
    /// through one and loaded through it are the new ones; loaded through the other in the same
    /// submission they are counted as a meeting, and how many are old is printed, not asked for
    /// (40 of 40 runs on an M4, but that is the GPU's to decide). After a wait on the CPU the
    /// other buffer shows the new ones too.
    #[test]
    fn words_stored_through_one_buffer_and_loaded_through_another_are_a_meeting() {
        use crate::backend::{BarrierBefore, HeapAccess, HeapRange, Heaps};
        use crate::metal::Pipeline;
        use crate::resources::{GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        const WORDS: usize = 65536;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Entry { ulong gpu; ulong tex; ulong meta; };
            kernel void store(device const Entry *heap [[buffer(0)]], constant uint &seed [[buffer(2)]],
                              uint at [[thread_position_in_grid]]) {
                ((device uint *)heap[0].gpu)[at] = seed + at;
            }
            kernel void load_same(device const Entry *heap [[buffer(0)]], uint at [[thread_position_in_grid]]) {
                ((device uint *)heap[2].gpu)[at] = ((device const uint *)heap[0].gpu)[at];
            }
            kernel void load_other(device const Entry *heap [[buffer(0)]], uint at [[thread_position_in_grid]]) {
                ((device uint *)heap[2].gpu)[at] = ((device const uint *)heap[1].gpu)[at];
            }
        "#;
        let library = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .unwrap();
        let pipeline = |function: &str| {
            let function = library
                .newFunctionWithName(&NSString::from_str(function))
                .unwrap();
            Pipeline(
                metal
                    .dev
                    .newComputePipelineStateWithFunction_error(&function)
                    .unwrap(),
                None,
                true,
            )
        };
        let (store, load_same, load_other) = (
            pipeline("store"),
            pipeline("load_same"),
            pipeline("load_other"),
        );
        let pages = crate::mem::Region::new(WORDS * 4, None).unwrap();
        let one = metal.wrap_title_memory(pages.ptr, pages.len).unwrap();
        let other = metal.wrap_title_memory(pages.ptr, pages.len).unwrap();
        assert_ne!(
            metal.gpu_address(&one, pages.ptr),
            metal.gpu_address(&other, pages.ptr)
        );
        let (out, out_at) = metal.host_buffer(WORDS * 4).unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        metal.write_buffer(&heap, 0, &one, pages.ptr, (WORDS * 4) as u32);
        metal.write_buffer(&heap, 1, &other, pages.ptr, (WORDS * 4) as u32);
        metal.write_buffer(&heap, 2, &out, out_at, (WORDS * 4) as u32);
        let range = |start, writes| HeapRange {
            start,
            end: start + 1,
            writes,
            fragment: false,
            pool_pairs: false,
        };
        let (stores, loads_same, loads_other) = (
            [range(0, true)],
            [range(0, false), range(2, true)],
            [range(1, false), range(2, true)],
        );
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let mut done = 0;
        // Stores `seed + index`, then loads with `load` in the same submission or after a wait: the old words loaded.
        let mut old = |load: &Pipeline, ranges: &[HeapRange], wait: bool, latest: &mut Latest| {
            let seed = (done as u32 + 1) << 20;
            let root = seed.to_le_bytes();
            let dispatch = |pipeline, ranges| Dispatch {
                pipeline,
                root: &root,
                resources: vec![&one, &other, &out].leak(),
                heaps: Heaps {
                    resource: Some(&heap),
                    sampler: None,
                },
                heap_access: HeapAccess {
                    all_stages: 0,
                    all_writes: false,
                    ranges,
                    ranges_complete: true,
                    buffer_only: true,
                    unbounded_buffers: false,
                    va_aliases: false,
                    ..HeapAccess::default()
                },
                root_heap_views: None,
                groups: [WORDS / 64, 1, 1],
                threads_per_group: [64, 1, 1],
                indirect: None,
                count: None,
                barrier_before: BarrierBefore::Title,
            };
            let (first, second) = ([dispatch(&store, &stores[..])], [dispatch(load, ranges)]);
            let met = [
                latest.dispatch(&uses(&metal, &first[0])),
                latest.dispatch(&uses(&metal, &second[0])),
            ];
            let mut submit = |passes: &[Pass<'_, Metal>]| {
                done += 1;
                metal
                    .submit_passes(
                        &queue,
                        &PassSubmission {
                            waits: &[],
                            passes,
                            signals: &[(&fence, done)],
                        },
                    )
                    .unwrap();
                assert!(metal.wait(&fence, done, 5000));
            };
            if wait {
                submit(&[Pass::Compute(&first)]);
                submit(&[Pass::Compute(&second)]);
            } else {
                submit(&[Pass::Compute(&first), Pass::Compute(&second)]);
            }
            // SAFETY: the GPU has finished with the shared buffer of `WORDS` words.
            let loaded = unsafe { std::slice::from_raw_parts(out_at.cast::<u32>(), WORDS) };
            (
                loaded
                    .iter()
                    .enumerate()
                    .filter(|&(i, &w)| w != seed + i as u32)
                    .count(),
                met,
            )
        };
        let mut latest = Latest::default();
        assert_eq!(
            old(&load_same, &loads_same, false, &mut latest),
            (0, [false, false]),
            "one buffer"
        );
        let (stale, met) = old(&load_other, &loads_other, false, &mut latest);
        assert_eq!(
            met,
            [false, true],
            "the load through the other buffer is counted"
        );
        println!(
            "loaded through the other buffer in the same submission: {stale} of {WORDS} words old"
        );
        let (stale, met) = old(&load_other, &loads_other, true, &mut latest);
        assert_eq!(
            (stale, met),
            (0, [false, true]),
            "after a wait on the CPU the other buffer has them"
        );
    }
}

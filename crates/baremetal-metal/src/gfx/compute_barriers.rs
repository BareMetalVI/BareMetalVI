use super::{EncoderHeap, EncoderHeaps, Metal, SealedHeaps};
use crate::backend::{Dispatch, HeapAccess};
use objc2_metal::MTLBuffer;

#[derive(Clone, Copy)]
struct ComputeBufferAccess {
    start: u64,
    end: u64,
    writes: bool,
}

impl ComputeBufferAccess {
    fn conflicts(self, other: Self) -> bool {
        (self.writes || other.writes) && self.start < other.end && other.start < self.end
    }
}

/// Raw and texture-buffer descriptors both store the buffer GPU address and its byte length.
/// Compare those ranges so that two heap entries for the same memory still order each other.
fn compute_buffer_accesses(
    heap: Option<EncoderHeap<'_>>,
    access: HeapAccess<'_>,
    out: &mut Vec<ComputeBufferAccess>,
) {
    let Some(heap) = heap else { return };
    let entries = heap.buffer().contents().as_ptr().cast::<[u64; 3]>();
    for range in access.ranges {
        for index in range.start..range.end.min(heap.count()) {
            // SAFETY: the entry lies in the heap. TITLE or the generation lease excludes writes.
            let [start, _, metadata] = unsafe { entries.add(index).read_volatile() };
            let size = u64::from(metadata as u32);
            if start != 0 && size != 0 {
                out.push(ComputeBufferAccess {
                    start,
                    end: start.saturating_add(size),
                    writes: range.writes,
                });
            }
        }
    }
}

/// A conflict starts a new compute wave. An explicit title barrier already
/// orders all earlier accesses, so only the new dispatch belongs to that wave.
fn order_compute_buffers(
    wave: &mut Vec<ComputeBufferAccess>,
    next: &[ComputeBufferAccess],
    barrier_before: bool,
) -> bool {
    let barrier = barrier_before
        || next
            .iter()
            .any(|access| wave.iter().any(|prior| access.conflicts(*prior)));
    if barrier {
        wave.clear();
    }
    wave.extend_from_slice(next);
    barrier
}

#[test]
fn compute_buffer_barriers_order_overlapping_reads_and_writes() {
    let clear = ComputeBufferAccess {
        start: 0x1000,
        end: 0x1400,
        writes: true,
    };
    let atomic_alias = ComputeBufferAccess {
        start: 0x1100,
        end: 0x1400,
        writes: true,
    };
    let adjacent = ComputeBufferAccess {
        start: 0x1400,
        end: 0x1800,
        writes: true,
    };
    let read = ComputeBufferAccess {
        writes: false,
        ..clear
    };
    let mut wave = Vec::new();
    assert!(!order_compute_buffers(&mut wave, &[clear], false));
    assert!(!order_compute_buffers(&mut wave, &[adjacent], false));
    assert!(order_compute_buffers(&mut wave, &[atomic_alias], false));
    assert!(order_compute_buffers(&mut wave, &[read], false));
    assert!(!order_compute_buffers(&mut wave, &[read], false));
    assert!(order_compute_buffers(&mut wave, &[], true));
    assert!(!order_compute_buffers(&mut wave, &[clear], false));
}

/// Drop empty dispatches while carrying their recorded barriers to the next active dispatch.
/// A barrier before the first dispatch has no earlier work to order in this encoder.
pub(super) fn plan<'a, 'work, const SEALED: bool>(
    dispatches: &'a [Dispatch<'work, Metal>],
    sealed: &'a [SealedHeaps],
    buffer_barriers: bool,
) -> Vec<(&'a Dispatch<'work, Metal>, EncoderHeaps<'a>, bool)>
where
    'work: 'a,
{
    let runs = |d: &Dispatch<'_, Metal>| d.indirect.is_some() || !d.groups.contains(&0);
    let mut active: Vec<(&Dispatch<'_, Metal>, EncoderHeaps<'_>, bool)> =
        Vec::with_capacity(dispatches.len());
    let mut carry_barrier = false;
    let mut wave_buffers: Vec<ComputeBufferAccess> = Vec::new();
    let mut dispatch_buffers = Vec::new();
    for (index, d) in dispatches.iter().enumerate() {
        carry_barrier |= d.barrier_before;
        if runs(d) {
            let heaps = EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, index);
            let mut barrier = carry_barrier;
            if buffer_barriers {
                dispatch_buffers.clear();
                compute_buffer_accesses(heaps.0[0], d.heap_access, &mut dispatch_buffers);
                barrier = order_compute_buffers(&mut wave_buffers, &dispatch_buffers, barrier);
            }
            carry_barrier = false;
            active.push((d, heaps, barrier && !active.is_empty()));
        }
    }
    active
}

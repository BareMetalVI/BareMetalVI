//! `BAREMETAL_FAST_ORDER`: a command buffer waits for the one before it on a plain event (#23).
//!
//! The host orders a queue's command buffers itself, through the queue's shared event. The kernel
//! holds a command buffer that waits for a shared event back until the event is raised, so the GPU
//! idles 80 to 170 us before each one (M5 Pro, macOS 27.2). The GPU waits for a plain `MTLEvent`
//! itself, in under 1 us, and signalling either costs nothing. But the CPU can raise only a shared
//! event, which a failed command buffer and a stop need. So the shared event stays as it is and has
//! a plain twin, which reaches the same values: each command buffer signals both ([`signal`]), and
//! where the CPU raises the shared one an empty command buffer raises the twin ([`raise_twins`]).
//! Either wait keeps the order, so an A/B phase may change between them at any command buffer.

use super::frame_time::{self, Metric};
use crate::encode_parallel::{SendObj, cb_failed};
use crate::metal::{Fence, Queue};
use objc2::Message;
use objc2::ffi::{
    OBJC_ASSOCIATION_RETAIN_NONATOMIC, objc_getAssociatedObject, objc_setAssociatedObject,
};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::*;
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Event = ProtocolObject<dyn MTLEvent>;
type SharedEvent = ProtocolObject<dyn MTLSharedEvent>;

/// Whether an A/B phase turned the setting off. It cannot turn it on: a twin is made with its event.
static OFF: AtomicBool = AtomicBool::new(false);

pub fn set_fast_order(on: Option<bool>) {
    OFF.store(on == Some(false), Relaxed);
}

/// Whether the run was started with the setting on.
pub fn fast_order_at_launch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::FAST_ORDER.value().trim() == "1")
}

/// An A/B phase's choice for `BAREMETAL_QUEUE_FENCE`: 0 the launch's, 1 off, 2 on.
static QUEUE_FENCE: AtomicU8 = AtomicU8::new(0);

pub fn set_queue_fence(on: Option<bool>) {
    QUEUE_FENCE.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

/// Whether the next command buffer orders its encoders with its queue's fence, not a new one.
pub(super) fn queue_fence() -> bool {
    match QUEUE_FENCE.load(Relaxed) {
        0 => baremetal_core::switch_on!(baremetal_core::switches::QUEUE_FENCE),
        live => live == 2,
    }
}

/// Where the empty command buffers that raise twins run. Made with the first twin, so a failure
/// needs nothing new from Metal. More slots than command buffers can be in flight: getting one
/// never blocks, even when the GPU runs nothing.
static RESCUE: OnceLock<SendObj<dyn MTLCommandQueue>> = OnceLock::new();

/// `event`, with its plain twin when the setting is on.
pub(crate) fn pair(
    dev: &ProtocolObject<dyn MTLDevice>,
    event: Retained<SharedEvent>,
) -> Retained<SharedEvent> {
    if fast_order_at_launch() {
        make_twin(dev, &event);
    }
    event
}

/// The address of `event`, and the key its twin is kept under.
fn slot(event: &SharedEvent) -> (*mut AnyObject, *const c_void) {
    static KEY: u8 = 0;
    (
        std::ptr::from_ref(event).cast_mut().cast(),
        (&raw const KEY).cast(),
    )
}

fn make_twin(dev: &ProtocolObject<dyn MTLDevice>, event: &SharedEvent) {
    if RESCUE.get().is_none()
        && let Some(queue) = dev.newCommandQueueWithMaxCommandBufferCount(4096)
    {
        let _ = RESCUE.set(SendObj(queue));
    }
    if RESCUE.get().is_some()
        && let Some(plain) = dev.newEvent()
    {
        let (object, key) = slot(event);
        let plain = Retained::as_ptr(&plain).cast_mut().cast();
        // SAFETY: two live objects. The first keeps the second from here on, for as long as it lives.
        unsafe { objc_setAssociatedObject(object, key, plain, OBJC_ASSOCIATION_RETAIN_NONATOMIC) };
    }
}

fn twin(event: &SharedEvent) -> Option<&Event> {
    RESCUE.get()?;
    let (object, key) = slot(event);
    // SAFETY: null, or what `make_twin` put there before `event` was shared, kept while it lives.
    unsafe {
        objc_getAssociatedObject(object, key)
            .cast::<Event>()
            .as_ref()
    }
}

/// Makes `cb` wait until `event`, a queue's order event or a split submission's, is raised to
/// `value`.
pub(super) fn wait(cb: &CommandBuffer, event: &SharedEvent, value: u64) {
    if let Some(plain) = twin(event)
        && !OFF.load(Relaxed)
    {
        frame_time::count(Metric::GpuWaitsOrderFast, 1);
        cb.encodeWaitForEvent_value(plain, value);
    } else {
        frame_time::count(Metric::GpuWaitsOrder, 1);
        cb.encodeWaitForEvent_value(ProtocolObject::from_ref(event), value);
    }
}

/// Makes `cb` raise `event` to `value`, and its twin.
pub(super) fn signal(cb: &CommandBuffer, event: &SharedEvent, value: u64) {
    if let Some(plain) = twin(event) {
        cb.encodeSignalEvent_value(plain, value);
    }
    cb.encodeSignalEvent_value(ProtocolObject::from_ref(event), value);
}

/// What a command buffer of `queue` waits for until the title fences in `waits` are at their values.
pub(super) fn fence_waits(
    queue: &Queue,
    waits: &[(&Fence, u64)],
) -> Vec<(Retained<SharedEvent>, u64)> {
    let queue = Retained::as_ptr(&queue.0).addr();
    let mut own = 0;
    let pending: Vec<_> = waits
        .iter()
        .filter_map(|(fence, value)| {
            let wait = fence.encode_wait(*value)?;
            own += u64::from(fence.3.load(Relaxed) == queue);
            Some(wait)
        })
        .collect();
    let n = pending.len() as u64;
    frame_time::count(Metric::GpuWaitsFence, n - own);
    frame_time::count(Metric::GpuWaitsFenceSameQueue, own);
    frame_time::count(Metric::GpuWaitsFenceReached, waits.len() as u64 - n);
    frame_time::count(Metric::GpuWaitsFenceCbs, u64::from(n > 0));
    pending
}

/// Raises the twins of shared events the CPU pays to these values. Always, also when the shared
/// event was there already: a failed command buffer's signals say nothing about each other.
pub(crate) fn raise_twins<'a>(events: impl IntoIterator<Item = (&'a SharedEvent, u64)>) {
    let twins: Vec<_> = events
        .into_iter()
        .filter_map(|(e, v)| Some((SendObj(twin(e)?.retain()), v)))
        .collect();
    if !twins.is_empty() {
        rescue(twins, 3);
    }
}

fn rescue(twins: Vec<(SendObj<dyn MTLEvent>, u64)>, tries: u32) {
    frame_time::count(Metric::GpuWaitRescues, 1);
    let Some(cb) = RESCUE.get().and_then(|queue| queue.0.commandBuffer()) else {
        tracing::error!("metal: no command buffer to raise plain events with");
        return;
    };
    for (plain, value) in &twins {
        cb.encodeSignalEvent_value(&plain.0, *value);
    }
    let twins = Cell::new(Some(twins));
    let done = block2::RcBlock::new(move |done: NonNull<CommandBuffer>| {
        // SAFETY: Metal passes the command buffer that completed.
        if cb_failed(unsafe { done.as_ref() })
            && let Some(twins) = twins.take()
        {
            // A GPU restart takes the command buffers in flight with it, this one too. Not raised
            // at all, Metal ends the waiting command buffers after 5 s and they pay for themselves.
            if tries > 1 {
                rescue(twins, tries - 1);
            } else {
                tracing::error!("metal: plain events could not be raised; their waiters time out");
            }
        }
    });
    // SAFETY: the block is retained by Metal until it has run.
    unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
    cb.commit();
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::mem::{Region, page_size};
    use std::time::Duration;

    /// The first command buffer waits for an event nobody signals: Metal fails it after 5 s and
    /// drops its work and its signals. The next one, waiting for it on the plain event, must run on
    /// the GPU all the same. Its copy shows that: had it failed too, the CPU would have paid its
    /// fence signal, but a copy is never replayed.
    #[test]
    fn a_failed_command_buffer_does_not_hold_the_next_one() {
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        // Kept: a failed assertion must not unmap what a command buffer in flight still writes.
        let region = std::mem::ManuallyDrop::new(Region::new(page_size(), None).unwrap());
        let buf = m.wrap_title_memory(region.ptr, region.len).unwrap();
        // SAFETY: inside the region; the GPU is idle.
        unsafe { std::ptr::write_bytes(region.ptr, 0x5A, 64) };
        let at = |o: usize| unsafe { region.ptr.add(o) as *const u8 };
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order event is in play
        make_twin(&m.dev, &q.2);
        assert!(twin(&q.2).is_some());
        let (never, fence) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        let fill = [Pass::Blit(vec![BlitOp::Fill {
            dst: (&buf, at(256)),
            len: 8,
            value: 7,
        }])];
        let copy = [Pass::Blit(vec![BlitOp::Copy {
            src: (&buf, at(0)),
            dst: (&buf, at(512)),
            len: 64,
        }])];
        let submit = |waits: &[(&Fence, u64)], passes: &[Pass<'_, Metal>], value| {
            let signals = [(&fence, value)];
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits,
                    passes,
                    signals: &signals,
                },
            )
            .unwrap();
        };
        submit(&[(&never, 1)], &fill, 1);
        // Each wait may last 5 s: committed together, both would run out before the first could
        // let the second go, on a shared event too.
        std::thread::sleep(Duration::from_secs(1));
        submit(&[], &copy, 2);
        assert!(
            m.wait(&fence, 2, 30_000),
            "the queue is stuck behind the failed command buffer"
        );
        // SAFETY: inside the region; the GPU is done with it.
        let bytes = |o: usize, len| unsafe { std::slice::from_raw_parts(at(o), len) };
        assert_eq!(
            bytes(256, 8),
            [7; 8],
            "the failed command buffer's fill is paid on the CPU"
        );
        assert_eq!(
            bytes(512, 64),
            [0x5A; 64],
            "the next command buffer failed with it"
        );
    }

    /// `BAREMETAL_QUEUE_FENCE`: one fence orders the encoders of every command buffer of the queue,
    /// also after the first has failed without raising it. Each copy takes what the copy before it
    /// wrote, in a buffer Metal does not track.
    #[test]
    fn one_fence_orders_the_encoders_of_every_command_buffer_of_a_queue() {
        const LEN: usize = 1 << 20;
        const BUFFERS: usize = 8;
        const PASSES: usize = 4;
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let q = m.create_queue().unwrap();
        q.1.set(true); // as with the pool's residency set: the order is the host's
        make_twin(&m.dev, &q.2);
        let (never, fence) = (m.create_fence(0).unwrap(), m.create_fence(0).unwrap());
        let mut buf = m.host_buffer(1).unwrap().0;
        let options =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        buf.len = LEN * (BUFFERS * PASSES + 2);
        buf.buf = m.dev.newBufferWithLength_options(buf.len, options).unwrap();
        buf.base = buf.buf.contents().as_ptr().cast();
        let at = |n: usize| buf.base.wrapping_add(n * LEN);
        // SAFETY: inside the buffer, which the GPU does not use yet.
        unsafe { std::ptr::write_bytes(buf.base.cast_mut(), 0xC3, LEN) };
        let submit = |waits: &[(&Fence, u64)], copies: Vec<(usize, usize)>, value| {
            let copy = |(from, to)| {
                Pass::Blit(vec![BlitOp::Copy {
                    src: (&buf, at(from)),
                    dst: (&buf, at(to)),
                    len: LEN,
                }])
            };
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits,
                    passes: &copies.into_iter().map(copy).collect::<Vec<_>>(),
                    signals: &[(&fence, value)],
                },
            )
            .unwrap();
        };
        set_queue_fence(Some(true));
        let last = BUFFERS * PASSES + 1;
        submit(&[(&never, 1)], vec![(0, last), (0, last)], 1);
        // As above: the others' waits must not run out with the first's.
        std::thread::sleep(Duration::from_secs(1));
        for n in 0..BUFFERS {
            let first = n * PASSES;
            let copies = (first..first + PASSES).map(|k| (k, k + 1)).collect();
            submit(&[], copies, n as u64 + 2);
        }
        set_queue_fence(None);
        assert!(
            m.wait(&fence, BUFFERS as u64 + 1, 30_000),
            "the queue is stuck"
        );
        // SAFETY: inside the buffer; the GPU is done with it.
        let end = unsafe { std::slice::from_raw_parts(at(BUFFERS * PASSES), LEN) };
        assert!(
            end.iter().all(|b| *b == 0xC3),
            "a copy ran before the one it reads from"
        );
        assert_eq!(q.4.borrow().len(), 1);
    }

    /// A stop lets go a command buffer waiting for a plain event nobody will raise, as it does one
    /// waiting for a shared event.
    #[test]
    fn a_stop_wakes_a_command_buffer_waiting_on_a_plain_event() {
        let _alone = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let q = m.create_queue().unwrap();
        q.1.set(true);
        make_twin(&m.dev, &q.2);
        q.3.set(5); // of five command buffers before, none ran
        let fence = m.create_fence(0).unwrap();
        let signals = [(&fence, 3)];
        m.submit_passes(
            &q,
            &PassSubmission {
                waits: &[],
                passes: &[],
                signals: &signals,
            },
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            m.completed(&fence),
            0,
            "the command buffer sleeps on its wait"
        );
        let long = Duration::from_secs(4);
        let (in_flight, left) = wake_and_drain(&[q.2.clone()], long, long);
        assert!(in_flight >= 1);
        assert_eq!(left, 0, "it completed on the GPU");
        assert_eq!(m.completed(&fence), 3);
    }

    /// Whichever event each command buffer waits on, it starts after the one before: every copy
    /// takes what the copy before it wrote, in a buffer Metal does not track.
    #[test]
    fn the_order_holds_while_the_setting_changes() {
        const LEN: usize = 1 << 20;
        const COPIES: usize = 48;
        let m = Metal::new().unwrap();
        let q = m.create_queue().unwrap();
        make_twin(&m.dev, &q.2);
        let options =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let buf = m
            .dev
            .newBufferWithLength_options(LEN * (COPIES + 1), options)
            .unwrap();
        // SAFETY: the buffer's own shared memory, which the GPU does not use yet.
        let all = unsafe {
            std::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<u8>(), buf.length())
        };
        all[..LEN].fill(0xC3);
        let cbs: Vec<_> = (0..COPIES)
            .map(|n| {
                set_fast_order((n % 3 == 0).then_some(false));
                let cb = q.0.commandBuffer().unwrap();
                if n > 0 {
                    wait(&cb, &q.2, n as u64);
                }
                let e = cb.blitCommandEncoder().unwrap();
                // SAFETY: both ranges are inside the buffer.
                unsafe {
                    e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &buf,
                        n * LEN,
                        &buf,
                        (n + 1) * LEN,
                        LEN,
                    );
                }
                e.endEncoding();
                signal(&cb, &q.2, n as u64 + 1);
                cb
            })
            .collect();
        set_fast_order(None);
        cbs.iter().for_each(|cb| cb.commit());
        cbs.iter().for_each(|cb| cb.waitUntilCompleted());
        assert!(cbs.iter().all(|cb| !cb_failed(cb)));
        assert!(
            all[COPIES * LEN..].iter().all(|b| *b == 0xC3),
            "a copy ran before the one it follows"
        );
        assert_eq!(
            q.2.signaledValue(),
            COPIES as u64,
            "the CPU still sees the count"
        );
    }
}

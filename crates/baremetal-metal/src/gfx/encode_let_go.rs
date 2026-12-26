//! `BAREMETAL_ENCODE_LET_GO`: the textures, views and buffers kept until their command buffers had
//! finished ([`Metal::keep_until_done`]) are dropped on the encode thread, right after the next
//! commit there. Metal takes 1 to 10 us for each, and some frames let go of a thousand.
//!
//! Metal's objects may be released on any thread. Heaps retain their own references independently
//! of extra placement references. Two things stay with the submitting thread: a dropped heap, whose entries
//! count references, and the wait before memory that a dropped buffer wrapped is unmapped
//! ([`settled`]).

use super::super::*;
use super::{CommandBuffer, recorder_of};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::*};

/// An A/B phase's choice: 0 the launch's, 1 off, 2 on.
static LIVE: AtomicU8 = AtomicU8::new(0);

pub fn set_encode_let_go(on: Option<bool>) {
    LIVE.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

pub(in crate::gfx) fn on() -> bool {
    match LIVE.load(Relaxed) {
        0 => baremetal_core::switch_on!(baremetal_core::switches::ENCODE_LET_GO),
        live => live == 2,
    }
}

/// What the encode thread has been given to drop and has not dropped yet.
static UNDER_WAY: AtomicUsize = AtomicUsize::new(0);

pub(super) struct Moved(Vec<KeptEntry>);

impl Drop for Moved {
    fn drop(&mut self) {
        let _time = Timer::new(Metric::EncodeLetGo);
        let placed = self.0.iter().map(|e| e.placed).sum::<usize>();
        self.0.clear();
        if placed != 0 {
            frame_time::count(Metric::PlacedFreed, placed as u64);
        }
        UNDER_WAY.fetch_sub(1, Release);
    }
}

impl Metal {
    /// [`Self::let_go_of_done`], or with the switch on what it would have dropped, for [`hand_over`].
    pub(in crate::gfx) fn done_for_encode_thread(&self) -> Vec<KeptEntry> {
        if on() || super::encode_passes::PASSES.mode() != super::encode_draws::Mode::Off {
            return self.take_done();
        }
        self.let_go_of_done();
        Vec::new()
    }
}

/// Drops `done`: on the encode thread if that makes `cb`'s calls, here if not.
pub(in crate::gfx) fn hand_over(cb: &CommandBuffer, done: Vec<KeptEntry>) {
    if done.is_empty() {
        return;
    }
    let _time = Timer::new(Metric::LetGo);
    let Some(recorder) = recorder_of(cb) else {
        return drop(done);
    };
    let (moved, _here): (Vec<_>, Vec<_>) = done.into_iter().partition(|e| e.heaps.is_empty());
    if moved.is_empty() {
        return;
    }
    let objects = moved.iter().map(|e| e.resources.len() + e.views.len());
    frame_time::count(Metric::EncodeLetGoMoved, objects.sum::<usize>() as u64);
    UNDER_WAY.fetch_add(1, Relaxed);
    let moved = Moved(moved);
    recorder.push(move |player| player.freed = Some(moved));
}

/// Whether nothing of what was handed over is left, after waiting for the encode thread if need be.
pub(crate) fn settled() -> bool {
    UNDER_WAY.load(Acquire) == 0 || super::drain(std::time::Duration::from_secs(1))
}

#[cfg(test)]
mod tests {
    use super::super::{hold_encode_thread, set_encode_thread};
    use super::*;
    use super::super::encode_draws::tests::Switched;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    fn soon(done: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        while !done() && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        done()
    }

    /// With the switch on a buffer lives until the encode thread gets to it, and whoever unmaps
    /// its memory is told so. Off, the submission frees it.
    #[test]
    fn the_encode_thread_frees_what_finished_command_buffers_held() {
        // Alone: ENCODE_PASSES hands these over as well.
        let _passes = Switched::to(&crate::gfx::rec::encode_passes::PASSES, 1);
        let _shared = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap().with_residency_sets(true);
        let q = m.create_queue().unwrap();
        let layout = std::alloc::Layout::from_size_align(65536, 65536).unwrap();
        set_encode_thread(Some(true));
        for on in [false, true] {
            set_encode_let_go(Some(on));
            // SAFETY: the size is not zero; freed only once `released` says that nothing wraps it.
            let mem = unsafe { std::alloc::alloc_zeroed(layout) };
            let released = Arc::new(AtomicBool::new(false));
            let wrap = m
                .wrap_title_memory_tracked(mem, layout.size(), released.clone())
                .unwrap();
            m.keep_until_done(
                vec![ProtocolObject::from_retained(wrap.buf.clone())],
                vec![],
            );
            drop(wrap);
            assert!(soon(|| work_done(work_mark())), "another test's work hangs");
            let held = hold_encode_thread();
            m.submit_passes(
                &q,
                &PassSubmission {
                    waits: &[],
                    passes: &[],
                    signals: &[],
                },
            )
            .unwrap();
            assert_eq!(released.load(Acquire), !on);
            assert_eq!(m.reclaimed(), !on);
            drop(held);
            assert!(m.reclaimed() && released.load(Acquire));
            // SAFETY: allocated above; Metal has let go of it.
            unsafe { std::alloc::dealloc(mem, layout) };
        }
        set_encode_let_go(None);
        set_encode_thread(None);
    }
}

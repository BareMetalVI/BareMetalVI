//! `BAREMETAL_TITLE_ASYNC=0`: what the title records for its second GPU queue goes to the first, by the
//! byte its own code asks (`baremetal_loader::title_async` finds it). Live in `BAREMETAL_AB_SCHEDULE`.
//!
//! The title asks the byte where it updates a frame and again where it records it. If the two answers
//! differed, a list would wait for a value that no list writes. Its main thread updates a frame while its
//! render thread records the one before, then hands it over and waits on a semaphore until that recording
//! is done. When a change is due, the host has it wait there once more (`WaitForSingleObject`): by then the
//! frame just handed over is recorded too, the render thread waits for the next, and nothing that asks the
//! byte runs. The count goes back, so the title's next wait finds it.
//!
//! The lists of a frame wait only for values that lists of the same frame write, so frames with the byte at 0
//! and at 1 can be on the GPU together.

use super::ab::Switch;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

struct Places {
    byte: &'static AtomicU8,
    /// The handle of the semaphore.
    recorded: &'static AtomicUsize,
    /// A fence and a recording context of the second queue. The title makes these once and only with the byte
    /// set, so a 0 before them would leave a later 1 without.
    made: [&'static AtomicUsize; 2],
    /// When a second wait last ended at [`LIMIT`].
    late: Mutex<Option<Instant>>,
}

static PLACES: OnceLock<Places> = OnceLock::new();

/// The longest second wait, several frames long. The render thread may be waiting for the main thread instead.
pub const LIMIT: Duration = Duration::from_millis(250);
/// From a second wait that ended there to the next, so that the title is not slowed for good.
const PAUSE: Duration = Duration::from_secs(1);

impl Places {
    fn late(&self) -> MutexGuard<'_, Option<Instant>> {
        self.late.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Changes the byte from the title's next frame on.
///
/// # Safety
/// The addresses of the byte, the handle and the pointers to the fence and the context, aligned, readable and
/// writable for as long as the process lives.
pub unsafe fn hold([byte, recorded, made @ ..]: [usize; 4]) {
    // SAFETY: the caller's promise.
    let places = unsafe {
        Places {
            byte: AtomicU8::from_ptr(byte as *mut u8),
            recorded: AtomicUsize::from_ptr(recorded as *mut usize),
            made: made.map(|at| AtomicUsize::from_ptr(at as *mut usize)),
            late: Mutex::new(None),
        }
    };
    let _ = PLACES.set(places);
}

/// Whether this run was started with the switch at 0 and its places were found.
pub(super) fn held() -> bool {
    PLACES.get().is_some()
}

fn wanted() -> u8 {
    u8::from(Switch::TitleAsync.enabled(false))
}

/// A wait of the title's without a limit on `handle` has ended: whether to wait there once more, up to
/// [`LIMIT`], and then call [`change`].
#[inline]
pub fn due(handle: usize) -> bool {
    PLACES.get().is_some_and(|p| {
        handle == p.recorded.load(Relaxed)
            && p.byte.load(Relaxed) != wanted()
            && p.made.iter().all(|made| made.load(Relaxed) != 0)
            && p.late().is_none_or(|at| at.elapsed() >= PAUSE)
    })
}

/// The second wait has ended, with the render thread `idle` or at [`LIMIT`].
pub fn change(idle: bool) {
    let Some(p) = PLACES.get() else { return };
    let on = wanted();
    if idle {
        p.byte.store(on, Relaxed);
    }
    *p.late() = (!idle).then(Instant::now);
    tracing::info!(on, idle, "title async compute");
}

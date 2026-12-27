//! `BAREMETAL_TITLE_ASYNC=0`: what the title records for its second GPU queue goes to the first, by the
//! byte its own code asks (`baremetal_loader::title_async` finds it). Live in `BAREMETAL_AB_SCHEDULE`.
//!
//! The title asks the byte all through a frame. If two answers in one frame differed, a list could wait for a
//! value that no list writes. In play its main thread goes round in this order:
//!
//! 1. it updates a frame,
//! 2. lets the render thread go on and waits until that has recorded the frame before,
//! 3. runs the render graph, which builds the frame's draw lists, and releases the semaphore for them. The
//!    render thread records them during the next 1.
//!
//! When a change is due, the host has it wait at the end of 3 until they are recorded (`ReleaseSemaphore`).
//! There the frame is done, the next is not begun, and nothing that asks the byte runs. The count goes back,
//! so the wait in 2 finds it.
//!
//! The title releases that semaphore elsewhere too: before the render graph, and when it empties the pipeline
//! in the middle of 1. A frame may have asked by then, so only the end of 3 counts: the first node of the graph
//! has its count at 0 from the graph's start until right after that release.
//!
//! The lists of a frame wait only for values that lists of the same frame write, so frames with the byte at 0
//! and at 1 can be on the GPU together.
//!
//! Each recording thread keeps its context for the second queue, linked to the one for the first. With the byte
//! at 0 the title no longer opens it, and only opening clears its mark for work. The map flushes both, and with
//! the mark left at 1 it wrote to a list that is not there (#1190). So a change to 0 clears the marks.

use super::ab::Switch;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// The pointer to an object of the title's, and an offset in there.
type Field = (&'static AtomicUsize, usize);

struct Places {
    byte: &'static AtomicU8,
    /// The handle of the semaphore that the render thread releases with a frame recorded.
    recorded: &'static AtomicUsize,
    /// A fence and a recording context of the second queue. The title makes these once and only with the byte
    /// set, so a 0 before them would leave a later 1 without.
    made: [&'static AtomicUsize; 2],
    /// The recording threads' contexts of the second queue, the first of them in `made` too.
    contexts: [&'static AtomicUsize; THREADS],
    /// Where a context has its mark for work, a byte.
    work: usize,
    /// The handle of the semaphore released with a frame's draw lists.
    built: Field,
    /// The count of the render graph's first node, 16 bits.
    graph: Field,
    /// When a wait last ended at [`LIMIT`].
    late: Mutex<Option<Instant>>,
}

/// The title's recording threads.
pub const THREADS: usize = 5;
/// From what the title keeps of one of them to the next.
pub const THREAD_SIZE: usize = 0x40;

static PLACES: OnceLock<Places> = OnceLock::new();

/// The longest wait, several frames long. The render thread may be waiting for the main thread instead.
pub const LIMIT: Duration = Duration::from_millis(250);
/// From a wait that ended there to the next, so that the title is not slowed for good.
const PAUSE: Duration = Duration::from_secs(1);

impl Places {
    fn late(&self) -> MutexGuard<'_, Option<Instant>> {
        self.late.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Changes the byte from the title's next frame on.
///
/// # Safety
/// The addresses of the byte, of the handle, and of the pointers to the fence, the context, the draw lists and
/// the render graph, aligned, readable and writable for as long as the process lives. The last two each come
/// with an offset, and point to an object with that field for as long as they are not null. The context's is the
/// first of [`THREADS`], [`THREAD_SIZE`] apart, and the last offset is that of a byte in each of those.
pub unsafe fn hold([byte, recorded, fence, context, lists, built, graph, first, work]: [usize; 9]) {
    // SAFETY: the caller's promise.
    let places = unsafe {
        let pointer = |at: usize| AtomicUsize::from_ptr(at as *mut usize);
        Places {
            byte: AtomicU8::from_ptr(byte as *mut u8),
            recorded: pointer(recorded),
            made: [pointer(fence), pointer(context)],
            contexts: std::array::from_fn(|thread| pointer(context + thread * THREAD_SIZE)),
            work,
            built: (pointer(lists), built),
            graph: (pointer(graph), first),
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

/// The field, or `None` while the title has no such object.
///
/// # Safety
/// It is a `T`.
unsafe fn read<T>((pointer, offset): Field) -> Option<T> {
    let object = pointer.load(Relaxed);
    // SAFETY: `hold`'s promise for the place, the caller's for the type.
    (object != 0).then(|| unsafe { ((object + offset) as *const T).read_volatile() })
}

/// The title has released the semaphore `handle`. If that ends its frame and a change is due: the handle to
/// wait for, up to [`LIMIT`], before [`change`].
#[inline]
pub fn due(handle: usize) -> Option<usize> {
    let p = PLACES.get()?;
    if p.byte.load(Relaxed) == wanted() || p.made.iter().any(|made| made.load(Relaxed) == 0) {
        return None;
    }
    // SAFETY: a handle and a count.
    let ends = unsafe { read(p.built) == Some(handle) && read(p.graph) == Some(0u16) };
    (ends && p.late().is_none_or(|at| at.elapsed() >= PAUSE)).then(|| p.recorded.load(Relaxed))
}

/// The wait has ended, with the frame recorded and the render thread `idle`, or at [`LIMIT`].
pub fn change(idle: bool) {
    let Some(p) = PLACES.get() else { return };
    let on = wanted();
    if idle {
        p.byte.store(on, Relaxed);
        if on == 0 {
            for context in p.contexts.map(|context| context.load(Relaxed)) {
                if context != 0 {
                    // SAFETY: `hold`'s promise. The frame is recorded, so no thread uses its context.
                    unsafe { AtomicU8::from_ptr((context + p.work) as *mut u8) }.store(0, Relaxed);
                }
            }
        }
    }
    *p.late() = (!idle).then(Instant::now);
    tracing::info!(on, idle, "title async compute");
}

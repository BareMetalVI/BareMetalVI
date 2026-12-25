//! `BAREMETAL_TRACE_HOLD=2`: which memory values each submission waited for and wrote, and when it
//! was made (#23). Laid beside the command buffers' own times (the `hold buffers:` line of
//! `baremetal_metal::frame_time`), it says how long after its value was there a list was let go,
//! and whether it ran after the one that wrote it.
//!
//! `hold trace:` lines hold records, separated by blanks:
//! - `S<queue>,<number there>,<began, s>,<took, us>,<thread>`, a submission, followed by
//!   `w<address>,<comparison>,<reference>,<how>` for each value its lists waited for and
//!   `v<address>,<value>` for each they write. How it went on: `m`, the value was in memory; `g`,
//!   behind its writer on the GPU; `n`, neither (right only if the writer finished that moment);
//! - `H<queue>,<held, us>`: a queue head that had been held and goes on, in the submission of the
//!   queue recorded last.

use super::list::NativeList;
use crate::hold::ValueWait;
use baremetal_backend::resources::GraphicsBackend;
use baremetal_core::fast_hash::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

#[derive(Default)]
struct Trace {
    /// What the segments let go in this pump waited for and how each wait ended, by their address.
    waits: Option<HashMap<usize, Vec<(ValueWait, char)>>>,
    line: String,
}

static TRACE: Mutex<Trace> = Mutex::new(Trace {
    waits: None,
    line: String::new(),
});

pub(super) fn on() -> bool {
    #[cfg(target_os = "macos")]
    return baremetal_metal::frame_time::hold_trace();
    #[cfg(not(target_os = "macos"))]
    false
}

fn trace() -> MutexGuard<'static, Trace> {
    TRACE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The time on the clock of the command buffers' times, with the trace on.
pub(super) fn began() -> Option<f64> {
    #[cfg(target_os = "macos")]
    return on().then(baremetal_metal::frame_time::host_seconds);
    #[cfg(not(target_os = "macos"))]
    None
}

/// The segment at `segment`, which waited for `wait`, is about to be submitted: the value is
/// `in_memory`, or its submission waits for the writer `on_gpu`.
pub(super) fn let_go(segment: usize, wait: ValueWait, in_memory: bool, on_gpu: bool) {
    if on() {
        let how = if in_memory {
            'm'
        } else if on_gpu {
            'g'
        } else {
            'n'
        };
        trace()
            .waits
            .get_or_insert_default()
            .entry(segment)
            .or_default()
            .push((wait, how));
    }
}

/// `lists` were submitted to `queue`, as its command buffer `number`, since [`began`].
pub(super) fn submitted<B: GraphicsBackend>(
    began: Option<f64>,
    queue: usize,
    number: Option<u64>,
    lists: &[Rc<NativeList<B>>],
) {
    let (Some(began), Some(now)) = (began, self::began()) else {
        return;
    };
    let mut trace = trace();
    let Trace { waits, line } = &mut *trace;
    let thread = std::thread::current()
        .name()
        .unwrap_or("title")
        .replace(' ', "-");
    let (number, took) = (number.unwrap_or(0), (now - began) * 1e6);
    let _ = write!(line, " S{queue:x},{number},{began:.6},{took:.0},{thread}");
    for list in lists {
        let waited = waits
            .as_mut()
            .and_then(|w| w.remove(&(Rc::as_ptr(list) as usize)));
        for (w, how) in waited.unwrap_or_default() {
            let _ = write!(
                line,
                " w{:x},{},{},{how}",
                w.address, w.comparison, w.reference
            );
        }
        for (address, _, value) in &list.value_writes {
            let _ = write!(line, " v{address:x},{value}");
        }
    }
    if line.len() > 4000 {
        tracing::info!("hold trace:{line}");
        line.clear();
    }
}

/// A head of `queue` went on after `held`.
#[cfg(target_os = "macos")]
pub(super) fn released(queue: usize, held: Duration) {
    use baremetal_metal::frame_time::{Metric, count};
    if held >= Duration::from_millis(100) {
        count(Metric::HeldLong, 1);
    }
    if on() {
        let _ = write!(trace().line, " H{queue:x},{}", held.as_micros());
    }
}

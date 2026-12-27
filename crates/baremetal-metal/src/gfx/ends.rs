//! When the GPU ended the last command buffers, for `BAREMETAL_TRACE_EARLY_REUSE` and `BAREMETAL_TRACE_DRAW_TABLES`.
use super::*;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// Far more than are ever in flight.
const KEPT: usize = 512;

/// By serial, in host seconds.
static ENDS: Mutex<VecDeque<(u64, f64)>> = Mutex::new(VecDeque::new());

fn ends() -> MutexGuard<'static, VecDeque<(u64, f64)>> {
    ENDS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// From the completion handlers, before the command buffer leaves the list of those in flight.
pub(super) fn note(serial: u64, done: &ProtocolObject<dyn MTLCommandBuffer>) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| {
        use baremetal_core::switches::{TRACE_DRAW_TABLES, TRACE_EARLY_REUSE};
        TRACE_EARLY_REUSE.on() || TRACE_DRAW_TABLES.is_set()
    }) {
        return;
    }
    // One the GPU gave up can be without a time.
    let end = done.GPUEndTime();
    let end = if end > 0.0 {
        end
    } else {
        crate::frame_time::host_seconds()
    };
    let mut ends = ends();
    if ends.len() == KEPT {
        ends.pop_front();
    }
    ends.push_back((serial, end));
}

pub(crate) fn last(marks: Range<u64>) -> Option<f64> {
    let ends = ends();
    let of = ends.iter().filter(|e| marks.contains(&e.0));
    of.map(|e| e.1).reduce(f64::max)
}

pub(crate) fn unfinished(marks: Range<u64>) -> usize {
    flights()
        .iter()
        .filter(|f| marks.contains(&f.serial))
        .count()
}

//! One submit worker. Charge only the increase in each simulated finish time.
use super::{Cell, Duration, Instant, Metric, ORIGIN, TOTAL, nanos};

pub fn enabled() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TRACE_PIPELINE)
}

fn stamp(at: Instant) -> u64 {
    nanos(at.duration_since(*ORIGIN.get().expect("frame timing enabled")))
}

#[derive(Clone, Copy, Default)]
struct Trace {
    queued: u64,
    begun: u64,
    drained: u64,
    synced: u64,
    submitting: bool,
    slots: u64,
    resident: u64,
    ended: u64,
    clocks: [(u64, u64); 3],
}

thread_local! { static TRACE: Cell<Trace> = Cell::default(); }

pub fn begin(queued: Instant) {
    let old = TRACE.get();
    TRACE.set(Trace {
        queued: stamp(queued),
        begun: stamp(Instant::now()),
        ended: old.ended,
        clocks: old.clocks,
        ..Trace::default()
    });
}

pub(super) fn stage(metric: Metric, start: Instant, took: Duration) {
    let mut t = TRACE.get();
    if t.begun == 0 {
        return;
    }
    match metric {
        Metric::SyncJobs => t.drained = stamp(start),
        Metric::Resident if t.slots != 0 && t.resident == 0 => t.resident = stamp(start + took),
        _ => return,
    }
    TRACE.set(t);
}

pub(super) fn released(kind: Metric, start: Instant, held: Duration) {
    let mut t = TRACE.get();
    if t.begun == 0 {
        return;
    }
    if kind == Metric::HoldSync {
        t.synced = stamp(start + held);
        TRACE.set(t);
    } else if t.resident != 0 {
        let overlap = stamp(start + held).saturating_sub(stamp(start).max(t.resident));
        TOTAL.add(Metric::PipeBackHeld, overlap);
    }
}

pub(super) fn submitting() {
    let mut t = TRACE.get();
    t.submitting = t.begun != 0;
    TRACE.set(t);
}

pub fn slots_done() {
    if enabled() {
        let mut t = TRACE.get();
        // Ignore earlier work pumped during sync. A job can execute several pieces.
        if t.submitting && t.slots == 0 {
            t.slots = stamp(Instant::now());
            TRACE.set(t);
        }
    }
}

fn advance(
    clock: &mut (u64, u64),
    ready: bool,
    queued: u64,
    begun: u64,
    cut: u64,
    end: u64,
) -> u64 {
    let (front, back) = if ready { *clock } else { (begun, begun) };
    clock.0 = front.max(queued) + (cut - begun);
    clock.1 = back.max(clock.0) + (end - cut);
    clock.1 - back
}

pub fn finish() {
    use Metric::*;
    let end = stamp(Instant::now());
    let mut t = TRACE.get();
    let ready = t.queued < t.ended;
    TOTAL.add(PipeReady, u64::from(ready));
    TOTAL.add(PipeSubmits, 1);
    TOTAL.add(PipeNow, end - t.begun);
    if t.resident != 0 {
        TOTAL.add(PipeBack, end - t.resident);
    }
    // No execution (e.g. a waiting queue) means no back at the missing cuts.
    let cuts = [
        (PipeCutSync, t.synced.max(t.drained)),
        (PipeCutSlots, t.slots),
        (PipeCutExecute, t.resident),
    ];
    for (clock, (metric, cut)) in t.clocks.iter_mut().zip(cuts) {
        let cut = if cut == 0 { end } else { cut };
        TOTAL.add(metric, advance(clock, ready, t.queued, t.begun, cut, end));
    }
    t.ended = end;
    t.begun = 0;
    t.submitting = false;
    TRACE.set(t);
}

#[cfg(test)]
mod tests {
    use super::advance;

    #[test]
    fn equal_submissions() {
        let mut clock = (0, 0);
        let total: u64 = (0..8)
            .map(|i| advance(&mut clock, i != 0, 0, i * 4, i * 4 + 2, i * 4 + 4))
            .sum();
        assert_eq!(total, 18);
    }

    #[test]
    fn long_middle_front() {
        let mut clock = (0, 0);
        assert_eq!(advance(&mut clock, false, 0, 0, 1, 2), 2);
        assert_eq!(advance(&mut clock, true, 0, 2, 12, 13), 10);
        assert_eq!(advance(&mut clock, true, 0, 13, 14, 15), 1);
    }

    #[test]
    fn empty_queue_restarts_both_clocks() {
        let mut clock = (2, 6);
        assert_eq!(advance(&mut clock, false, 40, 50, 52, 56), 6);
        assert_eq!(clock, (52, 56));
        assert_eq!(advance(&mut clock, true, 55, 56, 58, 62), 5);
    }
}

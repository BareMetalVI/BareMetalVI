//! Counting and logging of guest descriptors the GPU translation refuses (#46).

use crate::frame_time::{self, Metric};
use baremetal_backend::guest_descriptor::GuestReject;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Rejections logged in full per run.
const LOGGED: usize = 16;
static NOTED: AtomicUsize = AtomicUsize::new(0);

/// The refusals of the run, by reason (#1124): `note`'s log caps at [`LOGGED`] full entries and
/// the frame-time counters reset with every report, so neither was a census. These counters never
/// reset; the app logs [`census`] at exit. Index: the five [`GuestReject`] codes in
/// [`GuestReject::ALL`] order, then [`UNKNOWN`] for a code the kernel sent that
/// [`GuestReject::from_code`] does not name.
static CENSUS: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];
const UNKNOWN: usize = 5;

fn bucket(reason: Option<GuestReject>) -> usize {
    reason.map_or(UNKNOWN, |reason| reason as usize)
}

/// The refusals of the run, by reason: one line the app logs at exit (#1124).
pub fn census() -> String {
    let counts: Vec<usize> = CENSUS.iter().map(|c| c.load(Relaxed)).collect();
    let total: usize = counts.iter().sum();
    let named = GuestReject::ALL
        .iter()
        .map(|reason| format!("{}={}", reason.name(), counts[*reason as usize]))
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "guest descriptor refusals: {named} unknown={} (total {total}; the first {LOGGED} logged in full)",
        counts[UNKNOWN]
    )
}

fn metric(reason: GuestReject) -> Metric {
    match reason {
        GuestReject::Range => Metric::GuestRejectRange,
        GuestReject::NoPair => Metric::GuestRejectNoPair,
        GuestReject::Mixed => Metric::GuestRejectMixed,
        GuestReject::NullPair => Metric::GuestRejectNullPair,
        GuestReject::PastEnd => Metric::GuestRejectPastEnd,
    }
}

/// Splits an id of the kernel's feedback list into the job entry and its reason.
pub fn split(raw: u32) -> (u32, Option<GuestReject>) {
    (
        raw & ((1 << GuestReject::SHIFT) - 1),
        GuestReject::from_code(raw >> GuestReject::SHIFT),
    )
}

/// Counts one refused slot under its reason; the first [`LOGGED`] of a run are logged with
/// their V# words. `late` says whether the kernel refused it (the slot was null for a
/// submission) or the CPU before staging.
pub fn note(slot: u32, v: [u32; 4], reason: Option<GuestReject>, late: bool) {
    CENSUS[bucket(reason)].fetch_add(1, Relaxed);
    if let Some(reason) = reason {
        frame_time::count(metric(reason), 1);
    }
    if NOTED.load(Relaxed) < LOGGED && NOTED.fetch_add(1, Relaxed) < LOGGED {
        tracing::warn!(
            slot,
            v = ?v.map(|w| format!("{w:#010x}")),
            reason = reason.map_or("unknown", GuestReject::name),
            late,
            "Metal guest descriptor refused (#46)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The census counts every refusal the log cap hides (#1124): past [`LOGGED`] full entries
    /// the log goes quiet but the counters keep counting, and an unnamed reason lands in
    /// `unknown` instead of vanishing.
    #[test]
    fn the_census_counts_past_the_log_cap() {
        let before: Vec<usize> = CENSUS.iter().map(|c| c.load(Relaxed)).collect();
        for _ in 0..(LOGGED + 5) {
            note(1, [0; 4], Some(GuestReject::Range), false);
        }
        note(2, [0; 4], None, false);
        let after: Vec<usize> = CENSUS.iter().map(|c| c.load(Relaxed)).collect();
        assert_eq!(after[GuestReject::Range as usize] - before[GuestReject::Range as usize], LOGGED + 5);
        assert_eq!(after[UNKNOWN] - before[UNKNOWN], 1);
        let line = census();
        assert!(line.contains(&format!("range={}", after[GuestReject::Range as usize])));
        assert!(line.contains(&format!("unknown={}", after[UNKNOWN])));
        assert!(line.contains(&format!("total {}", after.iter().sum::<usize>())));
    }
}
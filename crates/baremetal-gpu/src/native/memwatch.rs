//! `BAREMETAL_MEMWATCH=<seconds>` (10 if not a number): one memory sample line every that many
//! seconds, from a thread of its own (#196, #835, #811, #530).
//!
//! The per-64-frame line (`native draws so far`) already names the process footprint and Metal's
//! allocated bytes, but it only exists while frames advance, and says nothing about *which* kind of
//! memory grows. A tester's drive that grows 15.6 to 24.2 GB over 20 minutes and ends in a GPU page
//! fault (#835) needs a series that (a) keeps flowing through loading screens, shader compiles and
//! stalls, and (b) separates a leak (a live kind that only grows, while the bytes that stop being
//! shown stay flat) from high-water-mark churn (live kinds plateau while the cumulative mapped and
//! stopped bytes grow together).
//!
//! Every figure is a lock-free read: an atomic counter, a Mach call, or a Metal object query. No
//! title lock is taken and nothing is walked (a scan under the title lock cost 39 % of the world
//! frames once, #533), so the sampler itself cannot change what it measures. The pool-table and
//! held-queue counters live with their data (`memory::watch_counts`, `host::held_counts`); Metal's
//! own bytes and the system's wired memory are asked for here.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Set while the sampling thread runs; `stop` clears it, and the thread leaves on its next slice.
static RUNNING: AtomicBool = AtomicBool::new(false);

/// One sample: what the process, the GPU driver and the host's accounting hold at one moment.
/// Every field is bytes unless its name says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sample {
    /// The process footprint (`task_info`'s `phys_footprint`).
    pub footprint: u64,
    /// Metal's own count of the device's allocations (`currentAllocatedSize`).
    pub metal: u64,
    /// The system's wired memory, or `None` where the kernel statistics cannot be read.
    pub wired: Option<u64>,
    /// The bytes the process's residency sets keep resident.
    pub heap_set: u64,
    /// Command buffers in flight.
    pub in_flight: usize,
    /// The pool table's counts (`memory::watch_counts`): pools live, pool bytes live, title bytes
    /// mapped now, title bytes mapped in all, title bytes that stopped being shown in all, pools
    /// released in all.
    pub pools: [u64; 6],
    /// The held-memory queue's counts (`host::held_counts`): allocations pushed, released, kept
    /// mapped at teardown, then the bytes of each.
    pub held: [u64; 6],
    /// The released pools held for work in flight (`host::held_pool_counts`): batches pushed,
    /// pool ids in them, pool ids let go.
    pub pool_holds: [u64; 3],
    /// Idle span buffers handed to the retirement queue in all, and their bytes (`span_pruning`).
    pub retired_spans: (u64, u64),
    /// The view table's counts (`descriptor::view_counts`): entries appended, reused from the
    /// free list, freed. The first protocol run's footprint growth sat here, as malloc (#196, #668).
    pub views: [u64; 3],
    /// What malloc holds of every zone: bytes in use and the blocks holding them
    /// (`baremetal_metal::memory_trace::malloc_in_use`).
    pub malloc: (u64, u64),
}

impl Sample {
    /// Reads every counter now. Lock-free: safe whatever the title threads are doing.
    fn now() -> Self {
        #[cfg(target_os = "macos")]
        let footprint = baremetal_platform::mem::footprint() as u64;
        #[cfg(not(target_os = "macos"))]
        let footprint = 0;
        Sample {
            footprint,
            metal: baremetal_metal::metal::device_allocated_bytes(),
            wired: baremetal_metal::memory_trace::wired_mib(),
            heap_set: baremetal_metal::gfx::residency_set_bytes(),
            in_flight: baremetal_metal::gfx::in_flight(),
            pools: super::memory::watch_counts(),
            held: super::host::held_counts(),
            pool_holds: super::host::held_pool_counts(),
            retired_spans: super::host::span_pruning::retired_totals(),
            views: crate::descriptor::view_counts(),
            malloc: baremetal_metal::memory_trace::malloc_in_use(),
        }
    }

    /// Host memory held for GPU work now: the pushes that have not gone out again.
    fn held_own(&self) -> (u64, u64) {
        (
            self.held[0] - self.held[1] - self.held[2],
            self.held[3] - self.held[4] - self.held[5],
        )
    }

    /// Pool ids whose release the host is still holding for work in flight.
    fn held_pool_ids(&self) -> u64 {
        self.pool_holds[1] - self.pool_holds[2]
    }
}

impl std::fmt::Display for Sample {
    /// The sample line, as `run-summary` and a grep read it. Bytes are in MiB; counts stay counts.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |b: u64| b >> 20;
        let (held_own, held_own_mb) = self.held_own();
        let views_live = self.views[0] - self.views[2] + self.views[1];
        write!(
            f,
            "memwatch: footprint {} MiB, metal {} MiB, wired {} MiB, heap sets {} MiB, in flight {}; \
             pools {} ({} MiB), mapped {} MiB (mapped in all {} MiB, stopped being shown {} MiB, pools released {}); \
             held for GPU work {} ({} MiB; pushed {} in all, released {} MiB in all, kept mapped at teardown {}); \
             released pools held {} ({} of {} ids); retired spans {} ({} MiB); \
             views {} appended ({} reused, {} freed, {} live); malloc in use {} MiB in {} blocks",
            mib(self.footprint),
            mib(self.metal),
            self.wired.map_or("?".to_string(), |m| m.to_string()),
            mib(self.heap_set),
            self.in_flight,
            self.pools[0],
            mib(self.pools[1]),
            mib(self.pools[2]),
            mib(self.pools[3]),
            mib(self.pools[4]),
            self.pools[5],
            held_own,
            mib(held_own_mb),
            self.held[0],
            mib(self.held[4]),
            self.held[2],
            self.pool_holds[0],
            self.held_pool_ids(),
            self.pool_holds[1],
            self.retired_spans.0,
            mib(self.retired_spans.1),
            self.views[0],
            self.views[1],
            self.views[2],
            views_live,
            mib(self.malloc.0),
            self.malloc.1,
        )
    }
}

/// `BAREMETAL_MEMWATCH`'s period: the seconds between samples; `None` when the switch is unset. A
/// non-number, `0` or a negative number means 10, like `BAREMETAL_TRACE_MEMORY`.
pub(crate) fn period_from(raw: Option<&str>) -> Option<Duration> {
    let raw = raw?;
    Some(Duration::from_secs(
        raw.trim()
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or(10),
    ))
}

/// The seconds between samples from the switch.
fn period() -> Option<Duration> {
    period_from(baremetal_core::switches::MEMWATCH.var().ok().as_deref())
}

/// Starts the sampling thread once per process when `BAREMETAL_MEMWATCH` is set (#196). The line
/// keeps flowing through loading screens and stalls, and up to the exit drain: `stop` logs one
/// final sample when the GPU's work has been woken and drained.
#[cfg(target_os = "macos")]
pub fn start() {
    let Some(wait) = period() else { return };
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        RUNNING.store(true, Ordering::Release);
        let _ = std::thread::Builder::new()
            .name("memwatch".into())
            .spawn(move || {
                let mut next = std::time::Instant::now();
                loop {
                    // Slices, so `stop` is noticed within a fraction of a second.
                    std::thread::sleep(Duration::from_millis(250));
                    if !RUNNING.load(Ordering::Acquire) {
                        return;
                    }
                    if next.elapsed() < wait {
                        continue;
                    }
                    next = std::time::Instant::now();
                    tracing::info!("{}", Sample::now());
                }
            });
    });
}

#[cfg(not(target_os = "macos"))]
pub fn start() {}

/// Stops the sampling thread and logs one final sample: what memory the process holds as it exits,
/// beside the exit drain's own lines (`stopped the GPU's work`, `stop: residency sets emptied`).
/// The held-queue counters then name what teardown keeps mapped on purpose (#863) — the memory an
/// exit can strand (#530). No-op (and no line) when the sampler never started.
pub fn stop() {
    if RUNNING.swap(false, Ordering::AcqRel) {
        tracing::info!("{}", Sample::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Sample {
        Sample {
            footprint: 17 << 20,
            metal: 20 << 20,
            wired: Some(21),
            heap_set: 18 << 20,
            in_flight: 3,
            pools: [7, 8 << 20, 6 << 20, 40 << 20, 34 << 20, 1],
            held: [10, 6, 0, 100 << 20, 60 << 20, 0],
            pool_holds: [2, 3, 1],
            retired_spans: (4, 5 << 20),
            views: [23, 3, 19],
            malloc: (11 << 20, 47),
        }
    }

    #[test]
    fn the_line_names_every_kind_with_live_and_cumulative_figures() {
        let line = sample().to_string();
        assert!(line.starts_with("memwatch: footprint 17 MiB, metal 20 MiB, wired 21 MiB"), "{line}");
        assert!(line.contains("mapped 6 MiB (mapped in all 40 MiB, stopped being shown 34 MiB"), "{line}");
        assert!(line.contains("held for GPU work 4 (40 MiB; pushed 10 in all"), "{line}");
        assert!(line.contains("released pools held 2 (2 of 3 ids)"), "{line}");
        assert!(line.contains("retired spans 4 (5 MiB)"), "{line}");
        assert!(line.contains("views 23 appended (3 reused, 19 freed, 7 live)"), "{line}");
        assert!(line.contains("malloc in use 11 MiB in 47 blocks"), "{line}");
    }

    #[test]
    fn an_unreadable_wired_figure_stays_a_question_mark() {
        let mut s = sample();
        s.wired = None;
        assert!(s.to_string().contains("wired ? MiB"), "{}", s);
    }

    #[test]
    fn the_period_is_unset_off_zero_or_a_non_number_ten() {
        assert_eq!(period_from(None), None);
        assert_eq!(period_from(Some("5")), Some(Duration::from_secs(5)));
        assert_eq!(period_from(Some("")), Some(Duration::from_secs(10)));
        assert_eq!(period_from(Some("0")), Some(Duration::from_secs(10)));
        assert_eq!(period_from(Some("soon")), Some(Duration::from_secs(10)));
    }
}

//! Counters and `verify` reports of the host's fast paths (`BAREMETAL_MEMORY_TABLE_FAST`,
//! `BAREMETAL_TWIN_FAST`, `BAREMETAL_DRAIN_DEFERRED_FAST`), kept out of `host.rs` and `glue.rs`.
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{self, Metric};

/// A memory page table built by `BAREMETAL_MEMORY_TABLE_FAST`; `reused`: its words or a retired
/// table's buffer were taken again.
pub(crate) fn memory_table_built(reused: bool) {
    #[cfg(target_os = "macos")]
    frame_time::count(if reused { Metric::MemoryTableFastReused } else { Metric::MemoryTableFastBuilds }, 1);
    #[cfg(not(target_os = "macos"))]
    let _ = reused;
}

/// `BAREMETAL_MEMORY_TABLE_FAST=verify`: whether the fast page table matched the legacy one.
pub(crate) fn memory_table_verified(legacy: &[u32], fast: &[u32]) {
    memory_table_built(false);
    if legacy != fast {
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::MemoryTableFastMismatch, 1);
        tracing::warn!(
            legacy_len = legacy.len(),
            fast_len = fast.len(),
            "BAREMETAL_MEMORY_TABLE_FAST=verify: fast page table disagreed with legacy"
        );
    }
}

/// `BAREMETAL_ARG_PLAN=verify`: a stage's planned arguments were not the reference's.
pub(crate) fn arg_plan_mismatch(name: &str, planned: usize, reference: usize) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::ArgPlanMismatch, 1);
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
        tracing::warn!(name, planned, reference, "BAREMETAL_ARG_PLAN=verify: planned arguments disagreed with the reference");
    }
}

/// `BAREMETAL_SMALL_CUTS=verify`: `what` went wrong for heap entry `index`.
pub(crate) fn small_cuts_mismatch(what: &str, index: usize) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::SmallCutsMismatch, 1);
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
        tracing::warn!(what, index, "BAREMETAL_SMALL_CUTS=verify: disagreed with the reference");
    }
}

/// `BAREMETAL_TWIN_FAST`: a fast twin pass over `cmds` commands; `by_bits`: the way of `BAREMETAL_TWIN_BITS`.
pub(crate) fn twin_fast_pass(cmds: usize, by_bits: bool) {
    #[cfg(target_os = "macos")]
    frame_time::count(if by_bits { Metric::TwinBits } else { Metric::TwinFastHits }, cmds as u64);
    #[cfg(not(target_os = "macos"))]
    let _ = (cmds, by_bits);
}

/// `BAREMETAL_TWIN_FAST=verify`: the fast twin pass disagreed with the legacy one.
pub(crate) fn twin_fast_mismatch(cmds: usize, same_pre: bool, cut_eq: bool, copies_eq: bool, newer_eq: bool) {
    #[cfg(target_os = "macos")]
    frame_time::count(Metric::TwinFastMismatch, 1);
    tracing::warn!(
        cmds,
        same_pre,
        cut_eq,
        copies_eq,
        newer_eq,
        "BAREMETAL_TWIN_FAST=verify: fast twin pass disagreed with legacy"
    );
}

/// `BAREMETAL_DRAIN_DEFERRED_FAST`: `ops` deferred descriptor ops drained, `skipped` of them
/// superseded by a later op on the same slot.
#[cfg(target_os = "macos")]
pub(crate) fn drain_deferred(ops: usize, skipped: u64) {
    frame_time::count(Metric::DrainDeferredFastOps, ops as u64);
    if skipped != 0 {
        frame_time::count(Metric::DrainDeferredFastSkipped, skipped);
    }
}

/// `BAREMETAL_SHADER_OPT` bit 268435456: the totals the mesh programs keep in `words`, the lock
/// words' buffer (`check_first_lane` in the translator): lanes that held another value than the
/// first one where bit 67108864 takes them to hold the same, and checks made.
pub(crate) fn same_lanes_checked<B: baremetal_backend::backend::ComputeBackend>(words: &super::addr::Pages<B>) {
    #[cfg(target_os = "macos")]
    if baremetal_shader::emit::check_same_lanes() {
        let at = words.ptr().cast::<u32>();
        // SAFETY: the buffer's first two dwords, which only the GPU changes.
        let [differ, checks] = unsafe { [at.read_volatile(), at.add(1).read_volatile()] };
        frame_time::maximum(Metric::SameLaneDiffers, differ.into());
        frame_time::maximum(Metric::SameLaneChecks, checks.into());
    }
    #[cfg(not(target_os = "macos"))]
    let _ = words;
}

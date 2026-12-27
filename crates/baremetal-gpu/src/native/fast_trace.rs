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
    #[cfg(target_os = "macos")]
    if baremetal_shader::emit::count_outside() {
        static SEEN: std::sync::Mutex<OutsideSeen> = std::sync::Mutex::new((u64::MAX, Vec::new()));
        outside_writes(words.ptr().cast(), crate::queue::frames(), &mut SEEN.lock().unwrap());
    }
    #[cfg(not(target_os = "macos"))]
    let _ = words;
}

/// The frame [`outside_writes`] looked at last, and of each slot the count and how many lines it got.
#[cfg(target_os = "macos")]
type OutsideSeen = (u64, Vec<[u32; 2]>);

/// `BAREMETAL_SHADER_OPT` bit 256: once a `frame`, a line for each program with more writes outside
/// their views, 16 of each at most, from the lock words' buffer at `words` (`note_outside` in the
/// translator). `program` is the FNV-1a hash of its console code. Returns the lines.
#[cfg(target_os = "macos")]
fn outside_writes(words: *const u32, frame: u64, (last, seen): &mut OutsideSeen) -> usize {
    use baremetal_shader::emit::{OUTSIDE_AT, OUTSIDE_SLOTS};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    if std::mem::replace(last, frame) == frame {
        return 0;
    }
    seen.resize(OUTSIDE_SLOTS as usize, [0; 2]);
    let mut lines = 0;
    for (k, [times, told]) in seen.iter_mut().enumerate() {
        // SAFETY: the slots lie in the buffer, and programs write them by atomics alone.
        let slot = unsafe { &*words.add(OUTSIDE_AT as usize / 4 + 4 * k).cast::<[AtomicU32; 4]>() };
        let [all, program, at, size] = slot.each_ref().map(|x| x.load(Relaxed));
        let more = all.wrapping_sub(std::mem::replace(times, all));
        if more != 0 && *told < 16 {
            (*told, lines) = (*told + 1, lines + 1);
            let (program, at) = (format!("{program:08x}"), format!("{at:#x}"));
            tracing::warn!(frame, program, more, all, at, size, "a program wrote outside its view");
        }
    }
    lines
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn a_write_outside_a_view_is_told_once_a_frame() {
    let at = baremetal_shader::emit::OUTSIDE_AT as usize / 4 + 4 * 7;
    let mut words = vec![0; (at + 4 * baremetal_shader::emit::OUTSIDE_SLOTS as usize) * 2];
    let mut seen = (u64::MAX, Vec::new());
    let mut lines = Vec::new();
    for frame in [1, 2, 2, 3, 4] {
        // Slot 7 counts more before frames 2 and 4.
        words[at..at + 4].copy_from_slice(&[(frame / 2) as u32 * 5, 0xABCD_0007, 1 << 30, 64]);
        lines.push(outside_writes(words.as_ptr(), frame, &mut seen));
    }
    assert_eq!(lines, [0, 1, 0, 0, 1]);
}

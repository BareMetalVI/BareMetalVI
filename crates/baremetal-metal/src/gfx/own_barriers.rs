//! `BAREMETAL_COMPUTE_BARRIER_AFTER`: our own compute barriers by a fixed rule, one after each
//! dispatch of a listed program, instead of by the range analysis in `compute_hazards` (#526).
//! `BAREMETAL_TRACE_BARRIER_PAIRS` names the programs that analysis holds apart.
//!
//! The console lets two dispatches overlap when the title puts no barrier between them, so the
//! title can only miss a barrier where our own work needs an order it never asked for. None of
//! that order comes from the analysis, and all of it stays: the boundary between command lists
//! (`BarrierBefore::Required`), the waits after an encoder's descriptor jobs and after each gate
//! batch, and the fence each encoder waits for (clears, fills, copies and texture updates have
//! encoders of their own). A gate batch reads its wave's records at the wave's start; the title's
//! barrier between a record's writer and its `ExecuteIndirect` starts that wave.
//! The list is for programs the title counts on to finish first all the same.
//!
//! The rule and its first program are ported from WinMac (sahib453/WinMac, GPL-3.0-or-later):
//! `crates/winmac-gpu/src/pipeline/metal.rs`, `tools/macos/play-main-mac.sh`
//! (`WINMAC_METAL_BARRIER_AFTER_PIPES`).

use crate::backend::{BarrierBefore, Dispatch};
use crate::metal::{Metal, Pipeline};
use baremetal_core::switches;
use objc2::rc::Retained;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// What `1` stands for: the clear of the exposure histogram, whose counting follows it with no
/// barrier (white picture without this one), and a program Florida Driving Sim waits for too
/// (codeberg.org/RobinWithoutBatman/florida-driving-sim: distant windows flicker at night).
const PROGRAMS: [u64; 2] = [0xd511_f57a_b09c_0a90, 0xa1f6_cdf8_8749_60a9];

/// The program hash in a pipeline's name, "compute d511f57ab09c0a90".
fn program(name: &str) -> Option<u64> {
    name.split_whitespace()
        .filter(|word| word.len() == 16)
        .find_map(|word| u64::from_str_radix(word, 16).ok())
}

/// The programs `value` lists; `None` is off. So is a list without one hash: the mode with
/// nothing to wait for would leave out every barrier over a typing error.
fn parse(value: &str) -> Option<Vec<u64>> {
    match value.trim() {
        "" | "0" | "off" => None,
        "1" => Some(PROGRAMS.to_vec()),
        list => {
            let (known, unknown): (Vec<_>, Vec<_>) =
                list.split(',').map(|word| (word, program(word))).partition(|(_, hash)| hash.is_some());
            if !unknown.is_empty() {
                tracing::warn!(?unknown, "BAREMETAL_COMPUTE_BARRIER_AFTER: not a program hash of 16 digits");
            }
            let listed: Vec<u64> = known.into_iter().filter_map(|(_, hash)| hash).collect();
            (!listed.is_empty()).then_some(listed)
        }
    }
}

/// The launch's list.
fn launch() -> Option<&'static [u64]> {
    static LIST: OnceLock<Option<Vec<u64>>> = OnceLock::new();
    LIST.get_or_init(|| parse(&switches::COMPUTE_BARRIER_AFTER.value())).as_deref()
}

/// An A/B phase's choice: 0 the launch's, 1 off, 2 on.
static LIVE: AtomicU8 = AtomicU8::new(0);

pub fn set_barrier_after(on: Option<bool>) {
    LIVE.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

/// Whether the next submission's own compute barriers follow the list.
pub(super) fn listed_only() -> bool {
    match LIVE.load(Relaxed) {
        0 => launch().is_some(),
        live => live == 2,
    }
}

pub(super) fn key(p: &Pipeline) -> usize {
    Retained::as_ptr(&p.0) as *const u8 as usize
}

impl Metal {
    /// Remembers `p` when `name` is a listed program's, also while the mode is off: an A/B phase
    /// may turn it on later.
    pub(crate) fn note_barrier_after(&self, p: &Pipeline, name: &str) {
        let listed = launch().unwrap_or(&PROGRAMS);
        if program(name).is_some_and(|hash| listed.contains(&hash)) {
            let mut after = self.barrier_after.borrow_mut();
            if !after.contains(&key(p)) {
                after.push(key(p));
            }
        }
    }
}

pub(crate) fn tracing_pairs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switches::TRACE_BARRIER_PAIRS.on())
}

/// What two programs held apart share: how often, the kinds of access, the longest range.
#[derive(Default)]
struct Pair {
    count: u64,
    kinds: &'static str,
    start: u64,
    bytes: u64,
}

static PAIRS: Mutex<BTreeMap<(String, String), Pair>> = Mutex::new(BTreeMap::new());

/// Notes the last dispatch of `wave` that shares a range with `d`, by `shared`, which gives the
/// kinds of access and the longest range as (start, bytes).
pub(super) fn note_pair(
    metal: &Metal,
    wave: &[(&Dispatch<'_, Metal>, BarrierBefore)],
    d: &Dispatch<'_, Metal>,
    mut shared: impl FnMut(&Dispatch<'_, Metal>) -> Option<(&'static str, u64, u64)>,
) {
    let found = wave.iter().rev().find_map(|&(p, _)| shared(p).map(|range| (p, range)));
    // A dispatch whose ranges are not known is held apart from all before and after it.
    let Some((before, (kinds, start, bytes))) =
        found.or_else(|| wave.last().map(|&(p, _)| (p, ("unknown", 0, 0))))
    else {
        return;
    };
    let names = metal.pipe_names.borrow();
    let name = |d: &Dispatch<'_, Metal>| names.get(&key(d.pipeline)).cloned().unwrap_or_default();
    let mut pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner());
    let pair = pairs.entry((name(before), name(d))).or_default();
    pair.count += 1;
    if bytes >= pair.bytes {
        (pair.kinds, pair.start, pair.bytes) = (kinds, start, bytes);
    }
}

/// Called at each present: the pairs of 300 frames are logged together, the most frequent first.
pub fn log_barrier_pairs() {
    const FRAMES: u64 = 300;
    static PRESENTS: AtomicU64 = AtomicU64::new(0);
    if !tracing_pairs() || !(PRESENTS.fetch_add(1, Relaxed) + 1).is_multiple_of(FRAMES) {
        return;
    }
    let pairs = std::mem::take(&mut *PAIRS.lock().unwrap_or_else(|e| e.into_inner()));
    let mut pairs: Vec<_> = pairs.into_iter().collect();
    pairs.sort_by_key(|(_, pair)| std::cmp::Reverse(pair.count));
    let a_frame = |count: u64| count as f64 / FRAMES as f64;
    let all = pairs.iter().map(|(_, pair)| pair.count).sum();
    tracing::warn!("barrier pairs: {:.1} own barriers a frame between {} pairs", a_frame(all), pairs.len());
    for ((before, after), Pair { count, kinds, start, bytes }) in pairs {
        tracing::warn!("barrier pair: {:.2} a frame, {before} -> {after}, {kinds}, {bytes} bytes at {start:#x}", a_frame(count));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_the_default_or_hashes_and_never_empty() {
        for off in ["", "0", "off", " ", "d511f57ab09c0a9", "exposure", "exposure,"] {
            assert_eq!(parse(off), None, "{off:?}");
        }
        assert_eq!(parse("1"), Some(PROGRAMS.to_vec()));
        assert_eq!(parse("00000000000000ab, 00000000000000CD"), Some(vec![0xab, 0xcd]));
        assert_eq!(parse("exposure,00000000000000ab"), Some(vec![0xab]));
    }

    #[test]
    fn a_name_gives_its_program() {
        assert_eq!(program("compute d511f57ab09c0a90"), Some(PROGRAMS[0]));
        assert_eq!(program("compute a1f6cdf8874960a9 by thread counts"), Some(PROGRAMS[1]));
        assert_eq!(program("bounding boxes"), None);
    }

    /// A slow clear, then a count into what it clears, with no barrier from the title: exact only
    /// if the count waits. In a process of its own, where the switch is on from the start.
    #[test]
    fn a_count_waits_for_the_listed_clear() {
        use crate::backend::{ComputeBackend, HeapAccess, HeapRange, Heaps};
        use crate::resources::{BlitOp, GraphicsBackend, HeapKind, Pass, PassSubmission, ResourceBackend};
        use objc2_foundation::NSString;
        use objc2_metal::{MTLDevice, MTLLibrary};

        if !switches::COMPUTE_BARRIER_AFTER.is_set() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gfx::own_barriers::tests::a_count_waits_for_the_listed_clear", "--nocapture"])
                .env(switches::COMPUTE_BARRIER_AFTER.name, "1")
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Entry { ulong gpu; ulong tex; ulong meta; };
            kernel void clear(device const Entry *heap [[buffer(0)]], constant uint &spin [[buffer(2)]],
                              uint at [[thread_position_in_grid]]) {
                uint x = 2 * at + 1;
                for (uint i = 0; i < spin; i++) x = x * 1664525u + 1013904223u;
                // Never 0: `x` starts odd, each step flips its lowest bit, `spin` is even. Keeps the loop.
                atomic_store_explicit((device atomic_uint *)heap[0].gpu + at, x == 0 ? 1 : 0, memory_order_relaxed);
            }
            kernel void count(device const Entry *heap [[buffer(0)]], uint at [[thread_position_in_grid]]) {
                atomic_fetch_add_explicit((device atomic_uint *)heap[0].gpu + at % 64, 1, memory_order_relaxed);
            }
        "#;
        let library = metal.dev.newLibraryWithSource_options_error(&NSString::from_str(source), None).unwrap();
        let pipeline = |function: &str, program: &str| {
            let function = library.newFunctionWithName(&NSString::from_str(function)).unwrap();
            let pso = metal.dev.newComputePipelineStateWithFunction_error(&function).unwrap();
            let pipeline = Pipeline(pso, None, true);
            metal.name_pipeline(&pipeline, program);
            pipeline
        };
        let clear = pipeline("clear", "compute d511f57ab09c0a90");
        let count = pipeline("count", "compute 214cae4f6e1ef745");

        const BINS: usize = 64;
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let (bins, at) = metal.host_buffer(BINS * 4).unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
        metal.write_buffer(&heap, 0, &bins, at, (BINS * 4) as u32);
        let ranges = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
        let rounds = 2_000_000u32.to_le_bytes();
        let dispatch = |pipeline, groups: usize| Dispatch {
            pipeline,
            root: &rounds,
            resources: vec![&bins].leak(),
            heaps: Heaps { resource: Some(&heap), sampler: None },
            heap_access: HeapAccess { all_stages: 0, all_writes: false, ranges: &ranges, ranges_complete: true, buffer_only: true, unbounded_buffers: false, va_aliases: false, ..HeapAccess::default() },
            root_heap_views: None,
            groups: [groups, 1, 1],
            threads_per_group: [BINS, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let work = [dispatch(&clear, 1), dispatch(&count, 100)];
        // The list alone, the analysis as an A/B phase brings it back, and the list again.
        for (run, phase) in [None, Some(false), Some(true)].into_iter().enumerate() {
            set_barrier_after(phase);
            let passes = [Pass::Blit(vec![BlitOp::Fill { dst: (&bins, at), len: BINS * 4, value: 0x11 }]), Pass::Compute(&work)];
            let done = run as u64 + 1;
            metal.submit_passes(&queue, &PassSubmission { waits: &[], passes: &passes, signals: &[(&fence, done)] }).unwrap();
            assert!(metal.wait(&fence, done, 5000));
            // SAFETY: the GPU has finished with the shared buffer of `BINS` words.
            let counted = unsafe { std::slice::from_raw_parts(at.cast::<u32>(), BINS) };
            assert_eq!(counted, [100; BINS], "{phase:?}");
        }
        set_barrier_after(None);
    }
}

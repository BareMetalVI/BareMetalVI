//! `BAREMETAL_METAL_RT_REFIT`: when a title's update of a bottom level is a Metal refit.
//!
//! A refit keeps the tree of the last full build. Its hits are a full build's only over the same
//! triangles, and a corner that build saw as NaN stays out of the tree. So the decode kernels, which
//! read every index and position anyway, report a sum of the indices and the corners that were not
//! good ([`Report`]). A report lands frames after its build: what it says stops the next refit, not
//! those already queued, which is why a refit's own passes write no NaN and another index buffer is
//! told by its address. Nothing of this reads the title's buffers on the CPU.
//!
//! The rule that an update is of the structure where it stands, and [`Tree::due`], follow WinMac
//! (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/rt.rs and metal/rt.rs.

use super::*;
use std::ops::Range;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// GPU nanoseconds past which a command buffer that traces rays pauses refits (in the world one takes
/// 1 to 2 ms on average, while it loads one was seen to take 130). A test lowers it.
pub(super) static SLOW: AtomicU64 = AtomicU64::new(100_000_000);
/// How many pauses a session has before the next takes the rest of it.
pub(super) const PAUSES: u32 = 8;
/// With `grow`: the seconds of the first pause, the longest one, and the seconds with refits after
/// which those before are forgotten.
pub(super) const GROW: [u64; 3] = [5, 60, 300];

/// Whether this session has made a refit, until which of its seconds it makes none, and its pauses.
pub(super) static BEGUN: AtomicBool = AtomicBool::new(false);
pub(super) static OFF_UNTIL: AtomicU64 = AtomicU64::new(0);
pub(super) static PAUSED: AtomicU32 = AtomicU32::new(0);

/// Refits of bottom and of top levels, the bunching, [`holds`] and [`tiny`], held back by an A/B
/// phase ([`hold_refits`]).
static HELD: [AtomicBool; 5] = [const { AtomicBool::new(false) }; 5];

/// `BAREMETAL_METAL_RT_REFIT_PAUSE`: the seconds without a slow command buffer that a pause takes;
/// 0: no pause, and refits go on even after a failed one. `None` for `grow`: a pause is twice as long
/// as the one before ([`GROW`]), and only a buffer whose own submission traces rays begins one.
fn pause() -> Option<u64> {
    #[cfg(test)]
    if let Some(seconds) = TEST_PAUSE.get() {
        return seconds;
    }
    static SECONDS: OnceLock<Option<u64>> = OnceLock::new();
    *SECONDS.get_or_init(|| {
        let set = baremetal_core::switches::METAL_RT_REFIT_PAUSE.value();
        (set.trim() != "grow").then(|| set.trim().parse().unwrap_or(60))
    })
}

/// Full builds a level has before its first refit.
const FIRST: u32 = 4;
/// Refits in a row at most, so a full build every eighth update; levels take theirs in different
/// frames.
const MOST: u32 = 7;

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    pub(super) static TEST_HOLDS: Cell<bool> = const { Cell::new(false) };
    pub(super) static TEST_TINY: Cell<Option<bool>> = const { Cell::new(None) };
    pub(super) static TEST_PAUSE: Cell<Option<Option<u64>>> = const { Cell::new(None) };
}

pub(super) fn on() -> bool {
    let on = baremetal_core::switch_on!(baremetal_core::switches::METAL_RT_REFIT);
    #[cfg(test)]
    let on = TEST_ON.get().unwrap_or(on);
    on
}

/// `BAREMETAL_METAL_RT_TOP_REFIT`: how many refits in a row a top level has at most; 0: each is a
/// full build.
pub fn top_refits() -> u32 {
    static MOST: OnceLock<u32> = OnceLock::new();
    *MOST.get_or_init(|| {
        let set = baremetal_core::switches::METAL_RT_TOP_REFIT.value();
        set.trim().parse().unwrap_or(0)
    })
}

/// Holds refits back from now on, for an A/B phase: every build is a full one, as with the switch
/// off. `bunch` holds back `BAREMETAL_METAL_RT_REFIT_BUNCH`, `hold` `BAREMETAL_METAL_RT_HOLD`,
/// `tiny` `BAREMETAL_METAL_RT_ZERO_TINY`.
pub fn hold_refits(bottoms: bool, tops: bool, bunch: bool, hold: bool, tiny: bool) {
    for (held, now) in HELD.iter().zip([bottoms, tops, bunch, hold, tiny]) {
        held.store(now, Relaxed);
    }
}

/// `BAREMETAL_METAL_RT_REFIT_BUNCH` at launch, and whether the A/B phase lets it be.
pub(super) fn bunch() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::METAL_RT_REFIT_BUNCH)
}
pub(super) fn may_bunch() -> bool {
    !HELD[2].load(Relaxed)
}

/// `BAREMETAL_METAL_RT_HOLD`, for measuring, unless the A/B phase holds it back.
pub(super) fn holds() -> bool {
    #[cfg(test)]
    if TEST_HOLDS.get() {
        return true;
    }
    baremetal_core::switch_on!(baremetal_core::switches::METAL_RT_HOLD) && !HELD[3].load(Relaxed)
}

/// With `BAREMETAL_METAL_RT_ZERO_TINY` the bits of 1e-30: the decode kernels turn what is under it
/// into 0. Such numbers are another job's words, read where corners should be. Metal's first refit of
/// a tree with triangles that small makes one that costs a ray thousands of times its time.
pub(super) fn tiny() -> u32 {
    let on = baremetal_core::switch_on!(baremetal_core::switches::METAL_RT_ZERO_TINY);
    let on = on && !HELD[4].load(Relaxed);
    #[cfg(test)]
    let on = TEST_TINY.get().unwrap_or(on);
    if on { 0x0DA2_4260 } else { 0 }
}

/// Whether levels may be refitted at this time.
pub(super) fn may(top: bool) -> bool {
    let until = OFF_UNTIL.load(Relaxed);
    (until == 0 || until <= second()) && !HELD[usize::from(top)].load(Relaxed)
}

/// Of this session, from the first call on.
fn second() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs()
}

/// A command buffer has ended after `nanos` on the GPU, or one that builds structures has failed;
/// `rays`: its own submission traces rays, not just one near it. A refit may be why: after a slow one
/// they pause, after a failed one there are no more, but for [`pause`].
pub(super) fn ended(nanos: u64, failed: bool, rays: impl FnOnce() -> bool) {
    if (failed || nanos > SLOW.load(Relaxed)) && BEGUN.load(Relaxed) {
        let pause = pause();
        let traces = pause.is_none() && !failed && rays();
        ended_at(second(), pause, nanos, failed, traces);
    }
}

pub(super) fn ended_at(now: u64, pause: Option<u64>, nanos: u64, failed: bool, rays: bool) {
    let grow = pause.is_none();
    if grow && !failed && !rays {
        frame_time::count(Metric::RtSlowOther, 1);
        return;
    }
    // One that ends in a pause only makes that longer.
    let ends = OFF_UNTIL.load(Relaxed);
    let begins = ends <= now;
    if grow && ends > 0 && ends.saturating_add(GROW[2]) <= now {
        PAUSED.store(0, Relaxed);
    }
    let paused = PAUSED.fetch_add(u32::from(begins), Relaxed) + u32::from(begins);
    frame_time::count(Metric::RtPauses, u64::from(begins));
    let grown = (GROW[0] << paused.saturating_sub(1).min(8)).min(GROW[1]);
    let seconds = pause.unwrap_or(grown);
    let for_good = seconds > 0 && (failed || paused > PAUSES);
    let until = if for_good { u64::MAX } else { now + seconds };
    let was = OFF_UNTIL.fetch_max(until, Relaxed);
    if begins || (for_good && was != u64::MAX) {
        tracing::warn!(
            failed,
            ms = nanos / 1_000_000,
            rays = (grow && !failed).then_some(rays),
            paused,
            seconds,
            for_good,
            "metal rt refit: off for a while, or for good, after a command buffer that was slow or failed"
        );
    }
}

/// Why an update, or a build, is a full one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// The title does not ask for an update.
    NotAsked,
    /// The update starts from another structure than the one at its destination.
    Source,
    /// A command buffer was slow or failed ([`ended`]), or an A/B phase holds refits back.
    Off,
    /// Nothing whole stands there that is this level's alone and was built to be refitted.
    New,
    /// Another count, format, flag or index buffer.
    Shape,
    /// Vertices Metal reads as they are: nothing reports on them.
    Format,
    Indices,
    /// The last full build reported on, or a refit since, had a corner that was not good.
    Dropped,
    /// The command buffer of a build or refit it stands on failed, or never ran.
    Lost,
    Settling,
    Due,
}

/// In their order, each with its counter on the `frame time:` line.
const WHYS: [(Why, Metric); 11] = [
    (Why::NotAsked, Metric::RtFullNotAsked),
    (Why::Source, Metric::RtFullSource),
    (Why::Off, Metric::RtFullOff),
    (Why::New, Metric::RtFullNew),
    (Why::Shape, Metric::RtFullShape),
    (Why::Format, Metric::RtFullFormat),
    (Why::Indices, Metric::RtFullIndices),
    (Why::Dropped, Metric::RtFullDropped),
    (Why::Lost, Metric::RtFullLost),
    (Why::Settling, Metric::RtFullSettling),
    (Why::Due, Metric::RtFullDue),
];

#[derive(Clone, Copy, Default)]
pub(super) struct Counts {
    pub(super) refits: u64,
    full: [u64; WHYS.len()],
    /// Builds and refits reported on, those that lost a corner, and a level's first builds of them.
    landed: u64,
    dropped: u64,
    dropped_first: u64,
}

impl Counts {
    pub(super) fn full(&self, why: Why) -> u64 {
        self.full[why as usize]
    }
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refits={}", self.refits)?;
        for (why, _) in WHYS {
            write!(f, " {why:?}={}", self.full(why))?;
        }
        write!(
            f,
            " reported={} dropped={} dropped_first={}",
            self.landed, self.dropped, self.dropped_first
        )
    }
}

/// What a call's decode passes say, once the GPU has run them: for each the sum of its indices and
/// the corners that were not good. Empty if they never ran.
pub(super) type Report = Arc<OnceLock<Box<[[u32; 2]]>>>;

/// Report buffers no command buffer writes.
#[derive(Default)]
pub(super) struct Spare(Mutex<Vec<RawBuffer>>);
// SAFETY: a Metal buffer may be used and let go on any thread, and the lock orders the uses.
unsafe impl Send for Spare {}
// SAFETY: as above.
unsafe impl Sync for Spare {}

impl Spare {
    /// A zeroed buffer for `n` passes.
    pub(super) fn take(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
        n: usize,
    ) -> Result<RawBuffer, Refusal> {
        let had = reuse(&mut self.0.lock().unwrap(), n * 8);
        let b = match had {
            Some(b) => b,
            None => raw_buffer(dev, n * 8, MTLResourceOptions::StorageModeShared)?,
        };
        (0..n).for_each(|i| write(&b, i * 8, [0u32; 2]));
        Ok(b)
    }

    /// The GPU has written `n` passes' words to `buffer` and is done with it.
    pub(super) fn land(&self, buffer: &RawBuffer, n: usize, report: &Report) {
        assert!(n * 8 <= buffer.length(), "a report past its buffer");
        // SAFETY: inside the shared buffer, checked above, whose command buffer has ended.
        let words =
            unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<[u32; 2]>(), n) };
        let tiny = words.iter().map(|[_, dropped]| u64::from(dropped >> 20));
        frame_time::count(Metric::RtTiny, tiny.sum());
        let _ = report.set(words.into());
        let mut spare = self.0.lock().unwrap();
        if spare.len() < SPARE_MOST {
            spare.push(buffer.clone());
        }
    }
}

/// A build or refit of a level, the passes of its call's report that are its own, and the full
/// build whose tree it has.
struct Waited {
    report: Report,
    passes: Range<usize>,
    of: u32,
    full: bool,
}

/// What a level's next update must match.
pub(super) struct Tree {
    /// Its last full build was made to be refitted.
    allowed: bool,
    shape: Vec<[u64; 6]>,
    reported: bool,
    waiting: Vec<Waited>,
    /// Full builds so far, and refits since.
    fulls: u32,
    refits: u32,
    /// The index sum of the last full build, and whether every corner was good in the last one
    /// reported on and the refits since.
    indices: Option<u32>,
    kept_all: Option<bool>,
    other_indices: bool,
    lost: bool,
    /// What Metal needs for this shape, and the usage it was asked for.
    pub(super) sizes: Option<(MTLAccelerationStructureUsage, MTLAccelerationStructureSizes)>,
}

/// What of `g` a refit cannot change, as Metal is told it, and all its [`Tree::sizes`] follow from.
fn shape(g: &Geometry) -> [u64; 6] {
    let unfit = |t: &[f32; 12]| !in_bounds(t) || linear(t) == [0.0; 9];
    let left_out = g.transform.as_ref().is_some_and(unfit);
    let flags = [g.opaque, g.swap, g.transform.is_some()];
    [
        flags
            .iter()
            .fold(g.stride, |all, &f| all << 1 | u64::from(f)),
        g.index_format.into(),
        g.vertex_format.into(),
        if left_out { 0 } else { g.triangles().into() },
        g.vertices.into(),
        if g.index_format == 0 { 0 } else { g.ib },
    ]
}

impl Tree {
    /// Takes in the reports that have landed.
    fn hear(&mut self, counts: &mut Counts) {
        for w in std::mem::take(&mut self.waiting) {
            let Some(words) = w.report.get() else {
                self.waiting.push(w);
                continue;
            };
            let Some(words) = words.get(w.passes.clone()) else {
                self.lost |= w.of == self.fulls;
                continue;
            };
            let sum = words
                .iter()
                .fold(0u32, |all, [i, _]| all.rotate_left(5) ^ i);
            let kept = words.iter().all(|[_, dropped]| dropped & 0xF_FFFF == 0);
            counts.landed += 1;
            counts.dropped += u64::from(!kept);
            counts.dropped_first += u64::from(w.full && !kept && w.of == 1);
            if w.full || (!kept && w.of == self.fulls) {
                self.kept_all = Some(kept);
            }
            if w.of == self.fulls {
                self.other_indices |= *self.indices.get_or_insert(sum) != sum;
            }
        }
    }

    /// `bunched` is the frame's number when full builds are made in every fourth frame only, a
    /// quarter of the levels in each: the first of a frame costs the GPU as much as the next
    /// 60,000 triangles.
    fn due(&self, dest: u64, bunched: Option<u32>) -> bool {
        let at = ((dest >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
        if let Some(frame) = bunched {
            return frame % 16 == at % 4 * 4 || self.refits >= 15;
        }
        // The first round is the shorter by the phase, each later one whole.
        self.refits
            >= if self.fulls == FIRST {
                MOST - at % (MOST + 1)
            } else {
                MOST
            }
    }

    fn why_full(&mut self, dest: u64, bunched: Option<u32>, counts: &mut Counts) -> Option<Why> {
        self.hear(counts);
        if !self.reported {
            Some(Why::Format)
        } else if self.lost {
            Some(Why::Lost)
        } else if self.other_indices {
            Some(Why::Indices)
        } else if self.kept_all == Some(false) {
            Some(Why::Dropped)
        } else if self.fulls < FIRST || self.kept_all.is_none() {
            Some(Why::Settling)
        } else {
            self.due(dest, bunched).then_some(Why::Due)
        }
    }
}

/// The tree `job` leaves at its destination, where `standing` was, and whether it is a refit's.
pub(super) fn next(
    job: &Job,
    geometries: &[Geometry],
    bunched: Option<u32>,
    standing: Option<Tree>,
    counts: &mut Counts,
) -> (Tree, bool) {
    let shape: Vec<_> = geometries.iter().map(shape).collect();
    let (same, other) = match standing {
        Some(t) if t.allowed && t.shape == shape => (Some(t), false),
        t => (None, t.is_some_and(|t| t.allowed)),
    };
    let mut tree = same.unwrap_or_else(|| Tree {
        allowed: false,
        reported: shape.iter().all(|s| s[3] == 0 || matches!(s[2], 6 | 16)),
        shape,
        waiting: Vec::new(),
        fulls: 0,
        refits: 0,
        indices: None,
        kept_all: None,
        other_indices: false,
        lost: false,
        sizes: None,
    });
    let update = ALLOW_UPDATE | PERFORM_UPDATE;
    let why = if job.flags & update != update {
        Some(Why::NotAsked)
    } else if job.source != Some(job.dest) {
        Some(Why::Source)
    } else if !may(false) {
        Some(Why::Off)
    } else if other {
        Some(Why::Shape)
    } else if tree.fulls == 0 {
        Some(Why::New)
    } else {
        tree.why_full(job.dest, bunched, counts)
    };
    match why {
        None => {
            counts.refits += 1;
            tree.refits += 1;
        }
        Some(why) => {
            counts.full[why as usize] += 1;
            frame_time::count(WHYS[why as usize].1, 1);
            tree.fulls = tree.fulls.saturating_add(1);
            tree.allowed = job.flags & ALLOW_UPDATE != 0 && may(false);
            (tree.refits, tree.indices) = (0, None);
            (tree.other_indices, tree.lost) = (false, false);
        }
    }
    (tree, why.is_none())
}

impl Tree {
    #[cfg(test)]
    pub(super) fn told(&self) -> bool {
        self.waiting.iter().all(|w| w.report.get().is_some())
    }

    /// The build or refit [`next`] chose has these passes of `report`.
    pub(super) fn wait_for(&mut self, report: &Report, passes: Range<usize>, refit: bool) {
        if !passes.is_empty() {
            self.waiting.push(Waited {
                report: report.clone(),
                passes,
                of: self.fulls,
                full: !refit,
            });
        }
    }
}

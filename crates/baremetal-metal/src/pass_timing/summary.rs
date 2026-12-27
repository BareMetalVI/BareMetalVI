//! `BAREMETAL_PASS_TIMING=summary`: where all of a frame's GPU time goes, by class of pass.
//!
//! The other mode names the slowest passes and programs, which hold under half of the time. This one
//! files every encoder of a submission, the host's own included, under what it is ([`Class`]), and
//! splits the time the GPU was busy by the stages that ran ([`shares`]). What is left is then a
//! figure too: `idle`, a command buffer on the GPU with none of its passes running. The waits that
//! make the GPU run dry are counted by who asked for them, and the time between command buffers by
//! whether the next one was committed yet ([`gaps`]).
//!
//! With `BAREMETAL_PASS_TIMING_BY_PROGRAM=1` every program is named too ([`Scene::list`]).

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::backend::BarrierBefore;

/// What a pass is filed under.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Class {
    /// A compute pass, by the fewest dispatches of its group: 1, 2, 10 or 100.
    Compute(u32),
    /// Our dispatch that checks a render pass's indirect records before the pass.
    Gates,
    /// Our descriptor translation ahead of a submission.
    Guest,
    /// Our ray-tracing structures (`BAREMETAL_METAL_RT`): the decodes of what builds read, then the
    /// builds and refits of bottom levels, then those of top levels.
    Decodes,
    Bottoms,
    Tops,
    Blit,
    Render { size: (usize, usize), colors: usize, depth: bool, samples: usize, draws: bool },
}

impl Class {
    pub(crate) fn compute(dispatches: usize) -> Class {
        Class::Compute(match dispatches {
            0..=1 => 1,
            2..=9 => 2,
            10..=99 => 10,
            _ => 100,
        })
    }

    /// The bits of [`shares`] its two stages count for.
    fn kinds(self) -> [usize; 2] {
        match self {
            Class::Render { .. } => [VERTEX, FRAGMENT],
            Class::Blit => [BLIT, BLIT],
            _ => [COMPUTE, COMPUTE],
        }
    }
}

impl fmt::Display for Class {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Class::Compute(1) => write!(f, "compute 1"),
            Class::Compute(100) => write!(f, "compute 100+"),
            Class::Compute(n) => write!(f, "compute {n}-{}", if *n == 2 { 9 } else { 99 }),
            Class::Gates => write!(f, "gates"),
            Class::Guest => write!(f, "guest descriptors"),
            Class::Decodes => write!(f, "structure decodes"),
            Class::Bottoms => write!(f, "structure bottoms"),
            Class::Tops => write!(f, "structure tops"),
            Class::Blit => write!(f, "blit"),
            Class::Render { size: (w, h), colors, depth, samples, draws } => {
                write!(f, "render {w}x{h} {colors}c{}", if *depth { "+d" } else { "" })?;
                if *samples > 1 {
                    write!(f, " {samples}x")?;
                }
                if *draws { Ok(()) } else { write!(f, " no draws") }
            }
        }
    }
}

/// What a pass holds, summed per class.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub(crate) struct Facts {
    /// Dispatches, draws or copies.
    pub(crate) jobs: usize,
    /// Barriers before dispatches: the title's, then the host's own (and the few a list requires).
    pub(crate) barriers: [usize; 2],
    /// Barriers that make indirect dispatches wait for the gate of their records.
    pub(crate) gates: usize,
    /// Attachments loaded and stored, and their bytes uncompressed.
    pub(crate) loads: (usize, usize),
    pub(crate) stores: (usize, usize),
    /// Of a pass that builds ray-tracing structures: how many of its jobs are refits.
    pub(crate) refits: Option<usize>,
}

impl Facts {
    pub(crate) fn jobs(jobs: usize) -> Facts {
        Facts { jobs, ..Facts::default() }
    }

    /// Of a compute pass's dispatches: the barrier before each, and whether it is indirect. Those
    /// between two barriers share one gate and one wait for it (`BAREMETAL_COMPUTE_BATCH_GATES`).
    pub(crate) fn compute(dispatches: impl Iterator<Item = (BarrierBefore, bool)>) -> Facts {
        let mut facts = Facts::default();
        let mut gated = false;
        for (before, indirect) in dispatches {
            facts.jobs += 1;
            if before.is_set() {
                facts.barriers[usize::from(!before.is_title())] += 1;
                gated = false;
            }
            facts.gates += usize::from(indirect && !gated);
            gated |= indirect;
        }
        facts
    }

    /// Of a render pass: `draws`, and per attachment its bytes and whether it is cleared. Every one is
    /// stored, and loaded unless cleared (`prepare_render_pass_desc`).
    pub(crate) fn render(draws: usize, attachments: impl Iterator<Item = (usize, bool)>) -> Facts {
        let mut facts = Facts::jobs(draws);
        for (bytes, cleared) in attachments {
            facts.stores = (facts.stores.0 + 1, facts.stores.1 + bytes);
            if !cleared {
                facts.loads = (facts.loads.0 + 1, facts.loads.1 + bytes);
            }
        }
        facts
    }

    fn add(&mut self, o: &Facts) {
        self.jobs += o.jobs;
        self.barriers[0] += o.barriers[0];
        self.barriers[1] += o.barriers[1];
        self.gates += o.gates;
        self.loads = (self.loads.0 + o.loads.0, self.loads.1 + o.loads.1);
        self.stores = (self.stores.0 + o.stores.0, self.stores.1 + o.stores.1);
    }
}

/// From, to, in nanoseconds of the clock of `GPUStartTime`.
pub(crate) type Span = (u64, u64);

/// A pass's programs with their dispatch or draw counts; empty for a pass that runs none of the title's.
pub(crate) type Programs = Vec<(usize, usize)>;

/// One sampled pass: a render pass's vertex and fragment stages, or another pass's whole time twice.
pub(crate) struct Timed<'a> {
    pub(crate) class: Class,
    pub(crate) facts: Facts,
    pub(crate) programs: &'a Programs,
    pub(crate) stages: [Span; 2],
}

/// A command buffer that ran, with passes or without: its scene and queue, when it was committed.
pub(crate) struct Buffer {
    pub(crate) scene: usize,
    pub(crate) queue: usize,
    pub(crate) committed: u64,
    pub(crate) on: Span,
}

/// The time between command buffers in which none ran, a figure for each such gap.
#[derive(Default, PartialEq, Debug)]
pub(crate) struct Gaps {
    all: Vec<u64>,
    /// Their part after the next buffer was committed: that one's wait is to blame, not the CPU.
    committed: u64,
    /// Those between two buffers of one queue.
    same_queue: u64,
}

/// The gaps between `buffers`, by the scene of the one that ends each. The buffer that ended last
/// stays, for the gap after it. Command buffers of the present and of texture uploads are not here:
/// one that runs in a gap counts as part of it.
pub(crate) fn gaps(buffers: &mut Vec<Buffer>) -> [Gaps; 3] {
    buffers.sort_by_key(|b| b.on.0);
    let mut out: [Gaps; 3] = Default::default();
    let mut last: Option<usize> = None;
    for (i, b) in buffers.iter().enumerate() {
        let before = last.map(|at| &buffers[at]);
        if let Some(before) = before
            && b.on.0 > before.on.1
        {
            let gap = b.on.0 - before.on.1;
            let to = &mut out[b.scene];
            to.all.push(gap);
            to.committed += gap - b.committed.saturating_sub(before.on.1).min(gap);
            to.same_queue += if before.queue == b.queue { gap } else { 0 };
        }
        if before.is_none_or(|before| b.on.1 > before.on.1) {
            last = Some(i);
        }
    }
    if let Some(at) = last {
        buffers.swap(0, at);
        buffers.truncate(1);
    }
    out
}

impl Gaps {
    /// The line of `frames` frames with so many command buffers, of them so many without a pass;
    /// `None` without a frame.
    pub(crate) fn line(&mut self, name: &str, frames: usize, [buffers, empty]: [usize; 2]) -> Option<String> {
        if frames == 0 {
            return None;
        }
        self.all.sort_unstable();
        let per = 1.0 / frames as f64;
        Some(format!(
            "scene={name} frames={frames} buffers={:.1} empty={:.1} gaps={:.1} ms={:.2} median_us={:.1} committed_ms={:.2} same_queue_ms={:.2}",
            per * buffers as f64,
            per * empty as f64,
            per * self.all.len() as f64,
            per * self.all.iter().sum::<u64>() as f64 / 1e6,
            self.all.get(self.all.len() / 2).map_or(0.0, |&ns| ns as f64 / 1e3),
            per * self.committed as f64 / 1e6,
            per * self.same_queue as f64 / 1e6,
        ))
    }
}

const VERTEX: usize = 1;
const FRAGMENT: usize = 2;
const COMPUTE: usize = 4;
const BLIT: usize = 8;
/// A command buffer on the GPU.
const BUFFER: usize = 16;

/// How long exactly the kinds of each bit set ran together: the time under any span, split 32 ways.
fn shares(spans: &[(Span, usize)]) -> [u64; 32] {
    let mut edges: Vec<(u64, bool, usize)> = Vec::with_capacity(2 * spans.len());
    for &((from, to), kind) in spans.iter().filter(|((from, to), _)| from < to) {
        edges.push((from, true, kind));
        edges.push((to, false, kind));
    }
    edges.sort_unstable();
    let mut out = [0u64; 32];
    let mut open = [0u32; 5];
    let (mut set, mut at) = (0usize, 0u64);
    for (t, starts, kind) in edges {
        out[set] += t - at;
        at = t;
        let n = &mut open[kind.trailing_zeros() as usize];
        *n = if starts { *n + 1 } else { *n - 1 };
        set = if *n > 0 { set | kind } else { set & !kind };
    }
    // Before the first span, and between spans that do not touch, nothing ran.
    out[0] = 0;
    out
}

/// What a program ran: dispatches or draws, the passes they were in, and its time, of which
/// `shared` is its part by count of passes with other programs, an estimate.
#[derive(Default)]
struct Program {
    runs: u64,
    passes: u64,
    time: u64,
    shared: u64,
}

#[derive(Default)]
struct Row {
    passes: usize,
    /// From the start of its first stage to the end of its last, then each stage's own.
    time: u64,
    stages: [u64; 2],
    facts: Facts,
}

/// The sampled frames of one scene since the last line.
#[derive(Default)]
pub(crate) struct Scene {
    /// Each frame's draws.
    pub(crate) frames: Vec<u64>,
    rows: BTreeMap<Class, Row>,
    spans: Vec<(Span, usize)>,
    buffers: usize,
    /// Time in a buffer before its first pass, between two, between the stages of one, after the last.
    gaps: [u64; 4],
    /// Passes and their time by length: under each of [`SIZES`], and the rest.
    sizes: [(usize, u64); SIZES.len() + 1],
    /// By the address of its pipeline.
    programs: HashMap<usize, Program>,
    /// Encoders that took no sample, or whose samples were lost.
    pub(crate) missed: usize,
}

/// Pass lengths in microseconds.
const SIZES: [u64; 7] = [10, 20, 50, 100, 200, 500, 1000];

/// Programs to a line of [`Scene::list`].
const LISTED: usize = 100;

/// The scene a frame of so many draws shows: `other`, the house or the streets around it.
pub(crate) const SCENES: [&str; 3] = ["other", "in", "out"];
pub(crate) fn scene(draws: u64) -> usize {
    match draws {
        5_500..=8_000 => 1,
        10_001.. => 2,
        _ => 0,
    }
}

impl Scene {
    /// Adds a command buffer that ran over `on`, with its sampled passes.
    pub(crate) fn add(&mut self, on: Span, mut passes: Vec<Timed<'_>>) {
        self.buffers += 1;
        self.spans.push((on, BUFFER));
        passes.sort_by_key(|p| p.stages[0].0);
        let mut end = None;
        for Timed { class, facts, programs, stages: [first, last] } in passes {
            let time = first.1.max(last.1) - first.0;
            let size = &mut self.sizes[SIZES.partition_point(|&us| time >= 1000 * us)];
            *size = (size.0 + 1, size.1 + time);
            let jobs: usize = programs.iter().map(|p| p.1).sum();
            for &(program, n) in programs {
                let part = time * n as u64 / jobs as u64;
                let p = self.programs.entry(program).or_default();
                p.runs += n as u64;
                p.passes += 1;
                p.time += part;
                p.shared += if programs.len() == 1 { 0 } else { part };
            }
            let row = self.rows.entry(class).or_default();
            row.passes += 1;
            row.time += time;
            row.facts.add(&facts);
            for ((span, kind), sum) in [first, last].into_iter().zip(class.kinds()).zip(&mut row.stages) {
                *sum += span.1 - span.0;
                self.spans.push((span, kind));
            }
            self.gaps[usize::from(end.is_some())] += first.0.saturating_sub(end.unwrap_or(on.0));
            self.gaps[2] += last.0.saturating_sub(first.1);
            end = end.max(Some(first.1.max(last.1)));
        }
        if let Some(end) = end {
            self.gaps[3] += on.1.saturating_sub(end);
        }
    }

    /// The scene's lines, per frame: the totals, every class with the longest first, the passes by
    /// length, and how much of the time the longest programs hold. `None` without a counted frame
    /// (`BAREMETAL_TRACE_FRAME_TIME` counts them).
    pub(crate) fn lines(&mut self, name: &str) -> Option<[String; 4]> {
        let frames = self.frames.len();
        if frames == 0 {
            return None;
        }
        self.frames.sort_unstable();
        let per = |n: usize| n as f64 / frames as f64;
        let ms = |ns: u64| per(1) * ns as f64 / 1e6;
        let mb = |bytes: usize| per(bytes) / 1e6;
        let shares = shares(&self.spans);
        let time = |want: &dyn Fn(usize) -> bool| ms((0..32).filter(|&set| want(set)).map(|set| shares[set]).sum());
        let any = |kind: usize| time(&|set| set & kind != 0);
        let mut all = Facts::default();
        let (mut passes, mut sum, mut empty) = (0, 0, (0, 0));
        for (class, row) in &self.rows {
            all.add(&row.facts);
            passes += row.passes;
            sum += row.time;
            if matches!(class, Class::Render { draws: false, .. }) {
                empty = (empty.0 + row.passes, empty.1 + row.time);
            }
        }
        let [head, between, inside, tail] = self.gaps.map(ms);
        let totals = format!(
            "scene={name} frames={frames} draws={} busy={:.2} idle={:.2} outside={:.2} vertex={:.2} fragment={:.2} compute={:.2} blit={:.2} \
             together={:.2} passes={:.1} sum={:.2} missed={:.1} no_draws={:.1} no_draws_ms={:.2} \
             gap_first={head:.2} gap_between={between:.2} gap_stages={inside:.2} gap_last={tail:.2} \
             barriers_title={:.1} barriers_ours={:.1} waits_gate={:.1} waits_encoder={:.1} waits_buffer={:.1} \
             loads={:.1} load_mb={:.1} stores={:.1} store_mb={:.1}",
            self.frames[frames / 2],
            any(BUFFER),
            ms(shares[BUFFER]),
            // Passes outside every buffer: 0, or the two clocks differ.
            time(&|set| set & BUFFER == 0),
            any(VERTEX),
            any(FRAGMENT),
            any(COMPUTE),
            any(BLIT),
            time(&|set| (set & !BUFFER).count_ones() > 1),
            per(passes),
            ms(sum),
            per(self.missed),
            per(empty.0),
            ms(empty.1),
            per(all.barriers[0]),
            per(all.barriers[1]),
            per(all.gates),
            per((passes + self.missed).saturating_sub(self.buffers)),
            per(self.buffers),
            per(all.loads.0),
            mb(all.loads.1),
            per(all.stores.0),
            mb(all.stores.1),
        );
        let mut rows: Vec<_> = self.rows.iter().collect();
        rows.sort_by_key(|(_, row)| std::cmp::Reverse(row.time));
        let mut classes = format!("scene={name}");
        for (class, Row { passes, time, stages, facts }) in rows {
            classes.push_str(&format!(" [{class}: ms={:.3} passes={:.1} jobs={:.1}", ms(*time), per(*passes), per(facts.jobs)));
            if let Class::Render { .. } = class {
                classes.push_str(&format!(" vertex={:.3} fragment={:.3}", ms(stages[0]), ms(stages[1])));
                classes.push_str(&format!(" load_mb={:.2} store_mb={:.2}", mb(facts.loads.1), mb(facts.stores.1)));
            }
            let waits = facts.barriers[0] + facts.barriers[1] + facts.gates;
            if waits > 0 {
                classes.push_str(&format!(" waits={:.1}", per(waits)));
            }
            classes.push(']');
        }
        let mut sizes = format!("scene={name}");
        for (i, &(passes, time)) in self.sizes.iter().enumerate() {
            let under = SIZES.get(i).map_or("longer".into(), |us| format!("<{us}us"));
            sizes.push_str(&format!(" [{under}: passes={:.1} ms={:.3}]", per(passes), ms(time)));
        }
        let mut longest: Vec<u64> = self.programs.values().map(|p| p.time).collect();
        longest.sort_unstable_by_key(|&time| std::cmp::Reverse(time));
        let all: u64 = longest.iter().sum();
        let shared: u64 = self.programs.values().map(|p| p.shared).sum();
        let mut programs = format!("scene={name} programs={} ms={:.2} one_program_ms={:.2}", longest.len(), ms(all), ms(all - shared));
        for n in [10, 20, 40, 80, 160, 320] {
            programs.push_str(&format!(" top{n}={:.2}", ms(longest.iter().take(n).sum())));
        }
        Some([totals, classes, sizes, programs])
    }

    /// Every program with its figures per frame, the longest first, over as many lines as it takes.
    pub(crate) fn list(&self, scene: &str, names: &BTreeMap<usize, String>) -> Vec<String> {
        let per = |n: u64| n as f64 / self.frames.len().max(1) as f64;
        let mut all: Vec<_> = self.programs.iter().collect();
        all.sort_unstable_by_key(|&(&at, p)| (std::cmp::Reverse(p.time), at));
        let parts = all.len().div_ceil(LISTED);
        let mut lines = Vec::with_capacity(parts);
        for (i, part) in all.chunks(LISTED).enumerate() {
            let mut line = format!("scene={scene} part={}/{parts}", i + 1);
            for &(at, p) in part {
                let name = names.get(at).cloned().unwrap_or_else(|| format!("{at:#x}"));
                line.push_str(&format!(" [{name}: ms={:.4} runs={:.3} passes={:.3}", per(p.time) / 1e6, per(p.runs), per(p.passes)));
                if p.shared > 0 {
                    line.push_str(&format!(" shared_ms={:.4}", per(p.shared) / 1e6));
                }
                line.push(']');
            }
            lines.push(line);
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn timed(class: Class, facts: Facts, programs: &Programs, stages: [(u64, u64); 2]) -> Timed<'_> {
        Timed { class, facts, programs, stages: stages.map(|(a, b)| (a * MS, b * MS)) }
    }

    #[test]
    fn a_gap_is_the_waits_from_the_commit_of_the_next_buffer_on() {
        let buffer = |queue, committed, on| Buffer { scene: 1, queue, committed, on };
        // 10..30 idle, committed long before; 40..50 idle, committed at 46 on another queue; the
        // third runs inside the second.
        let mut all = vec![buffer(7, 0, (30, 40)), buffer(7, 0, (0, 10)), buffer(7, 0, (32, 35)), buffer(8, 46, (50, 60))];
        let [_, mut house, _] = gaps(&mut all);
        assert_eq!(house, Gaps { all: vec![20, 10], committed: 20 + 4, same_queue: 20 });
        assert_eq!(all.len(), 1, "the last buffer stays");
        all.push(buffer(8, 90, (80, 81)));
        assert_eq!(gaps(&mut all)[1], Gaps { all: vec![20], committed: 0, same_queue: 20 });
        house.all = vec![2_000, 100_000, 300_000];
        let line = house.line("in", 2, [5, 3]).unwrap();
        assert_eq!(line, "scene=in frames=2 buffers=2.5 empty=1.5 gaps=1.5 ms=0.20 median_us=100.0 committed_ms=0.00 same_queue_ms=0.00");
        assert_eq!(house.line("in", 0, [0, 0]), None);
    }

    #[test]
    fn busy_time_is_split_by_what_ran_together() {
        let s = shares(&[((10, 100), BUFFER), ((20, 50), VERTEX), ((40, 80), FRAGMENT), ((45, 60), VERTEX), ((200, 210), BUFFER), ((7, 7), BLIT)]);
        assert_eq!(s[BUFFER], 10 + 20 + 10, "a buffer with no stage running, both buffers");
        assert_eq!(s[BUFFER | VERTEX], 20);
        assert_eq!(s[BUFFER | VERTEX | FRAGMENT], 20, "two overlapping vertex spans count once");
        assert_eq!(s[BUFFER | FRAGMENT], 20);
        assert_eq!(s.iter().sum::<u64>(), 90 + 10, "all of the busy time, and none of the time between");
    }

    #[test]
    fn a_compute_pass_counts_waits_by_who_asked() {
        use BarrierBefore::*;
        let pass = [(None, false), (Title, true), (None, true), (Required, false), (TitleBuffers, true)];
        let facts = Facts::compute(pass.into_iter());
        assert_eq!(facts, Facts { jobs: 5, barriers: [2, 1], gates: 2, ..Facts::default() }, "one gate wait between two barriers");
        assert_eq!(["1", "2-9", "10-99", "100+"], [1, 9, 33, 100].map(|n| Class::compute(n).to_string()[8..].to_string()).each_ref().map(|s| s.as_str()));
    }

    #[test]
    fn a_render_pass_loads_what_it_does_not_clear_and_stores_all() {
        let facts = Facts::render(3, [(100, false), (50, true)].into_iter());
        assert_eq!(facts, Facts { jobs: 3, loads: (1, 100), stores: (2, 150), ..Facts::default() });
    }

    #[test]
    fn draws_tell_the_scene() {
        assert_eq!([0, 5_499, 5_500, 8_000, 8_001, 10_000, 10_001].map(|d| SCENES[scene(d)]), ["other", "other", "in", "in", "other", "other", "out"]);
    }

    #[test]
    fn the_lines_are_per_frame_and_leave_no_time_out() {
        let main = Class::Render { size: (1280, 720), colors: 3, depth: true, samples: 1, draws: true };
        let clear = Class::Render { size: (64, 32), colors: 0, depth: true, samples: 4, draws: false };
        let mut s = Scene { frames: vec![6_600, 6_500], missed: 2, ..Scene::default() };
        assert!(Scene::default().lines("in").is_none(), "nothing to divide by");
        // 0..20: a compute pass of 4 ms after 1, a gap of 1, a render pass whose stages overlap for
        // 1, then 2 with nothing. Then a buffer of its own for a clear with a hole of 1 in it.
        s.add(
            (0, 20 * MS),
            vec![
                timed(main, Facts::render(10, [(2_000_000, false)].into_iter()), &vec![(70, 9), (71, 3)], [(6, 12), (11, 18)]),
                timed(Class::compute(2), Facts::compute([(BarrierBefore::Title, true), (BarrierBefore::Required, false)].into_iter()), &vec![(72, 2)], [(1, 5), (1, 5)]),
            ],
        );
        s.add((20 * MS, 24 * MS), vec![timed(clear, Facts::render(0, [(1_000_000, true)].into_iter()), &vec![], [(20, 21), (22, 24)])]);
        let [totals, classes, sizes, programs] = s.lines("in").unwrap();
        for want in [
            "scene=in frames=2 draws=6600 busy=12.00 idle=2.50 outside=0.00 vertex=3.50 fragment=4.50 compute=2.00 blit=0.00 together=0.50 ",
            " passes=1.5 sum=10.00 missed=1.0 no_draws=0.5 no_draws_ms=2.00 ",
            " gap_first=0.50 gap_between=0.50 gap_stages=0.50 gap_last=1.00 ",
            " barriers_title=0.5 barriers_ours=0.5 waits_gate=0.5 waits_encoder=1.5 waits_buffer=1.0 ",
            " loads=0.5 load_mb=1.0 stores=1.0 store_mb=1.5",
        ] {
            assert!(totals.contains(want), "{want:?} in {totals}");
        }
        assert_eq!(
            classes,
            "scene=in [render 1280x720 3c+d: ms=6.000 passes=0.5 jobs=5.0 vertex=3.000 fragment=3.500 load_mb=1.00 store_mb=1.00] \
             [compute 2-9: ms=2.000 passes=0.5 jobs=1.0 waits=1.5] \
             [render 64x32 0c+d 4x no draws: ms=2.000 passes=0.5 jobs=0.0 vertex=0.500 fragment=1.000 load_mb=0.00 store_mb=0.50]"
        );
        assert!(sizes.ends_with(" [<500us: passes=0.0 ms=0.000] [<1000us: passes=0.0 ms=0.000] [longer: passes=1.5 ms=10.000]"), "{sizes}");
        // 12 ms shared 9 to 3, and 4 ms: 9, 4 and 3 ms over two frames.
        assert_eq!(programs, "scene=in programs=3 ms=8.00 one_program_ms=2.00 top10=8.00 top20=8.00 top40=8.00 top80=8.00 top160=8.00 top320=8.00");
        let names = BTreeMap::from([(70, "vertex a pixel b".to_string()), (72, "compute c".to_string())]);
        assert_eq!(
            s.list("in", &names),
            ["scene=in part=1/1 [vertex a pixel b: ms=4.5000 runs=4.500 passes=0.500 shared_ms=4.5000] \
              [compute c: ms=2.0000 runs=1.000 passes=0.500] [0x47: ms=1.5000 runs=1.500 passes=0.500 shared_ms=1.5000]"]
        );
        let mut many = Scene { frames: vec![1], ..Scene::default() };
        let even: Programs = (0..20).map(|p| (p, 1)).collect();
        many.add((0, 40 * MS), vec![timed(Class::compute(20), Facts::jobs(20), &even, [(0, 40), (0, 40)])]);
        many.add((40 * MS, 41 * MS), vec![timed(Class::Blit, Facts::jobs(1), &vec![], [(40, 41), (40, 41)])]);
        assert!(many.lines("in").unwrap()[3].contains(" programs=20 ms=40.00 one_program_ms=0.00 top10=20.00 top20=40.00 "));
        let more: Programs = (0..=LISTED).map(|p| (p, 1)).collect();
        many.add((41 * MS, 42 * MS), vec![timed(Class::compute(LISTED + 1), Facts::jobs(LISTED + 1), &more, [(41, 42), (41, 42)])]);
        let list = many.list("in", &names);
        assert_eq!(list.iter().map(|line| line.matches(": ms=").count()).collect::<Vec<_>>(), [LISTED, 1], "every program once");
        assert!(list[1].starts_with("scene=in part=2/2 [0x64: ms=0.0099 "), "{}", list[1]);
    }
}

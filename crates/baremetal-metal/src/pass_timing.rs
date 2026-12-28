//! `BAREMETAL_PASS_TIMING=1`: GPU time per pass (#460), off by default.
//!
//! The host otherwise times whole command buffers (`GPUEndTime - GPUStartTime`), so a slow pass in
//! a world frame cannot be told from the others. With the switch, each compute, render and blit pass
//! of a submission gets two timestamp samples, at the start and the end of its encoder, through its
//! pass descriptor (`sampleBufferAttachments`; Apple GPUs sample at stage boundaries only, not
//! between dispatches or draws). `MTLCounterSampleBuffer`s that the command buffers share hold them;
//! when a command buffer completes, its samples are resolved and each pass's time is added to its key: the
//! names of its pipelines (or their addresses) and its dispatch or draw count. About every 10
//! seconds one `pass timing` line lists the passes that took the most GPU time since the last line,
//! with the total, the share of the command buffers' own GPU time that the passes cover and the
//! command buffers not sampled. A `pass timing by program` line follows: every timed pass's time
//! added to its programs (a pass of several programs is shared among them by dispatch or draw
//! count, an estimate), the longest first, with the share of the passes' time they hold.
//!
//! A device without timestamp counters at stage boundaries logs that once and times nothing. A
//! submission split into pieces (`BAREMETAL_PASSES_PER_BUFFER`), one whose sample buffer could not
//! be made and one the GPU failed are not timed: they are the `not sampled` count.
//!
//! GPU timestamps are converted to nanoseconds by the device's own correlation of its GPU and CPU
//! clocks (`sampleTimestamps:gpuTimestamp:`), taken when timing starts and again at each line.
//!
//! `=summary` files every pass under its class instead and accounts for all of the time ([`summary`]);
//! `=summary/8` samples one frame in eight. Both keep the encode thread (`BAREMETAL_ENCODE_THREAD`).
//! With `BAREMETAL_PASS_TIMING_BY_PROGRAM=1` they list every program.

mod summary;
pub(crate) mod watch;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;

pub(crate) use summary::{Class, Facts};
use summary::{Buffer, Programs, SCENES, Scene, Span, Timed, gaps, scene};

/// How often a `pass timing` line is logged.
const EVERY: Duration = Duration::from_secs(10);
/// Samples of a sample buffer: 32 KiB of timestamps, the most Metal takes. Command buffers share
/// one, since an M5 Pro makes only 32 sample buffers at a time and more command buffers are in flight.
const SAMPLES: usize = 4096;
/// How many passes a line names.
const TOP: usize = 12;
/// How many programs the `by program` line names.
const TOP_PROGRAMS: usize = 400;

/// Whether the switch is on.
pub(crate) fn asked() -> bool {
    asked_value(std::env::var("BAREMETAL_PASS_TIMING").ok().as_deref())
}

/// Whether the switch is on for `v`, its value: anything but unset, empty or `0`. A value meant as
/// an interval or a repeat count (`=12`) turns it on rather than off without a word.
fn asked_value(v: Option<&str>) -> bool {
    v.is_some_and(|v| !matches!(v.trim(), "" | "0"))
}

/// `summary` or `summary/N`: the summary, sampling one frame in N (every frame for a bad N).
fn summary_every(v: &str) -> Option<u64> {
    let n = v.trim().strip_prefix("summary")?;
    Some(n.strip_prefix('/').and_then(|n| n.parse().ok()).filter(|&n| n > 0).unwrap_or(1))
}

/// [`summary_every`] of the switch.
fn every() -> Option<u64> {
    static EVERY: OnceLock<Option<u64>> = OnceLock::new();
    *EVERY.get_or_init(|| summary_every(&std::env::var("BAREMETAL_PASS_TIMING").ok()?))
}

/// The frame being submitted, for the summary.
#[derive(Default)]
struct Frames {
    ended: u64,
    /// The last ended frame's draws: they tell the scene of the next.
    draws: u64,
    /// The sampled frames that ended since the last line: the scene they were filed under, their draws.
    sampled: Vec<(usize, u64)>,
    /// All frames that ended since the last line, by scene.
    all: [usize; 3],
}

static FRAMES: Mutex<Frames> = Mutex::new(Frames { ended: 0, draws: 0, sampled: Vec::new(), all: [0; 3] });

impl Frames {
    /// The scene to file the current frame's passes under, or `None` when it is not sampled.
    fn now(&self, every: u64) -> Option<usize> {
        self.ended.is_multiple_of(every).then(|| scene(self.draws))
    }

    fn end(&mut self, every: u64, draws: u64) {
        if let Some(scene) = self.now(every) {
            self.sampled.push((scene, draws));
        }
        self.all[scene(self.draws)] += 1;
        self.ended += 1;
        self.draws = draws;
    }
}

/// A frame of `draws` was presented.
pub(crate) fn frame_ended(draws: u64) {
    if let Some(every) = every() {
        FRAMES.lock().unwrap_or_else(PoisonError::into_inner).end(every, draws);
    } else if watch::asked().is_some_and(|watch| watch.every > 1) {
        FRAMES.lock().unwrap_or_else(PoisonError::into_inner).ended += 1;
    }
}

/// Whether the summary is on, and when each command buffer in flight was committed, by its address,
/// in nanoseconds of the clock of `GPUStartTime`.
static SUMMARY: AtomicBool = AtomicBool::new(false);
static COMMITTED: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

fn address(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> usize {
    std::ptr::from_ref(cb).cast::<u8>() as usize
}

/// `cb`, Metal's own and not a recording of it, is about to be committed.
pub(crate) fn committing(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
    if SUMMARY.load(Ordering::Relaxed) {
        let now = (objc2_quartz_core::CACurrentMediaTime() * 1e9) as u64;
        COMMITTED.lock().unwrap_or_else(PoisonError::into_inner).push((address(cb), now));
    }
}

/// The pipelines' names by address, for the summary's list: its lines are made where the device's
/// own (`pipe_names`) cannot be read.
static NAMES: Mutex<BTreeMap<usize, String>> = Mutex::new(BTreeMap::new());
/// Whether anything reads [`NAMES`]: the summary or the watch.
static NAMED: AtomicBool = AtomicBool::new(false);

/// The pipeline at `address` is called `name`.
pub(crate) fn name(address: usize, name: &str) {
    if NAMED.load(Ordering::Relaxed) {
        NAMES.lock().unwrap_or_else(PoisonError::into_inner).insert(address, name.to_string());
    }
}

/// What the timed passes added up to since the last line.
#[derive(Default)]
pub(crate) struct Totals {
    /// Per key: passes seen, GPU ticks.
    passes: HashMap<String, (u64, u64)>,
    /// Per program: dispatches or draws, GPU ticks (its share of each pass).
    programs: HashMap<String, (u64, f64)>,
    /// GPU ticks of the passes of several programs, shared among them by count.
    shared: u64,
    /// The command buffers' own GPU time (seconds) and how many there were.
    buffers: (f64, u64),
    /// Command buffers not sampled.
    unsampled: u64,
    /// The summary's, by [`scene`], and every command buffer for the gaps between them.
    scenes: [Scene; 3],
    ran: Vec<Buffer>,
    /// Command buffers by scene, and those of them without a pass (they only wait and signal).
    counts: [[usize; 2]; 3],
    since: Option<Instant>,
}

impl Totals {
    /// Adds one timed pass of `ticks`.
    fn add(&mut self, key: &Key, ticks: u64) {
        let e = self.passes.entry(key.text.clone()).or_default();
        e.0 += 1;
        e.1 += ticks;
        let all = key.programs.iter().map(|p| p.1).sum::<usize>().max(1) as f64;
        if key.programs.len() > 1 {
            self.shared += ticks;
        }
        for (name, n) in &key.programs {
            let share = ticks as f64 * *n as f64 / all;
            match self.programs.get_mut(name) {
                Some(e) => *e = (e.0 + *n as u64, e.1 + share),
                None => {
                    self.programs.insert(name.clone(), (*n as u64, share));
                }
            }
        }
    }
}

/// Counts a command buffer not sampled.
fn unsampled(totals: &Mutex<Totals>) {
    totals.lock().unwrap_or_else(PoisonError::into_inner).unsampled += 1;
}

type SampleBuffer = Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>;

/// Timing for one device.
pub(crate) struct PassTiming {
    set: Retained<ProtocolObject<dyn MTLCounterSet>>,
    totals: Arc<Mutex<Totals>>,
    /// The device's CPU (ns) and GPU clocks when timing started.
    start: (u64, u64),
    /// One frame in this many is sampled, for the summary or the watch.
    every: Option<u64>,
    /// `BAREMETAL_TRACE_GPU_FAILS=encoders` or `=times` ([`watch`]).
    watch: Option<watch::Asked>,
    /// Only the watch wants the samples: nothing is added up, and passes go the way they go untimed.
    quiet: bool,
    /// The sample buffer in use and how many of its samples are taken.
    pool: RefCell<Option<(SampleBuffer, usize)>>,
}

/// Two clocks read together: CPU in nanoseconds, GPU in its ticks.
pub(crate) fn clocks(dev: &ProtocolObject<dyn MTLDevice>) -> (u64, u64) {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    // SAFETY: both pointers are valid for one write each.
    unsafe {
        dev.sampleTimestamps_gpuTimestamp(std::ptr::NonNull::from(&mut cpu), std::ptr::NonNull::from(&mut gpu))
    };
    (cpu, gpu)
}

impl PassTiming {
    /// Timing on `dev` if the switch is on and the device can sample timestamps at stage
    /// boundaries; otherwise `None` (logged once when the switch is on).
    pub(crate) fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Option<PassTiming> {
        if !asked() {
            return Self::watching(dev, watch::asked()?);
        }
        let timing = Self::on(dev, every())?;
        // The watch reads what the summary samples; the other mode does not keep what each pass was.
        let watch = watch::asked().filter(|_| timing.every.is_some());
        Some(PassTiming { watch, ..timing })
    }

    /// Samples for the watch alone, as `BAREMETAL_TRACE_GPU_FAILS` asks when nothing else is timed.
    pub(crate) fn watching(dev: &ProtocolObject<dyn MTLDevice>, watch: watch::Asked) -> Option<PassTiming> {
        let set = Self::timestamps(dev)?;
        tracing::info!("gpu watch: on (BAREMETAL_TRACE_GPU_FAILS): {watch:?}");
        NAMED.store(true, Ordering::Relaxed);
        let every = Some(watch.every);
        Some(PassTiming { set, totals: Arc::default(), start: (0, 0), every, watch: Some(watch), quiet: true, pool: RefCell::default() })
    }

    /// [`Self::new`] whatever the switch says, with the summary of one frame in `every`, if any.
    pub(crate) fn on(dev: &ProtocolObject<dyn MTLDevice>, every: Option<u64>) -> Option<PassTiming> {
        let set = Self::timestamps(dev)?;
        tracing::info!("pass timing: on (BAREMETAL_PASS_TIMING); a line about every {}s", EVERY.as_secs());
        if every.is_some() && !crate::frame_time::enabled() {
            tracing::warn!("pass timing: the summary counts frames at the frame time line; set BAREMETAL_TRACE_FRAME_TIME");
        }
        SUMMARY.store(every.is_some(), Ordering::Relaxed);
        NAMED.store(every.is_some(), Ordering::Relaxed);
        Some(PassTiming { set, totals: Arc::default(), start: clocks(dev), every, watch: None, quiet: false, pool: RefCell::default() })
    }

    /// The counters both need, if the device can sample them at stage boundaries.
    pub(crate) fn timestamps(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
        if !dev.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
            tracing::warn!("pass timing: this GPU samples no counters at stage boundaries; nothing is timed");
            return None;
        }
        // SAFETY: a static string of the framework.
        let wanted = unsafe { MTLCommonCounterSetTimestamp };
        let sets = dev.counterSets()?;
        let set = (0..sets.count()).map(|i| sets.objectAtIndex(i)).find(|s| s.name().to_string() == wanted.to_string());
        if set.is_none() {
            tracing::warn!("pass timing: this GPU has no timestamp counter set; nothing is timed");
        }
        set
    }

    /// Whether passes are timed for a report, and so must go the ways that take samples. The watch
    /// leaves every pass its way.
    pub(crate) fn reports(&self) -> bool {
        !self.quiet
    }

    /// Whether the next command buffer asks Metal for a report on each encoder.
    pub(crate) fn asks_status(&self) -> bool {
        self.watch.is_some_and(|watch| watch.status)
            && self.every.is_some_and(|every| FRAMES.lock().unwrap_or_else(PoisonError::into_inner).now(every).is_some())
    }

    /// Whether passes may be recorded for the encode thread, which then makes the encoders.
    pub(crate) fn records(&self) -> bool {
        self.every.is_some()
    }

    /// Samples for a command buffer of `passes` passes.
    pub(crate) fn samples(&self, dev: &ProtocolObject<dyn MTLDevice>, passes: usize) -> Option<Samples> {
        if passes == 0 {
            return None;
        }
        // The summary samples four times a pass, and our own encoders too: one more with a pass (its
        // gates, or the copy after a clear), two with a submission (guest descriptors, refused fills).
        let (filed, each, passes) = match self.every {
            None => (Filed::Named(Vec::new()), 2, passes),
            Some(every) => {
                let scene = FRAMES.lock().unwrap_or_else(PoisonError::into_inner).now(every)?;
                (Filed::Classed { scene, passes: Vec::new(), missed: 0 }, 4, 2 * passes + 2)
            }
        };
        let mut pool = self.pool.borrow_mut();
        let (mut bufs, base) = pool.take().filter(|p| p.1 < SAMPLES).map_or((Vec::new(), 0), |(buf, used)| (vec![buf], used));
        let end = base + each * passes;
        while bufs.len() * SAMPLES < end {
            let d = MTLCounterSampleBufferDescriptor::new();
            d.setCounterSet(Some(&self.set));
            d.setStorageMode(MTLStorageMode::Shared);
            // SAFETY: Metal checks the count against its own limit.
            unsafe { d.setSampleCount(SAMPLES) };
            match dev.newCounterSampleBufferWithDescriptor_error(&d) {
                Ok(buf) => bufs.push(buf),
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!("pass timing: no sample buffer: {}", e.localizedDescription()));
                    self.unsampled();
                    return None;
                }
            }
        }
        *pool = bufs.last().map(|buf| (buf.clone(), end - (bufs.len() - 1) * SAMPLES));
        Some(Samples { bufs, base, filed, cap: passes, ends: self.quiet })
    }

    /// Counts a command buffer not sampled (a submission split into pieces, say).
    pub(crate) fn unsampled(&self) {
        unsampled(&self.totals);
    }

    /// Each key's passes and GPU ticks since the last line, and the command buffers counted.
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> (Vec<(String, u64, u64)>, u64) {
        let t = self.totals.lock().unwrap();
        (t.passes.iter().map(|(k, &(n, ticks))| (k.clone(), n, ticks)).collect(), t.buffers.1)
    }

    /// The summary's lines as if two frames had ended, with the line of their gaps and the list of
    /// programs, once `buffers` command buffers have completed.
    #[cfg(test)]
    pub(crate) fn summary(&self, buffers: usize) -> Option<([String; 4], String, Vec<String>)> {
        let mut t = self.totals.lock().unwrap();
        (t.counts[0][0] >= buffers).then(|| {
            t.scenes[0].frames = vec![1; 2];
            let counts = t.counts[0];
            let idle = gaps(&mut t.ran)[0].line(SCENES[0], 2, counts).unwrap();
            (t.scenes[0].lines(SCENES[0]).unwrap(), idle, t.scenes[0].list(SCENES[0], &NAMES.lock().unwrap()))
        })
    }

    /// What to move into the completed handler of command buffer `serial` of `queue` with so many
    /// passes and these `samples` of them.
    pub(crate) fn sink(
        &self,
        dev: &Retained<ProtocolObject<dyn MTLDevice>>,
        (queue, serial): (usize, u64),
        passes: usize,
        samples: Option<Samples>,
    ) -> Sink {
        let samples = samples.map(Arc::new);
        let watched = samples.clone().filter(|_| self.watch.is_some()).map(|samples| watch::Watched::new(serial, samples));
        let scene = self.every.filter(|_| !self.quiet).map(|_| scene(FRAMES.lock().unwrap_or_else(PoisonError::into_inner).draws));
        let samples = samples.filter(|_| !self.quiet);
        Sink { totals: self.totals.clone(), dev: dev.clone(), start: self.start, queue, empty: passes == 0, scene, samples, watched }
    }
}

/// What the sampled passes of a command buffer are filed under.
enum Filed {
    Named(Vec<Key>),
    /// For the summary: the scene, each pass, and the encoders that took no sample.
    Classed { scene: usize, passes: Vec<(Class, Facts, Programs)>, missed: usize },
}

/// The samples of one command buffer's passes, in order: from `base` on in the first buffer, which
/// it may share with the command buffers before it, and through the others.
pub(crate) struct Samples {
    bufs: Vec<SampleBuffer>,
    base: usize,
    filed: Filed,
    cap: usize,
    /// Keep of a pass's programs only the first and the last, found without a walk over its jobs.
    ends: bool,
}

// SAFETY: the sample buffers may be used from any thread, and nothing changes the rest once the
// command buffer is committed.
unsafe impl Send for Samples {}
// SAFETY: as above.
unsafe impl Sync for Samples {}

impl Samples {
    /// The buffer of sample `i`, and its index there.
    fn at(&self, i: usize) -> (&ProtocolObject<dyn MTLCounterSampleBuffer>, usize) {
        let i = self.base + i;
        (&self.bufs[i / SAMPLES], i % SAMPLES)
    }

    /// The first sample of the next pass, filed under `key`, or for the summary under its class,
    /// facts and programs; `None` when full.
    fn next(&mut self, key: impl FnOnce(&Programs) -> Key, class: Class, facts: Facts, programs: Programs) -> Option<usize> {
        match &mut self.filed {
            Filed::Named(keys) => {
                (keys.len() < self.cap).then(|| keys.push(key(&programs)))?;
                Some(2 * (keys.len() - 1))
            }
            Filed::Classed { passes, missed, .. } if passes.len() >= self.cap => {
                *missed += 1;
                None
            }
            Filed::Classed { passes, .. } => {
                passes.push((class, facts, programs));
                Some(4 * (passes.len() - 1))
            }
        }
    }

    /// What to keep of the next pass's programs, whose jobs run `ids`.
    fn programs(&self, mut ids: impl DoubleEndedIterator<Item = usize>) -> Programs {
        if self.ends {
            return ids.next().into_iter().chain(ids.next_back()).map(|id| (id, 1)).collect();
        }
        tally(ids)
    }

    /// Of a compute pass's jobs, `count` of them: all the summary adds up, or for the watch how many.
    pub(crate) fn facts(&self, count: usize, all: impl FnOnce() -> Facts) -> Facts {
        if self.ends { Facts::jobs(count) } else { all() }
    }

    /// Counts an encoder that takes no sample.
    pub(crate) fn miss(&mut self) {
        if let Filed::Classed { missed, .. } = &mut self.filed {
            *missed += 1;
        }
    }

    /// A compute pass descriptor that samples the next pass, whose dispatches run `programs`
    /// (addresses that `name` names).
    pub(crate) fn compute(
        &mut self,
        dispatch_type: MTLDispatchType,
        programs: impl DoubleEndedIterator<Item = usize>,
        name: impl Fn(usize) -> String,
        facts: Facts,
    ) -> Option<Retained<MTLComputePassDescriptor>> {
        let key = |p: &Programs| key("compute", "dispatches", facts.jobs, &named(p, name));
        let programs = self.programs(programs);
        let a = self.next(key, Class::compute(facts.jobs), facts, programs)?;
        Some(self.compute_at(a, dispatch_type))
    }

    /// As [`Self::compute`] for an encoder of our own, which only the summary samples.
    pub(crate) fn ours(&mut self, class: Class, jobs: usize) -> Option<Retained<MTLComputePassDescriptor>> {
        if matches!(self.filed, Filed::Named(_)) {
            return None;
        }
        let a = self.next(|_| unreachable!("the summary has no keys"), class, Facts::jobs(jobs), Vec::new())?;
        Some(self.compute_at(a, MTLDispatchType::Serial))
    }

    fn compute_at(&self, a: usize, dispatch_type: MTLDispatchType) -> Retained<MTLComputePassDescriptor> {
        let d = MTLComputePassDescriptor::computePassDescriptor();
        d.setDispatchType(dispatch_type);
        let (buf, a) = self.at(a);
        // SAFETY: index 0 of the attachment array always exists; the indices are inside the buffer.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(buf));
            s.setStartOfEncoderSampleIndex(a);
            s.setEndOfEncoderSampleIndex(a + 1);
        }
        d
    }

    /// A blit pass descriptor that samples the next pass, of `ops` copies and fills.
    pub(crate) fn blit(&mut self, ops: usize) -> Option<Retained<MTLBlitPassDescriptor>> {
        let a = self.next(|_| key("blit", "ops", ops, &[]), Class::Blit, Facts::jobs(ops), Vec::new())?;
        let (buf, a) = self.at(a);
        let d = MTLBlitPassDescriptor::blitPassDescriptor();
        // SAFETY: as for `compute`.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(buf));
            s.setStartOfEncoderSampleIndex(a);
            s.setEndOfEncoderSampleIndex(a + 1);
        }
        Some(d)
    }

    /// As [`Self::compute`] for our own dispatches that decode what structure builds read.
    pub(crate) fn decodes(&mut self, jobs: usize) -> Option<Retained<MTLComputePassDescriptor>> {
        let key = |_: &Programs| key("structures", "decodes", jobs, &[]);
        let a = self.next(key, Class::Decodes, Facts::jobs(jobs), Vec::new())?;
        Some(self.compute_at(a, MTLDispatchType::Concurrent))
    }

    /// A pass descriptor that samples the next pass, of `builds` ray-tracing structures, `refits` of
    /// them refits, all top levels or all bottom ones.
    pub(crate) fn structures(&mut self, builds: usize, refits: usize, top: bool) -> Option<Retained<MTLAccelerationStructurePassDescriptor>> {
        let key = |_: &Programs| key("structures", if refits > 0 { "refits" } else { "builds" }, builds, &[]);
        let a = self.next(key, if top { Class::Tops } else { Class::Bottoms }, Facts { refits: Some(refits), ..Facts::jobs(builds) }, Vec::new())?;
        let (buf, a) = self.at(a);
        let d = MTLAccelerationStructurePassDescriptor::accelerationStructurePassDescriptor();
        // SAFETY: as for `compute`.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(buf));
            s.setStartOfEncoderSampleIndex(a);
            s.setEndOfEncoderSampleIndex(a + 1);
        }
        Some(d)
    }

    /// Samples the next pass, a render pass described by `d` whose draws run `programs`: from the
    /// start of its vertex stage to the end of its fragment stage, and for the summary where the
    /// two part.
    pub(crate) fn render(
        &mut self,
        d: &MTLRenderPassDescriptor,
        programs: impl DoubleEndedIterator<Item = usize>,
        name: impl Fn(usize) -> String,
        (class, facts): (Class, Facts),
    ) {
        let key = |p: &Programs| key("render", "draws", facts.jobs, &named(p, name));
        let programs = self.programs(programs);
        let Some(a) = self.next(key, class, facts, programs) else { return };
        let (buf, a) = self.at(a);
        let (vertex_end, fragment_start, end) = match self.filed {
            Filed::Named(_) => (MTLCounterDontSample, MTLCounterDontSample, a + 1),
            Filed::Classed { .. } => (a + 1, a + 2, a + 3),
        };
        // SAFETY: as for `compute`; `MTLCounterDontSample` takes no sample.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(buf));
            s.setStartOfVertexSampleIndex(a);
            s.setEndOfVertexSampleIndex(vertex_end);
            s.setStartOfFragmentSampleIndex(fragment_start);
            s.setEndOfFragmentSampleIndex(end);
        }
    }

    /// The first `n` samples: all of a completed command buffer's, 0 for what a running one has not
    /// come to yet.
    fn ticks(&self, n: usize) -> Vec<u64> {
        let mut all = Vec::with_capacity(n);
        while all.len() < n {
            let (from, (buf, at)) = (all.len(), self.at(all.len()));
            let len = (SAMPLES - at).min(n - from);
            // SAFETY: the range is inside the buffer; the GPU writes a sample whole.
            let data = unsafe { buf.resolveCounterRange(NSRange::new(at, len)) };
            let data = data.map_or_else(Vec::new, |d| d.to_vec());
            all.extend(data.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())));
            all.resize(from + len, 0);
        }
        all
    }
}

/// From sample `a` to sample `b`. An omitted or failed sample reads 0 or `MTLCounterErrorValue` (all
/// ones); one that went backwards is dropped, never subtracted.
fn span(ticks: &[u64], a: usize, b: usize) -> Option<Span> {
    let (a, b) = (*ticks.get(a)?, *ticks.get(b)?);
    (a != 0 && b != u64::MAX && a <= b).then_some((a, b))
}

/// The sampled passes of the summary: a stage that left no sample is empty, at the other's start.
/// Those that left none at all are counted instead.
fn timed<'a>(passes: &'a [(Class, Facts, Programs)], ticks: &[u64]) -> (Vec<Timed<'a>>, usize) {
    let all: Vec<_> = passes
        .iter()
        .enumerate()
        .filter_map(|(i, &(class, facts, ref programs))| {
            let first = span(ticks, 4 * i, 4 * i + 1);
            let last = if let Class::Render { .. } = class { span(ticks, 4 * i + 2, 4 * i + 3) } else { first };
            let at = first.or(last)?.0;
            Some(Timed { class, facts, programs, stages: [first.unwrap_or((at, at)), last.unwrap_or((at, at))] })
        })
        .collect();
    let lost = passes.len() - all.len();
    (all, lost)
}

/// Adds a completed command buffer's passes to the totals, and logs a line when one is due.
pub(crate) struct Sink {
    /// The command buffer's queue, whether it has no pass, and for the summary its scene.
    queue: usize,
    empty: bool,
    scene: Option<usize>,
    totals: Arc<Mutex<Totals>>,
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    start: (u64, u64),
    /// Its samples, if any of its passes were sampled, and the watch over them.
    samples: Option<Arc<Samples>>,
    watched: Option<watch::Watched>,
}

impl Sink {
    /// The command buffer `done` has completed.
    pub(crate) fn done(&self, done: &ProtocolObject<dyn MTLCommandBuffer>) {
        if let Some(watched) = &self.watched {
            watched.landed(done);
        }
        let (start, end, failed) = (done.GPUStartTime(), done.GPUEndTime(), done.error().is_some());
        if let Some(scene) = self.scene {
            let mut all = COMMITTED.lock().unwrap_or_else(PoisonError::into_inner);
            let at = all.iter().position(|c| c.0 == address(done));
            if let Some((_, committed)) = at.map(|at| all.swap_remove(at))
                && !failed
                && start > 0.0
            {
                let on = ((start * 1e9) as u64, (end * 1e9) as u64);
                let buffer = Buffer { scene, queue: self.queue, committed, on };
                let mut t = self.totals.lock().unwrap_or_else(PoisonError::into_inner);
                t.ran.push(buffer);
                t.counts[scene][0] += 1;
                t.counts[scene][1] += usize::from(self.empty);
            }
        }
        match &self.samples {
            Some(_) if failed => self.unsampled(),
            Some(samples) => self.add(samples, start, end),
            None => {}
        }
    }

    /// `gpu_start` and `gpu_end`: the command buffer's `GPUStartTime` and `GPUEndTime`.
    fn add(&self, samples: &Samples, gpu_start: f64, gpu_end: f64) {
        let lock = || self.totals.lock().unwrap_or_else(PoisonError::into_inner);
        let mut t = match &samples.filed {
            Filed::Named(keys) => {
                let ticks = samples.ticks(2 * keys.len());
                let mut t = lock();
                for (i, k) in keys.iter().enumerate() {
                    if let Some((a, b)) = span(&ticks, 2 * i, 2 * i + 1) {
                        t.add(k, b - a);
                    }
                }
                t
            }
            Filed::Classed { scene, passes, missed } => {
                let (passes, lost) = timed(passes, &samples.ticks(4 * passes.len()));
                let mut t = lock();
                // An Apple GPU's ticks are nanoseconds of the clock of `GPUStartTime` (the GPU test).
                t.scenes[*scene].add(((gpu_start * 1e9) as u64, (gpu_end * 1e9) as u64), passes);
                t.scenes[*scene].missed += missed + lost;
                t
            }
        };
        t.buffers.0 += gpu_end - gpu_start;
        t.buffers.1 += 1;
        let since = *t.since.get_or_insert_with(Instant::now);
        if since.elapsed() < EVERY {
            return;
        }
        if let Filed::Classed { .. } = samples.filed {
            let mut idle = gaps(&mut t.ran);
            let ran = std::mem::take(&mut t.ran);
            let mut done = std::mem::replace(&mut *t, Totals { since: Some(Instant::now()), ran, ..Totals::default() });
            drop(t);
            let mut frames = FRAMES.lock().unwrap_or_else(PoisonError::into_inner);
            let (sampled, all) = (std::mem::take(&mut frames.sampled), std::mem::take(&mut frames.all));
            drop(frames);
            for (scene, draws) in sampled {
                done.scenes[scene].frames.push(draws);
            }
            for (i, name) in SCENES.into_iter().enumerate() {
                if let Some([totals, classes, sizes, programs]) = done.scenes[i].lines(name) {
                    tracing::info!("pass timing summary: {totals} buffers_failed={}", done.unsampled);
                    tracing::info!("pass timing classes: {classes}");
                    tracing::info!("pass timing sizes: {sizes}");
                    tracing::info!("pass timing programs: {programs}");
                    if std::env::var_os("BAREMETAL_PASS_TIMING_BY_PROGRAM").is_some() {
                        // Made before the loop: a new pipeline's name does not wait for the log.
                        let list = done.scenes[i].list(name, &NAMES.lock().unwrap_or_else(PoisonError::into_inner));
                        for line in list {
                            tracing::info!("pass timing list: {line}");
                        }
                    }
                }
                if let Some(line) = idle[i].line(name, all[i], done.counts[i]) {
                    tracing::info!("pass timing gaps: {line}");
                }
            }
            return;
        }
        let ns_per_tick = ns_per_tick(self.start, clocks(&self.dev));
        let (line, programs) = report(&t, ns_per_tick);
        *t = Totals { since: Some(Instant::now()), ..Totals::default() };
        drop(t);
        tracing::info!("pass timing: {line}");
        tracing::info!("pass timing by program: {programs}");
    }

    /// Counts a command buffer not sampled (one the GPU failed).
    pub(crate) fn unsampled(&self) {
        unsampled(&self.totals);
    }
}

/// Nanoseconds per GPU tick from two readings of both clocks (1 when the GPU clock did not move).
fn ns_per_tick(a: (u64, u64), b: (u64, u64)) -> f64 {
    let (cpu, gpu) = (b.0.saturating_sub(a.0), b.1.saturating_sub(a.1));
    if gpu == 0 { 1.0 } else { cpu as f64 / gpu as f64 }
}

/// The lines for `t`: the total, the share of command-buffer time, the command buffers not sampled,
/// then the top passes; and the programs, longest first.
fn report(t: &Totals, ns_per_tick: f64) -> (String, String) {
    let ms = |ticks: f64| ticks * ns_per_tick / 1e6;
    let mut passes: Vec<(&String, u64, f64)> = t.passes.iter().map(|(k, &(n, ticks))| (k, n, ms(ticks as f64))).collect();
    passes.sort_by(|a, b| b.2.total_cmp(&a.2));
    let total: f64 = passes.iter().map(|p| p.2).sum();
    let buffers_ms = t.buffers.0 * 1e3;
    let share = if buffers_ms > 0.0 { 100.0 * total / buffers_ms } else { 0.0 };
    let mut line = format!(
        "{:.1} ms in {} passes over {} command buffers ({:.1} ms, {share:.0}% covered), {} not sampled; top:",
        total,
        passes.iter().map(|p| p.1).sum::<u64>(),
        t.buffers.1,
        buffers_ms,
        t.unsampled
    );
    for (k, n, ms) in passes.iter().take(TOP) {
        line.push_str(&format!(" [{ms:.2} ms x{n}: {k}]"));
    }
    let mut programs: Vec<(&String, u64, f64)> = t.programs.iter().map(|(k, &(n, ticks))| (k, n, ms(ticks))).collect();
    programs.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
    let named: f64 = programs.iter().take(TOP_PROGRAMS).map(|p| p.2).sum();
    let pct = |part: f64| if total > 0.0 { 100.0 * part / total } else { 0.0 };
    let mut by = format!(
        "{} programs; the top {} hold {:.0}% of {total:.1} ms; {:.0}% is from passes of several programs, shared by count:",
        programs.len(),
        programs.len().min(TOP_PROGRAMS),
        pct(named),
        pct(ms(t.shared as f64)),
    );
    for (k, n, ms) in programs.iter().take(TOP_PROGRAMS) {
        by.push_str(&format!(" [{ms:.2} ms x{n}: {k}]"));
    }
    (line, by)
}

/// What a pass is filed under: its key, and its programs with their dispatch or draw counts.
pub(crate) struct Key {
    text: String,
    programs: Vec<(String, usize)>,
}

/// The key of a pass: its pipelines' names (or addresses), each once with its count, and what it
/// holds in all (`what`: "dispatches", "draws", "ops"). A pass of no pipeline (a blit, a render
/// pass that only clears) is filed under its kind as a program.
fn key(kind: &str, what: &str, count: usize, pipes: &[(String, usize)]) -> Key {
    let mut k = format!("{kind} {count} {what}");
    for (name, n) in pipes.iter().take(4) {
        k.push_str(&format!(" {name}x{n}"));
    }
    if pipes.len() > 4 {
        k.push_str(&format!(" +{}", pipes.len() - 4));
    }
    let programs = if pipes.is_empty() { vec![(format!("{kind} (no pipeline)"), 1)] } else { pipes.to_vec() };
    Key { text: k, programs }
}

/// The names of a pass's programs, with their counts.
fn named(programs: &Programs, name: impl Fn(usize) -> String) -> Vec<(String, usize)> {
    programs.iter().map(|&(p, n)| (name(p), n)).collect()
}

/// Counts the distinct values of `ids`, in first-seen order.
fn tally(ids: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut seen: Vec<(usize, usize)> = Vec::new();
    for k in ids {
        match seen.iter_mut().find(|(p, _)| *p == k) {
            Some((_, n)) => *n += 1,
            None => seen.push((k, 1)),
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_for_any_value_but_zero() {
        assert!(!asked_value(None), "unset is off");
        assert!(!asked_value(Some("")), "empty is off");
        assert!(!asked_value(Some("0")), "0 is off");
        assert!(!asked_value(Some(" 0 ")), "0 with spaces is off");
        assert!(asked_value(Some("1")), "1 is on");
        assert!(asked_value(Some("12")), "a value meant as a count is on, not silently off");
        assert!(asked_value(Some("true")), "any other value is on");
        let every = ["summary", " summary/8 ", "summary/0", "summary/x", "1", "0", ""].map(summary_every);
        assert_eq!(every, [Some(1), Some(8), Some(1), Some(1), None, None, None]);
        assert!(asked_value(Some("summary/8")));
    }

    #[test]
    fn one_frame_in_n_is_sampled_and_filed_under_the_scene_before_it() {
        let mut f = Frames::default();
        let mut now = Vec::new();
        for draws in [6_000, 6_100, 12_000, 12_100] {
            now.push(f.now(2));
            f.end(2, draws);
        }
        assert_eq!(now, [Some(0), None, Some(1), None]);
        assert_eq!(f.sampled, [(0, 6_000), (1, 12_000)], "a frame's draws go where its passes went");
        assert_eq!(f.all, [1, 2, 1]);
    }

    #[test]
    fn a_pass_without_all_its_samples_keeps_what_it_has_or_is_counted() {
        let render = || (Class::Render { size: (8, 8), colors: 1, depth: false, samples: 1, draws: true }, Facts::default(), vec![]);
        let blit = || (Class::Blit, Facts::jobs(1), vec![]);
        let none = u64::MAX;
        let ticks = [10, 20, 30, 40, /* fragment only */ 0, 0, 50, 60, 70, 80, 0, 0, /* nothing */ none, none, none, none, 90, 85, 0, 0];
        let passes = [render(), render(), blit(), render(), blit()];
        let (all, lost) = timed(&passes, &ticks);
        assert_eq!(all.iter().map(|t| t.stages).collect::<Vec<_>>(), [[(10, 20), (30, 40)], [(50, 50), (50, 60)], [(70, 80), (70, 80)]]);
        assert_eq!(lost, 2);
    }

    #[test]
    fn the_report_ranks_passes_by_time_and_shares_the_buffers_time() {
        let mut t = Totals::default();
        let slow = key("compute", "dispatches", 1, &[("slow".into(), 1)]);
        t.add(&slow, 1_500_000);
        t.add(&slow, 1_500_000);
        t.add(&key("blit", "ops", 1, &[]), 1_000_000);
        t.buffers = (0.008, 2);
        t.unsampled = 3;
        let (line, _) = report(&t, 1.0);
        assert!(
            line.starts_with("4.0 ms in 3 passes over 2 command buffers (8.0 ms, 50% covered), 3 not sampled"),
            "{line}"
        );
        let slow = line.find("slowx1").unwrap();
        let blit = line.find("blit 1 ops").unwrap();
        assert!(slow < blit, "the longest first: {line}");
    }

    #[test]
    fn every_pass_adds_to_its_programs_shared_by_count() {
        let mut t = Totals::default();
        // 4 ms over 3 dispatches of a and 1 of b; then 2 ms of b alone; then a 1 ms blit.
        t.add(&key("compute", "dispatches", 4, &[("a".into(), 3), ("b".into(), 1)]), 4_000_000);
        t.add(&key("compute", "dispatches", 2, &[("b".into(), 2)]), 2_000_000);
        t.add(&key("blit", "ops", 5, &[]), 1_000_000);
        let (_, by) = report(&t, 1.0);
        assert!(
            by.starts_with("3 programs; the top 3 hold 100% of 7.0 ms; 57% is from passes of several programs"),
            "{by}"
        );
        let a = by.find("[3.00 ms x3: a]").expect(&by);
        let b = by.find("[3.00 ms x3: b]").expect(&by);
        let blit = by.find("[1.00 ms x1: blit (no pipeline)]").expect(&by);
        assert!(a < b && b < blit, "the longest first, ties by name: {by}");
    }

    #[test]
    fn keys_name_each_pipeline_once_with_its_count() {
        let t = tally([5, 7, 5, 5].into_iter());
        assert_eq!(t, vec![(5, 3), (7, 1)]);
        let pipes: Vec<(String, usize)> = t.iter().map(|&(k, n)| (format!("p{k}"), n)).collect();
        assert_eq!(key("render", "draws", 4, &pipes).text, "render 4 draws p5x3 p7x1");
    }

    #[test]
    fn ticks_convert_by_the_two_clocks() {
        assert_eq!(ns_per_tick((100, 10), (300, 110)), 2.0);
        assert_eq!(ns_per_tick((100, 10), (300, 10)), 1.0);
    }
}

//! `BAREMETAL_MERGE_DRAWS`: neighbouring mesh draws that differ only in their user data run as one draw.
//! Apple7 and Apple8 have no mesh stage in hardware: every mesh draw takes about 4 us of GPU time,
//! whatever is in it (measured on an M1 Max, #1233).
//!
//! A run of draws becomes one draw of its pipeline's merged variant (`emit::Options::merged_draws`),
//! which finds each thread group's draw in a draw table. That happens to the pass before anything is
//! encoded ([`Metal::merge_pass`]), so every way to encode a pass sees an ordinary indirect draw. Its
//! record is a job ([`MERGED`], kind 7 of the gate kernel): the kernel adds up the draws' groups, which
//! it alone knows, and writes each draw's first group into the table. A run of direct draws needs none.
//!
//! A variant is translated and compiled on a worker the first time two neighbours ask for it
//! ([`RenderPipeline::merge_with`]); until then the draws stay apart.
//!
//! The design follows ZverDVD's `VICTORY_MERGE_DRAWS` (Animacustoms/ZverDVD_M1_Max, GPL-3.0-or-later).

use super::*;
use baremetal_backend::backend::{RootLayout, RootParam};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Draws in a run at most: the merged program finds its draw in seven steps.
pub(super) const RUN_MOST: usize = 128;

/// Where a stage's user data lies in its arguments: the bytes of the first root constants. `None`
/// without a layout, whose arguments are not known.
pub(super) fn user_bytes(layout: Option<&RootLayout>) -> Option<[usize; 2]> {
    let mut at = 0usize;
    for p in &layout?.params {
        if let RootParam::Constants { dwords, .. } = p {
            return Some([at, at + 4 * *dwords as usize]);
        }
        at = at.next_multiple_of(8) + 8;
    }
    Some([0, 0])
}

/// Whether `a` and `b` are the same outside `user`.
fn same(a: &[u8], b: &[u8], user: Option<[usize; 2]>) -> bool {
    a == b
        || user
            .filter(|u| a.len() == b.len() && u[1] <= a.len())
            .is_some_and(|[from, to]| a[..from] == b[..from] && a[to..] == b[to..])
}

/// Whether `b` can run in one draw with `a` before it: they differ in their user data at most.
fn joins(a: &Draw<'_, Metal>, b: &Draw<'_, Metal>) -> bool {
    fn fragment<'a>(d: &Draw<'a, Metal>) -> &'a [u8] {
        d.fragment_root.unwrap_or(d.root)
    }
    let [mesh, pixel] = b.pipeline.user;
    // Not Metal's state alone: pipelines that differ in what a draw sets (culling, depth) share it.
    std::ptr::eq(a.pipeline, b.pipeline)
        && a.topology == b.topology
        && a.state == b.state
        && heap_key(&a.heaps) == heap_key(&b.heaps)
        && same(a.root, b.root, mesh)
        // Without arguments of its own the pixel stage reads the mesh stage's.
        && ((a.fragment_root.is_none() && b.fragment_root.is_none()) || same(fragment(a), fragment(b), pixel))
}

/// The kind of a merged run's record.
pub(crate) const MERGED_KIND: u32 = 7;
/// The groups of a merged indirect draw, whose record is a job for the gate kernel.
pub(super) const MERGED: DrawCall = DrawCall::Mesh {
    groups: [u32::MAX, 1, 1],
};

/// The gate kernel's part for [`MERGED_KIND`], put before `GATE`.
pub(super) const GATE_RUN: &str = r#"
#include <metal_stdlib>
using namespace metal;
static void gate_run(device const uint *record, device uint *out) {
    // A merged run of mesh draws (`merge_draws`): the record is a job of `n` draws, its draw
    // table's address, then for each draw its record's address (bit 30 of the high word: of kind
    // 4) or, with all bits set above it, its groups. Out go each draw's first group and their sum.
    uint n = min(record[0], 128u), sum = 0u;
    device uint *table = reinterpret_cast<device uint *>(as_type<ulong>(uint2(record[1], record[2])));
    for (uint i = 0u; i < n; i++) {
        uint2 e = uint2(record[4u + 2u * i], record[5u + 2u * i]);
        uint groups = e.x;
        if (e.y != 0xffffffffu) {
            bool console = (e.y & 0x40000000u) != 0u;
            e.y &= 0xffffu;
            device const uint *r = reinterpret_cast<device const uint *>(as_type<ulong>(e));
            uint3 g = uint3(r[0], r[1], r[2]);
            if (console || (g.y == 0u && g.z == 0u)) { g.yz = 1u; }
            ulong plane = ulong(g.x) * g.y;
            groups = plane <= 4194304ul && plane * g.z <= 4194304ul ? uint(plane * g.z) : 0u;
        }
        table[8u + i] = sum;
        // The most groups Metal takes in a grid; a draw past it is left out, not half drawn.
        sum += sum + groups <= 1048575u ? groups : 0u;
    }
    table[8u + n] = sum;
    out[0] = sum; out[1] = 1u; out[2] = 1u;
    out[3] = sum; out[4] = 1u; out[5] = 1u;
}
"#;

impl OwnedDesc {
    /// `d` but for its stages' DXIL.
    pub(super) fn without_stages(d: &RenderPipelineDesc<'_>) -> OwnedDesc {
        let mesh = d.mesh.as_ref().map(|m| MeshPipelineDesc {
            mesh: &[],
            more: &[],
            ..*m
        });
        OwnedDesc::of(&RenderPipelineDesc {
            vs: &[],
            ps: None,
            mesh,
            ..*d
        })
    }
}

/// The merged programs of a mesh pipeline, with the arguments they are converted for: the plain
/// ones' and then the draw table's address.
pub struct Stages {
    pub mesh: Vec<u8>,
    pub pixel: Option<Vec<u8>>,
    pub mesh_layout: Option<RootLayout>,
    pub pixel_layout: Option<RootLayout>,
}
/// Makes them, on the worker.
pub type Source = Box<dyn FnOnce() -> Result<Stages, String> + Send>;

/// Whether an A/B phase has it off.
static HELD: AtomicBool = AtomicBool::new(false);

/// Whether the run has the switch on: pipelines are then given their variants' sources.
pub fn merges() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::MERGE_DRAWS)
}

/// An A/B phase's choice; `None`: the launch's.
pub fn set_merge_draws(on: Option<bool>) {
    HELD.store(on == Some(false), Relaxed);
}

/// What a worker hands back.
struct Compiled {
    pso: RenderState,
    mesh: MeshDispatch,
    statics: [Option<StaticSamplers>; 2],
    /// Where each stage's arguments hold the draw table's address; `None`: it reads no user data.
    table: [Option<usize>; 2],
}
struct Work {
    source: Source,
    desc: OwnedDesc,
    compiler: crate::metal::Compiler,
}
#[derive(Default)]
struct Job {
    work: Mutex<Option<Work>>,
    made: Mutex<Option<Result<Compiled, String>>>,
    /// 0 not asked for, 1 with the worker, 2 made or refused.
    state: AtomicU8,
}
// SAFETY: Metal's pipeline states, buffers and samplers may be used from any thread; each side has
// what is inside only under its lock.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// A mesh pipeline's merged variant.
pub(super) struct Variant {
    job: Arc<Job>,
    made: std::cell::OnceCell<Option<Merged>>,
}
pub(super) struct Merged {
    pipeline: Box<RenderPipeline>,
    table: [Option<usize>; 2],
}

impl Work {
    fn run(mut self) -> Result<Compiled, String> {
        let stages = (self.source)()?;
        let (msc, dev) = (&self.compiler.msc, &self.compiler.dev);
        let slot = (
            baremetal_shader::emit::ROOT_CBV_SPACE,
            u32::from(baremetal_shader::emit::DRAW_TABLE),
        );
        let table = |l: &Option<RootLayout>| -> Result<Option<usize>, String> {
            let Some(l) = l else { return Ok(None) };
            let at = msc.locations(l).map_err(|e| e.to_string())?;
            Ok(at.iter().find(|p| (p.1, p.2) == slot).map(|p| p.3 as usize))
        };
        let table = [table(&stages.mesh_layout)?, table(&stages.pixel_layout)?];
        if table == [None; 2] {
            return Err("it reads no user data".into());
        }
        let statics = |l: &Option<RootLayout>| Metal::static_samplers_of(dev, msc, l.as_ref());
        let statics = [
            statics(&stages.mesh_layout)?,
            statics(&stages.pixel_layout)?,
        ];
        let mesh = self.desc.mesh.as_mut().ok_or("not a mesh pipeline")?;
        (mesh.mesh, mesh.layout) = (stages.mesh, stages.mesh_layout.clone());
        (self.desc.ps, self.desc.ps_layout) = (stages.pixel, stages.pixel_layout);
        self.desc.vs_layout = stages.mesh_layout;
        let (pso, mesh) = self.compiler.render(&self.desc.desc())?;
        let mesh = mesh
            .filter(|m| !m.object && m.more.is_empty())
            .ok_or("no plain mesh pipeline")?;
        Ok(Compiled {
            pso,
            mesh,
            statics,
            table,
        })
    }
}

/// Hands `job` to the worker, which makes one variant after the other.
fn ask(job: &Arc<Job>) {
    static WORKER: OnceLock<Mutex<std::sync::mpsc::Sender<Arc<Job>>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (to, jobs) = std::sync::mpsc::channel::<Arc<Job>>();
        let run = move || {
            let mut counts = [0u32; 2];
            for job in jobs {
                let work = job.work.lock().unwrap_or_else(PoisonError::into_inner).take();
                let made = objc2::rc::autoreleasepool(|_| work.map_or(Err("no source".into()), Work::run));
                let refused = made.as_ref().err().cloned();
                counts[usize::from(refused.is_some())] += 1;
                if let Some(why) = &refused {
                    tracing::info!("merge draws: a pipeline without a merged variant, its draws stay apart: {why}");
                }
                if (counts[0] + counts[1]).is_multiple_of(50) {
                    tracing::info!("merge draws: variants made={} refused={}", counts[0], counts[1]);
                }
                *job.made.lock().unwrap_or_else(PoisonError::into_inner) = Some(made);
                job.state.store(2, std::sync::atomic::Ordering::Release);
            }
        };
        let _ = std::thread::Builder::new().name("merge-draws".into()).spawn(run);
        Mutex::new(to)
    });
    job.state.store(1, Relaxed);
    let _ = worker
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .send(job.clone());
}

impl Metal {
    /// Gives `pipeline` the source of its merged variant, unless it has one or cannot take one.
    pub fn merge_with(&self, pipeline: &RenderPipeline, source: impl FnOnce() -> Source) {
        let plain = pipeline
            .mesh
            .as_ref()
            .is_some_and(|m| !m.object && m.more.is_empty());
        let (true, None, Ok(compiler)) = (plain, pipeline.merge.get(), self.compiler()) else {
            return;
        };
        let Some(desc) = pipeline.merge_desc.take() else {
            return;
        };
        let job = Job {
            work: Mutex::new(Some(Work {
                source: source(),
                desc: *desc,
                compiler,
            })),
            ..Job::default()
        };
        let _ = pipeline.merge.set(Variant {
            job: Arc::new(job),
            made: std::cell::OnceCell::new(),
        });
    }
}

/// Merged runs made so far, for the tests.
pub static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl RenderPipeline {
    /// Whether the merged variant is made (`Some(false)`: refused); `None`: not yet, or never asked for.
    pub fn merge_ready(&self) -> Option<bool> {
        let v = self.merge.get()?;
        (v.job.state.load(std::sync::atomic::Ordering::Acquire) == 2)
            .then(|| self.merged().is_some())
    }

    /// Asks for the merged variant now, for the tests.
    pub fn merge_ask(&self) {
        self.merged();
    }

    /// The merged variant if it is ready; asked for if it was not yet.
    fn merged(&self) -> Option<&Merged> {
        let v = self.merge.get()?;
        if let Some(made) = v.made.get() {
            return made.as_ref();
        }
        match v.job.state.load(std::sync::atomic::Ordering::Acquire) {
            0 => ask(&v.job),
            2 => {
                let made = v
                    .job
                    .made
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                let made = made
                    .and_then(Result::ok)
                    .filter(|c| Some(c.mesh.threads) == self.mesh.as_ref().map(|m| m.threads));
                return v
                    .made
                    .get_or_init(|| made.map(|c| self.variant(c)))
                    .as_ref();
            }
            _ => {}
        }
        None
    }

    fn variant(&self, c: Compiled) -> Merged {
        let [vs_static, ps_static] = c.statics;
        let pipeline = Box::new(RenderPipeline {
            pso: c.pso,
            depth: self.depth.clone(),
            cull: self.cull,
            raster: self.raster,
            stencil: self.stencil,
            targetless: self.targetless,
            mesh: Some(c.mesh),
            object_static: None,
            vs_static,
            ps_static,
            user: self.user,
            merge: std::cell::OnceCell::new(),
            merge_desc: std::cell::Cell::new(None),
        });
        Merged {
            pipeline,
            table: c.table,
        }
    }
}

/// What the merged draws of a submission borrow, kept until its work is done.
#[derive(Default)]
struct Kept {
    draws: Vec<Draw<'static, Metal>>,
    bytes: Vec<Box<[u8]>>,
    resources: Vec<Box<[&'static Buffer]>>,
}

/// Draw tables and jobs: shared memory handed out in pieces, given again once the GPU is done with it.
type Slab = (Rc<Buffer>, *mut u8);
#[derive(Default)]
pub(crate) struct Tables {
    active: Option<(Slab, usize)>,
    /// Filled, and what was merged, since the last submission.
    slabs: Vec<Slab>,
    kept: Vec<Kept>,
    in_flight: VecDeque<(u64, Vec<Slab>, Vec<Kept>)>,
    ready: Vec<Slab>,
}
const SLAB: usize = 1 << 20;

impl Tables {
    fn alloc(&mut self, metal: &Metal, bytes: usize) -> Result<(Rc<Buffer>, *mut u8), String> {
        let bytes = bytes.next_multiple_of(16);
        if bytes > SLAB {
            return Err("a draw table over 1 MiB".into());
        }
        if let Some((slab, used)) = &mut self.active
            && *used + bytes <= SLAB
        {
            let at = slab.1.wrapping_add(*used);
            *used += bytes;
            return Ok((slab.0.clone(), at));
        }
        self.slabs.extend(self.active.take().map(|a| a.0));
        let slab = match self.ready.pop() {
            Some(s) => s,
            None => {
                let (b, at) = metal.host_buffer(SLAB)?;
                (Rc::new(b), at)
            }
        };
        self.active = Some((slab.clone(), bytes));
        Ok(slab)
    }

    /// A submission is on its way: what it used waits for `mark`.
    pub(super) fn retire(&mut self, mark: u64) {
        if !self.slabs.is_empty() || !self.kept.is_empty() {
            // The slab in use may be read by this submission; it is only filled further.
            self.in_flight.push_back((
                mark,
                std::mem::take(&mut self.slabs),
                std::mem::take(&mut self.kept),
            ));
        }
        while self.in_flight.front().is_some_and(|f| work_done(f.0)) {
            self.ready
                .extend(self.in_flight.pop_front().into_iter().flat_map(|f| f.1));
        }
        self.ready.truncate(16);
    }
}

fn copy(d: &Draw<'static, Metal>) -> Draw<'static, Metal> {
    Draw {
        heaps: Heaps { ..d.heaps },
        ..*d
    }
}

/// Whether a draw can be one of a run: groups in x alone and no count that the GPU reads.
fn candidate(d: &Draw<'_, Metal>) -> bool {
    let DrawCall::Mesh { groups: [_, y, z] } = d.call else {
        return false;
    };
    d.pipeline.merge.get().is_some()
        && d.pipeline.cull.is_some()
        && d.count.is_none()
        && (d.indirect.is_some() || (y, z) == (1, 1))
}

/// The table and, for a run with a record, the job behind it: dwords, laid out as
/// `emit::Options::merged_draws` and the gate kernel's kind 7 read them.
struct Layout {
    first: [usize; 2],
    dwords: [usize; 2],
    job: usize,
    all: usize,
}

impl Layout {
    fn of(draws: usize, dwords: [usize; 2]) -> Layout {
        let mesh = (8 + draws + 1).next_multiple_of(4);
        let pixel = mesh + draws * dwords[0];
        let job = (pixel + draws * dwords[1]).next_multiple_of(4);
        Layout {
            first: [mesh, pixel],
            dwords,
            job,
            all: job + 4 + 2 * draws,
        }
    }
}

impl Metal {
    /// `rp` with each run of neighbours that differ only in their user data as one draw; `None` if no
    /// run can be merged. What it borrows of this is kept until the work made so far is done.
    pub(super) fn merge_pass<'a>(
        &self,
        rp: &'a RenderPass<'_, Metal>,
        set_on_queue: bool,
    ) -> Result<Option<RenderPass<'a, Metal>>, String> {
        if !merges() || HELD.load(Relaxed) || rp.draws.len() < 2 {
            return Ok(None);
        }
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut from = 0;
        let mut taken = 0;
        for k in 1..=rp.draws.len() {
            let goes_on = k < rp.draws.len()
                && k - from < RUN_MOST
                && candidate(&rp.draws[k])
                && candidate(&rp.draws[k - 1])
                && joins(&rp.draws[k - 1], &rp.draws[k]);
            if !goes_on {
                if k - from > 1 && rp.draws[from].pipeline.merged().is_some() {
                    runs.push((from, k - from));
                    taken += k - from;
                }
                from = k;
            }
        }
        if runs.is_empty() {
            return Ok(None);
        }
        let mut kept = Kept {
            draws: Vec::with_capacity(rp.draws.len() - taken + runs.len()),
            ..Kept::default()
        };
        // SAFETY: only the lifetimes change. The caller's draws stay as they are for as long as the
        // pass that is made of these is read, by the same promise it gives for `rp`; the boxes of
        // `kept` and its slabs stay until the work made so far is done, which is later.
        let title = unsafe {
            std::mem::transmute::<&[Draw<'_, Metal>], &'static [Draw<'static, Metal>]>(rp.draws)
        };
        let mut tables = self.merge_tables.borrow_mut();
        let mut next = 0;
        for &(from, n) in &runs {
            kept.draws.extend(title[next..from].iter().map(copy));
            next = from + n;
            let draw = self.merged_run(&title[from..next], set_on_queue, &mut tables, &mut kept)?;
            kept.draws.push(draw);
        }
        kept.draws.extend(title[next..].iter().map(copy));
        frame_time::count(Metric::MergedDraws, taken as u64);
        frame_time::count(Metric::MergedRuns, runs.len() as u64);
        RUNS.fetch_add(runs.len() as u64, Relaxed);
        // The title's draws are counted, not ours.
        frame_time::count(Metric::Draws, (taken - runs.len()) as u64);
        // SAFETY: as above; a vector's draws do not move with it.
        let draws: &'static [Draw<'static, Metal>] =
            unsafe { std::mem::transmute(&kept.draws[..]) };
        tables.kept.push(kept);
        Ok(Some(RenderPass {
            color: rp.color.iter().map(|c| ColorTarget { ..*c }).collect(),
            depth: rp.depth.as_ref().map(|d| DepthTarget { ..*d }),
            draws,
            barrier_before: rp.barrier_before,
        }))
    }

    /// The one draw that `run` becomes.
    fn merged_run(
        &self,
        run: &'static [Draw<'static, Metal>],
        set_on_queue: bool,
        tables: &mut Tables,
        kept: &mut Kept,
    ) -> Result<Draw<'static, Metal>, String> {
        let first = &run[0];
        let merged = first.pipeline.merged().expect("asked before");
        let roots = |d: &Draw<'static, Metal>| [Some(d.root), d.fragment_root];
        // A stage that reads its draw's user data, and the bytes that holds.
        let user: [Option<[usize; 2]>; 2] = std::array::from_fn(|s| {
            merged.table[s]
                .and(first.pipeline.user[s])
                .filter(|_| roots(first)[s].is_some())
        });
        if (0..2).any(|s| merged.table[s].is_some() && user[s].is_none()) {
            return Err("a merged stage without its arguments".into());
        }
        let l = Layout::of(run.len(), user.map(|u| u.map_or(0, |u| (u[1] - u[0]) / 4)));
        let (buffer, at) = tables.alloc(self, 4 * l.all)?;
        let words = at.cast::<u32>();
        // SAFETY: `l.all` dwords at `at`, which no GPU work reads yet.
        let put = |k: usize, w: u32| unsafe {
            debug_assert!(k < l.all);
            words.add(k).write(w);
        };
        let head = [
            run.len(),
            l.dwords[0],
            l.first[0],
            l.dwords[1],
            l.first[1],
            0,
            0,
            0,
        ];
        head.iter().enumerate().for_each(|(k, &w)| put(k, w as u32));
        for (s, u) in user.iter().enumerate() {
            let Some([from, to]) = *u else { continue };
            for (n, d) in run.iter().enumerate() {
                let row = &roots(d)[s]
                    .ok_or("a draw without the arguments of the one before it")?
                    [from..to];
                // SAFETY: a row of the table, as laid out.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        words.add(l.first[s] + n * l.dwords[s]).cast::<u8>(),
                        row.len(),
                    )
                };
            }
        }
        // SAFETY: the buffer is kept as `kept` is (`Tables::retire`).
        let held: &'static Buffer = unsafe { &*Rc::as_ptr(&buffer) };
        let address = held.gpu_address_at(at);
        let mut sum = 0u32;
        put(l.job, run.len() as u32);
        put(l.job + 1, address as u32);
        put(l.job + 2, (address >> 32) as u32);
        put(l.job + 3, 0);
        for (n, d) in run.iter().enumerate() {
            let DrawCall::Mesh { groups } = d.call else {
                unreachable!()
            };
            put(8 + n, sum);
            let entry = match d.indirect {
                None => {
                    sum = sum.saturating_add(groups[0]);
                    [groups[0], u32::MAX]
                }
                Some((b, record)) => {
                    let record = b.gpu_address_at(record);
                    // Bit 30: the console's record, whose second and third words are no counts (kind 4).
                    [
                        record as u32,
                        (record >> 32) as u32 | u32::from(groups == [0, 1, 1]) << 30,
                    ]
                }
            };
            put(l.job + 4 + 2 * n, entry[0]);
            put(l.job + 5 + 2 * n, entry[1]);
        }
        put(8 + run.len(), sum);
        // A grid over Metal's limit goes to the kernel, which leaves out what is past it.
        let direct = sum <= 1_048_575 && run.iter().all(|d| d.indirect.is_none());
        let mut args = |s: usize| -> Option<&'static [u8]> {
            let plain = roots(first)[s]?;
            let Some(to) = merged.table[s] else {
                return Some(plain);
            };
            let mut b = vec![0; to + 8];
            b[..plain.len().min(to)].copy_from_slice(&plain[..plain.len().min(to)]);
            b[to..].copy_from_slice(&address.to_le_bytes());
            kept.bytes.push(b.into());
            // SAFETY: the box's bytes stay where they are as long as `kept`.
            kept.bytes
                .last()
                .map(|b| unsafe { &*std::ptr::from_ref::<[u8]>(b) })
        };
        let (root, fragment_root) = (args(0).unwrap_or(first.root), args(1));
        // Those of all its draws that no residency set of the queue holds, their records' (which the gate kernel
        // reads by address: `GateRecord::reads`), and the table's.
        let mut resources: Vec<&'static Buffer> = first.resources.to_vec();
        let records = run.iter().filter_map(|d| d.indirect.map(|(b, _)| b));
        for b in run[1..]
            .iter()
            .flat_map(|d| d.resources.iter().copied())
            .chain(records)
        {
            if !(set_on_queue && b.is_resident()) && !resources.iter().any(|r| std::ptr::eq(*r, b))
            {
                resources.push(b);
            }
        }
        resources.push(held);
        kept.resources.push(resources.into());
        let list = kept.resources.last().expect("pushed");
        // SAFETY: as for the arguments; the pipeline lives as long as the title's draws.
        let (resources, pipeline) = unsafe {
            (
                &*std::ptr::from_ref::<[&'static Buffer]>(list),
                &*std::ptr::from_ref::<RenderPipeline>(&merged.pipeline),
            )
        };
        Ok(Draw {
            pipeline,
            root,
            fragment_root,
            resources,
            call: if direct {
                DrawCall::Mesh {
                    groups: [sum, 1, 1],
                }
            } else {
                MERGED
            },
            indirect: (!direct).then(|| (held, at.wrapping_add(4 * l.job).cast_const())),
            ..copy(first)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_data_is_the_first_root_constants() {
        let c = |dwords| RootParam::Constants {
            register: 0,
            space: 0,
            dwords,
        };
        let v = RootParam::Srv {
            register: 1,
            space: 0,
        };
        let of = |params: Vec<RootParam>| {
            user_bytes(Some(&RootLayout {
                params,
                ..Default::default()
            }))
        };
        assert_eq!(of(vec![c(5), v]), Some([0, 20]));
        assert_eq!(of(vec![v, c(2)]), Some([8, 16]));
        assert_eq!(of(vec![v]), Some([0, 0]));
        assert_eq!(user_bytes(None), None);
    }

    #[test]
    fn only_a_difference_in_the_user_data_joins() {
        let a = [1u8, 2, 3, 4, 9, 9, 9, 9];
        let (mut user, mut view) = (a, a);
        user[1] = 7;
        view[6] = 7;
        assert!(same(&a, &a, None));
        assert!(same(&a, &user, Some([0, 4])));
        assert!(!same(&a, &view, Some([0, 4])));
        assert!(!same(&a, &user, None));
        assert!(!same(&a, &a[..4], Some([0, 4])));
        assert!(!same(&a, &user, Some([0, 12])));
    }
}

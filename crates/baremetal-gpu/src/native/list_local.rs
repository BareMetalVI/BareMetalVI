//! List-local descriptor binds, resets, and cached pipeline lookups on macOS (#127).
//!
//! `Title` and `NativeList` hold non-atomic `Rc`s (`NativeHeap`, `ComputePso`, `RenderPipeline`,
//! `Binding`, `Texture`). To record `SetDescriptorHeaps`, `Set*RootDescriptorTable`, `Reset`, and
//! warm-cache draws/dispatches under a list's own mutex without taking `TITLE`:
//! - Published heaps and pipelines wrap their `Rc`s in `Arc<TitleOwned<T>>`: worker threads only
//!   clone/drop the outer `Arc`, and if the last `Arc` drops outside `TITLE`, `Drop` moves the
//!   inner `Rc` by value onto `RETIRED` without touching its refcount.
//! - `Reset` moves the old `TitleList` onto `RETIRED` by value (`std::mem::take`).
//! - Every `TITLE` acquisition drains `RETIRED`, and `with_list` / `submit` materialize pending
//!   list-local binds and commands under `TITLE` before `segments` snapshots the list.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use baremetal_backend::resources::{DrawCall, DrawState, Format, GraphicsBackend, Topology};
use baremetal_metal::metal::Metal;

use super::glue::{self, MetalList, MetalTitle};
use super::list::{Binding, Cmd, ComputePso, NativeHeap, Root, Targets};
use super::title::{why, MeshRefusal, Pipe, TargetFormats, Title};
use crate::object::This;

type MetalRenderPipeline = <Metal as GraphicsBackend>::RenderPipeline;

/// `BAREMETAL_LIST_BINDS_LOCAL`: on unless `0` (also off when `BAREMETAL_LIST_LOCAL=0`).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BAREMETAL_LIST_LOCAL").as_deref() != Ok("0")
            && std::env::var("BAREMETAL_LIST_BINDS_LOCAL").as_deref() != Ok("0")
    })
}

/// Holds `Rc`-bearing objects moved off worker threads until the next `TITLE` holder drops them.
#[allow(dead_code)]
enum Retired {
    List(Box<MetalList>),
    Heap(Rc<NativeHeap<Metal>>),
    Compute(Rc<ComputePso<Metal>>),
    Render(Rc<MetalRenderPipeline>),
    Binding(Rc<Binding>),
    Root(Root<Metal>),
}

// SAFETY: `Retired` values are moved by value into `RETIRED` without cloning, dropping, or
// dereferencing their inner `Rc` or Objective-C objects, and are dropped exclusively while `TITLE`
// is held (`drain_retired`).
unsafe impl Send for Retired {}

static RETIRED: Mutex<Vec<Retired>> = Mutex::new(Vec::new());

fn retire(item: Retired) {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(item);
}

fn retire_heap(rc: Rc<NativeHeap<Metal>>) {
    retire(Retired::Heap(rc));
}
fn retire_compute(rc: Rc<ComputePso<Metal>>) {
    retire(Retired::Compute(rc));
}
fn retire_render(rc: Rc<MetalRenderPipeline>) {
    retire(Retired::Render(rc));
}
fn retire_binding(rc: Rc<Binding>) {
    retire(Retired::Binding(rc));
}

pub(super) fn retire_list(list: MetalList) {
    retire(Retired::List(Box::new(list)));
}

pub(super) fn retire_root(root: Root<Metal>) {
    retire(Retired::Root(root));
}

/// Drops all retired `Rc`-bearing objects. Caller MUST hold `TITLE`.
pub(super) fn drain_retired() {
    loop {
        let batch = {
            let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                break;
            }
            std::mem::take(&mut *q)
        };
        drop(batch);
    }
}

/// Wraps a `Title`-owned `Rc<T>` behind an atomic `Arc` so worker threads can retain and drop
/// references without touching `Rc`'s non-atomic count outside `TITLE`.
pub(crate) struct TitleOwned<T> {
    inner: Option<Rc<T>>,
    retire: fn(Rc<T>),
}

// SAFETY: `inner` is private and only accessed when a `&Title<P>` witness proves `TITLE` is held.
// Outside `TITLE`, threads only clone/drop `Arc<TitleOwned<T>>`; `Drop` moves `Rc<T>` by value to
// `RETIRED` without touching `Rc`'s refcount or `T`.
unsafe impl<T> Send for TitleOwned<T> {}
// SAFETY: Shared references `&TitleOwned<T>` only expose `inner` when `&Title<P>` proves `TITLE`
// is held on the calling thread, preventing concurrent access across threads.
unsafe impl<T> Sync for TitleOwned<T> {}

impl<T> TitleOwned<T> {
    fn new<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        _locked: &Title<P>,
        rc: Rc<T>,
        retire: fn(Rc<T>),
    ) -> Arc<Self> {
        Arc::new(Self { inner: Some(rc), retire })
    }

    fn get<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        &self,
        _locked: &Title<P>,
    ) -> &Rc<T> {
        self.inner.as_ref().expect("live until Drop")
    }
}

impl<T> Drop for TitleOwned<T> {
    fn drop(&mut self) {
        if let Some(rc) = self.inner.take() {
            (self.retire)(rc);
        }
    }
}

struct PublishedHeap {
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: Arc<TitleOwned<NativeHeap<Metal>>>,
}

static PUBLISHED_HEAPS: RwLock<Vec<PublishedHeap>> = RwLock::new(Vec::new());

pub(super) fn publish_heap(
    t: &MetalTitle,
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: &Rc<NativeHeap<Metal>>,
) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.start != start);
    heaps.push(PublishedHeap {
        start,
        end,
        step,
        sampler,
        heap: TitleOwned::new(t, heap.clone(), retire_heap),
    });
}

pub(super) fn ensure_published_heap(t: &MetalTitle, heap: &Rc<NativeHeap<Metal>>) {
    let exists = PUBLISHED_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|h| h.start == heap.start);
    if !exists {
        let sampler = heap.kind == baremetal_backend::resources::HeapKind::Sampler;
        let step = if sampler { 16 } else { 32 };
        publish_heap(t, heap.start, heap.start + step * heap.count as u64, step, sampler, heap);
    }
}

pub(super) fn forget_heap(start: u64) {
    PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|h| h.start != start);
}

type PublishedHeapLookup = (Arc<TitleOwned<NativeHeap<Metal>>>, usize, bool);

fn find_published_heap(handle: u64) -> Option<PublishedHeapLookup> {
    let heaps = PUBLISHED_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps.iter().find_map(|h| {
        if (h.start..h.end).contains(&handle) {
            let index = ((handle - h.start) / h.step) as usize;
            Some((h.heap.clone(), index, h.sampler))
        } else {
            None
        }
    })
}

const MAX_COLOR_TARGETS: usize = 8;
const MAX_VERTEX_SLOTS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactTargets {
    len: u8,
    color: [Option<Format>; MAX_COLOR_TARGETS],
    depth: Option<Format>,
}

impl CompactTargets {
    fn from_formats(f: &TargetFormats) -> Option<Self> {
        if f.color.len() > MAX_COLOR_TARGETS {
            return None;
        }
        let mut color = [None; MAX_COLOR_TARGETS];
        for (i, &c) in f.color.iter().enumerate() {
            color[i] = Some(c);
        }
        Some(Self { len: f.color.len() as u8, color, depth: f.depth })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactStrides {
    len: u8,
    slots: [u32; MAX_VERTEX_SLOTS],
}

impl CompactStrides {
    fn from_slice(s: &[u32]) -> Option<Self> {
        if s.len() > MAX_VERTEX_SLOTS {
            return None;
        }
        let mut slots = [0u32; MAX_VERTEX_SLOTS];
        slots[..s.len()].copy_from_slice(s);
        Some(Self { len: s.len() as u8, slots })
    }
}

#[derive(Clone)]
enum PublishedPipe {
    Compute {
        pso: Arc<TitleOwned<ComputePso<Metal>>>,
        threads: [usize; 3],
    },
    Render {
        pso: Arc<TitleOwned<MetalRenderPipeline>>,
        binding: Option<Arc<TitleOwned<Binding>>>,
        is_mesh: bool,
        mesh_split: bool,
        rect_strip: bool,
        heap_reads: bool,
    },
    Guess,
    MeshRefused(MeshRefusal),
    Skipped,
    Refused(&'static str),
}

#[derive(Default)]
struct PublishedPipes {
    pipes: HashMap<usize, PublishedPipe>,
    console_pipes: HashMap<(usize, CompactTargets), PublishedPipe>,
    rect_pipes: HashMap<(usize, CompactTargets, bool), PublishedPipe>,
    guessed_pipes: HashMap<(usize, CompactTargets, CompactStrides, bool, bool), PublishedPipe>,
    thread_pipes: HashMap<usize, PublishedPipe>,
}

static PUBLISHED_PIPES: RwLock<Option<PublishedPipes>> = RwLock::new(None);

fn convert_pipe(t: &MetalTitle, p: &Pipe<Metal>) -> Option<PublishedPipe> {
    Some(match p {
        Pipe::Compute(pso) => PublishedPipe::Compute {
            threads: pso.threads,
            pso: TitleOwned::new(t, pso.clone(), retire_compute),
        },
        Pipe::Render(pso, binding) => {
            let rect_strip = binding.as_ref().is_some_and(|b| b.rect_strip);
            let heap_reads =
                binding.as_ref().is_some_and(|b| b.heap || b.ps.as_ref().is_some_and(|ps| ps.heap));
            PublishedPipe::Render {
                is_mesh: pso.mesh_threads().is_some(),
                mesh_split: pso.mesh_passes() > 1,
                pso: TitleOwned::new(t, pso.clone(), retire_render),
                binding: binding.as_ref().map(|b| TitleOwned::new(t, b.clone(), retire_binding)),
                rect_strip,
                heap_reads,
            }
        }
        Pipe::Guess(_) => PublishedPipe::Guess,
        Pipe::MeshRefused(r) => PublishedPipe::MeshRefused(*r),
        Pipe::Skipped => PublishedPipe::Skipped,
        Pipe::Refused(w) if !why::is_put_off(w) => PublishedPipe::Refused(w),
        Pipe::Refused(_) => return None,
    })
}

pub(super) fn reset_all() {
    PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner()).clear();
    *PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(super) fn forget_pipeline(key: usize) {
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    let Some(p) = guard.as_mut() else { return };
    p.pipes.remove(&key);
    p.thread_pipes.remove(&key);
    p.console_pipes.retain(|k, _| k.0 != key);
    p.rect_pipes.retain(|k, _| k.0 != key);
    p.guessed_pipes.retain(|k, _| k.0 != key);
}

pub(super) fn publish_direct_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).pipes.insert(key, entry);
}

pub(super) fn publish_console_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    made: &Pipe<Metal>,
) {
    let (Some(ct), Some(entry)) = (CompactTargets::from_formats(targets), convert_pipe(t, made)) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).console_pipes.insert((key, ct), entry);
}

pub(super) fn publish_rect_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    one: bool,
    made: &Pipe<Metal>,
) {
    let (Some(ct), Some(entry)) = (CompactTargets::from_formats(targets), convert_pipe(t, made)) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).rect_pipes.insert((key, ct, one), entry);
}

pub(super) fn publish_guessed_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    strides: &[u32],
    rect: bool,
    one: bool,
    made: &Pipe<Metal>,
) {
    let (Some(ct), Some(cs), Some(entry)) = (
        CompactTargets::from_formats(targets),
        CompactStrides::from_slice(strides),
        convert_pipe(t, made),
    ) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).guessed_pipes.insert((key, ct, cs, rect, one), entry);
}

pub(super) fn publish_thread_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).thread_pipes.insert(key, entry);
}

fn lookup_compute(key: usize, thread_counted: bool) -> Option<PublishedPipe> {
    let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
    let p = guard.as_ref()?;
    if thread_counted { p.thread_pipes.get(&key) } else { p.pipes.get(&key) }.cloned()
}

fn lookup_graphics(
    key: usize,
    targets: &TargetFormats,
    strides: &[u32],
    rect: bool,
    one: bool,
) -> Option<(PublishedPipe, bool)> {
    let ct = CompactTargets::from_formats(targets)?;
    let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
    let p = guard.as_ref()?;
    let base = if rect {
        p.rect_pipes.get(&(key, ct, one))?
    } else {
        p.pipes.get(&key).or_else(|| p.console_pipes.get(&(key, ct)))?
    };
    match base {
        PublishedPipe::Guess => {
            let cs = CompactStrides::from_slice(strides)?;
            let resolved = p.guessed_pipes.get(&(key, ct, cs, rect, one))?.clone();
            Some((resolved, true))
        }
        other => Some((other.clone(), false)),
    }
}

enum FastCmd<B: GraphicsBackend> {
    Dispatch {
        pso: Arc<TitleOwned<ComputePso<B>>>,
        scalars: Vec<Option<Root<B>>>,
        tables: Vec<Option<(u32, usize)>>,
        heaps: (Option<u32>, Option<u32>),
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    Draw {
        pso: Arc<TitleOwned<B::RenderPipeline>>,
        binding: Option<Arc<TitleOwned<Binding>>>,
        topology: Topology,
        scalars: Vec<Option<Root<B>>>,
        tables: Vec<Option<(u32, usize)>>,
        heaps: (Option<u32>, Option<u32>),
        targets: u32,
        vertex: Vec<(usize, u64, u32)>,
        index: Option<(u64, u32, bool)>,
        state: DrawState,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
}

pub(crate) struct FastState<B: GraphicsBackend> {
    heaps: Vec<Arc<TitleOwned<NativeHeap<B>>>>,
    bound_heaps: Option<(Option<u32>, Option<u32>)>,
    compute_tables: Vec<Option<(u32, usize)>>,
    graphics_tables: Vec<Option<(u32, usize)>>,
    target_sets: Vec<Targets<B>>,
    current_targets: u32,
    /// `(segment_index, insert_before_cmd_index, cmd)` in recording order.
    cmds: Vec<(usize, usize, FastCmd<B>)>,
}

impl<B: GraphicsBackend> Default for FastState<B> {
    fn default() -> Self {
        Self {
            heaps: Vec::new(),
            bound_heaps: None,
            compute_tables: Vec::new(),
            graphics_tables: Vec::new(),
            target_sets: Vec::new(),
            current_targets: u32::MAX,
            cmds: Vec::new(),
        }
    }
}

impl<B: GraphicsBackend> FastState<B> {
    pub(super) fn segment_has_cmds(&self, segment: usize) -> bool {
        self.cmds.iter().rev().take_while(|(s, _, _)| *s >= segment).any(|(s, _, _)| *s == segment)
    }

    fn intern_heap(&mut self, heap: Arc<TitleOwned<NativeHeap<B>>>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Arc::ptr_eq(h, &heap)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(heap);
        idx
    }

    fn set_table(&mut self, compute: bool, slot: usize, val: Option<(u32, usize)>) {
        let tables = if compute { &mut self.compute_tables } else { &mut self.graphics_tables };
        if val.is_none() && slot >= tables.len() {
            return;
        }
        if tables.len() <= slot {
            tables.resize(slot + 1, None);
        }
        tables[slot] = val;
    }
}

type ResolvedHeaps = (Option<Rc<NativeHeap<Metal>>>, Option<Rc<NativeHeap<Metal>>>);

impl FastState<Metal> {
    fn intern_heap_rc(&mut self, t: &MetalTitle, rc: Rc<NativeHeap<Metal>>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Rc::ptr_eq(h.get(t), &rc)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(TitleOwned::new(t, rc, retire_heap));
        idx
    }

    fn resolve_roots(
        heaps: &[Arc<TitleOwned<NativeHeap<Metal>>>],
        t: &MetalTitle,
        mut scalars: Vec<Option<Root<Metal>>>,
        tables: Vec<Option<(u32, usize)>>,
    ) -> Vec<Option<Root<Metal>>> {
        if scalars.len() < tables.len() {
            scalars.resize_with(tables.len(), || None);
        }
        for (slot, entry) in tables.into_iter().enumerate() {
            if let Some((h_slot, idx)) = entry {
                let heap = heaps[h_slot as usize].get(t).clone();
                scalars[slot] = Some(Root::Table(heap, idx));
            }
        }
        scalars
    }

    fn resolve_roots_ref(
        heaps: &[Arc<TitleOwned<NativeHeap<Metal>>>],
        t: &MetalTitle,
        scalars: &[Option<Root<Metal>>],
        tables: &[Option<(u32, usize)>],
    ) -> Vec<Option<Root<Metal>>> {
        let len = scalars.len().max(tables.len());
        let mut out = Vec::with_capacity(len);
        for slot in 0..len {
            if let Some(Some((h_slot, idx))) = tables.get(slot) {
                let heap = heaps[*h_slot as usize].get(t).clone();
                out.push(Some(Root::Table(heap, *idx)));
            } else {
                out.push(scalars.get(slot).cloned().flatten());
            }
        }
        out
    }

    fn resolve_heaps(
        heaps: &[Arc<TitleOwned<NativeHeap<Metal>>>],
        t: &MetalTitle,
        pair: (Option<u32>, Option<u32>),
    ) -> ResolvedHeaps {
        (
            pair.0.map(|s| heaps[s as usize].get(t).clone()),
            pair.1.map(|s| heaps[s as usize].get(t).clone()),
        )
    }
}

impl FastCmd<Metal> {
    fn to_cmd(&self, fast: &FastState<Metal>, t: &MetalTitle) -> Cmd<Metal> {
        match self {
            FastCmd::Dispatch {
                pso,
                scalars,
                tables,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: pso.get(t).clone(),
                root: FastState::resolve_roots_ref(&fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                groups: *groups,
                threads: *threads,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            FastCmd::Draw {
                pso,
                binding,
                topology,
                scalars,
                tables,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            } => Cmd::Draw {
                pso: pso.get(t).clone(),
                binding: binding.as_ref().map(|b| b.get(t).clone()),
                topology: *topology,
                root: FastState::resolve_roots_ref(&fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                targets: if *targets == u32::MAX {
                    Targets { color: Vec::new(), depth: None }
                } else {
                    fast.target_sets[*targets as usize].clone()
                },
                vertex: vertex.clone(),
                index: *index,
                state: *state,
                call: *call,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
        }
    }
}

/// Builds submission segments directly from `l` under `TITLE` without mutating `l` or double-cloning.
pub(super) fn build_segments(
    t: &MetalTitle,
    l: &MetalList,
) -> Vec<(super::list::NativeList<Metal>, Vec<super::title::Wait>)> {
    if l.fast.cmds.is_empty() {
        return l.segments(t);
    }
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for (seg, pos, fcmd) in &l.fast.cmds {
        by_seg[(*seg).min(done_len)].push((*pos, fcmd.to_cmd(&l.fast, t)));
    }
    let current_ins = by_seg.pop().unwrap_or_default();
    let mut out = Vec::with_capacity(done_len + 1);
    for ((seg_list, waits), ins) in l.done.iter().zip(by_seg) {
        let mut snap = seg_list.snapshot();
        snap.merge_cmds(ins);
        out.push((snap, waits.clone()));
    }
    let mut cur_snap = l.list.snapshot();
    cur_snap.merge_cmds(current_ins);
    out.push((cur_snap, l.waits_slice().to_vec()));
    out
}

/// Records the current render targets into `l.fast` under `TITLE` (`OMSetRenderTargets`).
pub(super) fn sync_targets(l: &mut MetalList) {
    if !enabled() {
        return;
    }
    let cur = l.list.current_targets();
    if cur.color.is_empty() && cur.depth.is_none() {
        l.fast.current_targets = u32::MAX;
    } else if l.fast.target_sets.last().is_none_or(|prev| !prev.same(cur)) {
        l.fast.target_sets.push(l.list.clone_targets());
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    } else {
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    }
}

/// Materializes pending list-local binds and commands into `l.done` and `l.list` under `TITLE`.
pub(super) fn materialize(t: &MetalTitle, l: &mut MetalList) {
    if let Some(pair) = l.fast.bound_heaps {
        let (res, samp) = FastState::resolve_heaps(&l.fast.heaps, t, pair);
        l.list.set_heaps(res.as_ref(), samp.as_ref());
    }
    for (slot, entry) in l.fast.compute_tables.iter().enumerate() {
        if let Some((h_slot, idx)) = *entry {
            let heap = l.fast.heaps[h_slot as usize].get(t).clone();
            l.list.set_compute_root_table(slot, &heap, idx);
        }
    }
    for (slot, entry) in l.fast.graphics_tables.iter().enumerate() {
        if let Some((h_slot, idx)) = *entry {
            let heap = l.fast.heaps[h_slot as usize].clone();
            l.list.set_graphics_root_table(slot, heap.get(t), idx);
        }
    }
    if l.fast.cmds.is_empty() {
        return;
    }
    let pending = std::mem::take(&mut l.fast.cmds);
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for (seg, pos, fcmd) in pending {
        let cmd = match fcmd {
            FastCmd::Dispatch {
                pso,
                scalars,
                tables,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: pso.get(t).clone(),
                root: FastState::resolve_roots(&l.fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&l.fast.heaps, t, heaps),
                groups,
                threads,
                indirect,
                count,
                records,
            },
            FastCmd::Draw {
                pso,
                binding,
                topology,
                scalars,
                tables,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            } => Cmd::Draw {
                pso: pso.get(t).clone(),
                binding: binding.map(|b| b.get(t).clone()),
                topology,
                root: FastState::resolve_roots(&l.fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&l.fast.heaps, t, heaps),
                targets: if targets == u32::MAX {
                    Targets { color: Vec::new(), depth: None }
                } else {
                    l.fast.target_sets[targets as usize].clone()
                },
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            },
        };
        let target_seg = seg.min(done_len);
        by_seg[target_seg].push((pos, cmd));
    }
    let current = by_seg.pop().unwrap_or_default();
    for ((seg_list, _), ins) in l.done.iter_mut().zip(by_seg) {
        seg_list.merge_cmds(ins);
    }
    l.list.merge_cmds(current);
}

/// Moves `Rc<NativeHeap>` binds out of `l.list.state` back into `l.fast` and snapshots render
/// targets before `TITLE` is released, keeping `l.list.state` 100% free of heap `Rc`s outside `TITLE`.
pub(super) fn dematerialize_state(t: &MetalTitle, l: &mut MetalList) {
    if !enabled() {
        return;
    }
    let (res, samp) = l.list.take_heaps();
    if res.is_some() || samp.is_some() {
        let r_slot = res.map(|rc| l.fast.intern_heap_rc(t, rc));
        let s_slot = samp.map(|rc| l.fast.intern_heap_rc(t, rc));
        l.fast.bound_heaps = Some((r_slot, s_slot));
    }
    for (slot, rc, idx) in l.list.take_all_root_tables(true) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(true, slot, Some((h_slot, idx)));
    }
    for (slot, rc, idx) in l.list.take_all_root_tables(false) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(false, slot, Some((h_slot, idx)));
    }
    sync_targets(l);
}

pub(super) fn set_root_constants(l: &mut MetalList, compute: bool, slot: usize, offset: usize, words: &[u32]) {
    if let Some(old) = l.list.take_root_table(compute, slot) {
        retire_root(old);
    }
    l.fast.set_table(compute, slot, None);
    l.list.set_root_constants_at(compute, slot, offset, words);
}

pub(super) fn set_root_view(l: &mut MetalList, compute: bool, slot: usize, address: u64) {
    if let Some(old) = l.list.take_root_table(compute, slot) {
        retire_root(old);
    }
    l.fast.set_table(compute, slot, None);
    if compute {
        l.list.set_compute_root_view(slot, address);
    } else {
        l.list.set_graphics_root_view(slot, address);
    }
}

/// Attempts `Set*RootDescriptorTable` without `TITLE`. Returns `true` if handled (either bound or
/// ignored because no heap spans `handle`), `false` only when a newly created heap must be
/// realized for the first time under `TITLE`.
pub(super) fn try_root_table(this: This, compute: bool, slot: u32, handle: u64) -> bool {
    if !enabled() {
        return false;
    }
    if let Some((heap, index, _)) = find_published_heap(handle) {
        let _ = glue::with_plain_list_inner(this, |l| {
            if let Some(old) = l.list.take_root_table(compute, slot as usize) {
                retire_root(old);
            }
            let h_slot = l.fast.intern_heap(heap);
            l.fast.set_table(compute, slot as usize, Some((h_slot, index)));
        });
        return true;
    }
    !glue::heap_defined(handle)
}

/// Attempts `SetDescriptorHeaps` without `TITLE`. Returns `false` only if one of `heaps` is a newly
/// created heap not yet realized under `TITLE`.
pub(super) fn try_set_heaps(this: This, heaps: &[This]) -> bool {
    if !enabled() {
        return false;
    }
    let (mut views, mut samplers) = (None, None);
    for &h in heaps {
        let Some((start, sampler, _)) = crate::descriptor::span(h) else {
            continue;
        };
        let Some((published, _, is_sampler)) = find_published_heap(start) else {
            if glue::heap_defined(start) {
                return false;
            }
            continue;
        };
        if sampler || is_sampler {
            samplers = Some(published);
        } else {
            views = Some(published);
        }
    }
    let _ = glue::with_plain_list_inner(this, |l| {
        let (old_r, old_s) = l.list.take_heaps();
        if let Some(rc) = old_r {
            retire_heap(rc);
        }
        if let Some(rc) = old_s {
            retire_heap(rc);
        }
        let v_slot = views.map(|h| l.fast.intern_heap(h));
        let s_slot = samplers.map(|h| l.fast.intern_heap(h));
        l.fast.bound_heaps = Some((v_slot, s_slot));
    });
    true
}

pub(super) fn try_dispatch(this: This, x: u32, y: u32, z: u32) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        let Some(hit) = lookup_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            PublishedPipe::Compute { pso, .. } => {
                if ![x, y, z].contains(&0) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let scalars = l.list.snapshot_compute_roots();
                    let tables = l.fast.compute_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            scalars,
                            tables,
                            heaps,
                            groups: [x as usize, y as usize, z as usize],
                            threads: [u32::MAX; 3],
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                true
            }
            PublishedPipe::Refused(w) => {
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            _ => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_threads(this: This, threads: [u32; 3]) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        let Some(hit) = lookup_compute(l.pipeline, true) else {
            return false;
        };
        match hit {
            PublishedPipe::Compute { pso, threads: per } => {
                let groups = std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d]));
                if !groups.contains(&0) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let scalars = l.list.snapshot_compute_roots();
                    let tables = l.fast.compute_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            scalars,
                            tables,
                            heaps,
                            groups,
                            threads,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                true
            }
            PublishedPipe::Refused(w) => {
                glue::dropped_for("a dispatch of thread counts without a host compute pipeline", w);
                true
            }
            _ => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_mesh(
    this: This,
    groups: [u32; 3],
    record: Option<u64>,
    count: Option<u64>,
    (stride, n): (u32, u32),
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    let records = u64::from(n);
    glue::with_plain_list_inner(this, |l| {
        if !l.targets_ready {
            for _ in 0..n {
                glue::refuse_mesh(MeshRefusal::NoPipeline, record.is_some());
            }
            return true;
        }
        let Some((hit, _)) = lookup_graphics(l.pipeline, &l.targets, &l.strides, false, false) else {
            return false;
        };
        let failure = match hit {
            PublishedPipe::Render { pso, binding, is_mesh: true, mesh_split, .. } => {
                let empty = record.is_none() && groups.contains(&0);
                if !empty {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (scalars, vertex, index, state) = l.list.snapshot_draw_state(true);
                    let tables = l.fast.graphics_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pso,
                            binding,
                            topology: Topology::Triangles,
                            scalars,
                            tables,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call: DrawCall::Mesh { groups },
                            indirect: record,
                            count: count.map(|c| (c, 0)),
                            records: (stride, n),
                        },
                    ));
                }
                glue::ENCODED.fetch_add(records, Ordering::Relaxed);
                glue::MESH_COUNTS[0].fetch_add(records, Ordering::Relaxed);
                glue::MESH_SPLIT_DRAWN.fetch_add(u64::from(mesh_split) * records, Ordering::Relaxed);
                glue::mark_targets_drawn(&l.target_keys);
                return true;
            }
            PublishedPipe::MeshRefused(r) => r,
            PublishedPipe::Skipped => {
                glue::warn_once("a mesh dispatch whose guessed 0x1c8 stage registers are undecoded");
                MeshRefusal::NoPipeline
            }
            PublishedPipe::Render { is_mesh: false, .. } | PublishedPipe::Refused(_) | PublishedPipe::Compute { .. } => {
                MeshRefusal::NoPipeline
            }
            PublishedPipe::Guess => return false,
        };
        for _ in 0..n {
            glue::refuse_mesh(failure, record.is_some());
        }
        true
    })
    .unwrap_or(true)
}

struct ResolvedDraw {
    pso: Arc<TitleOwned<MetalRenderPipeline>>,
    binding: Option<Arc<TitleOwned<Binding>>>,
    topology: Topology,
    strip: bool,
}

enum FastGraphics {
    Ready(ResolvedDraw),
    Dropped,
    Miss,
}

fn resolve_fast_graphics(l: &MetalList, one: bool) -> FastGraphics {
    if !l.targets_ready {
        glue::dropped("a draw of a pass whose render targets the host cannot make");
        return FastGraphics::Dropped;
    }
    let rect = l.topology == 17;
    let Some((hit, guessed)) = lookup_graphics(l.pipeline, &l.targets, &l.strides, rect, one) else {
        return FastGraphics::Miss;
    };
    let (pso, binding, is_mesh, rect_strip, heap_reads) = match hit {
        PublishedPipe::Render { pso, binding, is_mesh, rect_strip, heap_reads, .. } => {
            (pso, binding, is_mesh, rect_strip, heap_reads)
        }
        PublishedPipe::Skipped => {
            glue::warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            return FastGraphics::Dropped;
        }
        PublishedPipe::Refused(w) => {
            glue::dropped_for("a draw without a host render pipeline", w);
            return FastGraphics::Dropped;
        }
        PublishedPipe::MeshRefused(_) => {
            glue::dropped_for("a draw without a host render pipeline", "a mesh pipeline the host refused");
            return FastGraphics::Dropped;
        }
        PublishedPipe::Compute { .. } => {
            glue::dropped_for("a draw without a host render pipeline", "a compute pipeline");
            return FastGraphics::Dropped;
        }
        PublishedPipe::Guess => return FastGraphics::Miss,
    };
    if is_mesh {
        glue::dropped("a draw of a mesh pipeline");
        return FastGraphics::Dropped;
    }
    if heap_reads && super::textures::switch::on(super::textures::switch::BAKE_SOURCES) {
        return FastGraphics::Miss;
    }
    let strip = if guessed { rect } else { rect && rect_strip };
    let topology = if strip {
        Topology::TriangleStrip
    } else if rect {
        Topology::Rectangles
    } else if let Some(top) = super::state::topology(l.topology) {
        top
    } else {
        return FastGraphics::Miss;
    };
    FastGraphics::Ready(ResolvedDraw { pso, binding, topology, strip })
}

pub(super) fn try_draw_instanced(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| match resolve_fast_graphics(l, false) {
        FastGraphics::Miss => false,
        FastGraphics::Dropped => true,
        FastGraphics::Ready(r) => {
            let (v, inst, fv, fi) = if r.strip {
                (4, vertices / 3, 0, first / 3)
            } else {
                (vertices, instances, first, first_instance)
            };
            if v != 0 && inst != 0 {
                let seg = l.done.len();
                let pos = l.list.cmds_len();
                let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                let tables = l.fast.graphics_tables.clone();
                let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                l.fast.cmds.push((
                    seg,
                    pos,
                    FastCmd::Draw {
                        pso: r.pso,
                        binding: r.binding,
                        topology: r.topology,
                        scalars,
                        tables,
                        heaps,
                        targets: l.fast.current_targets,
                        vertex,
                        index,
                        state,
                        call: DrawCall::Arrays {
                            vertex_count: v,
                            instance_count: inst,
                            first_vertex: fv,
                            first_instance: fi,
                        },
                        indirect: None,
                        count: None,
                        records: (0, 1),
                    },
                ));
            }
            glue::ENCODED.fetch_add(1, Ordering::Relaxed);
            glue::mark_targets_drawn(&l.target_keys);
            true
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if one && r.strip && (3..=5).contains(&indices) && i64::from(first) + i64::from(base) == 0 {
                    if instances != 0 {
                        let seg = l.done.len();
                        let pos = l.list.cmds_len();
                        let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                        let tables = l.fast.graphics_tables.clone();
                        let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                        l.fast.cmds.push((
                            seg,
                            pos,
                            FastCmd::Draw {
                                pso: r.pso,
                                binding: r.binding,
                                topology: r.topology,
                                scalars,
                                tables,
                                heaps,
                                targets: l.fast.current_targets,
                                vertex,
                                index,
                                state,
                                call: DrawCall::Arrays {
                                    vertex_count: 4,
                                    instance_count: instances,
                                    first_vertex: 0,
                                    first_instance,
                                },
                                indirect: None,
                                count: None,
                                records: (0, 1),
                            },
                        ));
                    }
                    glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                    glue::mark_targets_drawn(&l.target_keys);
                    return true;
                }
                if r.strip || l.topology == 17 {
                    return false;
                }
                let Some((_, _, wide)) = l.list.index_buffer() else {
                    return false;
                };
                if indices != 0 && instances != 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                    let tables = l.fast.graphics_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pso: r.pso,
                            binding: r.binding,
                            topology: r.topology,
                            scalars,
                            tables,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call: DrawCall::Indexed {
                                index_count: indices,
                                instance_count: instances,
                                first_index: first,
                                base_vertex: base,
                                first_instance,
                                wide,
                            },
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                glue::mark_targets_drawn(&l.target_keys);
                true
            }
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_indirect_dispatch(
    this: This,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, max) {
            return true;
        }
        let Some(hit) = lookup_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            PublishedPipe::Compute { pso, .. } => {
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let scalars = l.list.snapshot_compute_roots();
                    let tables = l.fast.compute_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            scalars,
                            tables,
                            heaps,
                            groups: [0; 3],
                            threads: [u32::MAX; 3],
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                }
                true
            }
            PublishedPipe::Refused(w) => {
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            _ => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_indirect_draw(
    this: This,
    indexed: bool,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = indexed && l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if (r.strip || l.topology == 17) && indexed && !(r.strip && one) {
                    return false;
                }
                let call = if r.strip && one {
                    DrawCall::InstancedRect
                } else if r.strip {
                    DrawCall::Rects
                } else if indexed {
                    let Some((_, _, wide)) = l.list.index_buffer() else {
                        return false;
                    };
                    DrawCall::Indexed {
                        index_count: 0,
                        instance_count: 0,
                        first_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                        wide,
                    }
                } else {
                    DrawCall::Arrays {
                        vertex_count: 0,
                        instance_count: 0,
                        first_vertex: 0,
                        first_instance: 0,
                    }
                };
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                    let tables = l.fast.graphics_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pso: r.pso,
                            binding: r.binding,
                            topology: r.topology,
                            scalars,
                            tables,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                    glue::ENCODED.fetch_add(u64::from(max), Ordering::Relaxed);
                    glue::mark_targets_drawn(&l.target_keys);
                }
                true
            }
        }
    })
    .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::title::Wait;
    use std::sync::Barrier;

    #[test]
    fn root_table_reset_and_interleaved_commands_record_while_title_is_held() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let heap_mem = vec![0u8; 32 * 16];
        let heap_start = heap_mem.as_ptr() as u64;
        glue::heap_created(heap_start, false, 16, true);
        let realize_ok = glue::with_title(|t| glue::realize_heap_for_test(t, heap_start)).flatten();
        assert!(realize_ok.is_some(), "shader-visible heap realized and published");

        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let pso_obj = crate::pipeline::test_compute(b"list_local test compute");
        let pso_key = pso_obj as usize;
        let has_pso = std::fs::read(&dxil_path)
            .ok()
            .and_then(|dxil| glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1]).ok())
            .is_some();

        // Allocate two real title command lists through the device/list API.
        let list_a = crate::list::new_for_native_test();
        let list_b = crate::list::new_for_native_test();

        // Put an `Rc`-bearing table onto `list_b` and materialize it so `reset_list(list_b)`
        // retires a populated list while another thread holds `TITLE`.
        glue::root_table(list_b, true, 0, heap_start + 64);
        glue::with_list(list_b, |_, _| {});

        let ready = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let ready_bg = ready.clone();
        let release_bg = release.clone();

        // Hold `TITLE` on a background thread while this thread records root tables, constants,
        // buffer copies, cached dispatches, waits, and `Reset` without blocking on `TITLE`.
        let holder = std::thread::spawn(move || {
            let _guard = glue::lock_for_test();
            ready_bg.wait();
            release_bg.wait();
        });
        ready.wait();

        let addr_a = list_a as usize;
        let addr_b = list_b as usize;
        let worker_done = std::thread::spawn(move || {
            let la = addr_a as This;
            let lb = addr_b as This;
            glue::set_pipeline(la, pso_key as This);
            glue::copy_memory(la, 0x2000, 0x1000, 64);
            glue::root_table(la, true, 0, heap_start + 32 * 3);
            glue::root_table(la, true, 1, heap_start + 32 * 5);
            // Overwriting slot 1 with constants must clear the pending table without `TITLE`.
            glue::root_constants(la, true, 1, 0, &[0xdead_beef]);
            if has_pso {
                glue::dispatch(la, 4, 1, 1);
            }
            glue::wait_value(
                la,
                Wait { address: 0x3000, bytes: 4, comparison: 3, reference: 1, mask: u64::MAX },
            );
            if has_pso {
                assert!(glue::execute_indirect(
                    la,
                    crate::signature::Command::Dispatch,
                    12,
                    2,
                    0x5000,
                    None,
                ));
            }
            glue::copy_memory(la, 0x4000, 0x3000, 32);
            glue::reset_list(lb);
        });
        worker_done.join().expect("recording and Reset completed while TITLE was held");

        release.wait();
        holder.join().expect("TITLE holder exited cleanly");

        // Next `TITLE` acquisition drains `list_b`'s retired state and materializes `list_a`.
        let (cuts, slot0_idx, slot1_const, seg0_kinds, seg1_kinds) = glue::with_list(list_a, |t, l| {
            let segs = l.segments(t);
            let slot0 = match l.list.compute_args().first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, heap_start);
                    Some(*idx)
                }
                _ => None,
            };
            let slot1 = match l.list.compute_args().get(1).and_then(|r| r.as_ref()) {
                Some(Root::Constants(words)) => Some(words.clone()),
                _ => None,
            };
            let kind_of = |c: &Cmd<Metal>| match c {
                Cmd::Copy { .. } => "copy",
                Cmd::Dispatch { indirect: None, groups: [4, 1, 1], root, .. } => {
                    assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 3))));
                    "dispatch"
                }
                Cmd::Dispatch { indirect: Some(0x5000), records: (12, 2), .. } => "indirect",
                _ => "other",
            };
            let k0: Vec<_> = segs[0].0.cmds.iter().map(kind_of).collect();
            let k1: Vec<_> = segs[1].0.cmds.iter().map(kind_of).collect();
            (l.cuts, slot0, slot1, k0, k1)
        })
        .expect("materialized list_a");

        assert_eq!(cuts, 1, "wait after fast dispatch cut segment 0");
        assert_eq!(slot0_idx, Some(3), "root table resolved to entry 3");
        assert_eq!(slot1_const, Some(vec![0xdead_beef]), "constants overwrote slot 1 table");
        if has_pso {
            assert_eq!(seg0_kinds, vec!["copy", "dispatch"]);
            assert_eq!(seg1_kinds, vec!["indirect", "copy"]);
            glue::pipeline_released(pso_key as This);
        } else {
            assert_eq!(seg0_kinds, vec!["copy"]);
            assert_eq!(seg1_kinds, vec!["copy"]);
        }

        let b_empty = glue::with_list(list_b, |_, l| l.list.is_empty() && l.cuts == 0).unwrap();
        assert!(b_empty, "list_b was reset while TITLE was held");

        crate::list::free_for_native_test(list_a);
        crate::list::free_for_native_test(list_b);
        glue::heap_released(heap_start);
    }
}

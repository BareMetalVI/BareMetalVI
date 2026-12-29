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

use baremetal_core::fast_hash::HashMap;
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use baremetal_backend::resources::{DrawCall, DrawState, Format, GraphicsBackend, Topology};
use baremetal_metal::metal::Metal;

use super::pipeline_trace::{self, Skip, Work};
use super::glue::{self, MetalList, MetalTitle};
use super::host::{DescriptorBackend, slot_plan};
use super::list::{
    Binding, Cmd, ComputePso, NativeHeap, Root, Targets, skip_direct_dispatch, skip_direct_draw,
};
use super::textures::bake::{list_split, named_offlock::{self, Param, Recording}};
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

/// Whether list-local recording may take `work` (`glue::FAST_*`). With
/// `BAREMETAL_TRACE_FRAME_TIME`, logs the switches that send recording through the locked path
/// each time that set changes, so a measured run says which path it measured (#16).
fn fast_allowed(work: u8) -> bool {
    static LAST: AtomicU16 = AtomicU16::new(0);
    if baremetal_metal::frame_time::enabled() {
        let mut on = 0u16;
        let mut blocked = false;
        for (i, c) in glue::FAST_RECORDING_OFF.iter().enumerate() {
            if (c.2)() {
                on |= 1 << i;
                blocked |= c.1 & work != 0;
            }
        }
        if let Some(switches) = locked_switches_change(&LAST, on) {
            tracing::info!(
                ?switches,
                "list-local recording: switches taking the locked path"
            );
        }
        return !blocked;
    }
    glue::fast_recording_allowed(work)
}

const _: () = assert!(glue::FAST_RECORDING_OFF.len() <= 16, "one bit per switch");

/// The names of the switches in `on` (bits of `glue::FAST_RECORDING_OFF`) if they are not those
/// last seen in `last`.
fn locked_switches_change(last: &AtomicU16, on: u16) -> Option<Vec<&'static str>> {
    if last.load(Ordering::Relaxed) == on {
        return None;
    }
    (last.swap(on, Ordering::Relaxed) != on).then(|| {
        let names = glue::FAST_RECORDING_OFF.iter().map(|c| c.0);
        names
            .enumerate()
            .filter(|c| on & 1 << c.0 != 0)
            .map(|c| c.1)
            .collect()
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
static RETIRED_ANY: AtomicBool = AtomicBool::new(false);

fn retire(item: Retired) {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(item);
    RETIRED_ANY.store(true, Ordering::Release);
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
    if !RETIRED_ANY.load(Ordering::Acquire) {
        return;
    }
    loop {
        let batch = {
            let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                RETIRED_ANY.store(false, Ordering::Release);
                break;
            }
            RETIRED_ANY.store(false, Ordering::Release);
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

// SAFETY: `inner` is private and only accessed through `new`/`get`, which by convention on the
// native host are called only while holding `TITLE` (`PUBLISHED_*` never stores standalone test or
// `offline` `Title` instances). Outside `TITLE`, worker threads only clone/drop `Arc<TitleOwned<T>>`;
// `Drop` moves `Rc<T>` by value to `RETIRED` without touching `Rc`'s refcount or `T`. The early
// scan (`named_inputs`) borrows immutable binding and heap metadata while its owning `Arc` lives.
unsafe impl<T> Send for TitleOwned<T> {}
// SAFETY: Shared references `&TitleOwned<T>` only expose `inner` when the caller follows the
// `TITLE`-held convention above, serialising all `Rc` accesses onto the `TITLE` holder.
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
    meta: Arc<super::list::HeapMeta>,
    heap: Arc<TitleOwned<NativeHeap<Metal>>>,
}

static PUBLISHED_HEAPS: RwLock<Vec<PublishedHeap>> = RwLock::new(Vec::new());
/// Bumped under `PUBLISHED_HEAPS.write()` on every mutation so per-list caches validate in one load (#9).
static PUBLISHED_HEAPS_GEN: AtomicU64 = AtomicU64::new(1);

pub(super) fn publish_heap(
    t: &MetalTitle,
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: &Rc<NativeHeap<Metal>>,
) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.meta.start != start);
    let kind = if sampler {
        baremetal_backend::resources::HeapKind::Sampler
    } else {
        baremetal_backend::resources::HeapKind::Resource
    };
    let meta = if heap.meta.start == start
        && heap.meta.end == end
        && heap.meta.step == step
        && heap.meta.kind == kind
    {
        heap.meta.clone()
    } else {
        Arc::new(super::list::HeapMeta {
            kind,
            start,
            end,
            step,
            count: ((end.saturating_sub(start)) / step.max(1)) as usize,
        })
    };
    heaps.push(PublishedHeap {
        meta,
        heap: TitleOwned::new(t, heap.clone(), retire_heap),
    });
    PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn ensure_published_heap(t: &MetalTitle, heap: &Rc<NativeHeap<Metal>>) {
    let exists = PUBLISHED_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|h| h.meta.start == heap.start);
    if !exists {
        let sampler = heap.kind == baremetal_backend::resources::HeapKind::Sampler;
        let step = if sampler { 16 } else { 32 };
        publish_heap(t, heap.start, heap.start + step * heap.count as u64, step, sampler, heap);
    }
}

pub(super) fn forget_heap(start: u64) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.meta.start != start);
    PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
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

    fn matches(&self, s: &[u32]) -> bool {
        s.len() == self.len as usize && &self.slots[..s.len()] == s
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
/// Bumped under `PUBLISHED_PIPES.write()` on every mutation so per-list caches validate in one load (#9).
static PUBLISHED_PIPES_GEN: AtomicU64 = AtomicU64::new(1);

fn convert_pipe(t: &MetalTitle, p: &Pipe<Metal>) -> Option<PublishedPipe> {
    Some(match p {
        // Its two walks take turns: chosen under the title's lock.
        Pipe::Compute(pso) if t.own_walk(pso).is_some() => return None,
        // It may become two dispatches (`split_taps.rs`).
        Pipe::Compute(pso) if t.host.splits.borrow().contains_key(&(Rc::as_ptr(pso) as usize)) => return None,
        Pipe::Compute(pso) => PublishedPipe::Compute {
            threads: pso.threads,
            pso: TitleOwned::new(t, pso.clone(), retire_compute),
        },
        Pipe::Render(pso, binding) => {
            let meta = binding.as_ref().map(|b| b.shared_meta());
            let rect_strip = meta.as_ref().is_some_and(|m| m.rect_strip);
            PublishedPipe::Render {
                is_mesh: pso.mesh_threads().is_some(),
                mesh_split: pso.mesh_passes() > 1,
                pso: TitleOwned::new(t, pso.clone(), retire_render),
                binding: binding.as_ref().map(|b| TitleOwned::new(t, b.clone(), retire_binding)),
                rect_strip,
            }
        }
        Pipe::Guess(_) => PublishedPipe::Guess,
        Pipe::MeshRefused(r) => PublishedPipe::MeshRefused(*r),
        Pipe::Skipped => PublishedPipe::Skipped,
        Pipe::Refused(w) if !why::is_put_off(w) => PublishedPipe::Refused(w),
        Pipe::Refused(_) => return None,
    })
}

#[derive(Clone, Copy)]
struct TargetMeta {
    own_format: Format,
    dxgi_format: u32,
    dimension: baremetal_formats::texture::Dimension,
    depth_or_layers: u32,
    mips: usize,
    samples: u32,
}

impl TargetMeta {
    fn from_info(info: &super::textures::TextureInfo) -> Option<Self> {
        let desc = info.desc()?;
        Some(Self {
            own_format: desc.format,
            dxgi_format: info.format,
            dimension: info.dimension,
            depth_or_layers: info.depth_or_layers,
            mips: desc.mips,
            samples: info.layout.desc.samples,
        })
    }
}

const TARGET_META_CAP: usize = 65_536;
static PUBLISHED_TARGETS: RwLock<Option<HashMap<usize, Option<TargetMeta>>>> = RwLock::new(None);

pub(super) fn publish_target_meta(key: usize, info: &super::textures::TextureInfo) {
    let meta = TargetMeta::from_info(info);
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::default);
    if map.len() >= TARGET_META_CAP {
        map.clear();
    }
    map.insert(key, meta);
}

pub(super) fn forget_resource(key: usize) {
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.remove(&key);
    }
}

fn target_meta(resource: This) -> Option<TargetMeta> {
    if resource.is_null() {
        return None;
    }
    let key = resource as usize;
    {
        let guard = PUBLISHED_TARGETS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(&cached) = guard.as_ref().and_then(|m| m.get(&key)) {
            return cached;
        }
    }
    if !crate::resource::is_resource(resource) {
        return None;
    }
    let meta = crate::resource::texture_info(resource).and_then(|info| TargetMeta::from_info(&info));
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::default);
    if map.len() >= TARGET_META_CAP {
        map.clear();
    }
    map.insert(key, meta);
    meta
}

fn srgb_twin(f: Format) -> Option<Format> {
    Some(match f {
        Format::Rgba8Unorm => Format::Rgba8UnormSrgb,
        Format::Rgba8UnormSrgb => Format::Rgba8Unorm,
        Format::Bgra8Unorm => Format::Bgra8UnormSrgb,
        Format::Bgra8UnormSrgb => Format::Bgra8Unorm,
        _ => return None,
    })
}

fn rtv_format_for(record: crate::descriptor::RtvRecord) -> Option<Format> {
    let meta = target_meta(record.resource)?;
    record.native_rtv_subresource(meta.dimension, meta.depth_or_layers, meta.mips, meta.samples)?;
    let own = meta.own_format;
    let extended = baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS);
    let requested = crate::resource::pc_format(record.format());
    let twin = super::descriptors::format(requested).filter(|&f| {
        srgb_twin(own) == Some(f)
            || (extended
                && own != f
                && own.color_castable(f)
                && crate::resource::family(crate::resource::pc_format(meta.dxgi_format))
                    == crate::resource::family(requested))
    });
    Some(twin.unwrap_or(own))
}

fn dsv_format_for(record: crate::descriptor::RtvRecord, subresources: bool) -> Option<Format> {
    let meta = target_meta(record.resource)?;
    if !subresources {
        return Some(meta.own_format);
    }
    if !meta.own_format.is_depth()
        || (record.format() != 0
            && super::descriptors::format(record.format()) != Some(meta.own_format))
    {
        return None;
    }
    record.native_dsv_subresource(meta.dimension, meta.depth_or_layers, meta.mips, meta.samples)?;
    Some(meta.own_format)
}

pub(super) fn reset_all() {
    {
        let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.clear();
        PUBLISHED_HEAPS_GEN.fetch_add(1, Ordering::Release);
    }
    {
        let mut pipes = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
        *pipes = None;
        PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
    }
    {
        let mut targets = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
        *targets = None;
    }
}

pub(super) fn forget_pipeline(key: usize) {
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    let Some(p) = guard.as_mut() else { return };
    p.pipes.remove(&key);
    p.thread_pipes.remove(&key);
    p.console_pipes.retain(|k, _| k.0 != key);
    p.rect_pipes.retain(|k, _| k.0 != key);
    p.guessed_pipes.retain(|k, _| k.0 != key);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_direct_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).pipes.insert(key, entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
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
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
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
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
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
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

pub(super) fn publish_thread_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).thread_pipes.insert(key, entry);
    PUBLISHED_PIPES_GEN.fetch_add(1, Ordering::Release);
}

const LIST_PIPE_CACHE_CAP: usize = 64;

#[derive(Clone, Copy)]
struct CachedHeapRange {
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    slot: u32,
}

#[derive(Clone, Copy)]
enum CachedCompute {
    Compute { slot: u32, threads: [usize; 3] },
    Refused(&'static str),
    Other,
}

#[derive(Clone, Copy)]
enum CachedGraphics {
    Render {
        slot: u32,
        is_mesh: bool,
        mesh_split: bool,
        rect_strip: bool,
        guessed: bool,
    },
    Skipped,
    Refused(&'static str),
    MeshRefused(MeshRefusal),
    Compute,
    Guess,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GraphicsLookupKey {
    pipeline: usize,
    targets: CompactTargets,
    strides_idx: u16,
    rect: bool,
    one: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Span {
    start: u32,
    len: u16,
}

impl Span {
    fn range(self) -> Range<usize> {
        let s = self.start as usize;
        s..s + usize::from(self.len)
    }
}

#[derive(Clone, Copy)]
enum FastRootEntry {
    None,
    View(u64),
    Table(u32, usize),
    Constants(Span),
}

/// The interned compute pipeline slot and root-entry span an ambient pass after a dispatch reads.
type AmbientCompute = (u32, Span);

#[derive(Clone, Copy)]
struct RawTargets {
    color_len: u8,
    color: [Option<crate::descriptor::RtvRecord>; MAX_COLOR_TARGETS],
    depth: Option<crate::descriptor::RtvRecord>,
    subresources: bool,
    drop_depth: bool,
}

enum FastTargets<B: GraphicsBackend> {
    Resolved(Targets<B>),
    Pending(u32),
}

struct InlineVertexSlots {
    /// Address, size and stride.
    slots: [(u64, u32, u32); MAX_VERTEX_SLOTS],
    mask: u32,
    synced_mask: u32,
    overflow: BTreeMap<usize, (u64, u32, u32)>,
    synced_overflow: bool,
    epoch: u64,
    list_gen: u64,
    dirty_list: bool,
}

impl Default for InlineVertexSlots {
    fn default() -> Self {
        Self {
            slots: [(0, 0, 0); MAX_VERTEX_SLOTS],
            mask: 0,
            synced_mask: 0,
            overflow: BTreeMap::new(),
            synced_overflow: false,
            epoch: 1,
            list_gen: 0,
            dirty_list: false,
        }
    }
}

impl InlineVertexSlots {
    fn is_empty(&self) -> bool {
        self.mask == 0 && self.overflow.is_empty()
    }

    fn set(&mut self, slot: usize, address: u64, size: u32, stride: u32) {
        if slot < MAX_VERTEX_SLOTS {
            let bit = 1u32 << slot;
            if address == 0 || size == 0 {
                if self.mask & bit != 0 {
                    self.mask &= !bit;
                    self.slots[slot] = (0, 0, 0);
                    self.epoch += 1;
                    self.dirty_list = true;
                }
            } else if self.mask & bit == 0 || self.slots[slot] != (address, size, stride) {
                self.mask |= bit;
                self.slots[slot] = (address, size, stride);
                self.epoch += 1;
                self.dirty_list = true;
            }
            return;
        }
        let changed = if address == 0 || size == 0 {
            self.overflow.remove(&slot).is_some()
        } else {
            self.overflow.insert(slot, (address, size, stride)) != Some((address, size, stride))
        };
        if changed {
            self.epoch += 1;
            self.dirty_list = true;
        }
    }

    fn push_into(&self, out: &mut Vec<(usize, u64, u32, u32)>) -> usize {
        let before = out.len();
        let mut bits = self.mask;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (addr, size, stride) = self.slots[slot];
            out.push((slot, addr, size, stride));
        }
        if !self.overflow.is_empty() {
            out.extend(self.overflow.iter().map(|(&slot, &(addr, size, stride))| (slot, addr, size, stride)));
        }
        out.len() - before
    }

    fn sync_to_list<B: GraphicsBackend>(&mut self, list: &mut super::list::NativeList<B>) {
        if !self.dirty_list {
            return;
        }
        let mut bits = self.mask | self.synced_mask;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if self.mask & (1u32 << slot) != 0 {
                let (addr, size, stride) = self.slots[slot];
                list.set_vertex_buffer_sized(slot, addr, size, stride);
            } else {
                list.set_vertex_buffer_sized(slot, 0, 0, 0);
            }
        }
        self.synced_mask = self.mask;
        if self.synced_overflow || !self.overflow.is_empty() {
            let stale: Vec<usize> = list
                .vertex_state()
                .0
                .keys()
                .copied()
                .filter(|&slot| slot >= MAX_VERTEX_SLOTS && !self.overflow.contains_key(&slot))
                .collect();
            for slot in stale {
                list.set_vertex_buffer_sized(slot, 0, 0, 0);
            }
            for (&slot, &(addr, size, stride)) in &self.overflow {
                list.set_vertex_buffer_sized(slot, addr, size, stride);
            }
            self.synced_overflow = !self.overflow.is_empty();
        }
        self.list_gen = list.vertex_state().1;
        self.dirty_list = false;
    }

    fn sync_from_list<B: GraphicsBackend>(&mut self, list: &super::list::NativeList<B>) {
        let (v_map, v_gen) = list.vertex_state();
        if v_gen == self.list_gen && !self.dirty_list {
            return;
        }
        self.mask = 0;
        self.slots = [(0, 0, 0); MAX_VERTEX_SLOTS];
        self.overflow.clear();
        for (&slot, &view) in v_map {
            if slot < MAX_VERTEX_SLOTS {
                self.mask |= 1u32 << slot;
                self.slots[slot] = view;
            } else {
                self.overflow.insert(slot, view);
            }
        }
        self.synced_mask = self.mask;
        self.synced_overflow = !self.overflow.is_empty();
        self.list_gen = v_gen;
        self.dirty_list = false;
        self.epoch += 1;
    }
}

enum FastCmd {
    Dispatch {
        pso: u32,
        roots: Span,
        heaps: (Option<u32>, Option<u32>),
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    Draw {
        pipe: u32,
        topology: Topology,
        roots: Span,
        heaps: (Option<u32>, Option<u32>),
        targets: u32,
        vertex: Span,
        index: Option<(u64, u32, bool)>,
        state: DrawState,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    ClearRtv {
        record: crate::descriptor::RtvRecord,
        color: [f32; 4],
        rects: Span,
    },
    ClearDsv {
        record: crate::descriptor::RtvRecord,
        flags: u32,
        depth: f32,
        stencil: u8,
        subresources: bool,
    },
    /// Ambient pass after the dispatch or draw recorded just before (`ambient::after`), decided
    /// at record time; the request is built under `TITLE` (it reads the pipeline's table slots).
    Ambient {
        role: super::ambient::Role,
        compute: Option<AmbientCompute>,
        targets: u32,
    },
}

type RenderPipeEntry<B> = (Arc<TitleOwned<<B as GraphicsBackend>::RenderPipeline>>, Option<Arc<TitleOwned<Binding>>>);

pub(crate) struct FastState<B: GraphicsBackend> {
    heaps: Vec<Arc<TitleOwned<NativeHeap<B>>>>,
    heaps_gen: u64,
    heap_ranges: Vec<CachedHeapRange>,
    compute_pipes: Vec<Arc<TitleOwned<ComputePso<B>>>>,
    render_pipes: Vec<RenderPipeEntry<B>>,
    pipes_gen: u64,
    compute_cache: Vec<((usize, bool), CachedCompute)>,
    graphics_cache: Vec<(GraphicsLookupKey, CachedGraphics)>,
    graphics_strides: Vec<CompactStrides>,
    bound_heaps: Option<(Option<u32>, Option<u32>)>,
    compute_tables: Vec<Option<(u32, usize)>>,
    graphics_tables: Vec<Option<(u32, usize)>>,
    compute_tables_gen: u64,
    graphics_tables_gen: u64,
    root_entries: Vec<FastRootEntry>,
    root_words: Vec<u32>,
    vertex_entries: Vec<(usize, u64, u32, u32)>,
    clear_rects: Vec<crate::list::Rect>,
    vertex_slots: InlineVertexSlots,
    last_compute_roots: Option<(u64, u64, Span)>,
    last_graphics_roots: Option<(u64, u64, Span)>,
    last_vertex: Option<(u64, Span)>,
    target_sets: Vec<FastTargets<B>>,
    raw_targets: Vec<RawTargets>,
    current_targets: u32,
    pending_targets: Option<u32>,
    targets_marked: bool,
    /// `(segment_index, insert_before_cmd_index, cmd)` in recording order.
    cmds: Vec<(usize, usize, FastCmd)>,
    /// The recording was moved to the submit thread (`BAREMETAL_SUBMIT_THREAD`); until `Reset`,
    /// another submission of the list takes the synchronous path.
    pub(super) taken: bool,
    plans: Vec<Arc<slot_plan::Plan>>,
}

impl<B: GraphicsBackend> Default for FastState<B> {
    fn default() -> Self {
        Self {
            heaps: Vec::new(),
            heaps_gen: 0,
            heap_ranges: Vec::new(),
            compute_pipes: Vec::new(),
            render_pipes: Vec::new(),
            pipes_gen: 0,
            compute_cache: Vec::new(),
            graphics_cache: Vec::new(),
            graphics_strides: Vec::new(),
            bound_heaps: None,
            compute_tables: Vec::new(),
            graphics_tables: Vec::new(),
            compute_tables_gen: 1,
            graphics_tables_gen: 1,
            root_entries: Vec::new(),
            root_words: Vec::new(),
            vertex_entries: Vec::new(),
            clear_rects: Vec::new(),
            vertex_slots: InlineVertexSlots::default(),
            last_compute_roots: None,
            last_graphics_roots: None,
            last_vertex: None,
            target_sets: Vec::new(),
            raw_targets: Vec::new(),
            current_targets: u32::MAX,
            pending_targets: None,
            targets_marked: false,
            cmds: Vec::new(),
            taken: false,
            plans: Vec::new(),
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

    fn intern_compute_pipe(&mut self, pso: Arc<TitleOwned<ComputePso<B>>>) -> u32 {
        if let Some(pos) = self.compute_pipes.iter().position(|p| Arc::ptr_eq(p, &pso)) {
            return pos as u32;
        }
        let idx = self.compute_pipes.len() as u32;
        self.compute_pipes.push(pso);
        idx
    }

    fn intern_render_pipe(
        &mut self,
        pso: Arc<TitleOwned<B::RenderPipeline>>,
        binding: Option<Arc<TitleOwned<Binding>>>,
    ) -> u32 {
        if let Some(pos) = self.render_pipes.iter().position(|(p, b)| {
            Arc::ptr_eq(p, &pso)
                && match (b, &binding) {
                    (Some(a), Some(c)) => Arc::ptr_eq(a, c),
                    (None, None) => true,
                    _ => false,
                }
        }) {
            return pos as u32;
        }
        let idx = self.render_pipes.len() as u32;
        self.render_pipes.push((pso, binding));
        idx
    }

    fn clear_pipe_caches(&mut self, epoch: u64) {
        self.compute_cache.clear();
        self.graphics_cache.clear();
        self.graphics_strides.clear();
        self.pipes_gen = epoch;
    }

    fn set_table(&mut self, compute: bool, slot: usize, val: Option<(u32, usize)>) {
        let (tables, epoch) = if compute {
            (&mut self.compute_tables, &mut self.compute_tables_gen)
        } else {
            (&mut self.graphics_tables, &mut self.graphics_tables_gen)
        };
        if val.is_none() && slot >= tables.len() {
            return;
        }
        if tables.len() <= slot {
            tables.resize(slot + 1, None);
        }
        if tables[slot] != val {
            tables[slot] = val;
            *epoch += 1;
        }
    }

    fn record_roots(&mut self, compute: bool, scalars: &[Option<Root<B>>], scalar_gen: u64) -> Span {
        let (tables_gen, cached) = if compute {
            (self.compute_tables_gen, self.last_compute_roots)
        } else {
            (self.graphics_tables_gen, self.last_graphics_roots)
        };
        if let Some((sg, tg, span)) = cached
            && sg == scalar_gen
            && tg == tables_gen
        {
            return span;
        }
        let tables = if compute { &self.compute_tables } else { &self.graphics_tables };
        let len = scalars.len().max(tables.len());
        let start = self.root_entries.len() as u32;
        self.root_entries.reserve(len);
        for slot in 0..len {
            if let Some(Some((h_slot, idx))) = tables.get(slot) {
                self.root_entries.push(FastRootEntry::Table(*h_slot, *idx));
                continue;
            }
            let entry = match scalars.get(slot).and_then(Option::as_ref) {
                None => FastRootEntry::None,
                Some(Root::View(a)) => FastRootEntry::View(*a),
                Some(Root::Constants(words)) => {
                    let w_start = self.root_words.len() as u32;
                    let w_len = words.len().min(usize::from(u16::MAX));
                    self.root_words.extend_from_slice(&words[..w_len]);
                    FastRootEntry::Constants(Span { start: w_start, len: w_len as u16 })
                }
                // Tables are dematerialized before an off-lock snapshot. One left here would
                // hold a heap `Rc` off the lock: leave it unset instead of panicking (#19).
                Some(Root::Table(..)) => {
                    debug_assert!(false, "a root table in an off-lock snapshot");
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a root table in an off-lock snapshot is left unset (first time)")
                    });
                    FastRootEntry::None
                }
            };
            self.root_entries.push(entry);
        }
        let span = Span { start, len: len.min(usize::from(u16::MAX)) as u16 };
        if compute {
            self.last_compute_roots = Some((scalar_gen, tables_gen, span));
        } else {
            self.last_graphics_roots = Some((scalar_gen, tables_gen, span));
        }
        span
    }

    fn record_vertex(&mut self, mesh: bool) -> Span {
        if mesh || self.vertex_slots.is_empty() {
            return Span::default();
        }
        let vertex_gen = self.vertex_slots.epoch;
        if let Some((vg, span)) = self.last_vertex
            && vg == vertex_gen
        {
            return span;
        }
        let start = self.vertex_entries.len() as u32;
        let count = self.vertex_slots.push_into(&mut self.vertex_entries);
        let span = Span { start, len: count.min(usize::from(u16::MAX)) as u16 };
        self.last_vertex = Some((vertex_gen, span));
        span
    }

    fn record_clear_rects(&mut self, rects: &[crate::list::Rect]) -> Span {
        if rects.is_empty() {
            return Span::default();
        }
        let start = self.clear_rects.len() as u32;
        let len = rects.len().min(usize::from(u16::MAX));
        self.clear_rects.extend_from_slice(&rects[..len]);
        Span { start, len: len as u16 }
    }

    fn clear_arenas(&mut self) {
        self.root_entries.clear();
        self.root_words.clear();
        self.vertex_entries.clear();
        self.clear_rects.clear();
        self.last_compute_roots = None;
        self.last_graphics_roots = None;
        self.last_vertex = None;
    }
}

type ResolvedHeaps = (Option<Rc<NativeHeap<Metal>>>, Option<Rc<NativeHeap<Metal>>>);

impl FastState<Metal> {
    fn resolve_heap_slot(&mut self, handle: u64) -> Option<(u32, usize, bool)> {
        let epoch = PUBLISHED_HEAPS_GEN.load(Ordering::Acquire);
        if self.heaps_gen == epoch {
            for r in &self.heap_ranges {
                if (r.start..r.end).contains(&handle) {
                    return Some((r.slot, ((handle - r.start) / r.step) as usize, r.sampler));
                }
            }
        }
        let heaps = PUBLISHED_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let locked_gen = PUBLISHED_HEAPS_GEN.load(Ordering::Acquire);
        if self.heaps_gen != locked_gen {
            self.heap_ranges.clear();
            self.heaps_gen = locked_gen;
        }
        let found = heaps.iter().find(|h| (h.meta.start..h.meta.end).contains(&handle))?;
        let meta = found.meta.as_ref();
        let (start, end, step, sampler, heap) = (
            meta.start,
            meta.end,
            meta.step,
            meta.kind == baremetal_backend::resources::HeapKind::Sampler,
            found.heap.clone(),
        );
        drop(heaps);
        let slot = self.intern_heap(heap);
        if !self.heap_ranges.iter().any(|r| r.start == start) {
            self.heap_ranges.push(CachedHeapRange { start, end, step, sampler, slot });
        }
        Some((slot, ((handle - start) / step) as usize, sampler))
    }

    fn resolve_compute(&mut self, key: usize, thread_counted: bool) -> Option<CachedCompute> {
        let epoch = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen == epoch
            && let Some(pos) = self.compute_cache.iter().rposition(|(k, _)| *k == (key, thread_counted))
        {
            let entry = self.compute_cache[pos].1;
            let last = self.compute_cache.len() - 1;
            if pos != last {
                self.compute_cache.swap(pos, last);
            }
            return Some(entry);
        }
        let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
        let locked_gen = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen != locked_gen {
            self.clear_pipe_caches(locked_gen);
        }
        let p = guard.as_ref()?;
        let found = if thread_counted { p.thread_pipes.get(&key) } else { p.pipes.get(&key) }?;
        let cloned = found.clone();
        drop(guard);
        let cached = match cloned {
            PublishedPipe::Compute { pso, threads } => {
                let slot = self.intern_compute_pipe(pso);
                CachedCompute::Compute { slot, threads }
            }
            PublishedPipe::Refused(w) => CachedCompute::Refused(w),
            _ => CachedCompute::Other,
        };
        if self.compute_cache.len() >= LIST_PIPE_CACHE_CAP {
            self.compute_cache.remove(0);
        }
        self.compute_cache.push(((key, thread_counted), cached));
        Some(cached)
    }

    fn resolve_graphics(
        &mut self,
        pipeline: usize,
        targets: &TargetFormats,
        strides: &[u32],
        rect: bool,
        one: bool,
    ) -> Option<CachedGraphics> {
        let ct = CompactTargets::from_formats(targets)?;
        let epoch = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen == epoch {
            let mut hit_pos = None;
            for (pos, (k, _)) in self.graphics_cache.iter().enumerate().rev() {
                if k.pipeline == pipeline
                    && k.rect == rect
                    && k.one == one
                    && k.targets == ct
                    && (k.strides_idx == u16::MAX
                        || self.graphics_strides[k.strides_idx as usize].matches(strides))
                {
                    hit_pos = Some(pos);
                    break;
                }
            }
            if let Some(pos) = hit_pos {
                let entry = self.graphics_cache[pos].1;
                let last = self.graphics_cache.len() - 1;
                if pos != last {
                    self.graphics_cache.swap(pos, last);
                }
                return Some(entry);
            }
        }
        let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
        let locked_gen = PUBLISHED_PIPES_GEN.load(Ordering::Acquire);
        if self.pipes_gen != locked_gen {
            self.clear_pipe_caches(locked_gen);
        }
        let p = guard.as_ref()?;
        let base = if rect {
            p.rect_pipes.get(&(pipeline, ct, one))?
        } else {
            p.pipes.get(&pipeline).or_else(|| p.console_pipes.get(&(pipeline, ct)))?
        };
        let (found, guessed, cs_opt) = match base {
            PublishedPipe::Guess => {
                let cs = CompactStrides::from_slice(strides)?;
                let resolved = p.guessed_pipes.get(&(pipeline, ct, cs, rect, one))?.clone();
                (resolved, true, Some(cs))
            }
            other => (other.clone(), false, None),
        };
        drop(guard);
        let cached = match found {
            PublishedPipe::Render { pso, binding, is_mesh, mesh_split, rect_strip } => {
                let slot = self.intern_render_pipe(pso, binding);
                CachedGraphics::Render { slot, is_mesh, mesh_split, rect_strip, guessed }
            }
            PublishedPipe::Skipped => CachedGraphics::Skipped,
            PublishedPipe::Refused(w) => CachedGraphics::Refused(w),
            PublishedPipe::MeshRefused(r) => CachedGraphics::MeshRefused(r),
            PublishedPipe::Compute { .. } => CachedGraphics::Compute,
            PublishedPipe::Guess => CachedGraphics::Guess,
        };
        let strides_idx = match cs_opt {
            Some(cs) => {
                if let Some(pos) = self.graphics_strides.iter().position(|s| *s == cs) {
                    pos as u16
                } else if self.graphics_strides.len() < LIST_PIPE_CACHE_CAP {
                    let idx = self.graphics_strides.len() as u16;
                    self.graphics_strides.push(cs);
                    idx
                } else {
                    return Some(cached);
                }
            }
            None => u16::MAX,
        };
        if self.graphics_cache.len() >= LIST_PIPE_CACHE_CAP {
            self.graphics_cache.remove(0);
        }
        self.graphics_cache.push((
            GraphicsLookupKey { pipeline, targets: ct, strides_idx, rect, one },
            cached,
        ));
        Some(cached)
    }

    fn intern_heap_rc(&mut self, t: &MetalTitle, rc: Rc<NativeHeap<Metal>>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Rc::ptr_eq(h.get(t), &rc)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(TitleOwned::new(t, rc, retire_heap));
        idx
    }

    fn resolve_roots_span(&self, t: &MetalTitle, span: Span) -> Vec<Option<Root<Metal>>> {
        if span.len == 0 {
            return Vec::new();
        }
        let entries = &self.root_entries[span.range()];
        let mut out = Vec::with_capacity(entries.len());
        for &entry in entries {
            out.push(match entry {
                FastRootEntry::None => None,
                FastRootEntry::View(a) => Some(Root::View(a)),
                FastRootEntry::Table(h_slot, idx) => {
                    Some(Root::Table(self.heaps[h_slot as usize].get(t).clone(), idx))
                }
                FastRootEntry::Constants(w) => Some(Root::Constants(self.root_words[w.range()].to_vec())),
            });
        }
        out
    }

    fn resolve_vertex_span(&self, span: Span) -> Vec<(usize, u64, u32, u32)> {
        if span.len == 0 {
            Vec::new()
        } else {
            self.vertex_entries[span.range()].to_vec()
        }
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

    pub(super) fn has_cmd_at(&self, seg: usize, pos: usize) -> bool {
        self.cmds.last().is_some_and(|&(s, p, _)| s == seg && p == pos)
    }
}

fn resolve_raw_targets(
    t: &mut MetalTitle,
    raw: &RawTargets,
) -> Option<(Targets<Metal>, TargetFormats, Vec<usize>)> {
    let views = &raw.color[..usize::from(raw.color_len)];
    let depth_key = raw.depth.map(|r| r.resource as usize);
    let depth = if raw.subresources {
        raw.depth.and_then(|record| t.depth_target_of(record))
    } else {
        depth_key.and_then(|key| t.texture_of(key).zip(t.format_of(key)))
    };
    let made: Option<Vec<_>> = views.iter().map(|slot| slot.and_then(|r| t.target_of(r))).collect();
    let made = made.filter(|_| !raw.subresources || raw.depth.is_none() || depth.is_some())?;
    let keys = views.iter().flatten().map(|r| r.resource as usize).chain(depth_key).collect();
    let formats = TargetFormats {
        color: made.iter().map(|(_, format)| *format).collect(),
        depth: depth.as_ref().filter(|_| !raw.drop_depth).map(|(_, format)| *format),
    };
    let targets = Targets {
        color: made.into_iter().map(|(texture, _)| texture).collect(),
        depth: depth.filter(|_| !raw.drop_depth).map(|(texture, _)| texture),
    };
    Some((targets, formats, keys))
}

fn resolve_target_set<'a>(
    fast: &FastState<Metal>,
    t: &mut MetalTitle,
    cache: &'a mut [Option<Option<Targets<Metal>>>],
    index: u32,
) -> Option<&'a Targets<Metal>> {
    let idx = index as usize;
    if idx >= fast.target_sets.len() {
        return None;
    }
    if cache[idx].is_none() {
        let resolved = match &fast.target_sets[idx] {
            FastTargets::Resolved(targets) => Some(targets.clone()),
            FastTargets::Pending(raw_idx) => {
                resolve_raw_targets(t, &fast.raw_targets[*raw_idx as usize])
                    .map(|(targets, _, _)| targets)
            }
        };
        cache[idx] = Some(resolved);
    }
    cache[idx].as_ref().and_then(Option::as_ref)
}

impl FastCmd {
    fn to_cmd(
        &self,
        fast: &FastState<Metal>,
        t: &mut MetalTitle,
        targets_cache: &mut [Option<Option<Targets<Metal>>>],
    ) -> Option<Cmd<Metal>> {
        Some(match self {
            FastCmd::Dispatch {
                pso,
                roots,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: fast.compute_pipes[*pso as usize].get(t).clone(),
                root: fast.resolve_roots_span(t, *roots),
                heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                groups: *groups,
                threads: *threads,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            FastCmd::Draw {
                pipe,
                topology,
                roots,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            } => {
                let resolved_targets = if *targets == u32::MAX {
                    Targets { color: Rc::from([]), depth: None }
                } else {
                    resolve_target_set(fast, t, targets_cache, *targets)?.clone()
                };
                let (pso, binding) = &fast.render_pipes[*pipe as usize];
                Cmd::Draw {
                    pso: pso.get(t).clone(),
                    binding: binding.as_ref().map(|b| b.get(t).clone()),
                    topology: *topology,
                    root: fast.resolve_roots_span(t, *roots),
                    heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                    targets: resolved_targets,
                    vertex: fast.resolve_vertex_span(*vertex),
                    index: *index,
                    state: *state,
                    call: *call,
                    indirect: *indirect,
                    count: *count,
                    records: *records,
                }
            }
            FastCmd::ClearRtv { record, color, rects } => {
                let (texture, _) = t.target_of(*record)?;
                let rects = if rects.len == 0 {
                    None
                } else {
                    Some(Arc::from(&fast.clear_rects[rects.range()]))
                };
                Cmd::Clear {
                    color: Some((texture, color.map(f64::from))),
                    depth: None,
                    rects,
                }
            }
            FastCmd::ClearDsv { record, flags, depth, stencil, subresources } => {
                let tex = if *subresources {
                    t.depth_target_of(*record).map(|(texture, _)| texture)
                } else {
                    t.texture_of(record.resource as usize)
                }?;
                let d = (*flags & 1 != 0).then_some(*depth);
                let s = (*flags & 2 != 0).then_some(*stencil);
                if d.is_none() && s.is_none() {
                    return None;
                }
                Cmd::Clear {
                    color: None,
                    depth: Some((tex, d, s)),
                    rects: None,
                }
            }
            FastCmd::Ambient { role, compute, targets } => {
                return ambient_cmd(fast, t, targets_cache, *role, *compute, *targets);
            }
        })
    }
}

/// The `Cmd::Ambient` `ambient::after` would have appended after the recorded dispatch or draw.
fn ambient_cmd(
    fast: &FastState<Metal>,
    t: &mut MetalTitle,
    targets_cache: &mut [Option<Option<Targets<Metal>>>],
    role: super::ambient::Role,
    compute: Option<AmbientCompute>,
    targets: u32,
) -> Option<Cmd<Metal>> {
    let pso = compute.map(|c| fast.compute_pipes[c.0 as usize].get(t).clone());
    let request = super::ambient::request(role, pso.as_deref())?;
    if request.stage.is_sky() {
        let sky = resolve_target_set(fast, t, targets_cache, targets)?.color.first()?.clone();
        return Some(Cmd::Ambient { request, root: Vec::new(), sky: Some(sky) });
    }
    let (_, roots) = compute?;
    let root = fast.resolve_roots_span(t, roots);
    Some(Cmd::Ambient { request, root, sky: None })
}

fn record_compute_roots(l: &mut MetalList) -> Span {
    let (scalars, epoch) = l.list.compute_roots();
    l.fast.record_roots(true, scalars, epoch)
}

fn record_draw_roots_and_vertex(l: &mut MetalList, mesh: bool) -> (Span, Span, Option<(u64, u32, bool)>, DrawState) {
    let (scalars, r_gen) = l.list.graphics_roots();
    let roots = l.fast.record_roots(false, scalars, r_gen);
    let vertex = l.fast.record_vertex(mesh);
    let (index, state) = l.list.draw_state(mesh);
    (roots, vertex, index, state)
}

pub(super) fn set_vertex_buffer(l: &mut MetalList, slot: usize, address: u64, size: u32, stride: u32) {
    l.fast.vertex_slots.set(slot, address, size, stride);
}

fn ambient_compute(l: &mut MetalList, pso: u32) {
    if !super::ambient::on() {
        return;
    }
    let Some(role) = crate::pipeline::ambient_role(l.pipeline as This) else { return };
    let (seg, pos) = (l.done.len(), l.list.cmds_len());
    let roots = record_compute_roots(l);
    l.fast.cmds.push((seg, pos, FastCmd::Ambient { role, compute: Some((pso, roots)), targets: u32::MAX }));
}

fn ambient_sky(l: &mut MetalList) {
    if !super::ambient::on() {
        return;
    }
    let Some(role) = crate::pipeline::ambient_role(l.pipeline as This) else { return };
    let (seg, pos) = (l.done.len(), l.list.cmds_len());
    l.fast.cmds.push((seg, pos, FastCmd::Ambient { role, compute: None, targets: l.fast.current_targets }));
}

/// Borrow immutable metadata under the recording lock. No title-owned reference is cloned here.
pub(crate) fn plan_slots(this: This) {
    if slot_plan::mode().1 {
        let mut l = crate::list::native(this).lock().unwrap_or_else(|e| e.into_inner());
        l.fast.plans = plans(&l);
    }
}

fn plans<B: DescriptorBackend>(l: &super::title::TitleList<B>) -> Vec<Arc<slot_plan::Plan>> {
    let fast = &l.fast;
    let mut rest = &fast.cmds[..];
    if !rest.windows(2).all(|w| w[0].0 <= w[1].0) { return Vec::new(); }
    let segments = l.done.iter().map(|(list, _)| list).chain([&l.list]);
    segments.enumerate().map(|(i, list)| {
        let (here, later) = rest.split_at(rest.partition_point(|c| c.0 <= i));
        rest = later;
        // Interleave both recordings in the same order as build_segments.
        slot_plan::build(list.cmds.len(), here.len(), |plan| {
            let mut at = 0;
            for (j, (_, before, cmd)) in here.iter().enumerate() {
                let to = (*before).clamp(at, list.cmds.len());
                for k in at..to { plan.slow(k + j, &list.cmds[k]); }
                at = to;
                let (roots, binding, check) = match cmd {
                    FastCmd::Dispatch { pso, roots, .. } => {
                        let pso = fast.compute_pipes[*pso as usize].inner.as_deref()?;
                        (roots, pso.binding.as_ref(), false)
                    }
                    FastCmd::Draw { pipe, roots, targets, .. } => {
                        let check = match fast.target_sets.get(*targets as usize) {
                            Some(FastTargets::Resolved(t)) => t.color.is_empty() && t.depth.is_none(),
                            Some(FastTargets::Pending(r)) => fast.raw_targets[*r as usize].color_len == 0,
                            None => true,
                        };
                        let binding = match &fast.render_pipes[*pipe as usize].1 {
                            Some(b) => Some(b.inner.as_deref()?),
                            None => None,
                        };
                        (roots, binding, check)
                    }
                    _ => continue,
                };
                plan.command(at + j, binding, check);
                for (slot, entry) in fast.root_entries[roots.range()].iter().enumerate() {
                    if let FastRootEntry::Table(h, first) = *entry {
                        let heap = fast.heaps[h as usize].inner.as_deref()?;
                        plan.table(slot, heap, first, binding);
                    }
                }
            }
            for k in at..list.cmds.len() { plan.slow(k + here.len(), &list.cmds[k]); }
            Some(())
        })
    }).collect::<Option<_>>().unwrap_or_default()
}

fn attach<B: GraphicsBackend>(
    l: &super::title::TitleList<B>,
    mut out: Vec<(super::list::NativeList<B>, Vec<super::title::Wait>)>,
) -> Vec<(super::list::NativeList<B>, Vec<super::title::Wait>)> {
    let plans = &l.fast.plans;
    // Recording only appends. A wait, a late command or materialization invalidates the positions.
    let slow = l.done.iter().map(|(list, _)| list).chain([&l.list]);
    if plans.len() == out.len() && plans.iter().map(|p| p.fast).sum::<usize>() == l.fast.cmds.len()
        && plans.iter().zip(slow).all(|(p, list)| p.slow == list.cmds.len()) {
        for ((segment, _), plan) in out.iter_mut().zip(plans) {
            segment.slot_plan = Some(plan.clone());
        }
    }
    out
}

/// Builds submission segments directly from `l` under `TITLE` without mutating `l` or double-cloning.
pub(super) fn build_segments(
    t: &mut MetalTitle,
    l: &MetalList,
) -> Vec<(super::list::NativeList<Metal>, Vec<super::title::Wait>)> {
    if l.fast.cmds.is_empty() {
        return attach(l, l.segments(t));
    }
    let fast = &l.fast.cmds;
    if !fast.windows(2).all(|w| w[0].0 <= w[1].0) {
        return merge_segments(t, l);
    }
    let mut targets_cache = vec![None; l.fast.target_sets.len()];
    // A command has 272 bytes, and a frame about 15,000: each is made at its place in a list of the
    // right size. Merged in afterwards, it moves three or four times.
    let mut segment = |list: &super::list::NativeList<Metal>, recorded: &[(usize, usize, FastCmd)]| {
        let mut cmds = Vec::with_capacity(list.cmds.len() + recorded.len());
        let mut at = 0;
        for (_, before, fcmd) in recorded {
            let to = (*before).clamp(at, list.cmds.len());
            cmds.extend_from_slice(&list.cmds[at..to]);
            at = to;
            cmds.extend(fcmd.to_cmd(&l.fast, t, &mut targets_cache));
        }
        cmds.extend_from_slice(&list.cmds[at..]);
        list.with_cmds_and_notes(cmds)
    };
    let mut out = Vec::with_capacity(l.done.len() + 1);
    let mut rest = &fast[..];
    for (i, (list, waits)) in l.done.iter().enumerate() {
        let (here, later) = rest.split_at(rest.partition_point(|c| c.0 <= i));
        rest = later;
        out.push((segment(list, here), waits.clone()));
    }
    out.push((segment(&l.list, rest), l.waits_slice().to_vec()));
    attach(l, out)
}

/// [`build_segments`] for commands recorded in any order of their segments.
fn merge_segments(
    t: &mut MetalTitle,
    l: &MetalList,
) -> Vec<(super::list::NativeList<Metal>, Vec<super::title::Wait>)> {
    let mut targets_cache = vec![None; l.fast.target_sets.len()];
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for (seg, pos, fcmd) in &l.fast.cmds {
        if let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut targets_cache) {
            by_seg[(*seg).min(done_len)].push((*pos, cmd));
        }
    }
    let current_ins = by_seg.pop().unwrap_or_default();
    let mut out = Vec::with_capacity(done_len + 1);
    for ((seg_list, waits), ins) in l.done.iter().zip(by_seg) {
        let mut snap = seg_list.snapshot();
        if !ins.is_empty() {
            snap.merge_cmds(ins);
        }
        out.push((snap, waits.clone()));
    }
    let mut cur_snap = l.list.snapshot();
    if !current_ins.is_empty() {
        cur_snap.merge_cmds(current_ins);
    }
    out.push((cur_snap, l.waits_slice().to_vec()));
    out
}

pub(super) fn named_inputs(l: &MetalList, visit: &mut dyn FnMut(Recording<'_>)) {
    for cmd in l.done.iter().map(|(seg, _)| seg).chain([&l.list]).flat_map(|l| &l.cmds) {
        Recording::record(cmd, visit);
    }
    let (fast, mut seen) = (&l.fast, baremetal_core::fast_hash::HashSet::default());
    for (_, _, cmd) in &fast.cmds {
        let (roots, heap, indirect, dispatch, binding) = match cmd {
            FastCmd::Draw { pipe, roots, heaps, indirect, .. } =>
                (roots, heaps.0, indirect, false, fast.render_pipes[*pipe as usize].1.as_ref().and_then(|b| b.inner.as_deref())),
            FastCmd::Dispatch { pso, roots, heaps, indirect, .. } =>
                (roots, heaps.0, indirect, true, fast.compute_pipes[*pso as usize].inner.as_deref().and_then(|p| p.binding.as_ref())),
            _ => continue,
        };
        if indirect.is_none() && !seen.insert((binding.map(std::ptr::from_ref), roots.start, roots.len, heap, dispatch)) { continue; }
        let meta = |slot: u32| &fast.heaps[slot as usize].inner.as_deref().expect("live heap").meta;
        let entries = &fast.root_entries[roots.range()];
        visit(Recording { binding, heap: heap.map(meta), dispatch, len: entries.len(), param: &|i| Some(match *entries.get(i)? {
            FastRootEntry::None => return None,
            FastRootEntry::View(a) => Param::View(a),
            FastRootEntry::Table(h, at) => Param::Table(meta(h), at),
            FastRootEntry::Constants(w) => Param::Constants(&fast.root_words[w.range()]),
        }) });
    }
}

/// A root argument of a [`HeapDraw`].
pub(super) enum HeapRoot<'a> {
    View(u64),
    /// The list's interned heap, the heap itself and the table's first entry in it.
    Table(u32, &'a NativeHeap<Metal>, usize),
    Constants(&'a [u32]),
}

/// A draw or dispatch whose shaders index the resource heap `heap`.
pub(super) struct HeapDraw<'a> {
    pub binding: &'a Binding,
    pub heap: &'a NativeHeap<Metal>,
    /// Where the heap's `Rc` is: the list's interned heap ([`fast_heap`]), or a command of a list that was held
    /// ([`held_heap`]).
    pub heap_slot: u32,
    pub dispatch: bool,
    args: Args<'a>,
}

/// The root arguments of a [`HeapDraw`].
enum Args<'a> {
    Recorded(&'a [FastRootEntry], &'a FastState<Metal>),
    /// Of a list that was held, and the heaps by whose places its tables' heaps are numbered.
    Held(&'a [Option<Root<Metal>>], &'a [Rc<NativeHeap<Metal>>]),
}

impl<'a> HeapDraw<'a> {
    pub fn root(&self, slot: usize) -> Option<HeapRoot<'a>> {
        Some(match self.args {
            Args::Recorded(entries, fast) => match *entries.get(slot)? {
                FastRootEntry::None => return None,
                FastRootEntry::View(a) => HeapRoot::View(a),
                FastRootEntry::Table(h, at) => HeapRoot::Table(h, fast.heaps[h as usize].inner.as_deref()?, at),
                FastRootEntry::Constants(w) => HeapRoot::Constants(&fast.root_words[w.range()]),
            },
            Args::Held(roots, heaps) => match roots.get(slot)?.as_ref()? {
                Root::View(a) => HeapRoot::View(*a),
                Root::Table(heap, at) => {
                    let known = heaps.iter().position(|h| Rc::ptr_eq(h, heap));
                    HeapRoot::Table(known.map_or(u32::MAX, |h| h as u32), heap, *at)
                }
                Root::Constants(words) => HeapRoot::Constants(words),
            },
        })
    }

    pub fn roots(&self) -> impl Iterator<Item = (usize, HeapRoot<'a>)> {
        let len = match self.args {
            Args::Recorded(entries, _) => entries.len(),
            Args::Held(roots, _) => roots.len(),
        };
        (0..len).filter_map(|slot| Some((slot, self.root(slot)?)))
    }
}

/// The heap-indexing draws and dispatches among the recorded commands `range` of `l`, as
/// [`keep_heap_draw_sources_for_lists`] visits them: equal ones once. Clones no `Rc`: any thread
/// may call it while the list's owner waits.
pub(super) fn heap_draws<'a>(l: &'a MetalList, range: std::ops::Range<usize>, mut visit: impl FnMut(&HeapDraw<'a>)) {
    let (fast, mut last, mut seen) = (&l.fast, None, baremetal_core::fast_hash::HashSet::default());
    for (_, _, cmd) in &fast.cmds[range] {
        let (binding, roots, heap_slot, indirect, dispatch) = match cmd {
            FastCmd::Draw { pipe, roots, heaps: (Some(heap), _), indirect, .. } =>
                (fast.render_pipes[*pipe as usize].1.as_ref().and_then(|b| b.inner.as_deref()), roots, *heap, indirect, false),
            FastCmd::Dispatch { pso, roots, heaps: (Some(heap), _), indirect, .. } =>
                (fast.compute_pipes[*pso as usize].inner.as_deref().and_then(|p| p.binding.as_ref()), roots, *heap, indirect, true),
            _ => continue,
        };
        let Some(binding) = binding.filter(|b| super::textures::bake::is_heap_draw(b)) else { continue };
        if indirect.is_none() {
            let sig = Some((std::ptr::from_ref(binding), roots.start, roots.len, heap_slot, dispatch));
            if last == sig || !seen.insert(sig) {
                continue;
            }
            last = sig;
        } else {
            last = None;
        }
        let Some(heap) = fast.heaps[heap_slot as usize].inner.as_deref() else { continue };
        let args = Args::Recorded(&fast.root_entries[roots.range()], fast);
        visit(&HeapDraw { binding, heap, heap_slot, dispatch, args });
    }
}

/// [`heap_draws`] for a list that was held: every one, as `HeapDrawScan::visit_native_list` takes them.
pub(super) fn held_draws<'a>(
    l: &'a super::list::NativeList<Metal>,
    range: std::ops::Range<usize>,
    heaps: &'a [Rc<NativeHeap<Metal>>],
    mut visit: impl FnMut(&HeapDraw<'a>),
) {
    for at in range {
        let (binding, root, heap, dispatch) = match &l.cmds[at] {
            Cmd::Draw { binding: Some(b), root, heaps: (Some(heap), _), .. } => (&**b, root, heap, false),
            Cmd::Dispatch { pso, root, heaps: (Some(heap), _), .. } => match &pso.binding {
                Some(b) => (b, root, heap, true),
                None => continue,
            },
            _ => continue,
        };
        if super::textures::bake::is_heap_draw(binding) {
            visit(&HeapDraw { binding, heap, heap_slot: at as u32, dispatch, args: Args::Held(root, heaps) });
        }
    }
}

/// The resource heap that command `at` of a list that was held is bound with.
pub(super) fn held_heap(l: &super::list::NativeList<Metal>, at: u32) -> Rc<NativeHeap<Metal>> {
    match &l.cmds[at as usize] {
        Cmd::Draw { heaps: (Some(heap), _), .. } | Cmd::Dispatch { heaps: (Some(heap), _), .. } => heap.clone(),
        _ => unreachable!("`held_draws` gives only commands with a heap"),
    }
}

/// How many recorded commands [`heap_draws`] walks.
pub(super) fn fast_len(l: &MetalList) -> usize {
    l.fast.cmds.len()
}

pub(super) fn fast_heap(t: &MetalTitle, l: &MetalList, slot: u32) -> Rc<NativeHeap<Metal>> {
    l.fast.heaps[slot as usize].get(t).clone()
}

/// By interned heap of `l`: whether it is a resource heap whose records are read in place.
pub(super) fn heaps_readable(t: &MetalTitle, l: &MetalList) -> Vec<bool> {
    let resource = baremetal_backend::resources::HeapKind::Resource;
    l.fast.heaps.iter().map(|h| h.get(t)).map(|h| h.kind == resource && t.host.records_readable_heap(h)).collect()
}

/// The segments of `l` recorded under `TITLE`.
pub(super) fn native_segments(l: &MetalList, visit: impl FnMut(&super::list::NativeList<Metal>)) {
    l.done.iter().map(|(segment, _)| segment).chain([&l.list]).for_each(visit);
}

/// Visits the resource tables bound in `lists` and any held segments, without cloning/merging `NativeList`
/// segments: whether a dispatch binds it, its heap, root slot and entries, and what the shader takes.
fn each_table<V>(t: &MetalTitle, lists: &glue::Lists, mut visit: V)
where
    V: FnMut(bool, &Rc<NativeHeap<Metal>>, usize, Range<usize>, Option<&Binding>),
{
    let push_heap_table = |visit: &mut V,
                           dispatch: bool,
                           h: &Rc<NativeHeap<Metal>>,
                           slot: usize,
                           at: usize,
                           binding: Option<&Binding>| {
        if h.kind == baremetal_backend::resources::HeapKind::Resource {
            let span = super::host::NativeHost::table_span(h, slot, at, binding);
            if !span.is_empty() {
                visit(dispatch, h, slot, span, binding);
            }
        }
    };
    let push_list_cmds = |visit: &mut V, list: &super::list::NativeList<Metal>| {
        for cmd in &list.cmds {
            let (dispatch, root, binding) = match cmd {
                Cmd::Dispatch { root, pso, .. } => (true, root, pso.binding.as_ref()),
                Cmd::Draw { root, binding, .. } => (false, root, binding.as_deref()),
                _ => continue,
            };
            for (slot, r) in root.iter().enumerate() {
                if let Some(Root::Table(h, at)) = r {
                    push_heap_table(visit, dispatch, h, slot, *at, binding);
                }
            }
        }
    };
    lists.each(|l| {
        for (seg_list, _) in &l.done {
            push_list_cmds(&mut visit, seg_list);
        }
        push_list_cmds(&mut visit, &l.list);
        for (_, _, fcmd) in &l.fast.cmds {
            let (dispatch, roots, binding) = match fcmd {
                FastCmd::Draw { pipe, roots, .. } => {
                    (false, *roots, l.fast.render_pipes[*pipe as usize].1.as_ref().map(|b| &**b.get(t)))
                }
                FastCmd::Dispatch { pso, roots, .. } => {
                    (true, *roots, l.fast.compute_pipes[*pso as usize].get(t).binding.as_ref())
                }
                _ => continue,
            };
            for (slot, &entry) in l.fast.root_entries[roots.range()].iter().enumerate() {
                if let FastRootEntry::Table(th_slot, at) = entry {
                    let h = l.fast.heaps[th_slot as usize].get(t);
                    push_heap_table(&mut visit, dispatch, h, slot, at, binding);
                }
            }
        }
    });
    for list in t.held.segments() {
        push_list_cmds(&mut visit, list);
    }
}

/// Scans `lists` and any held segments for texture names.
pub(super) fn scan_names_for_lists(t: &MetalTitle, lists: &glue::Lists) -> baremetal_core::fast_hash::HashSet<usize> {
    let mut tables = Vec::new();
    each_table(t, lists, |_, h, _, span, _| {
        tables.push((h.start, span.start, span.end, t.host.records_readable_heap(h)));
    });
    t.host.resources_named_from_tables(tables)
}

/// Those placed textures of `keys` that a shader of `lists` or of a held segment takes from a table:
/// whether a dispatch does, and its program, root slot and entry. Only entries the shader declares
/// count: what follows a table in the heap is another one, maybe of long ago.
pub(super) fn namers(t: &MetalTitle, lists: &glue::Lists, keys: &baremetal_core::fast_hash::HashSet<usize>) -> HashMap<usize, (bool, String)> {
    let views = crate::descriptor::view_records();
    let mut seen = baremetal_core::fast_hash::HashSet::default();
    let mut found: HashMap<usize, (bool, String)> = HashMap::default();
    each_table(t, lists, |dispatch, h, slot, span, binding| {
        let declared = super::host::table_declared_count(slot, binding).unwrap_or(span.len());
        if !seen.insert((h.start, span.start, declared, dispatch)) {
            return;
        }
        for (entry, index) in span.enumerate().take(declared) {
            let Ok(crate::descriptor::View::Placed(_, res, d)) = views.get(t.host.entry_record(h, index)) else { continue };
            let key = super::textures::placed_key(u64::from(d[10]) | u64::from(d[11]) << 32, res);
            if keys.contains(&key) && found.get(&key).is_none_or(|f| dispatch && !f.0) {
                found.insert(key, (dispatch, format!("{} {slot}.{entry}", binding.map_or("no name", |b| &b.name))));
            }
        }
    });
    found
}

/// All placed textures that shaders of `lists` or of a held segment take from a table, as [`namers`],
/// with every program that does.
pub(super) fn placed_readers(t: &MetalTitle, lists: &glue::Lists) -> super::textures::under_way::Readers {
    let views = crate::descriptor::view_records();
    let mut seen = baremetal_core::fast_hash::HashSet::default();
    let mut found = super::textures::under_way::Readers::default();
    each_table(t, lists, |_, h, slot, span, binding| {
        let declared = super::host::table_declared_count(slot, binding).unwrap_or(span.len());
        if !seen.insert((h.start, span.start, declared, binding.map(std::ptr::from_ref))) {
            return;
        }
        for index in span.take(declared) {
            let Ok(crate::descriptor::View::Placed(_, res, d)) = views.get(t.host.entry_record(h, index)) else { continue };
            let key = super::textures::placed_key(u64::from(d[10]) | u64::from(d[11]) << 32, res);
            found.entry(key).or_default().insert(binding.map_or("no name", |b| &b.name).to_string());
        }
    });
    found
}

/// Scans `lists` and any held segments for heap-reading draws and dispatches without materialising or cloning
/// `NativeList` segments when `names_wanted()` is false (#230, #268).
pub(super) fn keep_heap_draw_sources_for_lists(t: &mut MetalTitle, lists: &glue::Lists, mut prepared: Option<named_offlock::Prepared>) {
    if !super::textures::switch::on(super::textures::switch::BAKE_SOURCES) {
        return;
    }
    let found = prepared.as_mut().and_then(|p| p.found(t));
    if named_offlock::offlock_mode() != named_offlock::Mode::Off {
        use baremetal_metal::frame_time::{Metric, count};
        count(if found.is_some() { Metric::SyncNamedOfflockHits } else { Metric::SyncNamedOfflockStale }, 1);
    }
    let verify = named_offlock::offlock_mode() == named_offlock::Mode::Verify;
    use super::textures::bake::{FastMode, HeapDrawScan, RootRef, held_first, is_heap_draw, scan_fast_mode};
    let fast_mode = scan_fast_mode();
    let keep = held_first::mode();
    let mut scan = t.take_bake_scan_scratch(fast_mode == FastMode::On);
    if found.is_none() || verify {
        if keep != FastMode::Off {
            scan.note_reads();
        }
        let _list_scan = baremetal_metal::frame_time::Timer::new(
            baremetal_metal::frame_time::Metric::SyncNamedListScan,
        );
        let mut fast_verify = (fast_mode == FastMode::Verify || keep == FastMode::Verify)
            .then(|| HeapDrawScan::new_fast(t.host.memory(), true));
        let mut seen_cmds: baremetal_core::fast_hash::HashSet<(usize, usize, usize, u32, bool)> =
            baremetal_core::fast_hash::HashSet::default();
        let split = list_split::wanted(lists, fast_mode);
        let first = split.filter(|(_, m)| m.verify).map(|(lists, m)| list_split::found(t, lists, m.threads));
        if first.is_some() {
            // The scan on several threads keeps no such views: what only an old one names would look like its fault.
            scan.forget_guest_bufs();
        }
        let split_alone = split.is_some() && first.is_none();
        let mut visit = |scan: &mut HeapDrawScan<Metal>, fast_verify: &mut Option<HeapDrawScan<Metal>>| lists.each(|l| {
            for (seg_list, _) in &l.done {
                scan.visit_native_list(t, seg_list);
                if let Some(fs) = fast_verify.as_mut() {
                    fs.visit_native_list(t, seg_list);
                }
            }
            scan.visit_native_list(t, &l.list);
            if let Some(fs) = fast_verify.as_mut() {
                fs.visit_native_list(t, &l.list);
            }
            if split_alone {
                return;
            }
            seen_cmds.clear();
            let mut last_seen: Option<(usize, usize, usize, u32, bool)> = None;
            let mut root_refs: Vec<(usize, RootRef<'_, Metal>)> = Vec::new();
            for (_, _, fcmd) in &l.fast.cmds {
                let (b, roots, h_slot, indirect, dispatch) = match fcmd {
                    FastCmd::Draw {
                        pipe,
                        roots,
                        heaps: (Some(h_slot), _),
                        indirect,
                        ..
                    } => {
                        let Some(b_arc) = &l.fast.render_pipes[*pipe as usize].1 else { continue };
                        (&**b_arc.get(t), *roots, *h_slot, indirect, false)
                    }
                    FastCmd::Dispatch { pso, roots, heaps: (Some(h_slot), _), indirect, .. } => {
                        let Some(b) = &l.fast.compute_pipes[*pso as usize].get(t).binding else { continue };
                        (b, *roots, *h_slot, indirect, true)
                    }
                    _ => continue,
                };
                if !is_heap_draw(b) {
                    continue;
                }
                let r = roots.range();
                if indirect.is_none() {
                    let sig = (std::ptr::from_ref(b) as usize, r.start, r.end, h_slot, dispatch);
                    if last_seen == Some(sig) || !seen_cmds.insert(sig) {
                        continue;
                    }
                    last_seen = Some(sig);
                } else {
                    last_seen = None;
                }
                let heap = l.fast.heaps[h_slot as usize].get(t);
                if let Some(fs) = fast_verify.as_mut() {
                    root_refs.clear();
                    for (slot, &entry) in l.fast.root_entries[r].iter().enumerate() {
                        match entry {
                            FastRootEntry::None => {}
                            FastRootEntry::View(a) => root_refs.push((slot, RootRef::View(a))),
                            FastRootEntry::Table(th_slot, idx) => {
                                let th = l.fast.heaps[th_slot as usize].get(t);
                                root_refs.push((slot, RootRef::Table(th, idx)));
                            }
                            FastRootEntry::Constants(w) => {
                                root_refs.push((slot, RootRef::Constants(&l.fast.root_words[w.range()])));
                            }
                        }
                    }
                    let roots = root_refs.iter().copied();
                    if dispatch {
                        scan.visit_dispatch(t, b, heap, roots.clone(), *indirect);
                        fs.visit_dispatch(t, b, heap, roots, *indirect);
                    } else {
                        scan.visit_draw(t, b, heap, roots.clone(), *indirect);
                        fs.visit_draw(t, b, heap, roots, *indirect);
                    }
                } else {
                    let heaps = &l.fast.heaps;
                    let root_words = &l.fast.root_words;
                    let roots = l.fast.root_entries[r].iter().enumerate().filter_map(|(slot, &entry)| {
                        match entry {
                            FastRootEntry::None => None,
                            FastRootEntry::View(a) => Some((slot, RootRef::View(a))),
                            FastRootEntry::Table(th_slot, idx) => {
                                Some((slot, RootRef::Table(heaps[th_slot as usize].get(t), idx)))
                            }
                            FastRootEntry::Constants(w) => {
                                Some((slot, RootRef::Constants(&root_words[w.range()])))
                            }
                        }
                    });
                    if dispatch {
                        scan.visit_dispatch(t, b, heap, roots, *indirect);
                    } else {
                        scan.visit_draw(t, b, heap, roots, *indirect);
                    }
                }
            }
        });
        visit(&mut scan, &mut fast_verify);
        match (split, first) {
            (Some((lists, m)), Some(first)) => {
                list_split::compare(t, lists, m.threads, &first, &scan, || {
                    let mut again = HeapDrawScan::new_fast(t.host.memory(), true);
                    visit(&mut again, &mut None);
                    again.found_sorted_by_work()
                });
            }
            (Some((lists, m)), None) => list_split::scan(t, lists, &mut scan, m.threads),
            _ => {}
        }
        if keep == FastMode::Verify
            && let Some(plain) = fast_verify.take()
        {
            scan.check_noted(t, &plain);
        }
        if let Some(fs) = fast_verify {
            let legacy_res = scan.found_sorted_by_work();
            let fast_res = fs.found_sorted_by_work();
            if legacy_res != fast_res {
                let mut scan2 = HeapDrawScan::new_fast(t.host.memory(), false);
                lists.each(|l| {
                    let mut root_refs: Vec<(usize, RootRef<'_, Metal>)> = Vec::new();
                    for (seg_list, _) in &l.done {
                        scan2.visit_native_list(t, seg_list);
                    }
                    scan2.visit_native_list(t, &l.list);
                    for (_, _, fcmd) in &l.fast.cmds {
                        let (b, roots, h_slot, indirect, dispatch) = match fcmd {
                            FastCmd::Draw {
                                pipe,
                                roots,
                                heaps: (Some(h_slot), _),
                                indirect,
                                ..
                            } => {
                                let Some(b_arc) = &l.fast.render_pipes[*pipe as usize].1 else { continue };
                                (&**b_arc.get(t), *roots, h_slot, indirect, false)
                            }
                            FastCmd::Dispatch { pso, roots, heaps: (Some(h_slot), _), indirect, .. } => {
                                let Some(b) = &l.fast.compute_pipes[*pso as usize].get(t).binding else { continue };
                                (b, *roots, h_slot, indirect, true)
                            }
                            _ => continue,
                        };
                        if !is_heap_draw(b) {
                            continue;
                        }
                        let heap = l.fast.heaps[*h_slot as usize].get(t);
                        root_refs.clear();
                        for (slot, &entry) in l.fast.root_entries[roots.range()].iter().enumerate() {
                            match entry {
                                FastRootEntry::None => {}
                                FastRootEntry::View(a) => root_refs.push((slot, RootRef::View(a))),
                                FastRootEntry::Table(th_slot, idx) => {
                                    let th = l.fast.heaps[th_slot as usize].get(t);
                                    root_refs.push((slot, RootRef::Table(th, idx)));
                                }
                                FastRootEntry::Constants(w) => {
                                    root_refs.push((slot, RootRef::Constants(&l.fast.root_words[w.range()])));
                                }
                            }
                        }
                        let roots = root_refs.iter().copied();
                        if dispatch {
                            scan2.visit_dispatch(t, b, heap, roots, *indirect);
                        } else {
                            scan2.visit_draw(t, b, heap, roots, *indirect);
                        }
                    }
                });
                if scan2.found_sorted_by_work() == legacy_res {
                    baremetal_metal::frame_time::count(
                        baremetal_metal::frame_time::Metric::BakeScanFastMismatch,
                        1,
                    );
                    tracing::warn!(
                        legacy_draws = legacy_res[0].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        fast_draws = fast_res[0].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        legacy_dispatches = legacy_res[1].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        fast_dispatches = fast_res[1].iter().map(|(_, v)| v.len()).sum::<usize>(),
                        "BAREMETAL_BAKE_SCAN_FAST=verify: fast list scan disagreed with legacy scan"
                    );
                } else {
                    tracing::debug!("BAREMETAL_BAKE_SCAN_FAST=verify: transient concurrent mutation during list scan");
                }
            }
        }
    }
    let mut first = scan.noted();
    match found {
        Some(found) if verify => {
            let mut early = HeapDrawScan::new_fast(t.host.memory(), fast_mode == FastMode::On);
            early.absorb(t, &found);
            let (early, locked) = (early.found_sorted_by_work(), scan.found_sorted_by_work());
            let missed = named_offlock::missed(&early, &locked).count();
            named_offlock::count_missed("indices", missed);
            if let Some(p) = prepared.as_mut() {
                p.explain(t, lists, &early, &locked);
            }
        }
        Some(found) => {
            scan.absorb(t, &found);
            if keep != FastMode::Off {
                first = prepared.and_then(|p| p.keep(t, found));
            }
        }
        None => {}
    }
    t.held_first = first.map(Rc::new);
    t.scan_held(&mut scan);
    t.finish_heap_draw_scan(scan);
}

/// Records the current render targets into `l.fast` under `TITLE` (`OMSetRenderTargets`).
pub(super) fn sync_targets(l: &mut MetalList) {
    l.fast.targets_marked = false;
    l.fast.pending_targets = None;
    if !enabled() {
        return;
    }
    let cur = l.list.current_targets();
    if cur.color.is_empty() && cur.depth.is_none() {
        l.fast.current_targets = u32::MAX;
    } else if l.fast.target_sets.last().is_none_or(|prev| match prev {
        FastTargets::Resolved(prev) => !prev.same(cur),
        FastTargets::Pending(_) => true,
    }) {
        l.fast.target_sets.push(FastTargets::Resolved(l.list.clone_targets()));
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    } else {
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    }
}

/// Attempts `OMSetRenderTargets` without `TITLE`, recording raw RTV/DSV descriptor records locally
/// for resolution at submission/materialization time while computing target formats lock-free.
pub(super) fn try_targets(this: This, color: &[u64], depth: u64) -> bool {
    if !enabled() || color.len() > MAX_COLOR_TARGETS {
        return false;
    }
    let mut views = [None; MAX_COLOR_TARGETS];
    for (dst, &h) in views.iter_mut().zip(color.iter()) {
        *dst = crate::descriptor::rtv_record(h);
    }
    let depth_view = crate::descriptor::dsv_record(depth);
    let subresources = baremetal_core::switch_on!(baremetal_core::switches::DSV_SUBRESOURCES);
    let drop_depth = std::env::var_os("BAREMETAL_DEBUG_NO_DEPTH_ATTACH")
        .is_some_and(|v| !v.is_empty() && v != "0");

    let mut color_formats = Vec::with_capacity(color.len());
    for slot in &views[..color.len()] {
        let Some(fmt) = slot.and_then(rtv_format_for) else {
            return false;
        };
        color_formats.push(fmt);
    }
    let depth_fmt = depth_view.and_then(|record| dsv_format_for(record, subresources));
    if depth_view.is_some() && depth_fmt.is_none() {
        return false;
    }

    glue::with_plain_list_inner(this, |l| {
        l.fast.targets_marked = false;
        l.targets_ready = true;
        l.targets = TargetFormats {
            color: color_formats,
            depth: depth_fmt.filter(|_| !drop_depth),
        };
        l.target_keys.clear();
        for slot in views[..color.len()].iter().flatten() {
            l.target_keys.push(slot.resource as usize);
        }
        if let Some(d) = depth_view {
            l.target_keys.push(d.resource as usize);
        }
        let raw = RawTargets {
            color_len: color.len() as u8,
            color: views,
            depth: depth_view,
            subresources,
            drop_depth,
        };
        let raw_idx = l.fast.raw_targets.len() as u32;
        l.fast.raw_targets.push(raw);
        if color.is_empty() && (depth_view.is_none() || drop_depth) {
            l.fast.current_targets = u32::MAX;
        } else {
            l.fast.target_sets.push(FastTargets::Pending(raw_idx));
            l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
        }
        l.fast.pending_targets = Some(raw_idx);
    });
    true
}

/// Attempts `ClearRenderTargetView` without `TITLE`, recording the raw RTV descriptor locally.
pub(super) fn try_clear_rtv(
    this: This,
    handle: u64,
    color: [f32; 4],
    rects: &[crate::list::Rect],
) -> bool {
    if !enabled() || super::pass_on() || glue::tracing_targets() {
        return false;
    }
    let Some(record) = crate::descriptor::rtv_record(handle) else {
        return true;
    };
    if rtv_format_for(record).is_none() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let seg = l.done.len();
        let pos = l.list.cmds_len();
        let rects = l.fast.record_clear_rects(rects);
        l.fast.cmds.push((seg, pos, FastCmd::ClearRtv { record, color, rects }));
    });
    glue::mark_targets_drawn(&[record.resource as usize]);
    true
}

/// Attempts `ClearDepthStencilView` without `TITLE`, recording the raw DSV descriptor locally.
pub(super) fn try_clear_dsv(
    this: This,
    record: crate::descriptor::RtvRecord,
    flags: u32,
    depth: f32,
    stencil: u8,
    subresources: bool,
) -> bool {
    if !enabled() || super::pass_on() || glue::tracing_targets() {
        return false;
    }
    if dsv_format_for(record, subresources).is_none() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let seg = l.done.len();
        let pos = l.list.cmds_len();
        l.fast.cmds.push((seg, pos, FastCmd::ClearDsv { record, flags, depth, stencil, subresources }));
    });
    glue::mark_targets_drawn(&[record.resource as usize]);
    true
}

/// Materializes pending list-local binds and commands into `l.done` and `l.list` under `TITLE`.
pub(super) fn materialize(t: &mut MetalTitle, l: &mut MetalList) {
    if let Some(raw_idx) = l.fast.pending_targets.take() {
        match resolve_raw_targets(t, &l.fast.raw_targets[raw_idx as usize]) {
            Some((targets, formats, keys)) => {
                l.targets_ready = true;
                l.targets = formats;
                l.target_keys = keys;
                l.list.set_render_targets(&targets.color, targets.depth.as_ref());
            }
            None => {
                l.targets_ready = false;
                l.targets = TargetFormats::default();
                l.target_keys.clear();
                l.list.set_render_targets(&[], None);
                glue::warn_once("a render target the host cannot make; the passes that use it are refused");
            }
        }
    }
    l.fast.vertex_slots.sync_to_list(&mut l.list);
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
    #[derive(Default)]
    struct MaterializeScratch {
        targets_cache: Vec<Option<Option<Targets<Metal>>>>,
        by_seg: Vec<Vec<(usize, Cmd<Metal>)>>,
        merge_buf: Vec<Cmd<Metal>>,
    }
    thread_local! {
        static MATERIALIZE_SCRATCH: std::cell::RefCell<MaterializeScratch> =
            std::cell::RefCell::new(MaterializeScratch::default());
    }
    MATERIALIZE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.targets_cache.clear();
        scratch.targets_cache.resize(l.fast.target_sets.len(), None);
        let done_len = l.done.len();
        let cur_len = l.list.cmds_len();
        let append_only = l
            .fast
            .cmds
            .iter()
            .all(|(seg, pos, _)| *seg >= done_len && *pos >= cur_len);
        if append_only {
            // Fast path: every pending command appends directly to the current segment tail,
            // eliminating intermediate `by_seg` allocations and `merge_cmds` copies.
            l.list.cmds.reserve(l.fast.cmds.len());
            for (_, _, fcmd) in &l.fast.cmds {
                if let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut scratch.targets_cache) {
                    l.list.push_materialized(cmd);
                }
            }
        } else {
            let need_segs = done_len + 1;
            if scratch.by_seg.len() < need_segs {
                scratch.by_seg.resize_with(need_segs, Vec::new);
            }
            for seg_vec in &mut scratch.by_seg[..need_segs] {
                seg_vec.clear();
            }
            for &(seg, pos, ref fcmd) in &l.fast.cmds {
                let Some(cmd) = fcmd.to_cmd(&l.fast, t, &mut scratch.targets_cache) else {
                    continue;
                };
                let target_seg = seg.min(done_len);
                scratch.by_seg[target_seg].push((pos, cmd));
            }
            for (seg_idx, (seg_list, _)) in l.done.iter_mut().enumerate() {
                let MaterializeScratch { by_seg, merge_buf, .. } = &mut *scratch;
                seg_list.merge_cmds_with_scratch(&mut by_seg[seg_idx], merge_buf);
            }
            let MaterializeScratch { by_seg, merge_buf, .. } = &mut *scratch;
            l.list.merge_cmds_with_scratch(&mut by_seg[done_len], merge_buf);
        }
        // Drop all `Rc`-bearing elements before returning so zero `Rc`s remain in TLS outside `TITLE`.
        scratch.targets_cache.clear();
        scratch.merge_buf.clear();
        for seg_vec in &mut scratch.by_seg {
            seg_vec.clear();
        }
    });
    l.fast.cmds.clear();
    l.fast.plans.clear();
    l.fast.clear_arenas();
}

/// Moves `Rc<NativeHeap>` binds out of `l.list.state` back into `l.fast` and snapshots render
/// targets before `TITLE` is released, keeping `l.list.state` 100% free of heap `Rc`s outside `TITLE`.
pub(super) fn dematerialize_state(t: &MetalTitle, l: &mut MetalList) {
    if !enabled() {
        return;
    }
    l.fast.vertex_slots.sync_from_list(&l.list);
    let (res, samp) = l.list.take_heaps();
    let r_slot = res.map(|rc| l.fast.intern_heap_rc(t, rc));
    let s_slot = samp.map(|rc| l.fast.intern_heap_rc(t, rc));
    l.fast.bound_heaps = Some((r_slot, s_slot));
    l.fast.compute_tables.clear();
    l.fast.compute_tables_gen += 1;
    for (slot, rc, idx) in l.list.take_all_root_tables(true) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(true, slot, Some((h_slot, idx)));
    }
    l.fast.graphics_tables.clear();
    l.fast.graphics_tables_gen += 1;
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
    let Some(bound) = glue::with_plain_list_inner(this, |l| {
        let Some((h_slot, index, _)) = l.fast.resolve_heap_slot(handle) else {
            return false;
        };
        if let Some(old) = l.list.take_root_table(compute, slot as usize) {
            retire_root(old);
        }
        l.fast.set_table(compute, slot as usize, Some((h_slot, index)));
        true
    }) else {
        return true;
    };
    bound || !glue::heap_defined(handle)
}

/// Attempts `SetDescriptorHeaps` without `TITLE`. Returns `false` only if one of `heaps` is a newly
/// created heap not yet realized under `TITLE`.
pub(super) fn try_set_heaps(this: This, heaps: &[This]) -> bool {
    if !enabled() {
        return false;
    }
    let mut spans = Vec::with_capacity(heaps.len());
    for &h in heaps {
        if let Some((start, sampler, _)) = crate::descriptor::span(h) {
            spans.push((start, sampler));
        }
    }
    glue::with_plain_list_inner(this, |l| {
        let (mut v_slot, mut s_slot) = (None, None);
        for &(start, sampler) in &spans {
            let Some((h_slot, _, is_sampler)) = l.fast.resolve_heap_slot(start) else {
                if glue::heap_defined(start) {
                    return false;
                }
                continue;
            };
            if sampler || is_sampler {
                s_slot = Some(h_slot);
            } else {
                v_slot = Some(h_slot);
            }
        }
        let (old_r, old_s) = l.list.take_heaps();
        if let Some(rc) = old_r {
            retire_heap(rc);
        }
        if let Some(rc) = old_s {
            retire_heap(rc);
        }
        l.fast.bound_heaps = Some((v_slot, s_slot));
        true
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch(this: This, x: u32, y: u32, z: u32) -> bool {
    if !fast_allowed(glue::FAST_DISPATCH) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        if super::metalfx::takes_lock(l) {
            return false;
        }
        let Some(hit) = l.fast.resolve_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            CachedCompute::Compute { slot: pso, .. } => {
                let groups = [x as usize, y as usize, z as usize];
                let skip = skip_direct_dispatch(groups);
                if !skip {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let roots = record_compute_roots(l);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            roots,
                            heaps,
                            groups,
                            threads: [u32::MAX; 3],
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                if !skip || groups.contains(&0) {
                    ambient_compute(l, pso);
                }
                true
            }
            CachedCompute::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), 1);
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            CachedCompute::Other => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_threads(this: This, threads: [u32; 3]) -> bool {
    if !fast_allowed(glue::FAST_THREADS) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = l.fast.resolve_compute(l.pipeline, true) else {
            return false;
        };
        match hit {
            CachedCompute::Compute { slot: pso, threads: per } => {
                let groups = std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d]));
                let skip = skip_direct_dispatch(groups);
                if !skip {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let roots = record_compute_roots(l);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            roots,
                            heaps,
                            groups,
                            threads,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                if !skip || groups.contains(&0) {
                    ambient_compute(l, pso);
                }
                true
            }
            CachedCompute::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), 1);
                glue::dropped_for("a dispatch of thread counts without a host compute pipeline", w);
                true
            }
            CachedCompute::Other => false,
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
    if !fast_allowed(glue::FAST_MESH) {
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
        let Some(hit) = l.fast.resolve_graphics(l.pipeline, &l.targets, &l.strides, false, false) else {
            return false;
        };
        let failure = match hit {
            CachedGraphics::Render { slot: pipe, is_mesh: true, mesh_split, .. } => {
                let call = DrawCall::Mesh { groups };
                if record.is_some() || !skip_direct_draw(&call) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, true);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pipe,
                            topology: Topology::Triangles,
                            roots,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: record,
                            count: count.map(|c| (c, 0)),
                            records: (stride, n),
                        },
                    ));
                }
                glue::ENCODED.fetch_add(records, Ordering::Relaxed);
                glue::MESH_COUNTS[0].fetch_add(records, Ordering::Relaxed);
                glue::MESH_SPLIT_DRAWN.fetch_add(u64::from(mesh_split) * records, Ordering::Relaxed);
                if !l.fast.targets_marked {
                    glue::mark_targets_drawn(&l.target_keys);
                    l.fast.targets_marked = true;
                }
                return true;
            }
            CachedGraphics::MeshRefused(r) => {
                pipeline_trace::record(Work::Mesh, Skip::Refused, n);
                r
            }
            CachedGraphics::Refused(reason) => {
                pipeline_trace::record(Work::Mesh, Skip::from_reason(reason), n);
                MeshRefusal::NoPipeline
            }
            CachedGraphics::Skipped => {
                glue::warn_once("a mesh dispatch whose guessed 0x1c8 stage registers are undecoded");
                MeshRefusal::NoPipeline
            }
            CachedGraphics::Render { is_mesh: false, .. } | CachedGraphics::Compute => {
                MeshRefusal::NoPipeline
            }
            CachedGraphics::Guess => return false,
        };
        for _ in 0..n {
            glue::refuse_mesh(failure, record.is_some());
        }
        true
    })
    .unwrap_or(true)
}

#[derive(Clone, Copy)]
struct ResolvedDraw {
    pipe: u32,
    topology: Topology,
    strip: bool,
}

enum FastGraphics {
    Ready(ResolvedDraw),
    Dropped,
    Miss,
}

fn resolve_fast_graphics(l: &mut MetalList, one: bool, records: u32) -> FastGraphics {
    if !l.targets_ready {
        glue::dropped("a draw of a pass whose render targets the host cannot make");
        return FastGraphics::Dropped;
    }
    let rect = l.topology == 17;
    let Some(hit) = l.fast.resolve_graphics(l.pipeline, &l.targets, &l.strides, rect, one) else {
        return FastGraphics::Miss;
    };
    let (pipe, is_mesh, rect_strip, guessed) = match hit {
        CachedGraphics::Render { slot, is_mesh, rect_strip, guessed, .. } => {
            (slot, is_mesh, rect_strip, guessed)
        }
        CachedGraphics::Skipped => {
            glue::warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            return FastGraphics::Dropped;
        }
        CachedGraphics::Refused(w) => {
            pipeline_trace::record(Work::Draw, Skip::from_reason(w), records);
            glue::dropped_for("a draw without a host render pipeline", w);
            return FastGraphics::Dropped;
        }
        CachedGraphics::MeshRefused(_) => {
            pipeline_trace::record(Work::Draw, Skip::Refused, records);
            glue::dropped_for("a draw without a host render pipeline", "a mesh pipeline the host refused");
            return FastGraphics::Dropped;
        }
        CachedGraphics::Compute => {
            glue::dropped_for("a draw without a host render pipeline", "a compute pipeline");
            return FastGraphics::Dropped;
        }
        CachedGraphics::Guess => return FastGraphics::Miss,
    };
    if is_mesh {
        glue::dropped("a draw of a mesh pipeline");
        return FastGraphics::Dropped;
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
    FastGraphics::Ready(ResolvedDraw { pipe, topology, strip })
}

pub(super) fn try_draw_instanced(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) -> bool {
    if !fast_allowed(glue::FAST_DRAW) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| match resolve_fast_graphics(l, false, 1) {
        FastGraphics::Miss => false,
        FastGraphics::Dropped => true,
        FastGraphics::Ready(r) => {
            let (v, inst, fv, fi) = if r.strip {
                (4, vertices / 3, 0, first / 3)
            } else {
                (vertices, instances, first, first_instance)
            };
            let call = DrawCall::Arrays {
                vertex_count: v,
                instance_count: inst,
                first_vertex: fv,
                first_instance: fi,
            };
            if !skip_direct_draw(&call) {
                let seg = l.done.len();
                let pos = l.list.cmds_len();
                let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                l.fast.cmds.push((
                    seg,
                    pos,
                    FastCmd::Draw {
                        pipe: r.pipe,
                        topology: r.topology,
                        roots,
                        heaps,
                        targets: l.fast.current_targets,
                        vertex,
                        index,
                        state,
                        call,
                        indirect: None,
                        count: None,
                        records: (0, 1),
                    },
                ));
                ambient_sky(l);
            }
            glue::ENCODED.fetch_add(1, Ordering::Relaxed);
            if !l.fast.targets_marked {
                glue::mark_targets_drawn(&l.target_keys);
                l.fast.targets_marked = true;
            }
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
    if !fast_allowed(glue::FAST_DRAW) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one, 1) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if one && r.strip && (3..=5).contains(&indices) && i64::from(first) + i64::from(base) == 0 {
                    let call = DrawCall::Arrays {
                        vertex_count: 4,
                        instance_count: instances,
                        first_vertex: 0,
                        first_instance,
                    };
                    if !skip_direct_draw(&call) {
                        let seg = l.done.len();
                        let pos = l.list.cmds_len();
                        let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                        let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                        l.fast.cmds.push((
                            seg,
                            pos,
                            FastCmd::Draw {
                                pipe: r.pipe,
                                topology: r.topology,
                                roots,
                                heaps,
                                targets: l.fast.current_targets,
                                vertex,
                                index,
                                state,
                                call,
                                indirect: None,
                                count: None,
                                records: (0, 1),
                            },
                        ));
                        ambient_sky(l);
                    }
                    glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                    if !l.fast.targets_marked {
                        glue::mark_targets_drawn(&l.target_keys);
                        l.fast.targets_marked = true;
                    }
                    return true;
                }
                if r.strip || l.topology == 17 {
                    return false;
                }
                let Some((_, _, wide)) = l.list.index_buffer() else {
                    return false;
                };
                let call = DrawCall::Indexed {
                    index_count: indices,
                    instance_count: instances,
                    first_index: first,
                    base_vertex: base,
                    first_instance,
                    wide,
                };
                if !skip_direct_draw(&call) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pipe: r.pipe,
                            topology: r.topology,
                            roots,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                    ambient_sky(l);
                }
                glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                if !l.fast.targets_marked {
                    glue::mark_targets_drawn(&l.target_keys);
                    l.fast.targets_marked = true;
                }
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
    if !fast_allowed(glue::FAST_INDIRECT_DISPATCH) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, max) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = l.fast.resolve_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            CachedCompute::Compute { slot: pso, .. } => {
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let roots = record_compute_roots(l);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso,
                            roots,
                            heaps,
                            groups: [0; 3],
                            threads: [u32::MAX; 3],
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                    ambient_compute(l, pso);
                }
                true
            }
            CachedCompute::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), max);
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            CachedCompute::Other => false,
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
    if !fast_allowed(glue::FAST_INDIRECT_DRAW) {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = indexed && l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one, max) {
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
                    let (roots, vertex, index, state) = record_draw_roots_and_vertex(l, false);
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.cmds.push((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pipe: r.pipe,
                            topology: r.topology,
                            roots,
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
                    if !l.fast.targets_marked {
                        glue::mark_targets_drawn(&l.target_keys);
                        l.fast.targets_marked = true;
                    }
                }
                true
            }
        }
    })
    .unwrap_or(true)
}

/// The draws and dispatches of `list` as they are recorded without `TITLE`; equal roots share their
/// entries.
#[cfg(test)]
pub(super) fn recorded_for_test(t: &MetalTitle, list: &super::list::NativeList<Metal>) -> MetalList {
    let mut l = MetalList::default();
    let f = &mut l.fast;
    let mut spans: Vec<(String, Span)> = Vec::new();
    for cmd in &list.cmds {
        let (Cmd::Draw { root, heaps, .. } | Cmd::Dispatch { root, heaps, .. }) = cmd else { continue };
        let mut intern = |h: &Rc<NativeHeap<Metal>>| {
            let known = f.heaps.iter().position(|k| Rc::ptr_eq(k.get(t), h));
            known.unwrap_or_else(|| {
                f.heaps.push(TitleOwned::new(t, h.clone(), retire_heap));
                f.heaps.len() - 1
            }) as u32
        };
        let heaps = (heaps.0.as_ref().map(&mut intern), heaps.1.as_ref().map(&mut intern));
        let mut name = String::new();
        let mut entries = Vec::new();
        for root in root.iter() {
            let words = f.root_words.len() as u32;
            entries.push(match root {
                None => FastRootEntry::None,
                Some(Root::View(at)) => FastRootEntry::View(*at),
                Some(Root::Table(h, at)) => FastRootEntry::Table(intern(h), *at),
                Some(Root::Constants(w)) => {
                    f.root_words.extend_from_slice(w);
                    FastRootEntry::Constants(Span { start: words, len: w.len() as u16 })
                }
            });
            name += &match (root, entries.last()) {
                (Some(Root::Constants(w)), _) => format!("{w:x?}"),
                (_, Some(FastRootEntry::View(at))) => format!("v{at:x}"),
                (_, Some(FastRootEntry::Table(h, at))) => format!("t{h}.{at}"),
                _ => "-".into(),
            };
        }
        let known = spans.iter().find(|(n, _)| *n == name).map(|&(_, span)| span);
        let roots = known.unwrap_or_else(|| {
            let span = Span { start: f.root_entries.len() as u32, len: entries.len() as u16 };
            f.root_entries.extend(entries);
            spans.push((name, span));
            span
        });
        let cmd = match cmd {
            Cmd::Dispatch { pso, groups, threads, indirect, count, records, .. } => {
                f.compute_pipes.push(TitleOwned::new(t, pso.clone(), retire_compute));
                let pso = f.compute_pipes.len() as u32 - 1;
                let (groups, threads, indirect, count, records) = (*groups, *threads, *indirect, *count, *records);
                FastCmd::Dispatch { pso, roots, heaps, groups, threads, indirect, count, records }
            }
            Cmd::Draw { pso, binding, topology, state, call, indirect, count, records, index, .. } => {
                let binding = binding.as_ref().map(|b| TitleOwned::new(t, b.clone(), retire_binding));
                f.render_pipes.push((TitleOwned::new(t, pso.clone(), retire_render), binding));
                let (pipe, vertex) = (f.render_pipes.len() as u32 - 1, Span::default());
                let (topology, index, indirect, count, records) = (*topology, *index, *indirect, *count, *records);
                let (state, call, targets) = (*state, *call, u32::MAX);
                FastCmd::Draw { pipe, topology, roots, heaps, targets, vertex, index, state, call, indirect, count, records }
            }
            _ => unreachable!(),
        };
        f.cmds.push((0, 0, cmd));
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::list::{capped, Capped};
    use crate::native::title::Wait;
    use crate::object::slot;
    use baremetal_formats::texture::Swizzle;
    use baremetal_shader::native::HwStage;
    use std::sync::mpsc;
    use std::time::Duration;

    const VS_POINT: &[u32] = &[
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        0xF800_08CF, 0x0504_0302, // exp pos0 v2, v3, v4, v5 done
        0xBF81_0000, // s_endpgm
    ];

    const PS_SOLID: &[u32] = &[
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];

    fn translate(stage: HwStage, words: &[u32]) -> baremetal_shader::emit::HostShader {
        let mut meta = [0u8; 0x10];
        meta[12] = 0x40;
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &meta).unwrap();
        crate::native::shaders::translate(&c).unwrap()
    }

    /// Runs `f` on a worker thread while another thread holds `TITLE`. Reports completion over a
    /// channel with `recv_timeout` and releases `TITLE` before panicking so a lock-taking
    /// regression fails promptly rather than hanging the test binary.
    fn run_while_title_held<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = glue::lock_for_test();
            ready_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        ready_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("holder acquired TITLE");

        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let _ = done_tx.send(res);
        });
        let outcome = done_rx.recv_timeout(Duration::from_secs(5));
        let _ = release_tx.send(());
        holder.join().expect("TITLE holder exited cleanly");
        let res = match outcome {
            Ok(res) => res,
            Err(err) => {
                let _ = worker.join();
                panic!("worker blocked on TITLE while it was held ({err})");
            }
        };
        worker.join().expect("worker thread joined");
        match res {
            Ok(val) => val,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    #[test]
    fn named_offlock_dedups_targetless_fast_draws_by_binding_while_title_is_held() {
        let list = crate::list::new_for_native_test();
        let addr = list as usize;
        let shader = Arc::new(TitleOwned {
            inner: Some(Rc::new(Binding::default())), retire: retire_binding,
        });
        run_while_title_held(move || {
            let list = addr as This;
            let pipeline = Arc::new(TitleOwned { inner: None, retire: retire_render });
            glue::with_plain_list_inner(list, |l| {
                l.fast.render_pipes.push((pipeline.clone(), Some(shader.clone())));
                l.fast.render_pipes.push((pipeline, Some(shader)));
                l.fast.root_words.push(19);
                l.fast.root_entries.push(FastRootEntry::Constants(Span { start: 0, len: 1 }));
                let roots = Span { start: 0, len: 1 };
                for (pipe, indirect) in [(0, None), (1, None), (1, Some(0x200)), (1, Some(0x200))] {
                    l.fast.cmds.push((0, 0, FastCmd::Draw {
                        pipe, topology: Topology::Triangles, roots, heaps: (None, None), targets: u32::MAX,
                        vertex: Span { start: 0, len: 0 }, index: None, state: DrawState::default(),
                        call: DrawCall::Arrays { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
                        indirect, count: None, records: (0, 1),
                    }));
                }
                let mut n = 0;
                named_inputs(l, &mut |recording| {
                    assert!(!recording.dispatch);
                    assert!(matches!((recording.param)(0), Some(Param::Constants([19]))));
                    n += 1;
                });
                assert_eq!(n, 3);
            }).unwrap();
        });
        crate::list::free_for_native_test(list);
    }

    fn install_recording_pipelines() -> (usize, usize) {
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local test compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");
        glue::with_title(|t| publish_thread_pipe(t, pso_key, &t.pipelines[&pso_key]))
            .expect("publish thread-counted compute pipeline for recording");

        let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
        let gfx_state = crate::native::state::Graphics::guess_base()
            .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let gfx_pso = match glue::with_title(|t| t.render_pipe(&vs, Some(&ps), &gfx_state, "list_local draw")).unwrap() {
            Pipe::Render(pso, _) => pso,
            other => panic!("expected render pipeline, got {}", match other {
                Pipe::Refused(w) => w,
                _ => "non-render",
            }),
        };
        let gfx_key = 0xDEAD_BEEF_1270usize;
        glue::install_test_render_pipeline(gfx_key, gfx_pso);

        (pso_key, gfx_key)
    }

    /// One line each time the set of switches that send recording through the locked path changes,
    /// none while it stays the same (#16): a trace window opening at frame N is named.
    #[test]
    fn a_new_set_of_locked_switches_is_logged_once() {
        let (last, name) = (AtomicU16::new(0), |i: usize| glue::FAST_RECORDING_OFF[i].0);
        assert_eq!(locked_switches_change(&last, 0), None);
        let at = |part| (0..16).find(|&i| name(i).contains(part)).unwrap();
        let (p, a) = (at("TRACE_PASSES"), at("AMBIENT (without"));
        let (passes, ambient) = (1 << p, 1 << a);
        assert_eq!(locked_switches_change(&last, ambient), Some(vec![name(a)]));
        assert_eq!(locked_switches_change(&last, ambient), None);
        let both = locked_switches_change(&last, ambient | passes).expect("the window opened");
        assert_eq!(both, [name(p), name(a)]);
        assert_eq!(locked_switches_change(&last, ambient | passes), None);
        assert_eq!(locked_switches_change(&last, ambient), Some(vec![name(a)]));
    }

    #[test]
    fn fast_path_drops_oversized_direct_dispatches_and_draws() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let (compute, graphics) = install_recording_pipelines();
        let list = crate::list::new_for_native_test();
        let before = capped();

        glue::set_pipeline(list, compute as This);
        assert!(try_dispatch(list, u32::MAX, 1, 1));
        assert!(try_dispatch_threads(list, [u32::MAX, 1, 1]));
        assert!(try_dispatch(list, 4, 1, 1));
        assert!(try_dispatch_threads(list, [65, 1, 1]));

        glue::set_pipeline(list, graphics as This);
        glue::topology(list, 4);
        glue::index_buffer(list, Some((0x6000, 64, false)));
        assert!(try_draw_instanced(list, 3, u32::MAX, 0, 0));
        assert!(try_draw_indexed(list, u32::MAX, 1, 0, 0, 0));
        assert!(try_draw_instanced(list, 3, 1, 0, 0));
        assert!(try_draw_indexed(list, 3, 1, 0, 0, 0));

        let after = capped();
        let commands = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let segments = build_segments(t, l);
                assert_eq!(segments.len(), 1);
                segments[0].0.cmds.iter().map(|cmd| match cmd {
                    Cmd::Dispatch { groups: [4, 1, 1], indirect: None, .. } => "dispatch",
                    Cmd::Dispatch { threads: [65, 1, 1], groups: [2, 1, 1], indirect: None, .. } => "thread-counted dispatch",
                    Cmd::Draw { call: DrawCall::Arrays { vertex_count: 3, instance_count: 1, .. }, indirect: None, .. } => "array draw",
                    Cmd::Draw { call: DrawCall::Indexed { index_count: 3, instance_count: 1, .. }, indirect: None, .. } => "indexed draw",
                    _ => "unexpected",
                }).collect::<Vec<_>>()
            })
        })
        .flatten()
        .expect("submission segments");
        glue::pipeline_released(compute as This);
        glue::pipeline_released(graphics as This);
        crate::list::free_for_native_test(list);

        assert_eq!(after[Capped::Dispatch as usize] - before[Capped::Dispatch as usize], 2);
        assert_eq!(after[Capped::Draw as usize] - before[Capped::Draw as usize], 2);
        assert_eq!(commands, ["dispatch", "thread-counted dispatch", "array draw", "indexed draw"]);
    }

    #[test]
    fn root_table_reset_and_interleaved_commands_record_while_title_is_held() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let srv_heap = crate::descriptor::test_heap(false, 16);
        let samp_heap = crate::descriptor::test_heap(true, 8);
        let srv_start = slot::<extern "system" fn(This) -> u64>(srv_heap, 0x48)(srv_heap);
        let samp_start = slot::<extern "system" fn(This) -> u64>(samp_heap, 0x48)(samp_heap);
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, srv_start)).flatten().is_some(),
            "shader-visible view heap realized and published"
        );
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, samp_start)).flatten().is_some(),
            "shader-visible sampler heap realized and published"
        );

        let (pso_key, gfx_key) = install_recording_pipelines();

        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        let rt_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv_handle);

        let list_a = crate::list::new_for_native_test();
        let list_b = crate::list::new_for_native_test();

        // Bind render targets via `OMSetRenderTargets` before locking `TITLE`, and populate
        // `list_b` so `reset_list(list_b)` retires an `Rc`-bearing list while `TITLE` is held.
        glue::targets(list_a, &[rtv_handle], 0);
        glue::root_table(list_b, true, 0, srv_start + 64);
        glue::with_list(list_b, |_, _| {});

        let addr_a = list_a as usize;
        let addr_b = list_b as usize;
        let srv_addr = srv_heap as usize;
        let samp_addr = samp_heap as usize;
        run_while_title_held(move || {
            let la = addr_a as This;
            let lb = addr_b as This;
            let heaps = [srv_addr as This, samp_addr as This];
            glue::set_heaps(la, &heaps);
            glue::set_pipeline(la, pso_key as This);
            glue::copy_memory(la, 0x2000, 0x1000, 64);
            glue::root_table(la, true, 0, srv_start + 32 * 3);
            glue::root_table(la, true, 1, srv_start + 32 * 5);
            // Overwriting slot 1 with constants must clear the pending table without `TITLE`.
            glue::root_constants(la, true, 1, 0, &[0xdead_beef]);
            glue::dispatch(la, 4, 1, 1);
            glue::wait_value(
                la,
                Wait { address: 0x3000, bytes: 4, comparison: 3, reference: 1, mask: u64::MAX },
            );
            assert!(glue::execute_indirect(
                la,
                crate::signature::Command::Dispatch,
                12,
                2,
                0x5000,
                None,
            ));
            glue::set_pipeline(la, gfx_key as This);
            glue::topology(la, 4);
            glue::index_buffer(la, Some((0x6000, 64, false)));
            glue::root_table(la, false, 0, srv_start + 32 * 2);
            glue::draw(la, 3, 1, 0, 0);
            assert!(glue::execute_indirect(
                la,
                crate::signature::Command::DrawIndexed,
                20,
                2,
                0x7000,
                None,
            ));
            glue::copy_memory(la, 0x4000, 0x3000, 32);
            glue::reset_list(lb);
        });

        // Verify `build_segments` (used by `submit`) before `with_list` mutates `list_a`, then
        // verify `with_list` materialization as well.
        let built_kinds = glue::with_title(|t| {
            glue::with_plain_list_inner(list_a, |l| {
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 2);
                let kind_of = |c: &Cmd<Metal>| match c {
                    Cmd::Copy { .. } => "copy",
                    Cmd::Dispatch { indirect: None, groups: [4, 1, 1], root, heaps, .. } => {
                        assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 3))));
                        assert_eq!(heaps.0.as_ref().map(|h| h.start), Some(srv_start));
                        assert_eq!(heaps.1.as_ref().map(|h| h.start), Some(samp_start));
                        "dispatch"
                    }
                    Cmd::Dispatch { indirect: Some(0x5000), records: (12, 2), .. } => "indirect-dispatch",
                    Cmd::Draw { indirect: None, targets, root, heaps, call: DrawCall::Arrays { vertex_count: 3, .. }, .. } => {
                        assert_eq!(targets.color.len(), 1, "draw inherited OMSetRenderTargets RTV");
                        assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 2))));
                        assert_eq!(heaps.0.as_ref().map(|h| h.start), Some(srv_start));
                        assert_eq!(heaps.1.as_ref().map(|h| h.start), Some(samp_start));
                        "draw"
                    }
                    Cmd::Draw { indirect: Some(0x7000), targets, records: (20, 2), call: DrawCall::Indexed { .. }, .. } => {
                        assert_eq!(targets.color.len(), 1, "indirect draw inherited RTV");
                        "indirect-draw"
                    }
                    _ => "other",
                };
                let k0: Vec<_> = segs[0].0.cmds.iter().map(kind_of).collect();
                let k1: Vec<_> = segs[1].0.cmds.iter().map(kind_of).collect();
                (k0, k1)
            })
        })
        .flatten()
        .expect("build_segments inspected");
        assert_eq!(built_kinds.0, vec!["copy", "dispatch"]);
        assert_eq!(built_kinds.1, vec!["indirect-dispatch", "draw", "indirect-draw", "copy"]);

        let (cuts, slot0_idx, slot1_const, gfx0_idx, bound_res) = glue::with_list(list_a, |_, l| {
            let slot0 = match l.list.compute_args().first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, srv_start);
                    Some(*idx)
                }
                _ => None,
            };
            let slot1 = match l.list.compute_args().get(1).and_then(|r| r.as_ref()) {
                Some(Root::Constants(words)) => Some(words.clone()),
                _ => None,
            };
            let gfx0 = match l.list.graphics_args().0.first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, srv_start);
                    Some(*idx)
                }
                _ => None,
            };
            (l.cuts, slot0, slot1, gfx0, l.list.resource_heap().map(|h| h.start))
        })
        .expect("materialized list_a");

        assert_eq!(cuts, 1, "wait after fast dispatch cut segment 0");
        assert_eq!(slot0_idx, Some(3), "compute root table resolved to entry 3");
        assert_eq!(slot1_const, Some(vec![0xdead_beef]), "constants overwrote slot 1 table");
        assert_eq!(gfx0_idx, Some(2), "graphics root table resolved to entry 2");
        assert_eq!(bound_res, Some(srv_start), "try_set_heaps bound resource heap");

        let b_empty = glue::with_list(list_b, |_, l| l.list.is_empty() && l.cuts == 0).unwrap();
        assert!(b_empty, "list_b was reset while TITLE was held");

        glue::pipeline_released(pso_key as This);
        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list_a);
        crate::list::free_for_native_test(list_b);
        slot::<extern "system" fn(This) -> u32>(rt, 0x10)(rt);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
        slot::<extern "system" fn(This) -> u32>(samp_heap, 0x10)(samp_heap);
        slot::<extern "system" fn(This) -> u32>(srv_heap, 0x10)(srv_heap);
    }

    #[test]
    fn dematerialize_state_clears_stale_fast_heaps_when_slow_path_binds_none() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let srv_heap = crate::descriptor::test_heap(false, 8);
        let srv_start = slot::<extern "system" fn(This) -> u64>(srv_heap, 0x48)(srv_heap);
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, srv_start)).flatten().is_some(),
            "realized view heap"
        );
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local stale heap compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline");

        let list = crate::list::new_for_native_test();
        glue::set_heaps(list, &[srv_heap]);
        // Simulate a slow `set_heaps` path binding `(None, None)` (e.g. `heap_of` failing for all
        // passed heaps); `dematerialize_state` must overwrite `fast.bound_heaps` with `(None, None)`.
        glue::with_list(list, |_, l| {
            l.list.set_heaps(None, None);
        });

        let list_addr = list as usize;
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::dispatch(l, 2, 1, 1);
        });

        let (cmd_heaps_none, state_heap_none) = glue::with_list(list, |t, l| {
            let segs = l.segments(t);
            let cmd_none = match segs[0].0.cmds.first() {
                Some(Cmd::Dispatch { heaps, .. }) => heaps.0.is_none() && heaps.1.is_none(),
                _ => false,
            };
            (cmd_none, l.list.resource_heap().is_none())
        })
        .expect("inspected list");
        assert!(cmd_heaps_none, "fast dispatch must not inherit stale bound_heaps after slow (None, None)");
        assert!(state_heap_none, "materialized state must keep (None, None) heaps");

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(srv_heap, 0x10)(srv_heap);
    }

    #[test]
    fn fast_table_bind_and_warm_dispatch_race_heap_and_pipeline_release() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local race compute");
        let pso_key = pso_obj as usize;
        let heap_mem = vec![0u8; 32 * 8];
        let heap_start = heap_mem.as_ptr() as u64;

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_worker = stop.clone();

        let (worker_tx, worker_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let mut iters = 0usize;
            while !stop_worker.load(Ordering::Relaxed) {
                glue::set_pipeline(l, pso_key as This);
                glue::root_table(l, true, 0, heap_start + 32);
                glue::dispatch(l, 1, 1, 1);
                glue::reset_list(l);
                iters += 1;
                std::thread::yield_now();
            }
            let _ = worker_tx.send(iters);
        });

        for _ in 0..24 {
            glue::heap_created(heap_start, false, 8, true);
            let _ = glue::with_title(|t| glue::realize_heap_for_test(t, heap_start));
            glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
                .expect("install compute pipeline");
            std::thread::yield_now();
            glue::heap_released(heap_start);
            glue::pipeline_released(pso_key as This);
        }

        stop.store(true, Ordering::Relaxed);
        let iters = worker_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("race worker finished without deadlocking");
        worker.join().expect("race worker joined cleanly");
        assert!(iters > 0);

        // Drain any remaining retired `Rc`s under `TITLE`.
        glue::with_title(|_| {});
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn warm_fast_path_dispatches_preserve_intervening_barriers() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local barrier compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        // Recording while `TITLE` is held guarantees `D1`, `D2`, and `D3` take `list_local`'s
        // warm fast path (`l.fast.cmds`), while `glue::barrier` appends to `l.list.cmds`.
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::dispatch(l, 1, 1, 1);
            glue::barrier(l);
            glue::barrier(l); // back-to-back with no intervening command: deduped
            glue::dispatch(l, 2, 1, 1);
            glue::barrier(l); // separated from the previous barrier by D2 in `l.fast.cmds`
            glue::dispatch(l, 3, 1, 1);
        });

        let (fast_len, built_seq) = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let fast_len = l.fast.cmds.len();
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let seq: Vec<&'static str> = segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Dispatch { groups: [1, 1, 1], .. } => "d1",
                        Cmd::Dispatch { groups: [2, 1, 1], .. } => "d2",
                        Cmd::Dispatch { groups: [3, 1, 1], .. } => "d3",
                        Cmd::Barrier(..) => "barrier",
                        _ => "other",
                    })
                    .collect();
                (fast_len, seq)
            })
        })
        .flatten()
        .expect("inspected fast list");
        assert_eq!(fast_len, 3, "all three dispatches queued on the warm fast path");
        assert_eq!(built_seq, vec!["d1", "barrier", "d2", "barrier", "d3"]);

        let materialized_seq = glue::with_list(list, |_, l| {
            l.list
                .cmds
                .iter()
                .map(|c| match c {
                    Cmd::Dispatch { groups: [1, 1, 1], .. } => "d1",
                    Cmd::Dispatch { groups: [2, 1, 1], .. } => "d2",
                    Cmd::Dispatch { groups: [3, 1, 1], .. } => "d3",
                    Cmd::Barrier(..) => "barrier",
                    _ => "other",
                })
                .collect::<Vec<_>>()
        })
        .expect("materialized list");
        assert_eq!(materialized_seq, vec!["d1", "barrier", "d2", "barrier", "d3"]);

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn per_list_pipe_cache_interns_once_and_invalidates_on_forget() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local per-list pipe cache");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        // First dispatch populates the per-list cache; subsequent dispatches must hit it without
        // taking PUBLISHED_PIPES.read() or cloning the pipeline Arc.
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            assert!(try_dispatch(l, 1, 1, 1));
        });

        let (pipes_after_first, strong_after_first) = glue::with_plain_list_inner(list, |l| {
            (l.fast.compute_pipes.len(), Arc::strong_count(&l.fast.compute_pipes[0]))
        })
        .expect("inspect list after first dispatch");
        assert_eq!(pipes_after_first, 1);

        // Hold PUBLISHED_PIPES write lock on this thread while a worker records 4 more dispatches:
        // a hit on the per-list cache succeeds without ever touching PUBLISHED_PIPES.
        let write_guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let ok = (0..4).all(|i| try_dispatch(l, i + 2, 1, 1));
            let _ = tx.send(ok);
        });
        let ok = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("per-list pipe cache must not block on PUBLISHED_PIPES");
        drop(write_guard);
        worker.join().expect("worker joined");
        assert!(ok);

        let (cmds_len, pipes_after_more, strong_after_more) = glue::with_plain_list_inner(list, |l| {
            (
                l.fast.cmds.len(),
                l.fast.compute_pipes.len(),
                Arc::strong_count(&l.fast.compute_pipes[0]),
            )
        })
        .expect("inspect list after cached dispatches");
        assert_eq!(cmds_len, 5);
        assert_eq!(pipes_after_more, 1);
        assert_eq!(strong_after_more, strong_after_first, "no Arc clones per dispatch");

        // Forgetting the pipeline must invalidate the per-list cache so a further dispatch misses.
        forget_pipeline(pso_key);
        let after_forget = try_dispatch(list, 9, 1, 1);
        assert!(!after_forget, "forgotten pipeline must miss per-list cache");

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn per_list_heap_cache_hits_without_global_lock_and_invalidates_on_forget() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let base = 0x5500_0000_0000u64;
        let heap_rc = glue::with_title(|t| {
            let heap = t
                .host
                .heap(baremetal_backend::resources::HeapKind::Resource, base, 16)
                .expect("create heap");
            publish_heap(t, base, base + 16 * 32, 32, false, &heap);
            heap
        })
        .expect("title active");

        // First root-table bind populates `l.fast.heap_ranges`.
        assert!(try_root_table(list, true, 0, base + 32 * 2));
        let (heaps_len, ranges_len, strong_first) = glue::with_plain_list_inner(list, |l| {
            (l.fast.heaps.len(), l.fast.heap_ranges.len(), Arc::strong_count(&l.fast.heaps[0]))
        })
        .expect("inspect heap cache");
        assert_eq!((heaps_len, ranges_len), (1, 1));

        // Hold PUBLISHED_HEAPS write lock while worker binds another slot from the same heap.
        let write_guard = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let ok = try_root_table(l, true, 1, base + 32 * 5);
            let _ = tx.send(ok);
        });
        let ok = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("per-list heap cache must not block on PUBLISHED_HEAPS");
        drop(write_guard);
        worker.join().expect("worker joined");
        assert!(ok);

        let (tables, strong_after) = glue::with_plain_list_inner(list, |l| {
            (l.fast.compute_tables.clone(), Arc::strong_count(&l.fast.heaps[0]))
        })
        .expect("inspect bound tables");
        assert_eq!(tables, vec![Some((0, 2)), Some((0, 5))]);
        assert_eq!(strong_after, strong_first, "no Arc clone/drop on heap cache hit");

        // Forgetting the heap must invalidate `heap_ranges` so lookup misses.
        forget_heap(base);
        let resolved_after = glue::with_plain_list_inner(list, |l| l.fast.resolve_heap_slot(base + 32))
            .expect("inspect list");
        assert!(resolved_after.is_none(), "forgotten heap must not hit per-list range cache");

        glue::with_title(|_| drop(heap_rc));
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn flat_root_arena_reuses_unchanged_spans_and_preserves_prior_mutations() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local flat root arena");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let base = 0x5600_0000_0000u64;
        let heap_rc = glue::with_title(|t| {
            let heap = t
                .host
                .heap(baremetal_backend::resources::HeapKind::Resource, base, 16)
                .expect("create heap");
            publish_heap(t, base, base + 16 * 32, 32, false, &heap);
            heap
        })
        .expect("title active");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::with_plain_list_inner(l, |ml| {
                set_root_constants(ml, true, 0, 0, &[10, 20]);
                set_root_view(ml, true, 1, 0x1000);
            });
            assert!(try_root_table(l, true, 2, base + 32 * 3));
            // Dispatches 1 & 2 share identical roots -> must reuse the same Span in the arena.
            assert!(try_dispatch(l, 1, 1, 1));
            assert!(try_dispatch(l, 2, 1, 1));
            // Mutate constant word in-place -> dispatch 3 must record a fresh Span without
            // altering dispatches 1 & 2.
            glue::with_plain_list_inner(l, |ml| {
                set_root_constants(ml, true, 0, 1, &[99]);
            });
            assert!(try_dispatch(l, 3, 1, 1));
            // Mutate table slot -> dispatch 4 must record a fresh Span with new table index.
            assert!(try_root_table(l, true, 2, base + 32 * 7));
            assert!(try_dispatch(l, 4, 1, 1));
        });

        let (entries_len, spans, built) = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let spans: Vec<Span> = l
                    .fast
                    .cmds
                    .iter()
                    .map(|(_, _, c)| match c {
                        FastCmd::Dispatch { roots, .. } => *roots,
                        _ => panic!("expected dispatch"),
                    })
                    .collect();
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let summaries: Vec<(Vec<u32>, u64, usize)> = segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Dispatch { root, .. } => {
                            let words = match root[0].as_ref() {
                                Some(Root::Constants(w)) => w.clone(),
                                _ => panic!("expected constants"),
                            };
                            let view = match root[1].as_ref() {
                                Some(Root::View(a)) => *a,
                                _ => panic!("expected view"),
                            };
                            let idx = match root[2].as_ref() {
                                Some(Root::Table(_, i)) => *i,
                                _ => panic!("expected table"),
                            };
                            (words, view, idx)
                        }
                        _ => panic!("expected dispatch"),
                    })
                    .collect();
                (l.fast.root_entries.len(), spans, summaries)
            })
        })
        .flatten()
        .expect("inspected built segments");

        // 4 dispatches, 3 distinct root states (3 slots each -> 9 entries, not 12).
        assert_eq!(spans[0], spans[1], "identical consecutive dispatches reuse Span");
        assert_ne!(spans[1], spans[2], "in-place constant update allocates fresh Span");
        assert_ne!(spans[2], spans[3], "table update allocates fresh Span");
        assert_eq!(entries_len, 9);
        assert_eq!(
            built,
            vec![
                (vec![10, 20], 0x1000, 3),
                (vec![10, 20], 0x1000, 3),
                (vec![10, 99], 0x1000, 3),
                (vec![10, 99], 0x1000, 7),
            ]
        );

        // Verify `materialize` produces identical commands and clears the arenas.
        let (mat_count, arena_after) = glue::with_list(list, |_, l| {
            (l.list.cmds.len(), (l.fast.root_entries.len(), l.fast.root_words.len()))
        })
        .expect("materialized list");
        assert_eq!(mat_count, 4);
        assert_eq!(arena_after, (0, 0));

        forget_heap(base);
        glue::pipeline_released(pso_key as This);
        glue::with_title(|_| drop(heap_rc));
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn targets_clears_and_draw_record_while_title_is_held() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let (_, gfx_key) = install_recording_pipelines();

        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        let dsv_heap = crate::descriptor::test_heap(false, 4);
        let dsv_handle = slot::<extern "system" fn(This) -> u64>(dsv_heap, 0x48)(dsv_heap);

        let rt_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        let ds_mem = vec![0u8; 64 * 1024];
        let ds = crate::resource::test_texture_at(
            ds_mem.as_ptr() as u64,
            (16, 16),
            1,
            20,
            Swizzle::LINEAR.0,
            1,
        );
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv_handle);
        crate::descriptor::create_dsv(std::ptr::null(), ds, std::ptr::null(), dsv_handle);

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let rect = crate::list::Rect { left: 1, top: 2, right: 8, bottom: 10 };

        run_while_title_held(move || {
            let l = list_addr as This;
            glue::targets(l, &[rtv_handle], dsv_handle);
            glue::clear_rtv(l, rtv_handle, [0.25, 0.5, 0.75, 1.0], &[]);
            glue::clear_rtv(l, rtv_handle, [1.0, 0.0, 0.0, 1.0], &[rect]);
            glue::clear_dsv(l, dsv_handle, 3, 0.5, 7, 0);
            glue::set_pipeline(l, gfx_key as This);
            glue::topology(l, 4);
            glue::draw(l, 3, 1, 0, 0);
        });

        let built = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let (expected_rt, _) = t.target_of(crate::descriptor::rtv_record(rtv_handle).unwrap()).unwrap();
                let (expected_ds, _) = t.depth_target_of(crate::descriptor::dsv_record(dsv_handle).unwrap()).unwrap();
                segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Clear { color: Some((tex, col)), depth: None, rects: None } => {
                            assert!(Rc::ptr_eq(tex, &expected_rt));
                            assert_eq!(*col, [0.25, 0.5, 0.75, 1.0]);
                            "clear-rtv"
                        }
                        Cmd::Clear { color: Some((tex, _)), depth: None, rects: Some(rs) } => {
                            assert!(Rc::ptr_eq(tex, &expected_rt));
                            assert_eq!(rs.len(), 1);
                            assert_eq!(
                                (rs[0].left, rs[0].top, rs[0].right, rs[0].bottom),
                                (rect.left, rect.top, rect.right, rect.bottom)
                            );
                            "clear-rtv-rect"
                        }
                        Cmd::Clear { color: None, depth: Some((tex, Some(d), Some(7))), rects: None } => {
                            assert!(Rc::ptr_eq(tex, &expected_ds));
                            assert_eq!(*d, 0.5);
                            "clear-dsv"
                        }
                        Cmd::Draw { targets, .. } => {
                            assert_eq!(targets.color.len(), 1);
                            assert!(Rc::ptr_eq(&targets.color[0], &expected_rt));
                            assert!(targets.depth.as_ref().is_some_and(|d| Rc::ptr_eq(d, &expected_ds)));
                            "draw"
                        }
                        _ => "other",
                    })
                    .collect::<Vec<_>>()
            })
        })
        .flatten()
        .expect("built segments");
        assert_eq!(built, vec!["clear-rtv", "clear-rtv-rect", "clear-dsv", "draw"]);

        let (ready, color_len, has_depth, cmds_len, clear_rects_after) = glue::with_list(list, |_, l| {
            (
                l.targets_ready,
                l.list.color_targets().len(),
                l.list.depth_target().is_some(),
                l.list.cmds.len(),
                l.fast.clear_rects.len(),
            )
        })
        .expect("materialized list");
        assert!(ready);
        assert_eq!((color_len, has_depth, cmds_len, clear_rects_after), (1, true, 4, 0));

        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(ds, 0x10)(ds);
        slot::<extern "system" fn(This) -> u32>(rt, 0x10)(rt);
        slot::<extern "system" fn(This) -> u32>(dsv_heap, 0x10)(dsv_heap);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
    }

    #[test]
    fn inline_vertex_slots_record_dedup_and_sync_to_list() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let mut fast = FastState::<Metal>::default();
        fast.vertex_slots.set(0, 0x1000, 64, 16);
        fast.vertex_slots.set(3, 0x3000, 128, 32);
        fast.vertex_slots.set(34, 0x9000, 256, 8);

        let span1 = fast.record_vertex(false);
        let span2 = fast.record_vertex(false);
        assert_eq!(span1, span2, "unchanged vertex slots reuse arena span");
        assert_eq!(
            fast.resolve_vertex_span(span1),
            vec![(0, 0x1000, 64, 16), (3, 0x3000, 128, 32), (34, 0x9000, 256, 8)]
        );

        // The same buffers with other strides are other bindings.
        fast.vertex_slots.set(3, 0, 0, 0);
        fast.vertex_slots.set(0, 0x1000, 64, 24);
        fast.vertex_slots.set(34, 0x9000, 256, 12);
        let span3 = fast.record_vertex(false);
        assert_ne!(span1, span3);
        assert_eq!(
            fast.resolve_vertex_span(span3),
            vec![(0, 0x1000, 64, 24), (34, 0x9000, 256, 12)]
        );

        let mut list = crate::native::list::NativeList::<Metal>::default();
        fast.vertex_slots.sync_to_list(&mut list);
        assert_eq!(list.vertex_buffer_address(3), None);
        let bound = [(0, (0x1000, 64, 24)), (34, (0x9000, 256, 12))];
        assert!(list.vertex_state().0.iter().map(|(&slot, &view)| (slot, view)).eq(bound));
        list.set_vertex_buffer_sized(0, 0x1000, 64, 28);
        fast.vertex_slots.sync_from_list(&list);
        let back = fast.record_vertex(false);
        assert_eq!(fast.resolve_vertex_span(back)[0], (0, 0x1000, 64, 28));
    }

    #[test]
    fn build_segments_shares_target_slice_across_draws() {
        if glue::with_title(|_| ()).is_none() || !super::enabled() {
            return;
        }
        let (pso_key, gfx_key) = install_recording_pipelines();
        let rt_mem = vec![0u8; 64 * 1024];
        let color_res = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (64, 64),
            1,
            28,
            baremetal_formats::texture::Swizzle::LINEAR.0,
            1,
        );
        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        crate::descriptor::create_rtv(std::ptr::null(), color_res, std::ptr::null(), rtv_handle);

        let list = crate::list::new_for_native_test();
        glue::targets(list, &[rtv_handle], 0);
        glue::set_pipeline(list, gfx_key as This);
        glue::topology(list, 4);
        glue::draw(list, 3, 1, 0, 0);
        glue::draw(list, 3, 1, 3, 0);

        let shared = glue::with_title(|t| {
            let native = crate::list::native(list);
            let l = native.lock().unwrap();
            let segs = build_segments(t, &l);
            let mut target_slices = Vec::new();
            for (seg, _) in &segs {
                for cmd in &seg.cmds {
                    if let Cmd::Draw { targets, .. } = cmd {
                        target_slices.push(targets.color.clone());
                    }
                }
            }
            assert_eq!(target_slices.len(), 2);
            Rc::ptr_eq(&target_slices[0], &target_slices[1])
        })
        .unwrap();
        assert!(shared, "consecutive draws sharing a target set must share Targets::color Rc");

        glue::pipeline_released(pso_key as This);
        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(color_res, 0x10)(color_res);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
    }

    /// Every field of a command, objects by their address.
    fn told(c: &Cmd<Metal>) -> String {
        fn at<T: ?Sized>(o: &Option<Rc<T>>) -> Option<*const u8> {
            o.as_ref().map(|o| Rc::as_ptr(o).cast())
        }
        let roots = |root: &[Option<Root<Metal>>]| -> Vec<String> {
            let one = |r: &Option<Root<Metal>>| match r {
                None => "none".into(),
                Some(Root::Constants(words)) => format!("{words:?}"),
                Some(Root::View(address)) => format!("{address:#x}"),
                Some(Root::Table(heap, index)) => format!("{:p} {index}", Rc::as_ptr(heap)),
            };
            root.iter().map(one).collect()
        };
        match c {
            Cmd::Dispatch { pso, root, heaps, groups, threads, indirect, count, records } => format!(
                "dispatch {:p} {:?} {:?} {groups:?} {threads:?} {indirect:?} {count:?} {records:?}",
                Rc::as_ptr(pso), roots(root), (at(&heaps.0), at(&heaps.1))
            ),
            Cmd::Draw {
                pso, binding, topology, root, heaps, targets, vertex, index, state, call, indirect, count, records,
            } => format!(
                "draw {:p} {:?} {topology:?} {:?} {:?} {:?} {:?} {vertex:?} {index:?} {state:?} {call:?} {indirect:?} {count:?} {records:?}",
                Rc::as_ptr(pso), at(binding), roots(root), (at(&heaps.0), at(&heaps.1)),
                targets.color.iter().map(Rc::as_ptr).collect::<Vec<_>>(), at(&targets.depth)
            ),
            Cmd::Clear { color, depth, rects } => format!(
                "clear {:?} {:?} {:?}",
                color.as_ref().map(|(texture, color)| (Rc::as_ptr(texture), color)),
                depth.as_ref().map(|(texture, depth, stencil)| (Rc::as_ptr(texture), depth, stencil)),
                rects.as_ref().map(|r| r.len())
            ),
            Cmd::Copy { dst, src, len } => format!("copy {dst:#x} {src:#x} {len}"),
            Cmd::Fill { dst, len, value } => format!("fill {dst:#x} {len} {value}"),
            Cmd::Barrier(kind, _) => format!("{kind:?}"),
            _ => panic!("not recorded here"),
        }
    }

    #[test]
    fn segments_made_in_place_are_the_merged_ones() {
        if glue::with_title(|_| ()).is_none() || !super::enabled() {
            return;
        }
        let start = |heap: This| slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
        let heaps = [crate::descriptor::test_heap(false, 64), crate::descriptor::test_heap(true, 8)];
        for heap in heaps {
            let made = glue::with_title(|t| glue::realize_heap_for_test(t, start(heap)));
            assert!(made.flatten().is_some());
        }
        let (compute, graphics) = install_recording_pipelines();
        let rt_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(rt_mem.as_ptr() as u64, (16, 16), 1, 28, Swizzle::SW_64KB_R_X.0, 1);
        let rtv = start(crate::descriptor::test_heap(false, 4));
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv);
        // Nothing, one command, several segments, and one of more commands than a frame has.
        for (commands, cut) in [(0, 41), (1, 41), (200, 41), (16_000, u32::MAX)] {
            let list = crate::list::new_for_native_test();
            glue::targets(list, &[rtv], 0);
            glue::set_heaps(list, &heaps);
            glue::topology(list, 4);
            for i in 0..commands {
                if i % cut == cut - 1 {
                    glue::wait_value(list, Wait { address: 0x3000, bytes: 4, comparison: 3, reference: i.into(), mask: u64::MAX });
                }
                if i % 5 == 1 { glue::barrier(list); }
                if i % 7 == 2 { glue::copy_memory(list, 0x2000, 0x1000, i.into()); }
                if i % 11 == 3 { glue::clear_rtv(list, rtv, [i as f32; 4], &[]); }
                glue::with_plain_list_inner(list, |l| {
                    if i % 13 == 4 {
                        l.list.write_value(0x4000, i.into(), 4);
                        l.list.notes.push((l.list.cmds_len(), i.to_string()));
                    }
                    set_vertex_buffer(l, 0, 0x5000 + u64::from(i), 64, 16);
                });
                let dispatch = i % 3 == 0;
                glue::set_pipeline(list, if dispatch { compute } else { graphics } as This);
                glue::root_constants(list, dispatch, 0, 0, &[i]);
                glue::root_table(list, dispatch, 1, start(heaps[0]) + 32 * u64::from(i % 64));
                glue::root_view(list, dispatch, 2, 0x10_0000 + 256 * u64::from(i));
                if dispatch { glue::dispatch(list, 1 + i % 9, 1, 1) } else { glue::draw(list, 3, 1, i, 0) }
            }
            let built = glue::with_title(|t| {
                glue::with_plain_list_inner(list, |l| {
                    assert!(l.fast.cmds.len() >= commands as usize, "recorded without the title's lock");
                    slot_plan_tests::close(l);
                    let built = build_segments(t, l);
                    for (segment, _) in &built {
                        if segment.cmds.iter().any(|c| matches!(c, Cmd::Draw { .. } | Cmd::Dispatch { .. })) {
                            t.host.check_slot_plan(segment);
                        }
                    }
                    [built, merge_segments(t, l)].map(|segments| {
                        let whole = |(s, waits): &(crate::native::list::NativeList<Metal>, Vec<Wait>)| {
                            let cmds: Vec<String> = s.cmds.iter().map(told).collect();
                            (cmds, s.notes.clone(), s.value_writes.clone(), waits.clone())
                        };
                        segments.iter().map(whole).collect::<Vec<_>>()
                    })
                })
            });
            let [placed, merged] = built.flatten().unwrap();
            assert_eq!(placed.len(), 1 + (commands / cut) as usize);
            assert!(placed.iter().map(|s| s.0.len()).sum::<usize>() >= commands as usize);
            assert!(placed == merged, "a list of {commands} commands");
            crate::list::free_for_native_test(list);
        }
    }
}

#[cfg(test)]
pub(in crate::native) mod slot_plan_tests {
    use super::*;
    use crate::native::{list::NativeList, title::TitleList};

    pub(in crate::native) fn close<B: DescriptorBackend>(l: &mut TitleList<B>) {
        l.fast.plans = plans(l);
    }

    pub(in crate::native) fn submitted<B: GraphicsBackend>(l: &TitleList<B>, list: NativeList<B>) -> NativeList<B> {
        let mut segments: Vec<_> = l.done.iter().map(|(s, w)| (s.snapshot(), w.clone())).collect();
        segments.push((list, Vec::new()));
        attach(l, segments).pop().unwrap().0
    }

    fn keep<T>(v: &Rc<T>) -> Arc<TitleOwned<T>> {
        Arc::new(TitleOwned { inner: Some(v.clone()), retire: drop })
    }

    // Record a table and a dispatch through the local arenas between two ordinary commands.
    pub(in crate::native) fn local_dispatch<B: GraphicsBackend>(l: &mut TitleList<B>, cmd: &Cmd<B>) {
        let Cmd::Dispatch { root, pso, .. } = cmd else { panic!() };
        let Some(Root::Table(heap, first)) = &root[0] else { panic!() };
        let f = &mut l.fast;
        f.heaps.push(keep(heap));
        f.compute_pipes.push(keep(pso));
        f.root_entries.push(FastRootEntry::Table(0, *first));
        f.cmds.push((0, 1, FastCmd::Dispatch {
            pso: 0, roots: Span { start: 0, len: 1 }, heaps: (None, None), groups: [1; 3],
            threads: [1; 3], indirect: None, count: None, records: (0, 0),
        }));
    }
}

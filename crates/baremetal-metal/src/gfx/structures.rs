//! `BAREMETAL_METAL_RT`: Metal acceleration structures built from the title's own calls into its
//! structure builder, named by the title addresses it builds at.
//!
//! [`Metal::prepare_structures`] takes a call's builds in submission order, ahead of encoding, so
//! that whatever the submission binds next finds the table as of its place in the queue;
//! [`Metal::encode_structures`] encodes what it made. A top level is given to a shader as the Metal
//! Shader Converter's header ([`Metal::structure_header`]).
//!
//! Every build is a full one, the title's updates too, unless `BAREMETAL_METAL_RT_REFIT` is on
//! (`structures_refit.rs`): a Metal refit keeps the first build's hierarchy, which rays pay for once
//! triangles have moved apart, and WinMac's pull request 274 reports GPU hangs with refits that full
//! builds did not have.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/metal/rt.rs and
//! tools/macos/metal-bridge.sh.

#[path = "structures_again.rs"]
mod again;
#[path = "structures_census.rs"]
mod census;
#[path = "structures_kernels.rs"]
mod kernels;
#[path = "structures_lives.rs"]
mod lives;
#[path = "structures_marks.rs"]
mod marks;
#[path = "structures_refit.rs"]
mod refit;
#[path = "structures_seats.rs"]
mod seats;
#[path = "structures_slow.rs"]
mod slow;
use marks::KEEP;
pub use refit::{hold_refits, top_refits};
use seats::{Seated, Seats};
pub use slow::PICTURE;

use super::*;
use baremetal_backend::structures::{
    ALLOW_UPDATE, COMPACTED, Geometry, Job, Level, PERFORM_UPDATE, PREFER_FAST_BUILD,
    QUANTISED_HEADER, Refusal, StructureOp,
};
use baremetal_shader::emit::queries::{
    NO_PLACE, NO_PLACES, PLACE_PACKED, PLACE_QUANTISED, PLACE_SWAPPED, PLACES_AT, Place,
};
use objc2_foundation::{NSArray, NSString};
use std::any::Any;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

type State = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
type Allocation = Retained<ProtocolObject<dyn MTLAllocation>>;
/// The host buffer that holds `len` bytes at a title address, and where in it they start.
pub type Resolve<'a> = dyn FnMut(u64, u64) -> Option<(Rc<Buffer>, *const u8)> + 'a;

/// Whether `BAREMETAL_METAL_RT` is on.
pub fn on() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::METAL_RT)
}

static REFUSED: [AtomicU64; Refusal::ALL.len()] = [const { AtomicU64::new(0) }; Refusal::ALL.len()];

/// Counts a structure not built.
pub fn refused(why: Refusal) {
    frame_time::count(Metric::RtRefused, 1);
    if let Some(at) = Refusal::ALL.iter().position(|&r| r == why) {
        REFUSED[at].fetch_add(1, Relaxed);
    }
}

/// Bytes of structures kept at most on a Mac whose GPU can hold `working_set`: a ninth of that, and
/// never over 4 GiB. A GPU that is asked for more than it can hold fails command buffers.
///
/// shortcut: without `BAREMETAL_METAL_RT_LET_GO` the levels longest unused go for good when this
/// fills with those the title still has; make `1` the default if `evicted` and `out_gone` rise together.
fn held_most(working_set: u64) -> u64 {
    (working_set / 9).min(4 << 30)
}
/// Scratch bytes of one encoder's builds at most (one larger build has an encoder to itself).
const SCRATCH_MOST: usize = 64 << 20;
/// Buffers kept for reuse, of each kind.
const SPARE_MOST: usize = 32;
/// The largest value a transform, or an instance's inverse, may hold.
const FAR: f32 = 100_000.0;

/// Where a top level's side buffer holds what: the shader converter's header (the top level's
/// resource ID, the address of the contributions), the instance count, a contribution an
/// instance, the instance records, then where their triangles are ([`PLACES_AT`]).
const COUNT_AT: usize = PLACES_AT as usize;
const CONTRIBUTIONS_AT: usize = 128;

fn records_at(instances: usize) -> usize {
    (CONTRIBUTIONS_AT + 4 * instances).next_multiple_of(64)
}

/// `MTLIndirectAccelerationStructureInstanceDescriptor`, its transform row major.
#[repr(C)]
#[derive(Clone, Copy)]
struct Record {
    transform: [u32; 12],
    options: u32,
    mask: u32,
    table: u32,
    user: u32,
    bottom: u64,
}
const _: () =
    assert!(size_of::<Record>() == size_of::<MTLIndirectAccelerationStructureInstanceDescriptor>());

#[derive(Clone, Copy)]
enum Kernel {
    PackedIndices,
    Indices16,
    Indices32,
    Quantised,
    Float3,
    Sum,
}
const KERNELS: [&str; 6] = [
    "rt_packed_indices",
    "rt_indices16",
    "rt_indices32",
    "rt_quantised",
    "rt_float3",
    "rt_sum",
];

/// The attribute format of a DXGI vertex format a build reads as it is.
fn attribute(dxgi: u32) -> Option<MTLAttributeFormat> {
    Some(match dxgi {
        24 => MTLAttributeFormat::UInt1010102Normalized,
        10 => MTLAttributeFormat::Half4,
        34 => MTLAttributeFormat::Half2,
        13 => MTLAttributeFormat::Short4Normalized,
        37 => MTLAttributeFormat::Short2Normalized,
        11 => MTLAttributeFormat::UShort4Normalized,
        35 => MTLAttributeFormat::UShort2Normalized,
        28 => MTLAttributeFormat::UChar4Normalized,
        31 => MTLAttributeFormat::Char4Normalized,
        49 => MTLAttributeFormat::UChar2Normalized,
        51 => MTLAttributeFormat::Char2Normalized,
        _ => return None,
    })
}

/// The bytes the decode passes write for `g`: its indices, its positions.
fn decoded(g: &Geometry) -> [usize; 2] {
    let triangles = g.triangles() as usize;
    if triangles == 0 {
        return [0; 2];
    }
    let indices = match g.index_format {
        0 => 0,
        42 => triangles * 12,
        _ => triangles.div_ceil(2) * 12,
    };
    let positions = if matches!(g.vertex_format, 6 | 16) {
        g.vertices as usize * 12
    } else {
        0
    };
    [indices, positions].map(|n| n.next_multiple_of(256))
}

/// Where a ray program finds the vertices of `g` in title memory.
///
/// shortcut: only the formats that the title's geometry was seen to have, without a transform of its
/// own; the vertices of another read as 0 (`placeless` counts them), add its format if that rises.
fn place(g: &Geometry) -> Option<Place> {
    let indices = match g.index_format {
        53 if g.swap => PLACE_PACKED | PLACE_SWAPPED,
        53 => PLACE_PACKED,
        57 => 0,
        _ => return None,
    };
    let (header, positions) = match g.vertex_format {
        6 => (0, 0),
        16 => (QUANTISED_HEADER, PLACE_QUANTISED),
        _ => return None,
    };
    let vb = g.vb.checked_sub(header)?;
    let plain = g.transform.is_none() && (g.ib | vb | g.stride << 32) >> 48 == 0;
    plain.then_some([g.ib | indices | positions, vb | g.stride << 48])
}

/// A structure object; its memory is let go through [`Structures::dropped`], since the residency
/// set does not keep it alive.
struct Object {
    accel: Accel,
    bytes: u64,
    held: Rc<Cell<u64>>,
    dropped: Rc<RefCell<Vec<Allocation>>>,
}

impl Object {
    fn id(&self) -> u64 {
        resource_id(self.accel.gpuResourceID())
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        self.held.set(self.held.get() - self.bytes);
        self.dropped
            .borrow_mut()
            .push(ProtocolObject::from_retained(self.accel.clone()));
    }
}

#[allow(dead_code)]
struct SendAllocBatch(Vec<Allocation>);

// SAFETY: Objective-C `release` on `MTLAllocation` is thread-safe, and batches are sent
// only after `removeAllocation` and `residency_timed(... set.commit())`.
unsafe impl Send for SendAllocBatch {}

/// Frees retired batches on a bounded background thread (at most 4 batches waiting).
/// Falls back to dropping on the caller if full or unavailable.
struct AsyncDropper<T: Send + 'static> {
    tx: Option<std::sync::mpsc::SyncSender<T>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<T: Send + 'static> AsyncDropper<T> {
    fn new(name: &'static str) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<T>(4);
        match std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                while let Ok(batch) = rx.recv() {
                    drop(batch);
                }
            }) {
            Ok(thread) => Self {
                tx: Some(tx),
                thread: Some(thread),
            },
            Err(err) => {
                tracing::warn!(%err, thread = name, "async drop thread unavailable; freeing inline");
                Self {
                    tx: None,
                    thread: None,
                }
            }
        }
    }

    fn retire(&self, batch: T) {
        if let Some(tx) = &self.tx {
            match tx.try_send(batch) {
                Ok(()) => {}
                Err(std::sync::mpsc::TrySendError::Full(batch))
                | Err(std::sync::mpsc::TrySendError::Disconnected(batch)) => drop(batch),
            }
        } else {
            drop(batch);
        }
    }
}

impl<T: Send + 'static> Drop for AsyncDropper<T> {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The structure at a title address. An address it was copied to shares it.
struct Built {
    /// The stand-in for a bottom level without a triangle.
    object: Rc<Object>,
    /// Top level: the side buffer ([`records_at`]) and the bottom levels it names.
    top: Option<(RawBuffer, Vec<Rc<Object>>)>,
    /// Bottom level: where its geometries are ([`place`]).
    places: Vec<Place>,
    /// The call that last built or named it.
    used: Cell<u64>,
    /// Its call's [`Prepared::lost`], and that of the full build a refit stands on.
    lost: Arc<AtomicBool>,
    base: Arc<AtomicBool>,
    /// A bottom level's, while refits are asked about.
    tree: RefCell<Option<refit::Tree>>,
    /// A top level's that can be refitted, with its job's flags.
    seats: RefCell<Option<(u32, Seats)>>,
    /// A bottom level's, where it is built again after it was let go.
    recipe: Option<Rc<again::Recipe>>,
}

impl Built {
    /// Whether the GPU may read it: a trace through a structure that was never built can hang it.
    fn whole(&self) -> bool {
        !self.lost.load(Relaxed) && !self.base.load(Relaxed)
    }

    /// Whether it is one address's alone, and none that was let go may ask for it: only then may
    /// something else be built in its place.
    fn alone(built: &Rc<Built>) -> bool {
        Rc::strong_count(built) == 1 && Rc::weak_count(built) == 0
    }
}

/// What is let go once the GPU has finished with it.
enum Left {
    Built(Rc<Built>),
    /// A shared buffer in the residency set, and a private one that encoders name.
    Side(RawBuffer),
    Work(RawBuffer),
    Title(RawBuffer),
    /// So many bytes went with [`Structures::evict`].
    Evicted(u64),
    /// The call that built the level at an address.
    Mark(u64, u64),
}

#[derive(Clone, Copy, Default, Debug)]
struct Counts {
    bottoms: u64,
    tops: u64,
    top_refits: u64,
    /// Top levels with more instances than [`seats::packed`] can number.
    past_index: u64,
    in_place: u64,
    copies: u64,
    copies_of_none: u64,
    instances: u64,
    /// Instances of a bottom level that is not built, of these those that rays would meet and whose
    /// level was let go, and instances with a transform Metal cannot build.
    unbuilt: u64,
    out_gone: u64,
    bad_transforms: u64,
    /// Geometries whose vertices a ray program cannot find ([`place`]).
    placeless: u64,
    evicted: u64,
    /// Of the evicted, those built again as they were named, of these those from other words than at
    /// first, those the GPU still had, those whose corners were no longer there, and instances left
    /// out though theirs could have been built.
    again: u64,
    differs: u64,
    back: u64,
    changed: u64,
    missed: u64,
    /// Levels gone as the title had given them up, instances that name one of these all the same,
    /// levels in use whose words changed, and levels that went though they could not be built again.
    given_up: u64,
    misread: u64,
    words_changed: u64,
    forced: u64,
    /// Structure views bound: to a top level, to the empty one.
    bound: u64,
    bound_empty: u64,
}

/// Command buffers numbered below this may trace rays.
static RAYS_BELOW: AtomicU64 = AtomicU64::new(0);

/// From the completion handlers: command buffer `serial` has ended.
pub(super) fn ended(serial: u64, done: &ProtocolObject<dyn MTLCommandBuffer>) {
    let nanos = ((done.GPUEndTime() - done.GPUStartTime()) * 1e9) as u64;
    slow::ended(serial, nanos);
    if serial < RAYS_BELOW.load(Relaxed) {
        frame_time::maximum(Metric::RtCbMax, nanos);
        refit::ended(
            nanos,
            crate::encode_parallel::cb_failed(done),
            || slow::traces(serial),
        );
    }
}

pub(crate) struct Structures {
    map: FastMap<u64, Rc<Built>>,
    /// A bottom level nobody's ray meets, for instances that name none, and a top level with no
    /// instance, for views that name none.
    stand_in: Rc<Object>,
    zeros: RawBuffer,
    empty: Rc<Built>,
    decoder: Decoder,
    /// Holds every structure and side buffer, and is on every queue.
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    changed: bool,
    queues: Vec<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    /// Let go while the coming submission was prepared, during the one before it, and earlier with
    /// the mark each waits for.
    leaving: Vec<Left>,
    left: Vec<Left>,
    kept: VecDeque<(u64, Vec<Left>)>,
    dropped: Rc<RefCell<Vec<Allocation>>>,
    dropper: AsyncDropper<SendAllocBatch>,
    sides: Vec<RawBuffer>,
    works: Vec<RawBuffer>,
    /// `BAREMETAL_METAL_RT_ROOMS_GO`: how many of `works`, from the front, lie there since the last report or longer.
    idle: Option<usize>,
    held: Rc<Cell<u64>>,
    /// [`held_most`], and what of `held` is evicted already and only waits for the GPU.
    most: u64,
    going: u64,
    calls: u64,
    counts: Counts,
    said: std::time::Instant,
    census: Option<census::Census>,
    lives: Option<lives::Lives>,
    marks: marks::Marks,
    again: Option<again::Again>,
    /// Of the submission being put together.
    load: slow::Load,
    refit: bool,
    bunch: bool,
    /// Frames so far, and the top levels built in this one: the next begins as one is built again,
    /// or after 32.
    frame: u32,
    seen: Vec<u64>,
    /// [`Metal::with_top_refits`].
    tops: u32,
    /// With refits on, or the census, which counts what they would do.
    reports: Option<(Arc<refit::Spare>, refit::Counts)>,
}

struct Decode {
    kernel: Kernel,
    source: RawBuffer,
    at: usize,
    out: usize,
    /// `Args` of `structures_kernels.rs`.
    args: [u32; 6],
}

struct Build {
    object: Rc<Object>,
    of: Described,
    scratch_at: usize,
    refit: bool,
    top: bool,
}

/// What a level is built of: Metal's descriptor, or what one is made of where it is encoded. That
/// takes Metal longer than all the rest here, and the thread that submits has no time to spare.
#[derive(Clone)]
enum Described {
    Now(Retained<MTLAccelerationStructureDescriptor>),
    Later(Arc<Bottom>),
}

impl Described {
    fn descriptor(&self) -> Retained<MTLAccelerationStructureDescriptor> {
        match self {
            Described::Now(d) => d.clone(),
            Described::Later(bottom) => bottom.descriptor(),
        }
    }
}

struct Bottom {
    parts: Vec<Part>,
    /// The decoded inputs of the call's levels.
    decoded: Option<RawBuffer>,
    usage: MTLAccelerationStructureUsage,
}
// SAFETY: Metal's buffers may be used and let go of on any thread, and nothing in it changes.
unsafe impl Send for Bottom {}
unsafe impl Sync for Bottom {}

/// A geometry of a bottom level.
struct Part {
    opaque: bool,
    triangles: usize,
    /// Its corners and where they start in their buffer, else in the decoded inputs.
    vertices: Option<RawBuffer>,
    vertices_at: usize,
    format: MTLAttributeFormat,
    stride: usize,
    /// Where its indices start in the decoded inputs.
    indices: Option<(usize, MTLIndexType)>,
    /// 48 bytes, and where they start.
    transform: Option<(RawBuffer, usize)>,
}

impl Part {
    /// Triangles without a size, at the origin.
    fn points(zeros: &RawBuffer, opaque: bool, triangles: usize) -> Part {
        Part {
            opaque,
            triangles,
            vertices: Some(zeros.clone()),
            vertices_at: 0,
            format: MTLAttributeFormat::Float3,
            stride: 12,
            indices: None,
            transform: None,
        }
    }

    fn descriptor(
        &self,
        decoded: Option<&ProtocolObject<dyn MTLBuffer>>,
    ) -> Retained<MTLAccelerationStructureGeometryDescriptor> {
        let d = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        d.setOpaque(self.opaque);
        if let Some((at, kind)) = self.indices {
            d.setIndexBuffer(decoded);
            // SAFETY: a decode pass writes the triangles' indices there ([`Structures::geometry`]).
            unsafe { d.setIndexBufferOffset(at) };
            d.setIndexType(kind);
        }
        d.setVertexBuffer(self.vertices.as_deref().or(decoded));
        // SAFETY: the last vertex ends inside the buffer: [`Structures::geometry`] has looked, or
        // sized it for the pass that writes them.
        unsafe { d.setVertexBufferOffset(self.vertices_at) };
        d.setVertexFormat(self.format);
        d.setVertexStride(self.stride);
        d.setTriangleCount(self.triangles);
        if let Some((buffer, at)) = &self.transform {
            // SAFETY: 48 bytes written there.
            unsafe {
                d.setTransformationMatrixBuffer(Some(buffer));
                d.setTransformationMatrixBufferOffset(*at);
            }
            d.setTransformationMatrixLayout(MTLMatrixLayout::RowMajor);
        }
        d.into_super()
    }
}

impl Bottom {
    fn descriptor(&self) -> Retained<MTLAccelerationStructureDescriptor> {
        let decoded = self.decoded.as_deref();
        let parts: Vec<_> = self.parts.iter().map(|p| p.descriptor(decoded)).collect();
        let d = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        d.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&parts)));
        d.setUsage(self.usage);
        d.into_super()
    }
}

/// The GPU work of one call.
#[derive(Default)]
struct Prepared {
    decodes: Vec<Decode>,
    decoded: Option<RawBuffer>,
    scratch: Option<RawBuffer>,
    /// The builds, an encoder each.
    stages: Vec<Vec<Build>>,
    /// Set once these builds are known not to have run: dropped before they were encoded, or in a
    /// command buffer the GPU failed.
    lost: Arc<AtomicBool>,
    /// [`Seats::built`] of the top levels built in full.
    built: Vec<Arc<AtomicBool>>,
    encoded: Cell<bool>,
    /// The buffer its decodes report to, and where it goes once they have run.
    told: Option<(RawBuffer, Arc<refit::Spare>)>,
    report: refit::Report,
    /// Levels it builds that are asked for their compacted size, and where to ([`lives`]).
    sized: Option<(Vec<(Rc<Object>, bool)>, RawBuffer)>,
}

impl Drop for Prepared {
    fn drop(&mut self) {
        if !self.encoded.get() {
            self.lost.store(true, Relaxed);
            let _ = self.report.set(Box::default());
        }
    }
}

/// The stage being filled: its scratch, its level, the addresses it writes.
#[derive(Default)]
struct Stage {
    scratch: usize,
    top: bool,
    dests: Vec<u64>,
    most: usize,
}

/// `buffers`' smallest that holds `len` without being four times too large.
fn fitting(buffers: &[RawBuffer], len: usize) -> Option<usize> {
    let fits = |b: &RawBuffer| (len..=4 * len.max(64 << 10)).contains(&b.length());
    (0..buffers.len())
        .filter(|&i| fits(&buffers[i]))
        .min_by_key(|&i| buffers[i].length())
}

/// [`fitting`], taken out.
fn reuse(buffers: &mut Vec<RawBuffer>, len: usize) -> Option<RawBuffer> {
    fitting(buffers, len).map(|at| buffers.swap_remove(at))
}

fn raw_buffer(
    dev: &ProtocolObject<dyn MTLDevice>,
    len: usize,
    options: MTLResourceOptions,
) -> Result<RawBuffer, Refusal> {
    let buf = dev.newBufferWithLength_options(len.next_multiple_of(64 << 10), options);
    let buf = buf.ok_or(Refusal::Device)?;
    crate::metal::note_address(&buf, "a buffer of the structures");
    Ok(buf)
}

/// A shared buffer the GPU is not reading. Metal is asked once where it is and how long: that takes
/// longer than a write, and a top level's is written in more than ten thousand places.
struct Memory<'a> {
    at: *mut u8,
    len: usize,
    _of: &'a RawBuffer,
}

impl Memory<'_> {
    fn of(buffer: &RawBuffer) -> Memory<'_> {
        Memory {
            at: buffer.contents().as_ptr().cast(),
            len: buffer.length(),
            _of: buffer,
        }
    }

    fn write<T: Copy>(&self, at: usize, value: T) {
        assert!(at + size_of::<T>() <= self.len, "a write past the buffer");
        // SAFETY: inside the shared buffer, checked above; nothing reads it until it is committed.
        unsafe { self.at.add(at).cast::<T>().write_unaligned(value) };
    }
}

fn write<T: Copy>(buffer: &RawBuffer, at: usize, value: T) {
    Memory::of(buffer).write(at, value);
}

fn in_bounds(transform: &[f32; 12]) -> bool {
    transform.iter().all(|v| v.is_finite() && v.abs() <= FAR)
}

/// The transform of an instance the title describes.
fn transform(d: &[u32; 16]) -> [f32; 12] {
    std::array::from_fn(|k| f32::from_bits(d[k]))
}

/// The linear part of a 3x4 transform.
fn linear(t: &[f32; 12]) -> [f64; 9] {
    [0, 1, 2, 4, 5, 6, 8, 9, 10].map(|i| f64::from(t[i]))
}

/// Whether Metal can build an instance with this transform: it inverts it, whatever the mask.
fn invertible(t: &[f32; 12]) -> bool {
    let [a, b, c, d, e, f, g, h, i] = linear(t);
    let cofactors = [
        e * i - f * h,
        f * g - d * i,
        d * h - e * g,
        c * h - b * i,
        a * i - c * g,
        b * g - a * h,
        b * f - c * e,
        c * d - a * f,
        a * e - b * d,
    ];
    let det = a * cofactors[0] + b * cofactors[1] + c * cofactors[2];
    det != 0.0 && cofactors.iter().all(|v| (v / det).abs() <= f64::from(FAR))
}

/// A record no ray meets, at `at`: the stand-in masked out, and not moved to the origin, which
/// would stretch the boxes over it.
fn idle(stand_in: u64, at: [f32; 3]) -> Record {
    let [x, y, z] = at;
    let transform = [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z];
    Record {
        transform: transform.map(f32::to_bits),
        options: 0,
        mask: 0,
        table: 0,
        user: 0,
        bottom: stand_in,
    }
}

/// A top level of the records in `side` ([`records_at`]), at most `most` of them.
fn top_descriptor(
    side: &RawBuffer,
    most: usize,
    usage: MTLAccelerationStructureUsage,
) -> Retained<MTLAccelerationStructureDescriptor> {
    let d = MTLIndirectInstanceAccelerationStructureDescriptor::descriptor();
    // SAFETY: `side` holds `most` records and the count at these places.
    unsafe {
        d.setInstanceDescriptorBuffer(Some(side));
        d.setInstanceDescriptorBufferOffset(records_at(most));
        d.setInstanceDescriptorStride(size_of::<Record>());
        d.setMaxInstanceCount(most);
        d.setInstanceCountBuffer(Some(side));
        d.setInstanceCountBufferOffset(COUNT_AT);
    }
    d.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
    d.setInstanceTransformationMatrixLayout(MTLMatrixLayout::RowMajor);
    d.setUsage(usage);
    d.into_super()
}

/// The title address of the bottom level an instance names.
fn named(d: &[u32; 16]) -> u64 {
    u64::from(d[14]) | u64::from(d[15]) << 32
}

fn write_header(side: &RawBuffer, top: &Object, instances: usize) {
    write(
        side,
        0,
        [top.id(), side.gpuAddress() + CONTRIBUTIONS_AT as u64],
    );
    write(side, COUNT_AT, instances as u32);
}

fn kernels(dev: &ProtocolObject<dyn MTLDevice>, report: bool) -> Result<Vec<State>, String> {
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let source = if report {
        format!("#define REPORT 1\n{}", kernels::SOURCE)
    } else {
        kernels::SOURCE.into()
    };
    let library = dev
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .map_err(|e| e.localizedDescription().to_string())?;
    KERNELS
        .iter()
        .map(|name| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or("no decode kernel")?;
            dev.newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| e.localizedDescription().to_string())
        })
        .collect()
}

impl Structures {
    /// Builds the stand-in and the empty top level on a queue of their own and waits for them:
    /// once, at the title's first call.
    fn new(metal: &Metal) -> Result<Structures, String> {
        let dev = &metal.dev;
        if !dev.supportsRaytracing() || !metal.pool_sets {
            return Err("it needs a GPU with ray tracing and the pool's residency set (BAREMETAL_METAL_RESIDENCY_SETS)".into());
        }
        let device = |_: Refusal| "Metal made no object for it".to_string();
        let set = track_residency_set(
            dev.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
                .map_err(|e| e.localizedDescription().to_string())?,
        );
        let (held, dropped) = (
            Rc::<Cell<u64>>::default(),
            Rc::<RefCell<Vec<Allocation>>>::default(),
        );
        let object =
            |d: &MTLAccelerationStructureDescriptor| -> Result<(Rc<Object>, usize), String> {
                let sizes = dev.accelerationStructureSizesWithDescriptor(d);
                let accel = dev
                    .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                    .ok_or("no structure")?;
                set.addAllocation(ProtocolObject::from_ref(&*accel));
                let bytes = accel.size() as u64;
                held.set(held.get() + bytes);
                Ok((
                    Rc::new(Object {
                        accel,
                        bytes,
                        held: held.clone(),
                        dropped: dropped.clone(),
                    }),
                    sizes.buildScratchBufferSize,
                ))
            };
        let zeros = raw_buffer(dev, 64, MTLResourceOptions::StorageModeShared).map_err(device)?;
        let none = MTLAccelerationStructureUsage::None;
        let bottom = Bottom {
            parts: vec![Part::points(&zeros, true, 1)],
            decoded: None,
            usage: none,
        };
        let bottom = bottom.descriptor();
        let (stand_in, bottom_scratch) = object(&bottom)?;
        // The one record is the stand-in's, masked out; the count is 0.
        let side = raw_buffer(
            dev,
            records_at(1) + size_of::<Record>(),
            MTLResourceOptions::StorageModeShared,
        )
        .map_err(device)?;
        set.addAllocation(ProtocolObject::from_ref(&*side));
        write(&side, records_at(1), idle(stand_in.id(), [0.0; 3]));
        let top = top_descriptor(&side, 1, none);
        let (empty, top_scratch) = object(&top)?;
        write_header(&side, &empty, 0);

        let scratch = raw_buffer(
            dev,
            bottom_scratch.max(top_scratch).max(1),
            MTLResourceOptions::StorageModePrivate,
        )
        .map_err(device)?;
        let queue = dev.newCommandQueue().ok_or("no queue")?;
        let cb = queue.commandBuffer().ok_or("no command buffer")?;
        cb.useResidencySet(&set);
        let fence = dev.newFence().ok_or("no fence")?;
        for (object, descriptor) in [(&stand_in, &bottom), (&empty, &top)] {
            let e = Encoding(
                cb.accelerationStructureCommandEncoder()
                    .ok_or("no structure encoder")?,
            );
            if !Rc::ptr_eq(object, &stand_in) {
                e.waitForFence(&fence);
            }
            e.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                &object.accel,
                descriptor,
                &scratch,
                0,
            );
            e.updateFence(&fence);
            e.end();
        }
        let changes = RESIDENCY.changes().ok_or("the host is stopping")?;
        set.commit();
        cb.commit();
        drop(changes);
        cb.waitUntilCompleted();
        if let Some(e) = cb.error() {
            return Err(e.localizedDescription().to_string());
        }
        let empty = Rc::new(Built {
            object: empty,
            top: Some((side, Vec::new())),
            places: Vec::new(),
            used: Cell::new(0),
            lost: Arc::default(),
            base: Arc::default(),
            tree: RefCell::default(),
            seats: RefCell::default(),
            recipe: None,
        });
        let (census, refit) = (census::Census::new(), refit::on());
        let again = again::Again::new(metal.recommended_working_set());
        let reports = (refit || census.is_some() || again.is_some()).then(Default::default);
        Ok(Structures {
            map: FastMap::default(),
            stand_in,
            zeros,
            empty,
            decoder: Decoder {
                kernels: kernels(dev, reports.is_some())?,
                reports: reports.is_some(),
            },
            set,
            changed: false,
            queues: Vec::new(),
            leaving: Vec::new(),
            left: Vec::new(),
            kept: VecDeque::new(),
            dropped,
            dropper: AsyncDropper::new("metal-rt-drop"),
            sides: Vec::new(),
            works: Vec::new(),
            idle: baremetal_core::switch_on!(baremetal_core::switches::METAL_RT_ROOMS_GO).then_some(0),
            held,
            most: match &again {
                Some(again) => again.most(),
                None => held_most(metal.recommended_working_set()),
            },
            going: 0,
            calls: 0,
            counts: Counts::default(),
            said: std::time::Instant::now(),
            census,
            lives: lives::Lives::new(),
            marks: marks::Marks::new(),
            again,
            load: slow::Load::default(),
            refit,
            bunch: refit::bunch(),
            frame: 0,
            seen: Vec::new(),
            tops: metal.top_refits,
            reports,
        })
    }

    /// A private buffer for this call, given back once the GPU has finished with it.
    fn work(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        len: usize,
    ) -> Result<RawBuffer, Refusal> {
        let b = match fitting(&self.works, len) {
            Some(at) => {
                if let Some(idle) = &mut self.idle {
                    *idle -= usize::from(at < *idle);
                }
                // The rest keep their order: the longest unused first.
                self.works.remove(at)
            }
            None => {
                frame_time::count(Metric::RtRoomsMade, 1);
                raw_buffer(dev, len, MTLResourceOptions::StorageModePrivate)?
            }
        };
        self.leaving.push(Left::Work(b.clone()));
        Ok(b)
    }

    /// Frees the rooms to build in that nothing took since the last call. Without it the 32 kept only ever grow: a build
    /// that finds none large enough brings a new one, and the smaller ones make place for it.
    fn free_idle_rooms(&mut self) {
        let Some(idle) = &mut self.idle else { return };
        let freed: usize = self.works.drain(..*idle).map(|b| b.length()).sum();
        *idle = self.works.len();
        frame_time::count(Metric::RtRoomsFreedKb, freed as u64 >> 10);
    }

    /// A shared buffer in the residency set.
    fn side(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        len: usize,
    ) -> Result<RawBuffer, Refusal> {
        if let Some(b) = reuse(&mut self.sides, len) {
            return Ok(b);
        }
        let b = raw_buffer(dev, len, MTLResourceOptions::StorageModeShared)?;
        self.set.addAllocation(ProtocolObject::from_ref(&*b));
        self.changed = true;
        Ok(b)
    }

    /// `at` names `built` from here on (nothing for `None`).
    fn put(&mut self, at: u64, built: Option<Rc<Built>>) {
        if let Some(again) = &mut self.again {
            again.forget(at);
        }
        let level = built.as_ref().is_some_and(|b| b.top.is_none());
        let mark = self.marks.put(at, level.then_some(self.calls));
        self.leaving.extend(mark);
        let old = match built {
            Some(b) => self.map.insert(at, b),
            None => self.map.remove(&at),
        };
        self.leaving.extend(old.map(Left::Built));
    }

    /// The whole structure at `dest`, if it is that address's alone: what a refit starts from.
    fn standing(&self, dest: u64) -> Option<&Rc<Built>> {
        let built = self.map.get(&dest);
        built.filter(|b| Built::alone(b) && b.whole())
    }

    /// Whether nothing is built for `job` while [`refit::holds`]. The top level at its address goes,
    /// so that no ray, then or right after, meets one older than the title's instances.
    fn leaves_out(&mut self, job: &Job) -> bool {
        if let Level::Top(_) = job.level {
            self.put(job.dest, None);
            return true;
        }
        let stands = self.map.get(&job.dest).filter(|b| b.whole());
        job.flags & PERFORM_UPDATE != 0 && stands.inspect(|b| b.used.set(self.calls)).is_some()
    }

    /// Builds the structure at `dest`: into the object that stands there if it is large
    /// enough and no copy shares it, as the title builds over its own memory.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        prepared: &mut Prepared,
        stage: &mut Stage,
        dest: u64,
        top: bool,
        (of, sizes): (Described, MTLAccelerationStructureSizes),
        refit: bool,
    ) -> Result<Rc<Object>, Refusal> {
        let need = sizes.accelerationStructureSize as u64;
        if need == 0 {
            return Err(Refusal::Device);
        }
        let standing = self
            .map
            .get(&dest)
            .filter(|b| {
                Built::alone(b) && b.top.is_some() == top && !Rc::ptr_eq(&b.object, &self.stand_in)
            })
            .map(|b| b.object.clone())
            .filter(|o| (need..=2 * need).contains(&o.bytes));
        // Nothing large enough stands: what would be a refit builds a new one.
        let refit = refit && standing.is_some();
        let metric = if top {
            Metric::RtTopRefits
        } else {
            Metric::RtRefits
        };
        frame_time::count(metric, u64::from(refit));
        self.counts.top_refits += u64::from(top && refit);
        refit::BEGUN.fetch_or(refit, Relaxed);
        let object = match standing {
            Some(object) => {
                self.counts.in_place += 1;
                object
            }
            None => {
                let accel = dev
                    .newAccelerationStructureWithSize(need as usize)
                    .ok_or(Refusal::Device)?;
                self.set.addAllocation(ProtocolObject::from_ref(&*accel));
                self.changed = true;
                let bytes = accel.size() as u64;
                self.held.set(self.held.get() + bytes);
                Rc::new(Object {
                    accel,
                    bytes,
                    held: self.held.clone(),
                    dropped: self.dropped.clone(),
                })
            }
        };
        let of_kind = if refit {
            &mut self.load.refitted
        } else {
            &mut self.load.built
        };
        of_kind[0] += 1;
        of_kind[1] += object.bytes;
        let scratch = if refit {
            sizes.refitScratchBufferSize
        } else {
            sizes.buildScratchBufferSize
        }
        .next_multiple_of(256);
        // One encoder's builds run in any order: a top level waits for the bottom levels, a
        // second build of an address for the first, and scratch is not shared.
        if prepared.stages.is_empty()
            || stage.top != top
            || stage.dests.contains(&dest)
            || (stage.scratch > 0 && stage.scratch + scratch > SCRATCH_MOST)
        {
            prepared.stages.push(Vec::new());
            *stage = Stage {
                top,
                most: stage.most,
                ..Stage::default()
            };
        }
        let builds = prepared.stages.last_mut().expect("a stage was pushed");
        builds.push(Build {
            object: object.clone(),
            of,
            scratch_at: stage.scratch,
            refit,
            top,
        });
        stage.dests.push(dest);
        stage.scratch += scratch;
        stage.most = stage.most.max(stage.scratch);
        Ok(object)
    }

    /// Geometry `g` for Metal, with the passes that decode its inputs to `out` onwards.
    fn geometry(
        &mut self,
        g: &Geometry,
        prepared: &mut Prepared,
        out: &mut usize,
        transforms: Option<&RawBuffer>,
        transform_at: &mut usize,
        resolve: &mut Resolve<'_>,
    ) -> Result<Part, Refusal> {
        let triangles = g.triangles() as usize;
        let transform = g.transform.as_ref();
        // One that shrinks every triangle to the same point costs the rays near it all of them.
        let unfit = |t: &[f32; 12]| !in_bounds(t) || linear(t) == [0.0; 9];
        if triangles == 0 || transform.is_some_and(unfit) {
            // It keeps its place, and so its index.
            self.counts.bad_transforms += u64::from(triangles != 0);
            return Ok(Part::points(&self.zeros, g.opaque, 0));
        }
        let mut find = |at: u64, len: u64| -> Result<(RawBuffer, usize), Refusal> {
            let (b, ptr) = resolve(at, len).ok_or(Refusal::NotMapped)?;
            let from = b.offset(ptr);
            if from + len as usize > b.buf.length() {
                return Err(Refusal::NotMapped);
            }
            self.leaving.push(Left::Title(b.buf.clone()));
            Ok((b.buf.clone(), from))
        };
        let [index_bytes, position_bytes] = decoded(g);
        let tiny = refit::tiny();
        let mut decode = |kernel,
                          (source, from): (RawBuffer, usize),
                          len: u64,
                          align: usize,
                          count: u32,
                          arg: u32,
                          most: u32,
                          bytes: usize| {
            if !from.is_multiple_of(align) {
                return Err(Refusal::Alignment);
            }
            let (at, bias) = (from & !15, from & 15);
            let limit = (bias + len as usize)
                .div_ceil(4)
                .min((source.length() - at) / 4) as u32;
            let to = *out;
            prepared.decodes.push(Decode {
                kernel,
                source,
                at,
                out: to,
                args: [count, arg, bias as u32, limit, most, tiny],
            });
            *out += bytes;
            Ok(to)
        };
        let float3 = MTLAttributeFormat::Float3;
        let (vertices, vertices_at, format, stride) = if position_bytes > 0 {
            let (kernel, header) = if g.vertex_format == 16 {
                (Kernel::Quantised, QUANTISED_HEADER)
            } else {
                (Kernel::Float3, 0)
            };
            let len = header + g.vertex_len;
            let source = find(g.vb.checked_sub(header).ok_or(Refusal::NotMapped)?, len)?;
            (
                None,
                decode(
                    kernel,
                    source,
                    len,
                    4,
                    g.vertices,
                    g.stride as u32,
                    0x7FC0_0000, // NaN
                    position_bytes,
                )?,
                float3,
                12,
            )
        } else {
            let format = attribute(g.vertex_format).ok_or(Refusal::VertexFormat)?;
            let (buffer, at) = find(g.vb, g.vertex_len)?;
            if !at.is_multiple_of(4) || !g.stride.is_multiple_of(4) {
                return Err(Refusal::Alignment);
            }
            (Some(buffer), at, format, g.stride as usize)
        };
        let mut indices = None;
        if g.index_format != 0 {
            let (kernel, align, kind) = match g.index_format {
                53 => (Kernel::PackedIndices, 4, MTLIndexType::UInt16),
                57 => (Kernel::Indices16, 2, MTLIndexType::UInt16),
                _ => (Kernel::Indices32, 4, MTLIndexType::UInt32),
            };
            let source = find(g.ib, g.index_len)?;
            let at = decode(
                kernel,
                source,
                g.index_len,
                align,
                triangles as u32,
                u32::from(g.swap),
                g.vertices,
                index_bytes,
            )?;
            indices = Some((at, kind));
        }
        let transform = transform.zip(transforms).map(|(t, buffer)| {
            let at = *transform_at;
            write(buffer, at, *t);
            *transform_at += size_of_val(t);
            (buffer.clone(), at)
        });
        Ok(Part {
            opaque: g.opaque,
            triangles,
            vertices,
            vertices_at,
            format,
            stride,
            indices,
            transform,
        })
    }

    /// The side buffer of a top level of `instances`, all but its header, and the bottom levels
    /// it names. With `BAREMETAL_METAL_RT_TOP_REFIT` also their seats, and whether the level that
    /// `stood` there can be refitted for them.
    fn instances(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        instances: &[[u32; 16]],
        stood: Option<Seats>,
    ) -> Result<(RawBuffer, Vec<Rc<Object>>, Option<(Seats, bool)>), Refusal> {
        let stand_in = self.stand_in.id();
        // The bottom levels with where in `places` their geometries start; each instance's, and
        // whether a ray can meet it.
        let mut bottoms: Vec<(u64, Rc<Object>, u32)> = Vec::new();
        let mut places: Vec<Place> = Vec::new();
        let mut seen: FastMap<u64, Option<usize>> = FastMap::default();
        let of: Vec<(Option<usize>, bool)> = instances
            .iter()
            .map(|d| {
                let at = named(d);
                let bottom = *seen.entry(at).or_insert_with(|| {
                    let built = self.map.get(&at).filter(|b| b.top.is_none() && b.whole())?;
                    built.used.set(self.calls);
                    let start = size_of_val(&places[..]) as u32;
                    bottoms.push((built.object.id(), built.object.clone(), start));
                    places.extend_from_slice(&built.places);
                    Some(bottoms.len() - 1)
                });
                if at != 0 && bottom.is_none() {
                    self.counts.unbuilt += 1;
                    let missed = self.again.as_ref().is_some_and(|a| a.missed(at));
                    self.counts.missed += u64::from(missed);
                    frame_time::count(Metric::RtAgainMissed, u64::from(missed));
                }
                let transform = transform(d);
                let good = in_bounds(&transform) && invertible(&transform);
                self.counts.bad_transforms += u64::from(!good);
                if at != 0 && bottom.is_none() && good && d[12] >> 24 != 0 {
                    // Rays would meet it.
                    let (gone, misread) = self.marks.gone(at);
                    self.counts.out_gone += u64::from(gone);
                    self.counts.misread += u64::from(misread);
                    frame_time::count(Metric::RtMisread, u64::from(misread));
                    let why = if gone {
                        Metric::RtOutGone
                    } else if self.map.contains_key(&at) {
                        Metric::RtOutLost
                    } else {
                        Metric::RtOutNone
                    };
                    frame_time::count(why, 1);
                }
                let meant = bottom.is_some() && d[12] >> 24 != 0;
                if let (false, Some(census)) = (good, &mut self.census) {
                    census.left_out(&transform, meant);
                }
                (bottom, meant && good)
            })
            .collect();
        let may = self.tops > 0 && refit::may(true);
        frame_time::count(Metric::RtTopFullOff, u64::from(self.tops > 0 && !may));
        self.counts.past_index += u64::from(self.tops > 0 && instances.len() > 1 << 16);
        let seated = may.then(|| {
            let seat = |(d, &(_, met)): (&[u32; 16], &(_, bool))| Seated {
                bottom: named(d),
                at: [3, 7, 11].map(|k| f32::from_bits(d[k])),
                seat: if met { 0 } else { seats::NONE },
            };
            let list = instances.iter().zip(&of).map(seat).collect();
            let (seats, why) = Seats::next(stood, list, self.tops);
            why.inspect(|why| frame_time::count(why.metric(), 1));
            (seats, why.is_none())
        });
        let count = seated
            .as_ref()
            .map_or(instances.len(), |(s, _)| s.now.len());
        let records = records_at(count);
        let places_at =
            (records + count * size_of::<Record>()).next_multiple_of(size_of::<Place>());
        let starts_at = places_at + size_of_val(&places[..]);
        let side = self.side(dev, starts_at + 4 * count)?;
        let to = Memory::of(&side);
        to.write(
            COUNT_AT + 4,
            [places_at, starts_at - places_at].map(|n| n as u32),
        );
        to.write(NO_PLACE as usize, Place::default());
        for (i, place) in places.iter().enumerate() {
            to.write(places_at + i * size_of::<Place>(), *place);
        }
        // What stands at `at` in the level, and in the tables beside it.
        let put = |at: usize, record: Record, contribution: u32, start: u32| {
            to.write(records + at * size_of::<Record>(), record);
            to.write(CONTRIBUTIONS_AT + 4 * at, contribution);
            to.write(starts_at + 4 * at, start);
        };
        for (i, (d, &(bottom, met))) in instances.iter().zip(&of).enumerate() {
            let at = match &seated {
                Some((s, _)) if s.list[i].seat == seats::NONE => continue,
                Some((s, _)) => s.list[i].seat as usize,
                None => i,
            };
            let bottom = bottom.map(|k| &bottoms[k]);
            let transform = transform(d);
            let (user, contribution) = match (d[12] & 0xFF_FFFF, d[13] & 0xFF_FFFF) {
                (user, contribution) if self.tops > 0 => seats::packed(i, user, contribution),
                plain => plain,
            };
            let record = match bottom {
                Some(&(id, ..)) if met => Record {
                    transform: transform.map(f32::to_bits),
                    // D3D12's instance flags are Metal's options, bit for bit.
                    options: d[13] >> 24 & 0xF,
                    mask: d[12] >> 24,
                    table: 0,
                    user,
                    bottom: id,
                },
                _ if in_bounds(&transform) => idle(stand_in, [3, 7, 11].map(|k| transform[k])),
                _ => idle(stand_in, [0.0; 3]),
            };
            put(at, record, contribution, bottom.map_or(NO_PLACES, |b| b.2));
        }
        if let Some((s, _)) = &seated {
            for &f in &s.free {
                put(f as usize, idle(stand_in, s.now[f as usize]), 0, NO_PLACES);
            }
        }
        self.counts.instances += instances.len() as u64;
        Ok((side, bottoms.into_iter().map(|b| b.1).collect(), seated))
    }

    fn job(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        job: &Job,
        prepared: &mut Prepared,
        stage: &mut Stage,
        out: &mut usize,
        resolve: &mut Resolve<'_>,
    ) -> Result<Rc<Built>, Refusal> {
        let mut usage = MTLAccelerationStructureUsage::None;
        if job.flags & PREFER_FAST_BUILD != 0 {
            usage |= MTLAccelerationStructureUsage::PreferFastBuild;
        }
        let (used, lost) = (Cell::new(self.calls), prepared.lost.clone());
        let geometries = match &job.level {
            Level::Top(instances) if instances.is_empty() => return Ok(self.empty.clone()),
            Level::Top(instances) => {
                if self.seen.contains(&job.dest) || self.seen.len() == 32 {
                    self.frame = self.frame.wrapping_add(1);
                    self.seen.clear();
                }
                self.seen.push(job.dest);
                if let Some(census) = &mut self.census {
                    let stands = |b: &Rc<Built>| b.top.is_none() && b.whole();
                    census.top(job.dest, job.flags, instances, |at| {
                        self.map.get(&at).is_some_and(stands)
                    });
                }
                let stood = self.standing(job.dest);
                let base = stood.map(|b| b.base.clone());
                let stood = stood.and_then(|b| b.seats.take());
                let stood = stood.filter(|(flags, _)| *flags == job.flags).map(|s| s.1);
                let (side, named, seated) = self.instances(dev, instances, stood)?;
                let (seats, refit) = seated.unzip();
                let refit = refit == Some(true);
                let count = seats.as_ref().map_or(instances.len(), |s| s.now.len());
                if let Some(seats) = &seats {
                    usage |= MTLAccelerationStructureUsage::Refit;
                    let built = (!refit).then(|| seats.built.clone());
                    prepared.built.extend(built);
                }
                let descriptor = top_descriptor(&side, count, usage);
                let sizes = dev.accelerationStructureSizesWithDescriptor(&descriptor);
                let of = (Described::Now(descriptor), sizes);
                let object = self.build(dev, prepared, stage, job.dest, true, of, refit)?;
                write_header(&side, &object, count);
                return Ok(Rc::new(Built {
                    object,
                    top: Some((side, named)),
                    seats: RefCell::new(seats.map(|s| (job.flags, s))),
                    places: Vec::new(),
                    used,
                    base: base.filter(|_| refit).unwrap_or_else(|| lost.clone()),
                    lost,
                    tree: RefCell::default(),
                    recipe: None,
                }));
            }
            Level::Bottom(geometries) => geometries,
        };
        if let Some(census) = &mut self.census {
            census.note(job, geometries, resolve);
        }
        // One the title updates, or builds where one stands, is built again and again.
        if job.flags & ALLOW_UPDATE != 0 || self.map.contains_key(&job.dest) {
            usage |= MTLAccelerationStructureUsage::PreferFastBuild;
        }
        if self.refit && refit::may(false) && job.flags & ALLOW_UPDATE != 0 {
            usage |= MTLAccelerationStructureUsage::Refit;
        }
        let standing = self.standing(job.dest);
        let mut base = standing.map(|b| b.base.clone());
        let stood = standing.and_then(|b| b.tree.take());
        let bunched = (self.bunch && refit::may_bunch()).then_some(self.frame);
        let trees = self.refit || self.census.is_some();
        let reports = self.reports.as_mut().filter(|_| trees);
        let mut tree = reports.map(|(_, c)| refit::next(job, geometries, bunched, stood, c));
        let refit = self.refit && tree.as_ref().is_some_and(|(_, refit)| *refit);
        let passes = prepared.decodes.len();
        let moved = geometries.iter().filter(|g| g.transform.is_some()).count();
        let transforms = if moved > 0 {
            Some(self.side(dev, moved * 48)?)
        } else {
            None
        };
        self.leaving.extend(transforms.clone().map(Left::Side));
        let mut transform_at = 0;
        let parts = geometries.iter().map(|g| {
            let (transforms, at) = (transforms.as_ref(), &mut transform_at);
            self.geometry(g, prepared, out, transforms, at, resolve)
        });
        let parts = parts.collect::<Result<Vec<_>, _>>()?;
        if refit {
            // A refit takes no corner out: a bad one goes to the mesh's origin until the full
            // build its report asks for.
            for d in &mut prepared.decodes[passes..] {
                if matches!(d.kernel, Kernel::Quantised | Kernel::Float3) {
                    d.args[4] = 0;
                }
            }
        }
        let object = if parts.iter().any(|p| p.triangles > 0) {
            let bottom = Bottom {
                parts,
                decoded: prepared.decoded.clone(),
                usage,
            };
            let ask = |d: &_| dev.accelerationStructureSizesWithDescriptor(d);
            let known = tree.as_ref().and_then(|(t, _)| t.sizes);
            let of = match known.filter(|(asked, _)| *asked == usage) {
                Some((_, sizes)) => {
                    #[cfg(test)]
                    assert_eq!(sizes, ask(&bottom.descriptor()), "the shape's");
                    (Described::Later(Arc::new(bottom)), sizes)
                }
                None => {
                    let descriptor = bottom.descriptor();
                    let sizes = ask(&descriptor);
                    (Described::Now(descriptor), sizes)
                }
            };
            if let Some((tree, _)) = &mut tree {
                tree.sizes = Some((usage, of.1));
            }
            self.build(dev, prepared, stage, job.dest, false, of, refit)?
        } else {
            self.stand_in.clone()
        };
        if let Some((tree, refit)) = &mut tree {
            tree.wait_for(&prepared.report, passes..prepared.decodes.len(), *refit);
        }
        let recipe = self.recipe(job, geometries, prepared, resolve);
        let places = geometries.iter().map(|g| {
            let place = place(g);
            self.counts.placeless += u64::from(place.is_none() && g.triangles() > 0);
            place.unwrap_or_default()
        });
        Ok(Rc::new(Built {
            object,
            top: None,
            places: places.collect(),
            used,
            base: base.take_if(|_| refit).unwrap_or_else(|| lost.clone()),
            lost,
            tree: RefCell::new(tree.map(|(tree, _)| tree)),
            seats: RefCell::default(),
            recipe,
        }))
    }

    fn prepare(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        ops: &[StructureOp],
        resolve: &mut Resolve<'_>,
    ) -> Prepared {
        self.calls += 1;
        let mut prepared = Prepared::default();
        let holds = refit::holds();
        let again = if holds {
            Vec::new()
        } else {
            self.named_again(dev, ops, resolve)
        };
        let bytes: usize = again
            .iter()
            .map(|(op, _)| op)
            .chain(ops)
            .filter_map(|op| match op {
                StructureOp::Build(Job {
                    level: Level::Bottom(g),
                    ..
                }) => Some(g),
                _ => None,
            })
            .flatten()
            .flat_map(decoded)
            .sum();
        if bytes > 0 {
            prepared.decoded = self.work(dev, bytes).ok();
        }
        let (mut stage, mut out) = (Stage::default(), 0);
        let uploads = again.iter().map(|(op, upload)| (op, Some(upload)));
        for (op, upload) in uploads.chain(ops.iter().map(|op| (op, None))) {
            let _again = upload.map(|_| Timer::new(Metric::RtAgainCpu));
            match op {
                StructureOp::Build(job) if holds && self.leaves_out(job) => {
                    frame_time::count(Metric::RtHeld, 1);
                }
                StructureOp::End(at) => self.put(*at, None),
                StructureOp::Copy { dest, source } if dest == source => {}
                StructureOp::Copy { dest, source } => {
                    let built = self.map.get(source).cloned();
                    *if built.is_some() {
                        &mut self.counts.copies
                    } else {
                        &mut self.counts.copies_of_none
                    } += 1;
                    self.put(*dest, built);
                    self.marks.copied(*source);
                    self.laid(*dest, Some(COMPACTED));
                }
                StructureOp::Build(job) => {
                    let decodes = prepared.decodes.len();
                    let mut find = |at, len| match upload {
                        Some(upload) => upload.find(at, len),
                        None => resolve(at, len),
                    };
                    let built = if bytes > 0 && prepared.decoded.is_none() {
                        Err(Refusal::Device)
                    } else {
                        self.job(dev, job, &mut prepared, &mut stage, &mut out, &mut find)
                    };
                    let built = built.map_err(|why| {
                        prepared.decodes.truncate(decodes);
                        refused(why);
                    });
                    if let Ok(built) = &built {
                        let (n, metric) = match built.top {
                            Some(_) => (&mut self.counts.tops, Metric::RtTops),
                            None => (&mut self.counts.bottoms, Metric::RtBottoms),
                        };
                        *n += 1;
                        frame_time::count(metric, 1);
                    }
                    self.put(job.dest, built.ok());
                    self.laid(job.dest, marks::room(job).filter(|_| upload.is_none()));
                }
            }
        }
        if let Some((spare, _)) = &self.reports
            && !prepared.decodes.is_empty()
        {
            let told = spare.take(dev, prepared.decodes.len());
            prepared.told = told.ok().map(|b| (b, spare.clone()));
        }
        if !prepared.stages.is_empty() {
            prepared.scratch = self.work(dev, stage.most.max(1)).ok();
        }
        if let Some(lives) = &mut self.lives {
            let made = lives.note(ops, &self.map, self.frame, resolve);
            if !made.is_empty()
                && let Ok(sizes) = self.side(dev, 4 * made.len())
            {
                self.leaving.push(Left::Side(sizes.clone()));
                prepared.sized = Some((made, sizes));
            }
        }
        self.look(resolve);
        match self.again {
            Some(_) => self.let_go(resolve),
            None => self.evict(),
        }
        prepared
    }

    /// The structures not used in the last `keep` calls, the longest unused first.
    fn oldest(&self, keep: u64) -> Vec<again::Oldest> {
        let old = self
            .map
            .iter()
            .filter(|(_, b)| b.used.get() + keep <= self.calls)
            .map(|(&at, b)| (b.used.get(), Rc::as_ptr(&b.object), b.object.bytes, at));
        let mut old: Vec<_> = old.collect();
        old.sort_unstable();
        old
    }

    /// Lets go of the structures longest unused while more than [`held_most`] is held.
    fn evict(&mut self) {
        let held = self.held();
        if held <= self.most {
            return;
        }
        let old = self.oldest(1);
        let (mut over, mut gone) = (held - self.most / 8 * 7, 0);
        let mut last = std::ptr::null();
        for (_, object, bytes, at) in old {
            // The addresses a structure was copied to share it and stand beside each other here.
            if object != last {
                if over == 0 {
                    break;
                }
                over = over.saturating_sub(bytes);
                gone += bytes;
                last = object;
            }
            self.counts.evicted += 1;
            self.lose(at);
        }
        self.going += gone;
        self.leaving.push(Left::Evicted(gone));
    }

    /// Ahead of a submission's command buffers: what the submissions before it let go of is kept
    /// until they have finished, what the GPU has finished with is reused or freed, and the
    /// queue sees the residency set as it is now.
    fn submitting(&mut self, queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>) {
        // Its headers were asked for ahead of it, and its command buffers are numbered from here on.
        let load = std::mem::take(&mut self.load);
        slow::begins(SERIAL.load(Relaxed), load);
        let below = if load.ray_views > 0 {
            u64::MAX
        } else {
            RAYS_BELOW.load(Relaxed).min(SERIAL.load(Relaxed))
        };
        RAYS_BELOW.store(below, Relaxed);
        let left = std::mem::replace(&mut self.left, std::mem::take(&mut self.leaving));
        if !left.is_empty() {
            self.kept.push_back((work_mark(), left));
        }
        while self.kept.front().is_some_and(|(mark, _)| work_done(*mark)) {
            for left in self.kept.pop_front().into_iter().flat_map(|(_, left)| left) {
                let side = match left {
                    // `None` while a copy still names it.
                    Left::Built(b) => Rc::into_inner(b).and_then(|b| b.top).map(|(side, _)| side),
                    Left::Side(side) => Some(side),
                    Left::Work(b) => {
                        if self.works.len() < SPARE_MOST {
                            self.works.push(b);
                        }
                        None
                    }
                    Left::Title(b) => {
                        drop(b);
                        None
                    }
                    Left::Evicted(bytes) => {
                        self.going -= bytes;
                        None
                    }
                    Left::Mark(at, call) => {
                        self.marks.settled.push((at, call));
                        None
                    }
                };
                match side {
                    Some(side) if self.sides.len() < SPARE_MOST => self.sides.push(side),
                    Some(side) => self
                        .dropped
                        .borrow_mut()
                        .push(ProtocolObject::from_retained(side)),
                    None => {}
                }
            }
        }
        let mut dropped = self.dropped.borrow_mut();
        let retired = if (self.changed || !dropped.is_empty())
            && let Some(_changes) = RESIDENCY.changes()
        {
            for a in dropped.iter() {
                self.set.removeAllocation(a);
            }
            crate::metal::residency_timed("structures", Some(&self.set), || self.set.commit());
            self.changed = false;
            std::mem::take(&mut *dropped)
        } else {
            Vec::new()
        };
        drop(dropped);
        if !retired.is_empty() {
            self.dropper.retire(SendAllocBatch(retired));
        }
        if !self.queues.contains(queue) {
            queue.addResidencySet(&self.set);
            self.queues.push(queue.clone());
        }
        if self.said.elapsed().as_secs() >= 5 {
            self.said = std::time::Instant::now();
            self.free_idle_rooms();
            self.report();
        }
    }

    fn report(&mut self) {
        let refused: Vec<String> = Refusal::ALL
            .iter()
            .zip(&REFUSED)
            .map(|(why, n)| (why, n.load(Relaxed)))
            .filter(|(_, n)| *n > 0)
            .map(|(why, n)| format!("{why:?}={n}"))
            .collect();
        let spare: usize = self
            .sides
            .iter()
            .chain(&self.works)
            .map(|b| b.length())
            .sum();
        tracing::info!(
            structures = self.map.len(),
            held_mb = self.held.get() >> 20,
            spare_mb = spare >> 20,
            copied_mb = self
                .again
                .as_ref()
                .map_or(0, |again| again.copied.get() >> 20),
            refused = refused.join(" "),
            "metal rt: {:?}",
            self.counts
        );
        if let Some((_, counts)) = &self.reports {
            tracing::info!(on = self.refit, "metal rt refit: {counts}");
        }
        if let Some(census) = &mut self.census {
            census.say();
        }
        if let Some(lives) = &mut self.lives {
            lives.say(&self.map, self.frame);
        }
    }
}

impl Drop for Structures {
    fn drop(&mut self) {
        // The set does not keep what is in it alive.
        if let Some(_changes) = RESIDENCY.changes() {
            self.set.removeAllAllocations();
            self.set.commit();
        }
    }
}

impl Order<'_> {
    fn wait_structures(&self, e: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>) {
        if let Some((f, started)) = &self.single {
            if started.get() {
                e.waitForFence(f);
            }
            return;
        }
        for f in self.prev_wave.borrow().iter() {
            e.waitForFence(f);
        }
    }

    fn update_structures(&self, e: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>) {
        if let Some((f, started)) = &self.single {
            e.updateFence(f);
            started.set(true);
        } else if let Some(f) = self.next_fence() {
            e.updateFence(&f);
            self.curr_wave.borrow_mut().push(f);
        }
    }
}

impl Metal {
    /// Makes what the title's calls `ops` need and names it by their addresses, ahead of the
    /// submission that encodes the result as `Pass::Structures`. `None` where the device builds
    /// no structure.
    pub(crate) fn prepare_structure_ops(
        &self,
        ops: &[StructureOp],
        resolve: &mut Resolve<'_>,
    ) -> Option<Rc<dyn Any>> {
        let _prepare = Timer::new(Metric::RtPrep);
        let prepared = self
            .structures()?
            .borrow_mut()
            .prepare(&self.dev, ops, resolve);
        Some(Rc::new(prepared))
    }

    fn structures(&self) -> Option<&RefCell<Structures>> {
        let made = self.structures.get_or_init(|| match Structures::new(self) {
            Ok(s) => Some(RefCell::new(s)),
            Err(error) => {
                tracing::warn!(error, "metal rt: no structure is built");
                None
            }
        });
        made.as_ref()
    }

    /// The GPU address of the header of the top level built at `title`, and of an empty one, which
    /// every ray misses, where none is. `None` where the device builds no structure.
    pub(crate) fn top_level_header(&self, title: Option<u64>) -> Option<u64> {
        let mut s = self.structures()?.borrow_mut();
        if let (Some(census), Some(at)) = (&mut s.census, title) {
            census.bound(at);
        }
        let built = title
            .and_then(|at| s.map.get(&at))
            .filter(|b| b.top.is_some() && b.whole())
            .cloned();
        *if built.is_some() {
            &mut s.counts.bound
        } else {
            &mut s.counts.bound_empty
        } += 1;
        s.load.ray_views += 1;
        let built = built.unwrap_or_else(|| s.empty.clone());
        built.used.set(s.calls);
        built.top.as_ref().map(|(side, _)| side.gpuAddress())
    }

    /// Before `queue`'s next command buffers are made ([`Structures::submitting`]).
    pub(super) fn submitting_structures(&self, queue: &Queue) {
        if let Some(Some(s)) = self.structures.get() {
            s.borrow_mut().submitting(&queue.0);
        }
    }

    pub(super) fn encode_structures(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        prepared: &dyn Any,
        order: Option<&Order<'_>>,
    ) -> Result<(), String> {
        let decoder = self.decoder();
        structure_calls(cb, prepared, order, decoder.as_deref(), Some(&self.samples))?;
        land_structures(cb, prepared);
        Ok(())
    }

    /// What [`structure_calls`] takes from the structures here.
    pub(super) fn decoder(&self) -> Option<std::cell::Ref<'_, Decoder>> {
        Some(std::cell::Ref::map(self.structures()?.borrow(), |s| &s.decoder))
    }
}

/// The kernels that decode vertices, and whether they report.
#[derive(Clone)]
pub(super) struct Decoder {
    kernels: Vec<State>,
    reports: bool,
}

/// Makes the calls of a [`Metal::prepare_structures`]; `samples` times its encoders.
pub(super) fn structure_calls(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    prepared: &dyn Any,
    order: Option<&Order<'_>>,
    decoder: Option<&Decoder>,
    samples: Option<&RefCell<Option<crate::pass_timing::Samples>>>,
) -> Result<(), String> {
    let (Some(p), Some(decoder)) = (prepared.downcast_ref::<Prepared>(), decoder) else {
        return Err("not a prepared structure pass".into());
    };
    // Only the fences keep a top level's build behind those of the bottom levels it names.
    let order = order.ok_or("structure builds need a queue whose encoders are fenced")?;
    let _encode = Timer::new(Metric::RtEncode);
    if !p.decodes.is_empty() {
        let timed =
            samples.and_then(|s| s.borrow_mut().as_mut().and_then(|s| s.decodes(p.decodes.len())));
        let e = Encoding(
            match &timed {
                Some(d) => cb.computeCommandEncoderWithDescriptor(d),
                None => cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent),
            }
            .ok_or("no compute encoder")?,
        );
        order.wait_compute(&e);
        if decoder.reports != p.told.is_some() {
            return Err("no buffer for the decodes' report".into());
        }
        for (i, d) in p.decodes.iter().enumerate() {
            e.setComputePipelineState(&decoder.kernels[d.kernel as usize]);
            let count = d.args[0] as usize;
            let threads = if matches!(d.kernel, Kernel::PackedIndices | Kernel::Indices16) {
                count.div_ceil(2)
            } else {
                count
            };
            // SAFETY: the offsets are inside the buffers (`Structures::geometry`), and the
            // kernels bound their reads by the arguments and write 12 bytes a thread. `Sum`
            // reads a word a thread, all of them mapped (`Structures::recipe`).
            unsafe {
                e.setBuffer_offset_atIndex(Some(&d.source), d.at, 0);
                e.setBuffer_offset_atIndex(p.decoded.as_deref(), d.out, 1);
                e.setBytes_length_atIndex(
                    NonNull::from(&d.args).cast(),
                    size_of_val(&d.args),
                    2,
                );
                if let Some((told, _)) = &p.told {
                    e.setBuffer_offset_atIndex(Some(told), 8 * i, 3);
                }
            }
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            e.dispatchThreads_threadsPerThreadgroup(size(threads), size(64));
        }
        order.update_compute(&e);
        order.barrier();
        e.end();
    }
    for builds in &p.stages {
        let scratch = p
            .scratch
            .as_ref()
            .ok_or("no scratch buffer for structure builds")?;
        let timed = samples.and_then(|s| {
            let mut s = s.borrow_mut();
            // A stage holds one kind of level only (`Structures::build`).
            let top = builds.iter().any(|b| b.top);
            let refits = builds.iter().filter(|b| b.refit).count();
            s.as_mut().and_then(|s| s.structures(builds.len(), refits, top))
        });
        let e = Encoding(
            match &timed {
                Some(d) => Some(cb.accelerationStructureCommandEncoderWithDescriptor(d)),
                None => cb.accelerationStructureCommandEncoder(),
            }
            .ok_or("no structure encoder")?,
        );
        order.wait_structures(&e);
        for b in builds {
            let (level, of) = (b.object.accel.clone(), b.of.clone());
            let (scratch, at, refit) = (scratch.clone(), b.scratch_at, b.refit);
            let with = [address(&level), address(&scratch), at as u64, refit.into()];
            rec::structures(&e, with, move |e| {
                let d = of.descriptor();
                if refit {
                    // SAFETY: an earlier build of the same shape, allowing refits, stands there;
                    // it is refitted in place, and the scratch is sized for it.
                    unsafe {
                        e.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                            &level, &d, None, Some(&scratch), at,
                        )
                    }
                } else {
                    e.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        &level, &d, &scratch, at,
                    )
                }
            });
        }
        order.update_structures(&e);
        order.barrier();
        e.end();
    }
    if let Some((levels, sizes)) = &p.sized {
        let e = Encoding(
            cb.accelerationStructureCommandEncoder()
                .ok_or("no structure encoder")?,
        );
        order.wait_structures(&e);
        for (i, (level, _)) in levels.iter().enumerate() {
            let (level, to) = (level.accel.clone(), sizes.clone());
            rec::structures(&e, [address(&level), address(&to), i as u64], move |e| {
                e.writeCompactedAccelerationStructureSize_toBuffer_offset(&level, &to, 4 * i);
            });
        }
        order.update_structures(&e);
        order.barrier();
        e.end();
    }
    let lost = p.lost.clone();
    rec::on_refusal(cb, move || lost.store(true, Relaxed));
    Ok(())
}

/// An object's address, for what a recording notes of a call.
fn address<T: Message + ?Sized>(object: &Retained<T>) -> u64 {
    Retained::as_ptr(object) as *const u8 as u64
}

/// Has the builds of [`structure_calls`] count as made once `cb` has run.
pub(super) fn land_structures(cb: &ProtocolObject<dyn MTLCommandBuffer>, prepared: &dyn Any) {
    let Some(p) = prepared.downcast_ref::<Prepared>() else { return };
    let lost = p.lost.clone();
    let (told, report, passes) = (p.told.clone(), p.report.clone(), p.decodes.len());
    let built = p.built.clone();
    let sized = p.sized.as_ref().map(|(levels, sizes)| {
        let levels: Vec<_> = levels.iter().map(|(o, updated)| (o.bytes, *updated)).collect();
        (levels, sizes.clone())
    });
    let landed = block2::RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal passes the command buffer that ended.
        if crate::encode_parallel::cb_failed(unsafe { cb.as_ref() }) {
            lost.store(true, Relaxed);
            refit::ended(0, true, || true);
        }
        // One that ended well may still be without a build the encode thread was refused.
        if lost.load(Relaxed) {
            let _ = report.set(Box::default());
            return;
        }
        built.iter().for_each(|b| b.store(true, Relaxed));
        if let Some((levels, sizes)) = &sized {
            lives::sized(levels, sizes);
        }
        if let Some((told, spare)) = &told {
            spare.land(told, passes, &report);
        }
    });
    // SAFETY: the block is retained by Metal until it has run.
    unsafe { cb.addCompletedHandler(&*landed as *const _ as *mut _) };
    p.encoded.set(true);
}

/// Says that builds which count as made were not: the command buffer runs without them.
pub(super) fn lose_structures(prepared: &dyn Any) {
    if let Some(p) = prepared.downcast_ref::<Prepared>() {
        p.lost.store(true, Relaxed);
    }
}

#[cfg(test)]
#[path = "structures_tests.rs"]
mod tests;

#[cfg(test)]
mod async_drop_tests {
    use super::AsyncDropper;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    use std::thread::ThreadId;

    struct TrackDrop {
        on_thread: mpsc::Sender<ThreadId>,
        count: Arc<AtomicUsize>,
        gate: Option<Arc<std::sync::Barrier>>,
    }

    impl Drop for TrackDrop {
        fn drop(&mut self) {
            if let Some(gate) = self.gate.take() {
                gate.wait();
            }
            let _ = self.on_thread.send(std::thread::current().id());
            self.count.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn async_drop_runs_off_caller_and_drains_on_drop() {
        let caller = std::thread::current().id();
        let count = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel();
        {
            let dropper = AsyncDropper::new("metal-rt-drop-test");
            for _ in 0..3 {
                dropper.retire(TrackDrop {
                    on_thread: tx.clone(),
                    count: count.clone(),
                    gate: None,
                });
            }
        }
        assert_eq!(count.load(Ordering::SeqCst), 3);
        let threads: Vec<_> = rx.try_iter().collect();
        assert_eq!(threads.len(), 3);
        assert!(threads.iter().all(|&id| id != caller));
    }

    #[test]
    fn async_drop_falls_back_inline_when_full() {
        let caller = std::thread::current().id();
        let count = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel();
        let gate = Arc::new(std::sync::Barrier::new(2));
        let dropper = AsyncDropper::new("metal-rt-drop-full-test");
        // Occupy the worker inside its first drop, fill the 4-slot queue, then verify the 6th runs inline.
        dropper.retire(TrackDrop {
            on_thread: tx.clone(),
            count: count.clone(),
            gate: Some(gate.clone()),
        });
        // Wait briefly for the worker to dequeue the gated item so all 4 channel slots are free.
        std::thread::sleep(std::time::Duration::from_millis(20));
        for _ in 0..4 {
            dropper.retire(TrackDrop {
                on_thread: tx.clone(),
                count: count.clone(),
                gate: None,
            });
        }
        // 6th item hits a full queue and must drop inline on the caller thread.
        dropper.retire(TrackDrop {
            on_thread: tx,
            count: count.clone(),
            gate: None,
        });
        assert_eq!(rx.try_recv().unwrap(), caller);
        gate.wait();
        drop(dropper);
        assert_eq!(count.load(Ordering::SeqCst), 6);
    }
}

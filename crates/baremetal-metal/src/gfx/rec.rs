//! `BAREMETAL_ENCODE_THREAD`: a submission's Metal calls are recorded, then made on one encoder
//! thread. The scheme (record, `enqueue` at the hand-off, replay and commit on the encoder thread)
//! is from itar3's fork, `gfx/rec.rs`; its enum of calls is replaced here by one Objective-C class.
//!
//! [`Recorder`] answers the selectors `gfx` sends to a command buffer and its encoders, so the
//! encoding code runs unchanged on either. Metal runs a queue's command buffers in the order they
//! were enqueued, so the GPU's order does not change. The flight, the completion handler and the
//! queue's events are set up before the hand-off: `work_done` counts a recorded command buffer as
//! in flight, and nothing it uses is let go before it has run.
//!
//! A residency set must still hold what a command buffer uses when that is committed, so an
//! allocation leaves a set only after [`drain`].

use super::frame_time::{self, Metric, Timer};
use objc2::rc::{Allocated, Retained, autoreleasepool};
use objc2::runtime::{NSObject, ProtocolObject};
use objc2::{AnyThread, ClassType, DefinedClass, Message, define_class, msg_send};
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, mpsc};
use std::time::Duration;

#[path = "encode_dispatches.rs"]
pub(super) mod encode_dispatches;
#[path = "encode_draws.rs"]
pub(super) mod encode_draws;
#[path = "encode_let_go.rs"]
pub(crate) mod encode_let_go;
#[path = "encode_passes.rs"]
pub(super) mod encode_passes;
#[path = "encode_submission.rs"]
pub(super) mod encode_submission;

type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type RenderEncoder = ProtocolObject<dyn MTLRenderCommandEncoder>;
type ComputeEncoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
type BlitEncoder = ProtocolObject<dyn MTLBlitCommandEncoder>;
type StructureEncoder = ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>;
type Buf = ProtocolObject<dyn MTLBuffer>;
type Tex = ProtocolObject<dyn MTLTexture>;
type Fence = ProtocolObject<dyn MTLFence>;
type Event = ProtocolObject<dyn MTLEvent>;
type Resource = ProtocolObject<dyn MTLResource>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    /// Replayed on the submitting thread at commit: tests the recording alone.
    Inline,
    Thread,
}

/// An A/B phase's choice: 0 the launch's, 1 off, 2 on.
static LIVE: AtomicU8 = AtomicU8::new(0);

pub fn set_encode_thread(on: Option<bool>) {
    LIVE.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

/// The mode for the next submission.
pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    let launch =
        *MODE.get_or_init(
            || match baremetal_core::switches::ENCODE_THREAD.value().as_str() {
                "1" => Mode::Thread,
                "inline" => Mode::Inline,
                _ => Mode::Off,
            },
        );
    match (LIVE.load(Relaxed), launch) {
        (1, _) => Mode::Off,
        (2, Mode::Off) => Mode::Thread,
        _ => launch,
    }
}

/// The encoder a replay is making calls on.
enum Encoder {
    None,
    Render(Retained<RenderEncoder>),
    Compute(Retained<ComputeEncoder>),
    Blit(Retained<BlitEncoder>),
    Structures(Retained<StructureEncoder>),
}

/// A replay: calls to an encoder Metal would not make are dropped.
struct Player<'a> {
    cb: &'a CommandBuffer,
    on: Encoder,
    bytes: &'a [u8],
    refused: u64,
    /// Freed with the player: after the command buffer's commit.
    freed: Option<encode_let_go::Moved>,
}

impl Player<'_> {
    fn begin(&mut self, made: Option<Encoder>) {
        self.refused += u64::from(made.is_none());
        self.on = made.unwrap_or(Encoder::None);
    }

    fn end(&mut self) {
        match std::mem::replace(&mut self.on, Encoder::None) {
            Encoder::None => {}
            Encoder::Render(e) => e.endEncoding(),
            Encoder::Compute(e) => e.endEncoding(),
            Encoder::Blit(e) => e.endEncoding(),
            Encoder::Structures(e) => e.endEncoding(),
        }
    }
}

/// The recorded calls, one after another: a [`Header`], then the closure that makes the call.
#[derive(Default)]
struct Calls {
    words: Vec<MaybeUninit<u64>>,
    /// What `set*Bytes` calls pass.
    bytes: Vec<u8>,
}

struct Header {
    /// Takes the closure behind the header and runs it, or only drops it.
    take: unsafe fn(*const u8, Option<&mut Player<'_>>),
    words: usize,
}
const HEADER: usize = size_of::<Header>() / 8;

impl Calls {
    fn push<F: FnOnce(&mut Player<'_>)>(&mut self, call: F) {
        const { assert!(align_of::<F>() <= 8 && align_of::<Header>() == 8) };
        /// SAFETY: `at` holds an `F` nobody takes again.
        unsafe fn take<F: FnOnce(&mut Player<'_>)>(at: *const u8, player: Option<&mut Player<'_>>) {
            let call = unsafe { at.cast::<F>().read() };
            if let Some(player) = player {
                call(player);
            }
        }
        let at = self.words.len();
        let words = HEADER + size_of::<F>().div_ceil(8);
        self.words.resize(at + words, MaybeUninit::uninit());
        // SAFETY: `words` words from `at` were just added; both types need at most their alignment.
        unsafe {
            let to = self.words.as_mut_ptr().add(at);
            to.cast::<Header>().write(Header {
                take: take::<F>,
                words,
            });
            to.add(HEADER).cast::<F>().write(call);
        }
    }

    /// Makes the calls in order, or drops them; either way none is left.
    fn take_all(&mut self, mut player: Option<&mut Player<'_>>) {
        let words = std::mem::take(&mut self.words);
        let mut at = 0;
        while at < words.len() {
            // SAFETY: `at` is where `push` wrote a header, with its closure behind it.
            unsafe {
                let from = words.as_ptr().add(at);
                let header = from.cast::<Header>().read();
                (header.take)(from.add(HEADER).cast(), player.as_deref_mut());
                at += header.words;
            }
        }
    }

    /// Makes the calls, held back by [`noted`], on the encoder `player` has open.
    fn play(mut self, player: &mut Player<'_>) {
        let bytes = std::mem::take(&mut self.bytes);
        let on = std::mem::replace(&mut player.on, Encoder::None);
        let mut own = Player {
            cb: player.cb,
            on,
            bytes: &bytes,
            refused: 0,
            freed: None,
        };
        self.take_all(Some(&mut own));
        player.on = own.on;
        player.refused += own.refused;
    }
}

impl Drop for Calls {
    fn drop(&mut self) {
        self.take_all(None);
    }
}

struct Ivars {
    cb: Retained<CommandBuffer>,
    calls: RefCell<Calls>,
    mode: Mode,
    /// Of the calls to a render or compute encoder: which and with what, for [`noted`] only.
    notes: Option<RefCell<Vec<u64>>>,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements, and there is no `Drop`. It does not claim
    // Metal's protocols: it answers only what `gfx` sends.
    /// A command buffer being recorded, and each of its encoders in turn (one is open at a time).
    #[unsafe(super(NSObject))]
    #[name = "BareMetalRecorder"]
    #[ivars = Ivars]
    struct Recorder;

    /// The command buffer.
    impl Recorder {
        #[unsafe(method_id(renderCommandEncoderWithDescriptor:))]
        fn begin_render(&self, desc: &MTLRenderPassDescriptor) -> Option<Retained<Self>> {
            if self.ivars().notes.is_some() {
                self.note(render_pass_words(desc));
            }
            let desc = desc.retain();
            self.push(move |p| {
                p.begin(
                    p.cb.renderCommandEncoderWithDescriptor(&desc)
                        .map(Encoder::Render),
                )
            });
            Some(self.retain())
        }
        #[unsafe(method_id(computeCommandEncoder))]
        fn begin_compute(&self) -> Option<Retained<Self>> {
            self.note([]);
            self.push(|p| p.begin(p.cb.computeCommandEncoder().map(Encoder::Compute)));
            Some(self.retain())
        }
        #[unsafe(method_id(computeCommandEncoderWithDispatchType:))]
        fn begin_compute_typed(&self, kind: MTLDispatchType) -> Option<Retained<Self>> {
            self.note([kind.0 as u64]);
            self.push(move |p| {
                p.begin(
                    p.cb.computeCommandEncoderWithDispatchType(kind)
                        .map(Encoder::Compute),
                )
            });
            Some(self.retain())
        }
        #[unsafe(method_id(computeCommandEncoderWithDescriptor:))]
        fn begin_compute_with(&self, desc: &MTLComputePassDescriptor) -> Option<Retained<Self>> {
            let desc = desc.retain();
            self.push(move |p| {
                p.begin(
                    p.cb.computeCommandEncoderWithDescriptor(&desc)
                        .map(Encoder::Compute),
                )
            });
            Some(self.retain())
        }
        #[unsafe(method_id(blitCommandEncoderWithDescriptor:))]
        fn begin_blit_with(&self, desc: &MTLBlitPassDescriptor) -> Option<Retained<Self>> {
            let desc = desc.retain();
            self.push(move |p| {
                p.begin(
                    p.cb.blitCommandEncoderWithDescriptor(&desc)
                        .map(Encoder::Blit),
                )
            });
            Some(self.retain())
        }
        #[unsafe(method_id(blitCommandEncoder))]
        fn begin_blit(&self) -> Option<Retained<Self>> {
            self.note([]);
            self.push(|p| p.begin(p.cb.blitCommandEncoder().map(Encoder::Blit)));
            Some(self.retain())
        }
        #[unsafe(method_id(accelerationStructureCommandEncoderWithDescriptor:))]
        fn begin_structures_with(
            &self,
            desc: &MTLAccelerationStructurePassDescriptor,
        ) -> Retained<Self> {
            let desc = desc.retain();
            self.push(move |p| {
                let made =
                    p.cb.accelerationStructureCommandEncoderWithDescriptor(&desc);
                p.begin(Some(Encoder::Structures(made)))
            });
            self.retain()
        }
        #[unsafe(method_id(accelerationStructureCommandEncoder))]
        fn begin_structures(&self) -> Option<Retained<Self>> {
            self.note([]);
            self.push(|p| {
                p.begin(
                    p.cb.accelerationStructureCommandEncoder()
                        .map(Encoder::Structures),
                )
            });
            Some(self.retain())
        }
        #[unsafe(method(encodeWaitForEvent:value:))]
        fn wait_event(&self, event: &Event, value: u64) {
            let event = event.retain();
            self.push(move |p| p.cb.encodeWaitForEvent_value(&event, value));
        }
        #[unsafe(method(encodeSignalEvent:value:))]
        fn signal_event(&self, event: &Event, value: u64) {
            let event = event.retain();
            self.push(move |p| p.cb.encodeSignalEvent_value(&event, value));
        }
        #[unsafe(method(useResidencySet:))]
        fn use_residency_set(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
            self.note([at(set)]);
            let set = set.retain();
            self.push(move |p| p.cb.useResidencySet(&set));
        }
        #[unsafe(method(addCompletedHandler:))]
        fn add_completed_handler(
            &self,
            block: *mut block2::DynBlock<dyn Fn(NonNull<CommandBuffer>)>,
        ) {
            // SAFETY: the caller's block, passed on as it came.
            unsafe { self.ivars().cb.addCompletedHandler(block) };
        }
        #[unsafe(method(commit))]
        fn commit(&self) {
            let Ivars {
                cb, calls, mode, ..
            } = self.ivars();
            cb.enqueue();
            hand_off(
                Job {
                    cb: cb.clone(),
                    calls: calls.take(),
                },
                *mode,
            );
        }
    }

    /// What more than one kind of encoder answers.
    impl Recorder {
        #[unsafe(method(endEncoding))]
        fn end_encoding(&self) {
            self.note([]);
            self.push(|p| p.end());
        }
        #[unsafe(method(waitForFence:))]
        fn wait_fence(&self, fence: &Fence) {
            self.note([at(fence)]);
            let fence = fence.retain();
            self.push(move |p| match &p.on {
                Encoder::Compute(e) => e.waitForFence(&fence),
                Encoder::Blit(e) => e.waitForFence(&fence),
                Encoder::Structures(e) => e.waitForFence(&fence),
                _ => {}
            });
        }
        #[unsafe(method(updateFence:))]
        fn update_fence(&self, fence: &Fence) {
            self.note([at(fence)]);
            let fence = fence.retain();
            self.push(move |p| match &p.on {
                Encoder::Compute(e) => e.updateFence(&fence),
                Encoder::Blit(e) => e.updateFence(&fence),
                Encoder::Structures(e) => e.updateFence(&fence),
                _ => {}
            });
        }
    }

    /// The compute encoder.
    impl Recorder {
        #[unsafe(method(setComputePipelineState:))]
        fn compute_pipeline(&self, state: &ProtocolObject<dyn MTLComputePipelineState>) {
            let state = state.retain();
            self.compute([at(&*state)], move |e, _| e.setComputePipelineState(&state));
        }
        #[unsafe(method(setBytes:length:atIndex:))]
        fn compute_bytes(&self, bytes: NonNull<c_void>, len: usize, index: usize) {
            let at = self.bytes(bytes, len);
            // SAFETY (here and below): the caller's arguments, kept alive by the recording.
            self.compute([len as u64, index as u64], move |e, all| unsafe {
                e.setBytes_length_atIndex(pointer(all, at), len, index)
            });
        }
        #[unsafe(method(setBuffer:offset:atIndex:))]
        fn compute_buffer(&self, buf: Option<&Buf>, offset: usize, index: usize) {
            let buf = buf.map(Message::retain);
            self.compute(
                [buf.as_deref().map_or(0, at), offset as u64, index as u64],
                move |e, _| unsafe { e.setBuffer_offset_atIndex(buf.as_deref(), offset, index) },
            );
        }
        #[unsafe(method(useResource:usage:))]
        fn compute_use(&self, resource: &Resource, usage: MTLResourceUsage) {
            let resource = resource.retain();
            self.compute([at(&*resource), usage.0 as u64], move |e, _| {
                e.useResource_usage(&resource, usage)
            });
        }
        #[unsafe(method(memoryBarrierWithScope:))]
        fn compute_barrier(&self, scope: MTLBarrierScope) {
            self.compute([scope.0 as u64], move |e, _| e.memoryBarrierWithScope(scope));
        }
        #[unsafe(method(memoryBarrierWithResources:count:))]
        fn compute_barrier_of(&self, resources: NonNull<NonNull<Resource>>, count: usize) {
            // SAFETY: the caller passes `count` live resources.
            let held: Vec<Retained<Resource>> = (0..count)
                .map(|i| unsafe { resources.add(i).read().as_ref() }.retain())
                .collect();
            self.note(held.iter().map(|r| at(&**r)));
            self.compute([], move |e, _| {
                let mut list: Vec<NonNull<Resource>> =
                    held.iter().map(|r| NonNull::from(&**r)).collect();
                if let Some(first) = NonNull::new(list.as_mut_ptr()) {
                    unsafe { e.memoryBarrierWithResources_count(first, list.len()) };
                }
            });
        }
        #[unsafe(method(dispatchThreads:threadsPerThreadgroup:))]
        fn dispatch_threads(&self, threads: MTLSize, group: MTLSize) {
            self.compute(size(threads).into_iter().chain(size(group)), move |e, _| {
                e.dispatchThreads_threadsPerThreadgroup(threads, group)
            });
        }
        #[unsafe(method(dispatchThreadgroups:threadsPerThreadgroup:))]
        fn dispatch_groups(&self, groups: MTLSize, group: MTLSize) {
            self.compute(size(groups).into_iter().chain(size(group)), move |e, _| {
                e.dispatchThreadgroups_threadsPerThreadgroup(groups, group)
            });
        }
        #[unsafe(method(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:))]
        fn dispatch_indirect(&self, buf: &Buf, offset: usize, group: MTLSize) {
            let buf = buf.retain();
            let note = [at(&*buf), offset as u64].into_iter().chain(size(group));
            self.compute(note, move |e, _| unsafe {
                e.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &buf, offset, group,
                )
            });
        }
    }

    /// The blit encoder.
    impl Recorder {
        #[unsafe(method(copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:))]
        fn copy_buffer(
            &self,
            from: &Buf,
            from_offset: usize,
            to: &Buf,
            to_offset: usize,
            size: usize,
        ) {
            let (from, to) = (from.retain(), to.retain());
            let with = [at(&*from), from_offset as u64, at(&*to), to_offset as u64, size as u64];
            self.blit(with, move |e| unsafe {
                e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &from,
                    from_offset,
                    &to,
                    to_offset,
                    size,
                )
            });
        }
        #[unsafe(method(fillBuffer:range:value:))]
        fn fill_buffer(&self, buf: &Buf, range: NSRange, value: u8) {
            let buf = buf.retain();
            let with = [at(&*buf), range.location as u64, range.length as u64, value.into()];
            self.blit(with, move |e| e.fillBuffer_range_value(&buf, range, value));
        }
        #[unsafe(method(copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:))]
        fn copy_to_texture(
            &self,
            from: &Buf,
            offset: usize,
            row: usize,
            image: usize,
            size: MTLSize,
            to: &Tex,
            slice: usize,
            level: usize,
            origin: MTLOrigin,
            options: MTLBlitOption,
        ) {
            let with = [offset as u64, row as u64, image as u64, at(to), slice as u64, level as u64, options.0 as u64];
            let with = with.into_iter().chain(self::size(size)).chain(place(origin)).chain(alike(from));
            let (from, to) = (from.retain(), to.retain());
            self.blit(with, move |e| unsafe {
                e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                    &from, offset, row, image, size, &to, slice, level, origin, options)
            });
        }
        #[unsafe(method(copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:))]
        fn copy_from_texture(
            &self,
            from: &Tex,
            slice: usize,
            level: usize,
            origin: MTLOrigin,
            size: MTLSize,
            to: &Buf,
            offset: usize,
            row: usize,
            image: usize,
            options: MTLBlitOption,
        ) {
            let with = [at(from), slice as u64, level as u64, offset as u64, row as u64, image as u64, options.0 as u64];
            let with = with.into_iter().chain(self::size(size)).chain(place(origin)).chain(alike(to));
            let (from, to) = (from.retain(), to.retain());
            self.blit(with, move |e| unsafe {
                e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                    &from, slice, level, origin, size, &to, offset, row, image, options)
            });
        }
        #[unsafe(method(copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:))]
        fn copy_texture(
            &self,
            from: &Tex,
            from_slice: usize,
            from_level: usize,
            from_origin: MTLOrigin,
            size: MTLSize,
            to: &Tex,
            to_slice: usize,
            to_level: usize,
            to_origin: MTLOrigin,
        ) {
            let (from, to) = (from.retain(), to.retain());
            let with = [from_slice as u64, from_level as u64, at(&*to), to_slice as u64, to_level as u64];
            let with = with.into_iter().chain(place(from_origin)).chain(self::size(size)).chain(place(to_origin)).chain(shown(&from));
            self.blit(with, move |e| unsafe {
                e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &from, from_slice, from_level, from_origin, size, &to, to_slice, to_level, to_origin)
            });
        }
    }

    /// The render encoder.
    impl Recorder {
        #[unsafe(method(waitForFence:beforeStages:))]
        fn render_wait_fence(&self, fence: &Fence, stages: MTLRenderStages) {
            let fence = fence.retain();
            self.render([at(&*fence), stages.0 as u64], move |e, _| {
                e.waitForFence_beforeStages(&fence, stages)
            });
        }
        #[unsafe(method(updateFence:afterStages:))]
        fn render_update_fence(&self, fence: &Fence, stages: MTLRenderStages) {
            let fence = fence.retain();
            self.render([at(&*fence), stages.0 as u64], move |e, _| {
                e.updateFence_afterStages(&fence, stages)
            });
        }
        #[unsafe(method(useResource:usage:stages:))]
        fn render_use(
            &self,
            resource: &Resource,
            usage: MTLResourceUsage,
            stages: MTLRenderStages,
        ) {
            let resource = resource.retain();
            self.render(
                [at(&*resource), usage.0 as u64, stages.0 as u64],
                move |e, _| e.useResource_usage_stages(&resource, usage, stages),
            );
        }
        #[unsafe(method(setRenderPipelineState:))]
        fn render_pipeline(&self, state: &ProtocolObject<dyn MTLRenderPipelineState>) {
            let state = state.retain();
            self.render([at(&*state)], move |e, _| e.setRenderPipelineState(&state));
        }
        #[unsafe(method(setDepthStencilState:))]
        fn depth_stencil(&self, state: Option<&ProtocolObject<dyn MTLDepthStencilState>>) {
            let state = state.map(Message::retain);
            self.render([state.as_deref().map_or(0, at)], move |e, _| {
                e.setDepthStencilState(state.as_deref())
            });
        }
        #[unsafe(method(setStencilReferenceValue:))]
        fn stencil_reference(&self, value: u32) {
            self.render([value.into()], move |e, _| {
                e.setStencilReferenceValue(value)
            });
        }
        #[unsafe(method(setBlendColorRed:green:blue:alpha:))]
        fn blend_color(&self, r: f32, g: f32, b: f32, a: f32) {
            self.render([r, g, b, a].map(|c| c.to_bits().into()), move |e, _| {
                e.setBlendColorRed_green_blue_alpha(r, g, b, a)
            });
        }
        #[unsafe(method(setDepthBias:slopeScale:clamp:))]
        fn depth_bias(&self, bias: f32, slope: f32, clamp: f32) {
            self.render(
                [bias, slope, clamp].map(|c| c.to_bits().into()),
                move |e, _| e.setDepthBias_slopeScale_clamp(bias, slope, clamp),
            );
        }
        #[unsafe(method(setDepthClipMode:))]
        fn depth_clip(&self, mode: MTLDepthClipMode) {
            self.render([mode.0 as u64], move |e, _| e.setDepthClipMode(mode));
        }
        #[unsafe(method(setCullMode:))]
        fn cull(&self, mode: MTLCullMode) {
            self.render([mode.0 as u64], move |e, _| e.setCullMode(mode));
        }
        #[unsafe(method(setFrontFacingWinding:))]
        fn winding(&self, winding: MTLWinding) {
            self.render([winding.0 as u64], move |e, _| {
                e.setFrontFacingWinding(winding)
            });
        }
        #[unsafe(method(setTriangleFillMode:))]
        fn fill_mode(&self, mode: MTLTriangleFillMode) {
            self.render([mode.0 as u64], move |e, _| e.setTriangleFillMode(mode));
        }
        #[unsafe(method(setViewport:))]
        fn viewport(&self, viewport: MTLViewport) {
            let MTLViewport {
                originX,
                originY,
                width,
                height,
                znear,
                zfar,
            } = viewport;
            let note = [originX, originY, width, height, znear, zfar].map(f64::to_bits);
            self.render(note, move |e, _| e.setViewport(viewport));
        }
        #[unsafe(method(setScissorRect:))]
        fn scissor(&self, rect: MTLScissorRect) {
            let note = [rect.x, rect.y, rect.width, rect.height].map(|v| v as u64);
            self.render(note, move |e, _| e.setScissorRect(rect));
        }
        #[unsafe(method(setVertexBytes:length:atIndex:))]
        fn vertex_bytes(&self, bytes: NonNull<c_void>, len: usize, index: usize) {
            let at = self.bytes(bytes, len);
            self.render([len as u64, index as u64], move |e, all| unsafe {
                e.setVertexBytes_length_atIndex(pointer(all, at), len, index)
            });
        }
        #[unsafe(method(setFragmentBytes:length:atIndex:))]
        fn fragment_bytes(&self, bytes: NonNull<c_void>, len: usize, index: usize) {
            let at = self.bytes(bytes, len);
            self.render([len as u64, index as u64], move |e, all| unsafe {
                e.setFragmentBytes_length_atIndex(pointer(all, at), len, index)
            });
        }
        #[unsafe(method(setMeshBytes:length:atIndex:))]
        fn mesh_bytes(&self, bytes: NonNull<c_void>, len: usize, index: usize) {
            let at = self.bytes(bytes, len);
            self.render([len as u64, index as u64], move |e, all| unsafe {
                e.setMeshBytes_length_atIndex(pointer(all, at), len, index)
            });
        }
        #[unsafe(method(setObjectBytes:length:atIndex:))]
        fn object_bytes(&self, bytes: NonNull<c_void>, len: usize, index: usize) {
            let at = self.bytes(bytes, len);
            self.render([len as u64, index as u64], move |e, all| unsafe {
                e.setObjectBytes_length_atIndex(pointer(all, at), len, index)
            });
        }
        #[unsafe(method(setVertexBuffer:offset:atIndex:))]
        fn vertex_buffer(&self, buf: Option<&Buf>, offset: usize, index: usize) {
            let buf = buf.map(Message::retain);
            self.render(
                [buf.as_deref().map_or(0, at), offset as u64, index as u64],
                move |e, _| unsafe {
                    e.setVertexBuffer_offset_atIndex(buf.as_deref(), offset, index)
                },
            );
        }
        #[unsafe(method(setVertexBuffer:offset:attributeStride:atIndex:))]
        fn vertex_buffer_stride(&self, buf: Option<&Buf>, offset: usize, stride: usize, index: usize) {
            let buf = buf.map(Message::retain);
            self.render(
                [
                    buf.as_deref().map_or(0, at),
                    offset as u64,
                    stride as u64,
                    index as u64,
                ],
                move |e, _| unsafe {
                    e.setVertexBuffer_offset_attributeStride_atIndex(
                        buf.as_deref(),
                        offset,
                        stride,
                        index,
                    )
                },
            );
        }
        #[unsafe(method(setFragmentBuffer:offset:atIndex:))]
        fn fragment_buffer(&self, buf: Option<&Buf>, offset: usize, index: usize) {
            let buf = buf.map(Message::retain);
            self.render(
                [buf.as_deref().map_or(0, at), offset as u64, index as u64],
                move |e, _| unsafe {
                    e.setFragmentBuffer_offset_atIndex(buf.as_deref(), offset, index)
                },
            );
        }
        #[unsafe(method(setMeshBuffer:offset:atIndex:))]
        fn mesh_buffer(&self, buf: Option<&Buf>, offset: usize, index: usize) {
            let buf = buf.map(Message::retain);
            self.render(
                [buf.as_deref().map_or(0, at), offset as u64, index as u64],
                move |e, _| unsafe {
                    e.setMeshBuffer_offset_atIndex(buf.as_deref(), offset, index)
                },
            );
        }
        #[unsafe(method(setObjectBuffer:offset:atIndex:))]
        fn object_buffer(&self, buf: Option<&Buf>, offset: usize, index: usize) {
            let buf = buf.map(Message::retain);
            self.render(
                [buf.as_deref().map_or(0, at), offset as u64, index as u64],
                move |e, _| unsafe {
                    e.setObjectBuffer_offset_atIndex(buf.as_deref(), offset, index)
                },
            );
        }
        #[unsafe(method(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:))]
        fn draw(
            &self,
            kind: MTLPrimitiveType,
            first: usize,
            count: usize,
            instances: usize,
            base: usize,
        ) {
            self.render(
                [
                    kind.0 as u64,
                    first as u64,
                    count as u64,
                    instances as u64,
                    base as u64,
                ],
                move |e, _| unsafe {
                    e.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        kind, first, count, instances, base,
                    )
                },
            );
        }
        #[unsafe(method(drawPrimitives:indirectBuffer:indirectBufferOffset:))]
        fn draw_indirect(&self, kind: MTLPrimitiveType, buf: &Buf, offset: usize) {
            let buf = buf.retain();
            self.render(
                [kind.0 as u64, at(&*buf), offset as u64],
                move |e, _| unsafe {
                    e.drawPrimitives_indirectBuffer_indirectBufferOffset(kind, &buf, offset)
                },
            );
        }
        #[unsafe(method(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:))]
        fn draw_indexed(
            &self,
            kind: MTLPrimitiveType,
            count: usize,
            index: MTLIndexType,
            buf: &Buf,
            offset: usize,
            instances: usize,
            base_vertex: isize,
            base_instance: usize,
        ) {
            let buf = buf.retain();
            self.render([kind.0 as u64, count as u64, index.0 as u64, at(&*buf), offset as u64, instances as u64, base_vertex as u64, base_instance as u64], move |e, _| unsafe {
                e.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                    kind, count, index, &buf, offset, instances, base_vertex, base_instance)
            });
        }
        #[unsafe(method(drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:))]
        fn draw_indexed_indirect(
            &self,
            kind: MTLPrimitiveType,
            index: MTLIndexType,
            buf: &Buf,
            offset: usize,
            args: &Buf,
            args_offset: usize,
        ) {
            let (buf, args) = (buf.retain(), args.retain());
            self.render([kind.0 as u64, index.0 as u64, at(&*buf), offset as u64, at(&*args), args_offset as u64], move |e, _| unsafe {
                e.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                    kind, index, &buf, offset, &args, args_offset)
            });
        }
        #[unsafe(method(drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:))]
        fn draw_mesh(&self, groups: MTLSize, object: MTLSize, mesh: MTLSize) {
            self.render(
                size(groups)
                    .into_iter()
                    .chain(size(object))
                    .chain(size(mesh)),
                move |e, _| {
                    e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                        groups, object, mesh,
                    )
                },
            );
        }
        #[unsafe(method(drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:))]
        fn draw_mesh_indirect(&self, buf: &Buf, offset: usize, object: MTLSize, mesh: MTLSize) {
            let buf = buf.retain();
            self.render([at(&*buf), offset as u64].into_iter().chain(size(object)).chain(size(mesh)), move |e, _| unsafe {
                e.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                    &buf, offset, object, mesh)
            });
        }
    }
);

/// An object's address, for a note.
fn at<T: ?Sized>(object: &T) -> u64 {
    std::ptr::from_ref(object).cast::<u8>() as u64
}

/// [`at`] for a buffer of a texture copy. One only the GPU sees is the scratch of a depth plane,
/// which is made for the pass: its length has to do.
fn alike(buf: &Buf) -> impl Iterator<Item = u64> {
    std::iter::once_with(move || match buf.storageMode() {
        MTLStorageMode::Private => buf.length() as u64,
        _ => at(buf),
    })
}

/// [`at`] for the texture of a copy, which may be a view of another format made for that copy.
fn shown(t: &Tex) -> [u64; 2] {
    let format = |parent: &Tex| [at(parent), t.pixelFormat().0 as u64];
    t.parentTexture().map_or([at(t), 0], |parent| format(&parent))
}

fn size(s: MTLSize) -> [u64; 3] {
    [s.width, s.height, s.depth].map(|v| v as u64)
}

fn place(o: MTLOrigin) -> [u64; 3] {
    [o.x, o.y, o.z].map(|v| v as u64)
}

/// What of a render pass's descriptor `gfx` sets, for the notes.
fn render_pass_words(desc: &MTLRenderPassDescriptor) -> Vec<u64> {
    let mut words = vec![
        desc.renderTargetWidth() as u64,
        desc.renderTargetHeight() as u64,
        desc.renderTargetArrayLength() as u64,
        desc.defaultRasterSampleCount() as u64,
    ];
    let mut target = |a: &MTLRenderPassAttachmentDescriptor, clear: [f64; 4]| {
        words.push(a.texture().map_or(0, |t| at(&*t)));
        words.extend([a.loadAction().0 as u64, a.storeAction().0 as u64]);
        words.extend(clear.map(f64::to_bits));
    };
    for i in 0..8 {
        // SAFETY: a colour attachment's index is below 8.
        let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
        let c = a.clearColor();
        target(&a, [c.red, c.green, c.blue, c.alpha]);
    }
    let (depth, stencil) = (desc.depthAttachment(), desc.stencilAttachment());
    target(&depth, [depth.clearDepth(), 0.0, 0.0, 0.0]);
    target(&stencil, [f64::from(stencil.clearStencil()), 0.0, 0.0, 0.0]);
    words
}

/// The bytes a `set*Bytes` call passes, from `at` in the recording's.
fn pointer(bytes: &[u8], at: usize) -> NonNull<c_void> {
    NonNull::from(&bytes[at..]).cast()
}

impl Recorder {
    fn push(&self, call: impl FnOnce(&mut Player<'_>)) {
        self.ivars().calls.borrow_mut().push(call);
    }

    /// `with`: what the caller's selector was called with.
    #[track_caller]
    fn note(&self, with: impl IntoIterator<Item = u64>) {
        if let Some(notes) = &self.ivars().notes {
            let mut notes = notes.borrow_mut();
            // Its line here names the selector.
            notes.push(std::panic::Location::caller().line().into());
            notes.extend(with);
        }
    }

    #[track_caller]
    fn render(
        &self,
        with: impl IntoIterator<Item = u64>,
        call: impl FnOnce(&RenderEncoder, &[u8]),
    ) {
        self.note(with);
        self.push(move |p| {
            if let Encoder::Render(e) = &p.on {
                call(e, p.bytes)
            }
        });
    }

    #[track_caller]
    fn compute(
        &self,
        with: impl IntoIterator<Item = u64>,
        call: impl FnOnce(&ComputeEncoder, &[u8]),
    ) {
        self.note(with);
        self.push(move |p| {
            if let Encoder::Compute(e) = &p.on {
                call(e, p.bytes)
            }
        });
    }

    #[track_caller]
    fn blit(&self, with: impl IntoIterator<Item = u64>, call: impl FnOnce(&BlitEncoder)) {
        self.note(with);
        self.push(move |p| {
            if let Encoder::Blit(e) = &p.on {
                call(e)
            }
        });
    }

    /// Copies what a `set*Bytes` call passes: where it is in the recording's bytes.
    fn bytes(&self, bytes: NonNull<c_void>, len: usize) -> usize {
        let all = &mut self.ivars().calls.borrow_mut().bytes;
        let at = all.len();
        // SAFETY: the caller passes `len` readable bytes, as Metal's call takes them.
        all.extend_from_slice(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), len) });
        if let Some(notes) = &self.ivars().notes {
            let word = |c: &[u8]| {
                c.iter()
                    .rev()
                    .fold(0, |word, &byte| word << 8 | u64::from(byte))
            };
            notes.borrow_mut().extend(all[at..].chunks(8).map(word));
        }
        at
    }
}

/// `cb`, with its calls recorded from here on and made when it is committed.
pub(super) fn record(cb: Retained<CommandBuffer>, mode: Mode) -> Retained<CommandBuffer> {
    // SAFETY: a type only used to send the selectors above.
    unsafe { Retained::cast_unchecked(recorder(cb, mode, None)) }
}

fn recorder(
    cb: Retained<CommandBuffer>,
    mode: Mode,
    notes: Option<RefCell<Vec<u64>>>,
) -> Retained<Recorder> {
    let this: Allocated<Recorder> = Recorder::alloc();
    let this = this.set_ivars(Ivars {
        cb,
        calls: RefCell::default(),
        mode,
        notes,
    });
    // SAFETY: NSObject's plain `init`.
    unsafe { msg_send![super(this), init] }
}

/// The calls `make` makes on an encoder (`E`: a render or a compute one), which are not made yet, and
/// what each was made with.
fn noted<E>(cb: &CommandBuffer, make: impl FnOnce(&E)) -> (Calls, Vec<u64>) {
    let this = recorder(cb.retain(), Mode::Off, Some(RefCell::default()));
    // SAFETY: a type only used to send the selectors above.
    make(unsafe { &*Retained::as_ptr(&this).cast::<E>() });
    let Ivars { calls, notes, .. } = this.ivars();
    (
        calls.take(),
        notes.as_ref().expect("asked for above").take(),
    )
}

/// Makes the `call`s of an encoder of structures: now, or when it is replayed. `with`: what tells
/// them apart, for the notes.
#[track_caller]
pub(super) fn structures(
    e: &StructureEncoder,
    with: impl IntoIterator<Item = u64>,
    call: impl FnOnce(&StructureEncoder) + 'static,
) {
    let object: &objc2::runtime::AnyObject = e.as_ref();
    if object.class() != Recorder::class() {
        return call(e);
    }
    // SAFETY: `e` is a `Recorder`, by its class.
    let this = unsafe { &*std::ptr::from_ref(e).cast::<Recorder>() };
    this.note(with);
    this.push(move |p| {
        if let Encoder::Structures(e) = &p.on {
            call(e)
        }
    });
}

/// Whether `cb` is being recorded: what cannot be recorded takes another path.
pub(super) fn recorded(cb: &CommandBuffer) -> bool {
    let object: &objc2::runtime::AnyObject = cb.as_ref();
    object.class() == Recorder::class()
}

/// Metal's own command buffer for `cb`: the one a recording is made into, else `cb`. For its
/// status; nothing may be encoded into it here.
pub(super) fn real(cb: &CommandBuffer) -> Retained<CommandBuffer> {
    recorder_of(cb).map_or_else(|| cb.retain(), |this| this.ivars().cb.clone())
}

/// Runs `call` on Metal's own command buffer, with no encoder open: now, or when `cb` is
/// replayed. For what encodes into a command buffer by itself (MetalFX).
pub(super) fn on_real(cb: &CommandBuffer, call: impl FnOnce(&CommandBuffer) + 'static) {
    match recorder_of(cb) {
        Some(this) => this.push(move |p| call(p.cb)),
        None => call(cb),
    }
}

fn recorder_of(cb: &CommandBuffer) -> Option<&Recorder> {
    // SAFETY: `recorded` says that `cb` is a `Recorder`.
    recorded(cb).then(|| unsafe { &*std::ptr::from_ref(cb).cast::<Recorder>() })
}

/// Runs `lost` when `cb` is replayed, if Metal would not make one of its encoders so far.
/// Nothing is done for a `cb` that is not recorded: its encoders were refused to the caller.
pub(super) fn on_refusal(cb: &CommandBuffer, lost: impl FnOnce() + 'static) {
    if let Some(this) = recorder_of(cb) {
        this.push(move |p| {
            if p.refused > 0 {
                lost()
            }
        });
    }
}

struct Job {
    cb: Retained<CommandBuffer>,
    calls: Calls,
}
// SAFETY: Metal's objects may be used and released on any thread, and only the thread that has
// the job encodes into its command buffer.
unsafe impl Send for Job {}

impl Job {
    fn run(mut self) {
        let _replay = Timer::counted(Metric::EncodeReplay, Metric::EncodeReplays);
        let bytes = std::mem::take(&mut self.calls.bytes);
        let mut player = Player {
            cb: &self.cb,
            on: Encoder::None,
            bytes: &bytes,
            refused: 0,
            freed: None,
        };
        self.calls.take_all(Some(&mut player));
        player.end();
        if player.refused > 0 {
            frame_time::count(Metric::EncodeRefused, player.refused);
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!("Metal would not make a recorded encoder: its calls are dropped")
            });
        }
        crate::pass_timing::committing(&self.cb);
        self.cb.commit();
    }
}

/// Command buffers handed to the encoder thread and not committed yet.
static PENDING: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

fn hand_off(job: Job, mode: Mode) {
    static THREAD: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    if mode != Mode::Thread {
        return job.run();
    }
    let thread = THREAD.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("baremetal encode".into())
            .spawn(move || {
                for job in rx {
                    baremetal_platform::thread::keep_fixed_priority();
                    // An enqueued command buffer that is never committed stops its queue for good.
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        autoreleasepool(|_| job.run())
                    }));
                    if ran.is_err() {
                        tracing::error!("the encode thread panicked: aborting");
                        std::process::abort();
                    }
                    *PENDING.0.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
                    PENDING.1.notify_all();
                }
            })
            .expect("the encode thread");
        tx
    });
    *PENDING.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    thread
        .send(job)
        .unwrap_or_else(|_| unreachable!("the encode thread never ends"));
}

/// Stops the encode thread at this point of its work until the sender is dropped, for tests.
#[doc(hidden)]
pub fn hold_encode_thread() -> mpsc::Sender<()> {
    let queue = MTLCreateSystemDefaultDevice()
        .unwrap()
        .newCommandQueue()
        .unwrap();
    let (release, held) = mpsc::channel();
    let cb = record(queue.commandBuffer().unwrap(), Mode::Thread);
    recorder_of(&cb).unwrap().push(move |_| _ = held.recv());
    cb.commit();
    release
}

/// Tests: runs `call` on the encode thread, behind what was handed off before.
#[cfg(test)]
fn on_encode_thread(call: impl FnOnce() + 'static) {
    let queue = MTLCreateSystemDefaultDevice().unwrap().newCommandQueue();
    let cb = record(queue.unwrap().commandBuffer().unwrap(), Mode::Thread);
    recorder_of(&cb).unwrap().push(move |_| call());
    cb.commit();
}

/// Waits until `done`, asked again whenever the encoder thread is through with a command buffer.
pub fn wait_handed_off(mut done: impl FnMut() -> bool) {
    let mut pending = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
    while !done() {
        // The limit is for work that a test's backend keeps instead of the encoder thread.
        let woken = PENDING.1.wait_timeout(pending, Duration::from_millis(100));
        pending = woken.unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Waits until everything handed off is committed, at most `limit`; whether it is. The encoder
/// thread takes no lock of ours but [`PENDING`]'s and [`super::flights`]', under which nobody waits
/// for it, so any other may be held here.
pub(super) fn drain(limit: Duration) -> bool {
    let pending = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
    if *pending == 0 {
        return true;
    }
    let _wait = Timer::new(Metric::EncodeDrain);
    let (pending, _) = PENDING
        .1
        .wait_timeout_while(pending, limit, |n| *n > 0)
        .unwrap_or_else(|e| e.into_inner());
    *pending == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fills_land_in_order(mode: Mode) {
        let dev = MTLCreateSystemDefaultDevice().unwrap();
        let queue = dev.newCommandQueue().unwrap();
        let buf = dev
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let real = queue.commandBuffer().unwrap();
        let cb = record(real.clone(), mode);
        assert!(recorded(&cb) && !recorded(&real));
        let fill = |cb: &CommandBuffer, buf: &Buf, range, value| {
            let e = cb.blitCommandEncoder().unwrap();
            e.fillBuffer_range_value(buf, range, value);
            e.endEncoding();
        };
        fill(&cb, &buf, NSRange::new(0, 64), 0x11);
        // What encodes by itself is called in its place, on Metal's own command buffer.
        let (own, held) = (super::real(&cb), buf.clone());
        on_real(&cb, move |now| {
            assert!(std::ptr::eq(now, &*own));
            fill(now, &held, NSRange::new(8, 24), 0x33)
        });
        fill(&cb, &buf, NSRange::new(16, 16), 0x22);
        assert_eq!(
            real.status(),
            MTLCommandBufferStatus::NotEnqueued,
            "nothing reached Metal yet"
        );
        cb.commit();
        assert!(drain(Duration::from_secs(10)));
        real.waitUntilCompleted();
        assert_eq!(real.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: 64 shared bytes the GPU is done with.
        let bytes = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), 64) };
        assert_eq!(
            (&bytes[..8], &bytes[8..16], &bytes[16..32], &bytes[32..]),
            (
                &[0x11; 8][..],
                &[0x33; 8][..],
                &[0x22; 16][..],
                &[0x11; 32][..]
            )
        );
    }

    #[test]
    fn a_recording_replayed_at_commit_keeps_the_order() {
        fills_land_in_order(Mode::Inline);
    }

    #[test]
    fn a_recording_replayed_on_the_encode_thread_keeps_the_order() {
        fills_land_in_order(Mode::Thread);
    }

    /// What leaves a heap's residency set stays in it until the encode thread has caught up, however long that takes, and
    /// a stop can go ahead meanwhile (#357).
    #[test]
    fn a_residency_set_waits_for_the_encode_thread_and_lets_a_stop_through() {
        use super::super::*;
        const BEHIND: Duration = Duration::from_millis(1500);
        let m = Metal::new().unwrap().with_heap_sets();
        let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
        let Some(set) = &heap.set else { return };
        let texture = m
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
            .unwrap();
        m.write_texture(&heap, 0, &texture, 0.0);
        heap.commit_set(&m);
        m.clear_entry(&heap, 0);
        assert_eq!(set.allocationCount(), 2);
        *PENDING.0.lock().unwrap() += 1;
        let started = std::time::Instant::now();
        let stop = std::thread::spawn(|| {
            std::thread::sleep(BEHIND);
            // Other tests hold the gate too, but not for long.
            let through = (0..1000).any(|_| {
                std::thread::sleep(Duration::from_millis(1));
                RESIDENCY.0.try_write().is_ok()
            });
            *PENDING.0.lock().unwrap() -= 1;
            PENDING.1.notify_all();
            through
        });
        heap.commit_set_eager(&m);
        assert!(
            started.elapsed() >= BEHIND,
            "it gave up after {:?}",
            started.elapsed()
        );
        assert!(stop.join().unwrap(), "the wait keeps the gate from a stop");
        assert_eq!(set.allocationCount(), 1);
    }

    #[test]
    fn calls_that_are_never_made_let_go_of_what_they_hold() {
        let held = std::rc::Rc::new(());
        let mut calls = Calls::default();
        for n in 0..3u64 {
            let held = held.clone();
            calls.push(move |_| panic!("call {n} {held:?} was made"));
        }
        assert_eq!(std::rc::Rc::strong_count(&held), 4);
        drop(calls);
        assert_eq!(std::rc::Rc::strong_count(&held), 1);
    }
}

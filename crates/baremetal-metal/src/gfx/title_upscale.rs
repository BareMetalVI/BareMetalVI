//! `BAREMETAL_FSR4` ([`crate::fsr4`]): FSR 4 in place of the title's own temporal upscaler. The runtime
//! answers MetalFX's temporal scaler, so the picture is encoded as MetalFX's: from the title's colour,
//! depth, motion, jitter and exposure into a texture of ours, and from there into the title's output.
//!
//! The title's dispatch comes along. It runs in place of any picture FSR 4 cannot make, with the
//! reason logged. So that it then has a last frame to go on from, FSR 4's picture is written into the
//! title's history too, as pixels that are new, and no pixel locked: what the title writes itself
//! after a cut. FSR 4 in turn starts anew after a picture it did not make.
//!
//! With `BAREMETAL_FSR4_BOTH` both run for every picture, each with its own history, and the live
//! switch only picks which is seen.
//!
//! A picture that the runtime itself declines is MetalFX's, and nobody says so.

use super::*;
use crate::metalfx_temporal::{TemporalFrame, TemporalScaler};

type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type RawTexture = Retained<ProtocolObject<dyn MTLTexture>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Program = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Real = ProtocolObject<dyn MTLCommandBuffer>;

/// `clean` is the colour as the title's upscaler takes it: times its factor, nothing below 0. What is
/// not a number is 0 and +Inf the largest half: one such texel spreads over MetalFX's whole picture.
///
/// `expose` writes the title's exposure. Where that is no number above 0, it is FidelityFX's own: 1
/// over 9.6 times the mean light of the colour (the mean of its logarithms), from 128 x 72 texels.
/// `notes` gets both, and the jitter as the GPU reads it.
///
/// `pack` writes the picture times the title's factor, with an alpha.
const PROGRAMS: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void clean(texture2d<half> color [[texture(0)]],
                  texture2d<half, access::write> result [[texture(1)]],
                  constant float2 &factors [[buffer(0)]],
                  uint2 at [[thread_position_in_grid]]) {
    float3 c = float3(color.read(at).rgb) * factors.x;
    ushort3 bits = as_type<ushort3>(half3(c));
    bits = select(bits, ushort3(0x7bff), bits == ushort3(0x7c00));
    bits = select(bits, ushort3(0), bits > ushort3(0x7c00));
    result.write(half4(as_type<half3>(bits), 1.0h), at);
}
kernel void expose(texture2d<half> color [[texture(0)]],
                   texture2d<float, access::write> exposure [[texture(1)]],
                   texture2d<float> title [[texture(2)]],
                   constant float2 &factors [[buffer(0)]],
                   constant float2 &line [[buffer(1)]],
                   constant float2 &jitter [[buffer(2)]],
                   device float4 &notes [[buffer(3)]],
                   uint2 at [[thread_position_in_threadgroup]],
                   uint thread_index [[thread_index_in_threadgroup]],
                   uint group [[simdgroup_index_in_threadgroup]],
                   uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float2 sums[576];
    float2 sum = 0;
    for (uint i = 0; i < 16; ++i) {
        uint2 cell = 4 * at + uint2(i & 3, i >> 2);
        half3 c = color.read((2 * cell + 1) * uint2(color.get_width(), color.get_height()) / uint2(256, 144)).rgb;
        if (all((as_type<ushort3>(c) & ushort3(0x7c00)) != ushort3(0x7c00)))
            sum += float2(log(max(factors.x * dot(float3(c), float3(0.2126, 0.7152, 0.0722)), 1e-3)), 1);
    }
    sum = simd_sum(sum);
    if (simd_is_first()) sums[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        sum = 0;
        for (uint i = 0; i < groups; ++i) sum += sums[i];
        float metered = sum.y > 0 ? 1 / (9.6 * exp(sum.x / sum.y)) : 1;
        float used = line.x * title.read(uint2(0)).x + line.y;
        // In bits: the compiler may take it that no float is not a number.
        uint bits = as_type<uint>(used);
        if (bits == 0 || bits >= 0x7f800000) used = metered;
        exposure.write(float4(used), uint2(0));
        notes = float4(used, metered, jitter);
    }
}
kernel void pack(texture2d<half> picture [[texture(0)]],
                 texture2d<float, access::write> result [[texture(1)]],
                 constant float2 &factors [[buffer(0)]],
                 constant float &alpha [[buffer(1)]],
                 uint2 at [[thread_position_in_grid]]) {
    result.write(float4(float3(max(picture.read(at).rgb, 0.0h)) * factors.y, alpha), at);
}
kernel void zero(texture2d<float, access::write> result [[texture(0)]],
                 uint2 at [[thread_position_in_grid]]) {
    result.write(float4(0), at);
}
"#;

#[derive(Clone)]
struct Programs {
    clean: Program,
    expose: Program,
    pack: Program,
    zero: Program,
}

/// Has [`PROGRAMS`] compiled before the first picture asks for them: Metal keeps what it compiled.
pub(crate) fn compile(dev: &ProtocolObject<dyn MTLDevice>) -> Result<(), String> {
    Programs::new(dev).map(drop)
}

impl Programs {
    fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let source = objc2_foundation::NSString::from_str(PROGRAMS);
        let library = dev
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| e.to_string())?;
        let program = |name| {
            let name = objc2_foundation::NSString::from_str(name);
            let function = library
                .newFunctionWithName(&name)
                .ok_or("no such program")?;
            dev.newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| e.to_string())
        };
        Ok(Self {
            clean: program("clean")?,
            expose: program("expose")?,
            pack: program("pack")?,
            zero: program("zero")?,
        })
    }
}

/// The pictures whose notes and times can be under way at once.
const SLOTS: usize = 8;

/// What is made once. A clone is the same.
#[derive(Clone)]
struct Made {
    scaler: TemporalScaler,
    programs: Programs,
    /// The colour and the exposure the scaler reads, and the picture it writes.
    clean: RawTexture,
    exposure: RawTexture,
    picture: RawTexture,
    /// Four floats a slot (`expose`), and the starts and ends of its two encoders.
    notes: RawBuffer,
    samples: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    /// The device's two clocks when this was made.
    clocks: (u64, u64),
}

impl Made {
    fn new(m: &Metal, scaler: TemporalScaler) -> Result<Self, String> {
        let desc = *scaler.desc();
        let ours = MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite;
        let [color, .., output] = scaler.usage();
        let samples = crate::pass_timing::PassTiming::timestamps(&m.dev).and_then(|set| {
            let d = MTLCounterSampleBufferDescriptor::new();
            d.setCounterSet(Some(&set));
            d.setStorageMode(MTLStorageMode::Shared);
            // SAFETY: a small number of samples.
            unsafe { d.setSampleCount(4 * SLOTS) };
            m.dev.newCounterSampleBufferWithDescriptor_error(&d).ok()
        });
        Ok(Self {
            programs: Programs::new(&m.dev)?,
            clean: private(m, desc.color, desc.input, color | ours)?,
            exposure: super::metalfx_upscale::unit_exposure(m)?,
            picture: private(m, desc.output_format, desc.output, output | ours)?,
            notes: m
                .dev
                .newBufferWithLength_options(16 * SLOTS, MTLResourceOptions::StorageModeShared)
                .ok_or("no notes")?,
            samples,
            clocks: crate::pass_timing::clocks(&m.dev),
            scaler,
        })
    }
}

#[derive(Default)]
pub(crate) struct State {
    made: Option<Made>,
    /// Why there is no scaler.
    failed: Option<String>,
    /// Whether FSR 4 made the picture before this one.
    going: bool,
    pictures: u64,
    /// By slot: the command buffer of a picture and the jitter it was made with.
    under_way: [Option<(Cb, [f32; 2])>; SLOTS],
    /// The reason of the last picture that fell back, and how often one may still be said.
    said: String,
    lines: u8,
    late_said: bool,
}

/// The title's textures of a picture that FSR 4 makes, as the encoders take them.
struct Frame {
    color: RawTexture,
    depth: RawTexture,
    motion: RawTexture,
    title_exposure: RawTexture,
    exposure_line: [f32; 2],
    factors: (RawBuffer, usize),
    jitter_at: (RawBuffer, usize),
    /// As MetalFX counts it.
    jitter: [f32; 2],
    reset: bool,
    /// What gets the picture, with its alpha, and what is cleared.
    into: Vec<(RawTexture, f32)>,
    locks: Option<RawTexture>,
}

impl State {
    /// `parts` as FSR 4 takes them, or why it cannot. Nothing is encoded yet, and nothing can fail
    /// from here on but Metal itself.
    fn frame(
        &mut self,
        m: &Metal,
        parts: &UpscaleParts<Metal>,
    ) -> Result<(Frame, MtlFence), String> {
        if self.made.is_none() {
            if let Some(why) = &self.failed {
                return Err(why.clone());
            }
            let made = crate::fsr4::scaler().ok_or("no scaler was made at the start".to_owned());
            match made.and_then(|scaler| Made::new(m, scaler)) {
                Ok(made) => self.made = Some(made),
                Err(why) => {
                    self.failed = Some(why.clone());
                    return Err(why);
                }
            }
        }
        let made = self.made.as_ref().expect("made above");
        let desc = *made.scaler.desc();
        let size = |t: &RawTexture| [t.width(), t.height()];
        let color = parts.color.tex.clone();
        if size(&color) != desc.input || size(&parts.output.tex) != desc.output {
            return Err(format!(
                "from {:?} to {:?}: the runtime was made ready for {:?} to {:?}",
                size(&color),
                size(&parts.output.tex),
                desc.input,
                desc.output
            ));
        }
        let writes = [
            Some(&parts.output),
            Some(&parts.history),
            parts.locks.as_ref(),
        ];
        for t in writes.into_iter().flatten().map(|t| &t.tex) {
            if size(t) != desc.output || !t.usage().contains(MTLTextureUsage::ShaderWrite) {
                return Err(format!(
                    "a texture that FSR 4 cannot write: {:?} {:?}",
                    size(t),
                    t.usage()
                ));
            }
        }
        let offset = |(buffer, at): &(Rc<Buffer>, *const u8)| {
            (buffer.buf.clone(), *at as usize - buffer.base as usize)
        };
        let frame = Frame {
            color,
            depth: parts.depth.tex.clone(),
            motion: parts.motion.tex.clone(),
            title_exposure: parts.exposure.tex.clone(),
            exposure_line: parts.exposure_line,
            factors: offset(&parts.factors),
            jitter_at: offset(&parts.jitter_at),
            jitter: parts.jitter.map(|j| -j),
            reset: parts.reset || !self.going,
            into: Vec::new(),
            locks: None,
        };
        let fence = m.dev.newFence().ok_or("no fence")?;
        made.scaler.check(&made.temporal(&frame, &fence))?;
        Ok((frame, fence))
    }

    /// Reads what finished pictures left behind.
    fn read_back(&mut self, m: &Metal) {
        let Some(made) = &self.made else { return };
        for (slot, held) in self.under_way.iter_mut().enumerate() {
            let Some((cb, jitter)) = held.take_if(|(cb, _)| cb.status().0 >= 4) else {
                continue;
            };
            if cb.status() != MTLCommandBufferStatus::Completed {
                continue;
            }
            // SAFETY: four floats of shared memory that the GPU is done with.
            let [used, metered, x, y] =
                unsafe { made.notes.contents().cast::<[f32; 4]>().add(slot).read() };
            if [x, y] != jitter {
                frame_time::count(Metric::Fsr4Late, 1);
                if !std::mem::replace(&mut self.late_said, true) {
                    tracing::warn!(?jitter, gpu = ?[x, y], "FSR 4: the title's numbers changed between the submission and the GPU");
                }
            }
            let us = made.time(m, slot);
            let [all, own] = us.unwrap_or_default();
            frame_time::count(Metric::Fsr4GpuUs, all);
            frame_time::count(Metric::Fsr4OwnUs, own);
            if self.pictures % 256 < SLOTS as u64 && slot == 0 {
                tracing::info!(
                    pictures = self.pictures,
                    ?us,
                    exposure = used,
                    metered,
                    "FSR 4: the title's exposure, and the one the colour would ask for"
                );
            }
        }
    }

    fn fell_back(&mut self, why: String) {
        frame_time::count(Metric::Fsr4Fallback, 1);
        if why != self.said && self.lines < 32 {
            self.lines += 1;
            tracing::warn!("FSR 4: the title upscales itself: {why}");
        }
        self.said = why;
    }
}

impl Made {
    /// The time on the GPU of the finished picture in `slot`, and of our own two encoders in it, in us.
    fn time(&self, m: &Metal, slot: usize) -> Option<[u64; 2]> {
        // SAFETY: four samples of the buffer.
        let bytes = unsafe {
            self.samples
                .as_ref()?
                .resolveCounterRange(NSRange::new(4 * slot, 4))
        }?
        .to_vec();
        let [a, b, c, d] =
            [0, 8, 16, 24].map(|at| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()));
        let now = crate::pass_timing::clocks(&m.dev);
        let ns = now.0.saturating_sub(self.clocks.0) as f64
            / now.1.saturating_sub(self.clocks.1).max(1) as f64;
        let us = |ticks: u64| (ticks as f64 * ns / 1e3) as u64;
        (a != 0 && d != u64::MAX && a <= b && b <= c && c <= d)
            .then(|| [us(d - a), us(b - a + d - c)])
    }

    fn temporal<'a>(
        &'a self,
        frame: &'a Frame,
        fence: &'a ProtocolObject<dyn MTLFence>,
    ) -> TemporalFrame<'a> {
        TemporalFrame {
            color: &self.clean,
            depth: &frame.depth,
            motion: &frame.motion,
            output: &self.picture,
            exposure: Some(&self.exposure),
            jitter: frame.jitter,
            motion_scale: [1.0, 1.0],
            depth_reversed: true,
            reset: frame.reset,
            fence: Some(fence),
        }
    }

    /// Encodes the picture into Metal's own command buffer, between two uses of `fence`.
    fn encode(
        &self,
        cb: &Real,
        frame: &Frame,
        slot: usize,
        fence: &ProtocolObject<dyn MTLFence>,
    ) -> Result<(), String> {
        let group = MTLSize {
            width: 16,
            height: 16,
            depth: 1,
        };
        let grid = |t: &RawTexture| MTLSize {
            width: t.width(),
            height: t.height(),
            depth: 1,
        };
        let e = self.encoder(cb, 4 * slot)?;
        e.waitForFence(fence);
        // SAFETY: what `PROGRAMS` name; each buffer holds the floats at its offset.
        unsafe {
            e.setTexture_atIndex(Some(&frame.color), 0);
            e.setTexture_atIndex(Some(&self.clean), 1);
            e.setBuffer_offset_atIndex(Some(&frame.factors.0), frame.factors.1, 0);
            e.setComputePipelineState(&self.programs.clean);
            e.dispatchThreads_threadsPerThreadgroup(grid(&frame.color), group);
            e.setTexture_atIndex(Some(&self.exposure), 1);
            e.setTexture_atIndex(Some(&frame.title_exposure), 2);
            e.setBytes_length_atIndex(NonNull::from(&frame.exposure_line).cast(), 8, 1);
            e.setBuffer_offset_atIndex(Some(&frame.jitter_at.0), frame.jitter_at.1, 2);
            e.setBuffer_offset_atIndex(Some(&self.notes), 16 * slot, 3);
            let all = MTLSize {
                width: 32,
                height: 18,
                depth: 1,
            };
            e.setComputePipelineState(&self.programs.expose);
            e.dispatchThreads_threadsPerThreadgroup(all, all);
        }
        e.updateFence(fence);
        e.endEncoding();
        self.scaler.encode(cb, &self.temporal(frame, fence))?;
        let e = self.encoder(cb, 4 * slot + 2)?;
        e.waitForFence(fence);
        // SAFETY: as above.
        unsafe {
            e.setTexture_atIndex(Some(&self.picture), 0);
            e.setBuffer_offset_atIndex(Some(&frame.factors.0), frame.factors.1, 0);
            e.setComputePipelineState(&self.programs.pack);
            for (into, alpha) in &frame.into {
                e.setTexture_atIndex(Some(into), 1);
                e.setBytes_length_atIndex(NonNull::from(alpha).cast(), 4, 1);
                e.dispatchThreads_threadsPerThreadgroup(grid(into), group);
            }
            if let Some(locks) = &frame.locks {
                e.setTexture_atIndex(Some(locks), 0);
                e.setComputePipelineState(&self.programs.zero);
                e.dispatchThreads_threadsPerThreadgroup(grid(locks), group);
            }
        }
        e.updateFence(fence);
        e.endEncoding();
        Ok(())
    }

    /// An encoder whose start and end are samples `n` and `n + 1`. Both are taken: with an end or a start
    /// alone, and another compute encoder between the two, the GPU refused the work as out of memory.
    fn encoder(
        &self,
        cb: &Real,
        n: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, String> {
        let Some(samples) = &self.samples else {
            return cb.computeCommandEncoder().ok_or("no encoder".into());
        };
        let d = MTLComputePassDescriptor::computePassDescriptor();
        // SAFETY: index 0 of the attachment array always exists; both are inside the buffer.
        unsafe {
            let s = d.sampleBufferAttachments().objectAtIndexedSubscript(0);
            s.setSampleBuffer(Some(samples));
            s.setStartOfEncoderSampleIndex(n);
            s.setEndOfEncoderSampleIndex(n + 1);
        }
        cb.computeCommandEncoderWithDescriptor(&d)
            .ok_or("no encoder".into())
    }
}

/// A private texture of one level.
fn private(
    m: &Metal,
    format: MTLPixelFormat,
    [w, h]: [usize; 2],
    usage: MTLTextureUsage,
) -> Result<RawTexture, String> {
    // SAFETY: a plain 2D descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    m.dev
        .newTextureWithDescriptor(&td)
        .ok_or(format!("no {w}x{h} texture"))
}

impl Metal {
    /// Encodes the title's upscale into `cb` (no encoder open on it): by FSR 4, or by `title`, its
    /// own dispatch.
    pub(super) fn encode_title_upscale(
        &self,
        cb: &Real,
        upscale: &TitleUpscale<Metal>,
        order: Option<&Order<'_>>,
        title: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let begun = std::time::Instant::now();
        // The scaler keeps its history in the order it encodes, on one thread at a time: what an
        // A/B phase left with the encode thread goes first.
        if !rec::recorded(cb) {
            rec::drain(std::time::Duration::from_secs(10));
        }
        let mut state = self.title_upscale.borrow_mut();
        state.read_back(self);
        let asked = upscale.shown || upscale.both;
        let frame = asked.then(|| {
            let parts = upscale.parts.as_ref().map_err(|why| (*why).to_owned())?;
            Ok((parts, state.frame(self, parts)?))
        });
        state.going = false;
        let (parts, (mut frame, fence)) = match frame {
            Some(Ok(both)) => both,
            other => {
                if let Some(Err(why)) = other {
                    state.fell_back(why);
                }
                title()?;
                if let Some(order) = order {
                    order.barrier();
                }
                return Ok(());
            }
        };
        if upscale.both {
            title()?;
            if let Some(order) = order {
                order.barrier();
            }
        } else if let Some(samples) = self.samples.borrow_mut().as_mut() {
            samples.miss();
        }
        if upscale.shown {
            frame.into.push((parts.output.tex.clone(), 1.0));
        }
        if !upscale.both {
            frame.into.push((parts.history.tex.clone(), 0.0));
            frame.locks = parts.locks.as_ref().map(|locks| locks.tex.clone());
        }
        // The gate waits for the encoders before and opens the fence; the closing encoder waits for
        // it, and what follows waits for that.
        let gate = Encoding::new(cb.blitCommandEncoder().ok_or("no blit encoder")?);
        if let Some(order) = order {
            order.wait_blit(&gate);
        }
        gate.updateFence(&fence);
        gate.end();
        let slot = state.pictures as usize % SLOTS;
        state.pictures += 1;
        state.under_way[slot] = Some((rec::real(cb), parts.jitter));
        let made = state.made.as_ref().expect("a frame has it").clone();
        let ours = fence.clone();
        frame_time::count(Metric::Fsr4CpuUs, begun.elapsed().as_micros() as u64);
        rec::on_real(cb, move |cb| {
            let begun = std::time::Instant::now();
            // Checked before; the command buffer is not committed yet.
            if let Err(error) = made.encode(cb, &frame, slot, &ours) {
                tracing::error!(%error, "FSR 4: Metal refused a checked picture");
            }
            frame_time::count(Metric::Fsr4CpuUs, begun.elapsed().as_micros() as u64);
        });
        let close = Encoding::new(cb.blitCommandEncoder().ok_or("no blit encoder")?);
        close.waitForFence(&fence);
        if let Some(order) = order {
            order.wait_blit(&close);
            order.update_blit(&close);
            order.barrier();
        }
        close.end();
        state.going = true;
        if upscale.shown {
            frame_time::count(Metric::Fsr4, 1);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "title_upscale_tests.rs"]
pub(crate) mod tests;

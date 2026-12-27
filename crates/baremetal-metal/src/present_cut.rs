//! Hard cuts for frame interpolation at present (`BAREMETAL_PRESENT_INTERPOLATION`, #153): a
//! midpoint between two pictures of different scenes (the intro video, a cutscene's camera cut)
//! is both of them at once, a double image.
//!
//! Each real picture is shrunk on the GPU to a 32 by 18 grid of mean luminances (8 by 8 taps a
//! cell). The mean absolute difference of two grids is the metric: 0 for the same picture, a few
//! hundredths for a pan of 48 pixels at 1080p, tenths for another scene (`present_cut_tests`).
//! Above [`CUT`] the same command buffer copies the real picture over the generated one, by an
//! indirect draw that has no vertices when there is no cut, so the picture shown first is the real
//! one and the CPU never waits. The CPU reads the difference a frame later, counts the cut and
//! drops MetalFX's history for the next encode ([`crate::present_pair::PresentPair::cut`]).
//! Cost: two tiny dispatches and an empty draw a frame.
//!
//! The interpolation's other passes are here too: the copy of the title's motion MetalFX can take
//! ([`CutDetector::motion`]), and what stands still at the picture's lower edge ([`LowerEdge`]),
//! in part ported from WinMac (sahib453/WinMac), tools/metal/bridge/fg-settle-source.h.

use crate::frame_time::{Metric, count};
use crate::present_interp::when_done;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The grid: 16 by 9 like the pictures, cells of 60 pixels at 1080p.
const CELLS: [usize; 2] = [32, 18];

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant uint CW = 32, CH = 18, TAPS = 8;
kernel void cut_luma(texture2d<float, access::read> t [[texture(0)]],
                     device float *luma [[buffer(0)]],
                     uint2 cell [[thread_position_in_grid]]) {
    if (cell.x >= CW || cell.y >= CH) return;
    float2 size = float2(t.get_width(), t.get_height());
    float sum = 0.0;
    for (uint j = 0; j < TAPS; j++) {
        for (uint i = 0; i < TAPS; i++) {
            float2 p = (float2(cell) + (float2(i, j) + 0.5) / float(TAPS)) / float2(CW, CH) * size;
            float3 c = t.read(uint2(p)).rgb;
            sum += clamp(dot(c, float3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        }
    }
    luma[cell.y * CW + cell.x] = sum / float(TAPS * TAPS);
}
struct Args { uint vertex_count; uint instance_count; uint vertex_start; uint base_instance; };
kernel void cut_compare(device const float *now [[buffer(0)]],
                        device const float *before [[buffer(1)]],
                        device float *diff [[buffer(2)]],
                        device Args *args [[buffer(3)]],
                        constant float &threshold [[buffer(4)]],
                        uint id [[thread_position_in_grid]]) {
    if (id != 0) return;
    float sum = 0.0;
    for (uint i = 0; i < CW * CH; i++) sum += abs(now[i] - before[i]);
    float d = sum / float(CW * CH);
    *diff = d;
    *args = Args { d > threshold ? 3u : 0u, 1u, 0u, 0u };
}
kernel void written_motion(texture2d<float, access::read> from [[texture(0)]],
                           texture2d<float, access::write> to [[texture(1)]],
                           uint2 at [[thread_position_in_grid]]) {
    float2 v = from.read(at).xy;
    to.write(float4(any(v < -5000.0) ? float2(0.0) : v, 0.0, 0.0), at);
}
struct Out { float4 position [[position]]; float2 uv; };
vertex Out cut_vertex(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
fragment float4 cut_fragment(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge);
    return t.sample(s, in.uv);
}
// The mean around `uv`: 16 samples 5 pixels apart at 1080p, each between four pixels.
static float3 around(texture2d<float> t, float2 uv) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float3 sum = 0.0;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            sum += t.sample(s, uv + (float2(x, y) - 1.5) * 5.0 / float2(1920.0, 1080.0), level(0)).rgb;
    return sum / 16.0;
}
// Half the motion of what is at `uv`, from where it is in the newer picture: at its edge if it left.
static float2 half_way(texture2d<float> motion, float2 uv) {
    constexpr sampler texel(filter::nearest, address::clamp_to_edge);
    float2 size = float2(motion.get_width(), motion.get_height()), back = 0.0;
    for (int i = 0; i < 3; i++) back = motion.sample(texel, uv - back, level(0)).xy / size / 2.0;
    return back;
}
fragment float4 edge_fragment(Out in [[stage_in]],
                              texture2d<float> older [[texture(0)]],
                              texture2d<float> newer [[texture(1)]],
                              texture2d<float> motion [[texture(2)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 back = half_way(motion, in.uv);
    if (in.uv.y - back.y <= 1.0) {
        discard_fragment();
        return 0.0;
    }
    float3 a = around(older, in.uv), b = around(newer, in.uv);
    float3 moved = around(older, in.uv + back), after = around(newer, in.uv + back);
    float3 outside = max(min(a, b) - moved, moved - max(a, b)), gone = abs(moved - after);
    float kept = saturate((max3(outside.r, outside.g, outside.b) - max3(gone.r, gone.g, gone.b)) * 255.0 / 16.0 - 0.25);
    if (kept == 0.0) discard_fragment();
    return float4((older.sample(s, in.uv, level(0)).rgb + newer.sample(s, in.uv, level(0)).rgb) / 2.0, kept);
}
// As `around`, with 4 samples.
static float3 near(texture2d<float> t, float2 uv) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float3 sum = 0.0;
    for (int i = 0; i < 4; i++)
        sum += t.sample(s, uv + (float2(i & 1, i >> 1) - 0.5) * 9.0 / float2(1920.0, 1080.0), level(0)).rgb;
    return sum / 4.0;
}
// The light that stays at `uv`, the darker of the two pictures, so that no line passing by counts;
// `w` is how alike they are.
static float4 light(texture2d<float> older, texture2d<float> newer, float2 uv) {
    float3 a = near(older, uv) + 0.01, b = near(newer, uv) + 0.01;
    float la = dot(a, float3(1.0)), lb = dot(b, float3(1.0));
    return float4(la < lb ? a : b, 1.0 - smoothstep(0.25, 0.6, abs(log(la / lb))));
}
fragment float4 road_fragment(Out in [[stage_in]],
                              texture2d<float> older [[texture(0)]],
                              texture2d<float> newer [[texture(1)]],
                              texture2d<float> motion [[texture(2)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    // What moves by more than half the picture in a frame is not followed; the own car is in the lower half.
    if (all(abs(in.uv - 0.5) < 0.25) && in.uv.y < 0.5) {
        discard_fragment();
        return 0.0;
    }
    // Half the motion as in `half_way`, but of the point where the way of what is here leaves the newer
    // picture: a line on the road goes on without a bend.
    constexpr sampler texel(filter::nearest, address::clamp_to_edge);
    float2 size = float2(motion.get_width(), motion.get_height()), back = 0.0;
    for (int i = 0; i < 4; i++) {
        float2 inside = select(1.0 - in.uv, in.uv, back > 0.0) / max(abs(back), 1e-6);
        back = motion.sample(texel, in.uv - back * min3(1.0, inside.x, inside.y), level(0)).xy / size / 2.0;
    }
    // Fades in over the last rows and columns that the newer picture still has.
    float2 out = abs(in.uv - back - 0.5) - 0.5;
    float gone = smoothstep(-0.04, 0.0, max(out.x, out.y));
    // Whether the own car, which stands still, is where this came from: then the older picture does not have it.
    float2 now = back * size * 2.0, was = motion.sample(texel, in.uv + back, level(0)).xy;
    bool hidden = length(now) > 4.0 && length(was) < length(now) / 8.0;
    if (all(back == 0.0) || (gone == 0.0 && !hidden)) {
        discard_fragment();
        return 0.0;
    }
    bool left = max(out.x, out.y) > 0.0;
    float2 from = hidden && !left ? in.uv - back : in.uv + back;
    float3 stay = (older.sample(s, in.uv, level(0)).rgb + newer.sample(s, in.uv, level(0)).rgb) / 2.0;
    if (hidden && left) return float4(stay, 1.0);
    float3 road = (hidden ? newer : older).sample(s, from, level(0)).rgb;
    float4 here = light(older, newer, in.uv), there = light(older, newer, from);
    // Only the own car's shadow stays, and nothing of it is at the sides.
    float keep = hidden ? 1.0 : out.y > out.x ? here.w : 0.0;
    float other = abs(log(dot(here.rgb, float3(1.0)) / dot(there.rgb, float3(1.0))));
    return float4(mix(road, stay, keep * smoothstep(0.15, 0.45, other)), hidden ? 1.0 : gone);
}
"#;

/// Whether an A/B phase turned [`LowerEdge`] off, without and with `road`. It cannot turn it on: on
/// is what the run was started with.
static EDGE_OFF: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];

pub fn set_lower_edge(on: Option<bool>) {
    EDGE_OFF[0].store(on == Some(false), Relaxed);
}

pub fn set_road_edge(on: Option<bool>) {
    EDGE_OFF[1].store(on == Some(false), Relaxed);
}

/// Whether [`LowerEdge`] is drawn now, and if so its `road`.
pub(crate) fn lower_edge() -> Option<bool> {
    use baremetal_core::switches::{PRESENT_LOWER_EDGE, PRESENT_ROAD_EDGE};
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    let on = ON.get_or_init(|| [PRESENT_LOWER_EDGE.on(), PRESENT_ROAD_EDGE.on()]);
    let now = |road: bool| on[road as usize] && !EDGE_OFF[road as usize].load(Relaxed);
    [true, false].into_iter().find(|&road| now(road))
}

/// What stands still on the screen stays in its place along the generated picture's lower edge.
///
/// Where the road has left the newer picture, MetalFX takes the older one, moved by the title's
/// motion. The road goes that way, but not the own car's shadow on it: its edge shows a second
/// time, below a seam, in a strip half as high as the road moves in a frame.
///
/// The shader looks at that strip alone. Where the moved picture is neither like the older nor like
/// the newer one there, nor between them, though what it brings is still in its old place in the
/// newer one, it fades in the mean of the two real pictures. A line on the road is gone from its
/// old place and stays as MetalFX has it.
///
/// With `road` the whole strip is drawn anew. Above it MetalFX has the newer picture, moved by the
/// motion of the road that comes to stand there; in it the older one, moved by the motion of the
/// road that is there in the newer one, which is slower: the farther the road goes in a frame, the
/// larger the jump between them, over the whole width (some 28 pixels at 2 m a frame,
/// `a_fast_road_at_the_lower_edge`). So the shader takes the motion from the same road above and in
/// the strip, and where the light that stays is another than where the road was, the mean of the two
/// real pictures. How it knows that light is ported from WinMac.
///
/// The same jump stands at the left and right edge, there without the light, which is the own car's
/// shadow. And where the own car hid the road in the older picture, MetalFX takes single pixels of
/// its paint for the road that came out behind it: there the shader takes the newer picture, and
/// where neither has the road, the mean of the two.
pub(crate) struct LowerEdge<'a> {
    pub(crate) older: &'a ProtocolObject<dyn MTLTexture>,
    /// The title's motion as [`CutDetector::motion`] leaves it.
    pub(crate) motion: &'a ProtocolObject<dyn MTLTexture>,
    /// Which of the two counts of changed pixels is this frame's.
    pub(crate) slot: usize,
    /// Draw the whole strip anew, those at the sides and what came out behind the own car.
    pub(crate) road: bool,
}

/// The pixels [`LowerEdge`] changed at slot `slot` of `kept`, once its command buffer is done.
fn changed(kept: &Buffer, slot: usize) -> u64 {
    // SAFETY: a shared buffer of two counts, the slot's written by the completed pass.
    unsafe { kept.contents().cast::<u64>().add(slot).read() }
}

type Draw = (MTLPixelFormat, Retained<ProtocolObject<dyn MTLRenderPipelineState>>);

/// The GPU side of the cut detection of one surface.
pub(crate) struct CutDetector {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    luma_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    compare_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    motion_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The hold's copy, made for the output's format.
    copy: Option<Draw>,
    /// [`LowerEdge`]'s draw, made for the output's format.
    edge: Option<Draw>,
    /// The same with [`LowerEdge::road`].
    road: Option<Draw>,
    /// The pixels it changed at the frame of each slot, eight bytes each.
    kept: Buffer,
    /// The grid of each picture slot (the interpolator's two pictures).
    luma: [Buffer; 2],
    /// The difference found at the frame of each slot, read by the CPU a frame later.
    diff: [Buffer; 2],
    /// The indirect draw of the hold: three vertices at a cut, none otherwise.
    args: Buffer,
}

impl CutDetector {
    pub(crate) fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let library = dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let compute = |name: &str| {
            let f = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("no {name}"))?;
            dev.newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| e.localizedDescription().to_string())
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let buffer = |len: usize| {
            dev.newBufferWithLength_options(len, shared)
                .ok_or("no cut buffer")
        };
        let grid = CELLS[0] * CELLS[1] * 4;
        Ok(Self {
            luma_pipe: compute("cut_luma")?,
            compare_pipe: compute("cut_compare")?,
            motion_pipe: compute("written_motion")?,
            library,
            copy: None,
            edge: None,
            road: None,
            kept: buffer(16)?,
            luma: [buffer(grid)?, buffer(grid)?],
            diff: [buffer(4)?, buffer(4)?],
            args: buffer(16)?,
        })
    }

    /// Encodes the grid of `picture` into slot `slot` (0 or 1).
    pub(crate) fn luma(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        picture: &ProtocolObject<dyn MTLTexture>,
        slot: usize,
    ) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.luma_pipe);
        // SAFETY: the kernel's texture 0 and buffer 0 (a grid of floats).
        unsafe {
            e.setTexture_atIndex(Some(picture), 0);
            e.setBuffer_offset_atIndex(Some(&self.luma[slot]), 0, 0);
        }
        let size = |w, h| MTLSize {
            width: w,
            height: h,
            depth: 1,
        };
        e.dispatchThreads_threadsPerThreadgroup(size(CELLS[0], CELLS[1]), size(32, 1));
        e.endEncoding();
        Some(())
    }

    /// Encodes the difference of slot `slot`'s grid from the other one's, and the hold's draw.
    pub(crate) fn compare(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, slot: usize) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.compare_pipe);
        let threshold = crate::present_pair::CUT;
        // SAFETY: the kernel's buffers 0 to 3 and its constant threshold (4 bytes).
        unsafe {
            e.setBuffer_offset_atIndex(Some(&self.luma[slot]), 0, 0);
            e.setBuffer_offset_atIndex(Some(&self.luma[slot ^ 1]), 0, 1);
            e.setBuffer_offset_atIndex(Some(&self.diff[slot]), 0, 2);
            e.setBuffer_offset_atIndex(Some(&self.args), 0, 3);
            e.setBytes_length_atIndex(NonNull::from(&threshold).cast(), 4, 4);
        }
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        e.dispatchThreads_threadsPerThreadgroup(one, one);
        e.endEncoding();
        Some(())
    }

    /// Encodes the copy of the title's `motion` to `to`, of the same size, with none where the title
    /// wrote none: -10000 in the black bars of a cut scene, and MetalFX draws parts of the picture
    /// there (`metalfx_interpolate_tests`).
    pub(crate) fn motion(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        motion: &ProtocolObject<dyn MTLTexture>,
        to: &ProtocolObject<dyn MTLTexture>,
    ) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.motion_pipe);
        // SAFETY: the kernel's textures 0 and 1.
        unsafe {
            e.setTexture_atIndex(Some(motion), 0);
            e.setTexture_atIndex(Some(to), 1);
        }
        let size = |width, height| MTLSize { width, height, depth: 1 };
        e.dispatchThreads_threadsPerThreadgroup(size(to.width(), to.height()), size(16, 16));
        e.endEncoding();
        Some(())
    }

    /// Encodes [`LowerEdge`], if there is one, and then the copy of `picture` over `output` (a render
    /// target of the same size) that draws only when the last [`Self::compare`] found a cut.
    pub(crate) fn hold(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        picture: &ProtocolObject<dyn MTLTexture>,
        output: &ProtocolObject<dyn MTLTexture>,
        edge: Option<LowerEdge<'_>>,
    ) -> Result<(), String> {
        let format = output.pixelFormat();
        if self.copy.as_ref().is_none_or(|(f, _)| *f != format) {
            self.copy = Some((format, self.pipeline(&cb.device(), format, "cut_fragment", false)?));
        }
        if let Some(LowerEdge { road, .. }) = edge {
            let (made, name) = if road { (&self.road, "road_fragment") } else { (&self.edge, "edge_fragment") };
            if made.as_ref().is_none_or(|(f, _)| *f != format) {
                let made = Some((format, self.pipeline(&cb.device(), format, name, true)?));
                *(if road { &mut self.road } else { &mut self.edge }) = made;
            }
        }
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(output));
        a.setLoadAction(MTLLoadAction::Load);
        a.setStoreAction(MTLStoreAction::Store);
        if edge.is_some() {
            pass.setVisibilityResultBuffer(Some(&self.kept));
        }
        let e = cb
            .renderCommandEncoderWithDescriptor(&pass)
            .ok_or("no render encoder")?;
        if let Some(edge) = edge
            && let Some((_, pipe)) = if edge.road { &self.road } else { &self.edge }
        {
            let (width, height) = (output.width(), output.height());
            let below = |y| MTLScissorRect { x: 0, y, width, height: height - y };
            e.setRenderPipelineState(pipe);
            // What moves by more than half the picture's height in a frame is not followed.
            e.setScissorRect(below(if edge.road { 0 } else { height * 3 / 4 }));
            e.setVisibilityResultMode_offset(MTLVisibilityResultMode::Counting, edge.slot * 8);
            // SAFETY: the fragment's textures 0 to 2; the three vertices are made in the shader.
            unsafe {
                e.setFragmentTexture_atIndex(Some(edge.older), 0);
                e.setFragmentTexture_atIndex(Some(picture), 1);
                e.setFragmentTexture_atIndex(Some(edge.motion), 2);
                e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            e.setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, 0);
            e.setScissorRect(below(0));
            let kept = self.kept.clone();
            let metric = if edge.road { Metric::InterpRoadPx } else { Metric::InterpEdgePx };
            when_done(cb, move |_, _| count(metric, changed(&kept, edge.slot)));
        }
        let Some((_, pipe)) = &self.copy else {
            unreachable!("made above")
        };
        e.setRenderPipelineState(pipe);
        // SAFETY: the fragment's texture 0; the args buffer holds one draw's four counts.
        unsafe {
            e.setFragmentTexture_atIndex(Some(picture), 0);
            e.drawPrimitives_indirectBuffer_indirectBufferOffset(
                MTLPrimitiveType::Triangle,
                &self.args,
                0,
            );
        }
        e.endEncoding();
        Ok(())
    }

    /// A draw over the whole output with `fragment`, over what is there by its alpha if `blend`.
    fn pipeline(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
        format: MTLPixelFormat,
        fragment: &str,
        blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let d = MTLRenderPipelineDescriptor::new();
        let f = |n: &str| self.library.newFunctionWithName(&NSString::from_str(n));
        d.setVertexFunction(f("cut_vertex").as_deref());
        d.setFragmentFunction(f(fragment).as_deref());
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
        a.setPixelFormat(format);
        if blend {
            a.setBlendingEnabled(true);
            a.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
            a.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            a.setWriteMask(MTLColorWriteMask::Red | MTLColorWriteMask::Green | MTLColorWriteMask::Blue);
        }
        dev.newRenderPipelineStateWithDescriptor_error(&d)
            .map_err(|e| e.localizedDescription().to_string())
    }

    /// The difference found at slot `slot`'s last compare; read once its command buffer is done.
    pub(crate) fn diff(&self, slot: usize) -> f32 {
        // SAFETY: a shared buffer of one float the completed compare wrote.
        unsafe { self.diff[slot].contents().cast::<f32>().read() }
    }
}

#[cfg(test)]
#[path = "present_cut_tests.rs"]
mod tests;

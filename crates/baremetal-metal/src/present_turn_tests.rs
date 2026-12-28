//! The made pictures of a fast turn and of a fast drive, in a made-up street (no title data): the camera goes round a
//! man or follows a car, who stay in the middle of the picture. The real pictures are maps: a colour says where the thing
//! seen there is to be in the made picture, so that each of its pixels says by how many it is wrong.

use super::*;
use crate::metal::Metal;
use crate::metalfx_interpolate::tests::{Queue, Tex, all_usage, from_half, gpu, texture};

const STREET: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant float2 VIEW = float2(0.829, 0.466);
// How far the camera has turned, or gone with the car, in the picture drawn, in the older and the newer real one; the
// time of the made one; what is drawn: 0 a map, 1 the depth, 2 the motion, 3 all grey with the car's shadow; where the
// camera goes: 0 round the man, 1 ahead, 2 to the right, 3 ahead and round the car.
struct View { float now, older, newer, at; uint what, way; };
struct Hit { float z; bool man; };
static float some(uint n) {
    n = (n ^ 61u) ^ (n >> 16); n *= 9u; n ^= n >> 4; n *= 0x27d4eb2du; n ^= n >> 15;
    return float(n) / 4294967295.0;
}
static float3x3 axes(float h) { return float3x3(float3(cos(h), 0, -sin(h)), float3(0, 1, 0), float3(sin(h), 0, cos(h))); }
static float2 car(float h, uint way) { return h * float2(way == 2, way == 1 || way == 3); }
static float3x3 look(float h, uint way) { return axes(way == 0 ? h : way == 3 ? h / 15.0 : 0.0); }
static float3 eye(float h, uint way) {
    float2 c = car(h, way);
    return float3(c.x, way != 0 ? 2.5 : 1.7, c.y) - (way != 0 ? 8.0 : 3.4) * look(h, way)[2];
}
static float2 seen(float3 p, float h, uint way) {
    float3 c = (p - eye(h, way)) * look(h, way);
    return float2(c.x, -c.y) / max(c.z, 0.05) / VIEW / 2.0 + 0.5;
}
static void ball(thread Hit &hit, float3 o, float3 d, float3 c, float r) {
    float3 to = c - o;
    float a = dot(d, d), b = dot(to, d), e = b * b - a * (dot(to, to) - r * r);
    if (e > 0.0) { float z = (b - sqrt(e)) / a; if (z > 0.1 && z < hit.z) hit = Hit { z, false }; }
}
static void post(thread Hit &hit, float3 o, float3 d, float2 c, float r, float top, bool man) {
    float2 to = c - o.xz;
    float a = dot(d.xz, d.xz), b = dot(to, d.xz), e = b * b - a * (dot(to, to) - r * r);
    if (e > 0.0) {
        float z = (b - sqrt(e)) / a, y = o.y + d.y * z;
        if (z > 0.1 && z < hit.z && y > 0.0 && y < top) hit = Hit { z, man };
    }
}
static void box(thread Hit &hit, float3 o, float3 d, float3 c, float3 half_size) {
    float3 a = (c - half_size - o) / d, b = (c + half_size - o) / d, lo = min(a, b), hi = max(a, b);
    float z = max3(lo.x, lo.y, lo.z), end = min3(hi.x, hi.y, hi.z);
    if (z < end && z > 0.1 && z < hit.z) hit = Hit { z, false };
}
kernel void street(texture2d<float, access::write> to [[texture(0)]],
                   constant View &v [[buffer(0)]],
                   uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(to.get_width(), to.get_height()), uv = (float2(at) + 0.5) / size;
    float3 o = eye(v.now, v.way), d = look(v.now, v.way) * float3((uv * 2.0 - 1.0) * float2(1, -1) * VIEW, 1.0);
    Hit hit = { 1e5, false };
    if (d.y < 0.0) hit.z = min(hit.z, -o.y / d.y);
    for (uint i = 0; i < 16; i++) {
        float round = (float(i) + 0.6 * some(i)) / 16.0 * 6.2832, far = 28.0 + 30.0 * some(i + 100);
        box(hit, o, d, float3(sin(round) * far, 6.0, cos(round) * far), float3(4.0 + 3.0 * some(i + 200), 6.0, 4.0));
    }
    for (uint i = 0; i < 6; i++) {
        float round = (float(i) + 0.3) / 6.0 * 6.2832, far = 6.0 + 4.0 * some(i + 300);
        box(hit, o, d, float3(sin(round) * far, 0.7, cos(round) * far), float3(1.0, 0.7, 2.2));
    }
    for (uint i = 0; i < 24; i++) {
        float round = (float(i) + 0.7 * some(i + 400)) / 24.0 * 6.2832, far = 5.0 + 9.0 * some(i + 500);
        post(hit, o, d, far * float2(sin(round), cos(round)), 0.03 + 0.05 * some(i + 600), 2.5 + 3.0 * some(i + 700), false);
    }
    for (uint i = 0; i < 9; i++) {
        float round = (float(i) + 0.5) / 9.0 * 6.2832, far = 9.0 + 6.0 * some(i + 800);
        float3 crown = float3(sin(round) * far, 4.2, cos(round) * far);
        post(hit, o, d, crown.xz, 0.15, 4.0, false);
        for (uint k = 0; k < 40; k++) {
            uint n = 1000 + i * 200 + k * 3;
            ball(hit, o, d, crown + (float3(some(n), some(n + 1), some(n + 2)) - 0.5) * float3(4.0, 3.0, 4.0), 0.22);
        }
    }
    float2 middle = car(v.now, v.way);
    post(hit, o, d, middle, v.way != 0 ? 1.0 : 0.28, v.way != 0 ? 1.2 : 1.85, true);
    float3 p = o + d * hit.z;
    float2 there = hit.man ? uv : seen(p, v.what == 2 ? v.older : mix(v.older, v.newer, v.at), v.way);
    if (v.what == 1) to.write(float4(0.1 / hit.z), at);
    else if (v.what == 2) to.write(float4((there - uv) * size, 0, 0), at);
    else if (v.what == 3) to.write(hit.man ? 0.3 : p.y < 0.01 && all(abs(p.xz - middle - float2(0.6, -1.0)) < 2.0) ? 0.2 : 0.6, at);
    // Almost all blue, or the two would be made equally light by the places they hold.
    else to.write(float4(there - 0.5, 6e4, 1), at);
}
"#;

/// The size of the real and the made pictures, and of the title's motion.
const OUT: [usize; 2] = [1920, 1080];
const IN: [usize; 2] = [960, 540];

#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    now: f32,
    older: f32,
    newer: f32,
    at: f32,
    what: u32,
    way: u32,
}

struct Street<'a> {
    m: &'a Metal,
    q: &'a Queue,
    pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Street<'_> {
    fn draw(&self, format: MTLPixelFormat, size: [usize; 2], view: View) -> Tex {
        let to = texture(self.m, format, size, all_usage(), MTLStorageMode::Private);
        let cb = self.q.commandBuffer().unwrap();
        let e = cb.computeCommandEncoder().unwrap();
        e.setComputePipelineState(&self.pipe);
        let grid = |width, height| MTLSize {
            width,
            height,
            depth: 1,
        };
        // SAFETY: the kernel's texture and its constant.
        unsafe {
            e.setTexture_atIndex(Some(&to), 0);
            e.setBytes_length_atIndex(NonNull::from(&view).cast(), size_of::<View>(), 0);
        }
        e.dispatchThreads_threadsPerThreadgroup(grid(size[0], size[1]), grid(16, 16));
        e.endEncoding();
        done(&cb);
        to
    }
}

fn done(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
}

/// The picture at `at`, when the camera went on by `steps[0]` a picture up to the older real one and by `steps[1]` from
/// there to the newer, on its `way`; the real ones are drawn as `what` says.
fn made(
    street: &Street,
    det: &mut CutDetector,
    [what, way]: [u32; 2],
    steps: [f32; 2],
    at: f32,
) -> Tex {
    let look = [
        0.0,
        -steps[1],
        -steps[1] - steps[0],
        -steps[1] - 2.0 * steps[0],
    ];
    let real = |now: f32| {
        street.draw(
            MTLPixelFormat::RGBA16Float,
            OUT,
            View {
                now,
                older: look[1],
                newer: 0.0,
                at,
                what,
                way,
            },
        )
    };
    let halves = |size| {
        texture(
            street.m,
            MTLPixelFormat::RGBA16Float,
            size,
            all_usage(),
            MTLStorageMode::Private,
        )
    };
    let (older, newer, to) = (real(look[1]), real(0.0), halves(OUT));
    let inputs = [0, 1, 2].map(|n| {
        let view = |what| View {
            now: look[n],
            older: look[n + 1],
            newer: look[n],
            at,
            what,
            way,
        };
        [
            street.draw(MTLPixelFormat::RG16Float, IN, view(2)),
            street.draw(MTLPixelFormat::R32Float, IN, view(1)),
        ]
    });
    let (near, far) = (
        [(); 3].map(|_| halves(IN)),
        [(); 2].map(|_| halves(IN.map(|n| n.div_ceil(FAR)))),
    );
    let cb = street.q.commandBuffer().unwrap();
    for ([motion, depth], near) in inputs.iter().zip(&near) {
        det.near_motion(&cb, [motion, depth, near]).unwrap();
    }
    for n in 0..2 {
        det.far_motion(&cb, [&near[n], &near[n + 1], &older, &newer], &far[n])
            .unwrap();
    }
    det.between(
        &cb,
        [&older, &newer, &near[0], &near[1], &far[0], &far[1]],
        &to,
        [at, 1.0],
    )
    .unwrap();
    done(&cb);
    to
}

fn pixels(street: &Street, of: &Tex) -> Vec<[f32; 2]> {
    let bytes = OUT[0] * OUT[1] * 8;
    let read = street
        .m
        .dev
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = street.q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: the buffer holds every row of the texture.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            of, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: OUT[0], height: OUT[1], depth: 1 }, &read, 0, OUT[0] * 8, bytes,
        );
    }
    blit.endEncoding();
    done(&cb);
    // SAFETY: a completed shared buffer of that many halves.
    let px = unsafe {
        std::slice::from_raw_parts(read.contents().as_ptr().cast::<[u16; 4]>(), OUT[0] * OUT[1])
    };
    px.iter()
        .map(|p| [from_half(p[0]), from_half(p[1])])
        .collect()
}

/// Of a map a third and two thirds of the way, the pixels that show what belongs more than 32 away, in percent.
fn misplaced(street: &Street, det: &mut CutDetector, way: u32, steps: [f32; 2]) -> [f64; 2] {
    [1.0 / 3.0, 2.0 / 3.0].map(|at| {
        let px = pixels(street, &made(street, det, [0, way], steps, at));
        let off = |v: f32, n: usize, size: usize| (v + 0.5) * size as f32 - n as f32 - 0.5;
        let far = px.iter().enumerate().filter(|(i, p)| {
            off(p[0], i % OUT[0], OUT[0]).hypot(off(p[1], i / OUT[0], OUT[1])) > 32.0
        });
        far.count() as f64 * 100.0 / px.len() as f64
    })
}

fn street(run: impl FnOnce(&Street, &mut CutDetector)) {
    let Some((m, q)) = gpu() else { return };
    let library = m
        .dev
        .newLibraryWithSource_options_error(&NSString::from_str(STREET), None)
        .unwrap_or_else(|e| panic!("{e}"));
    let f = library
        .newFunctionWithName(&NSString::from_str("street"))
        .unwrap();
    let pipe = m.dev.newComputePipelineStateWithFunction_error(&f).unwrap();
    run(
        &Street { m: &m, q: &q, pipe },
        &mut CutDetector::new(&m.dev).unwrap(),
    );
}

/// A turn sets in: a third and two thirds of the way everything is about where it is to be. When the way was sought
/// from each pixel in a few steps, 20 and 10 percent were not, and areas ended at a line.
#[test]
fn a_fast_turn() {
    street(|street, det| {
        let wrong = misplaced(street, det, 0, [0.05, 0.2]);
        eprintln!("turn, more than 32 pixels off: {wrong:.2?} %");
        assert!(wrong.iter().all(|w| *w < 5.0), "{wrong:.2?}");
    });
}

/// The camera goes with a car by three metres a picture, behind it, beside it and round it: the road comes on faster and
/// faster, and the car's shadow stands, though the road under it has the road's motion. Behind it, by the same way for
/// near and far and without the shadow's rule, 18 percent were misplaced a third of the way. Beside it and round it the
/// shadow is not followed: those are only told.
#[test]
fn a_fast_drive() {
    street(|street, det| {
        for way in [1, 2, 3] {
            let wrong = misplaced(street, det, way, [3.0, 3.0]);
            let view = View {
                now: -1.5,
                older: 0.0,
                newer: 0.0,
                at: 0.0,
                what: 3,
                way,
            };
            let real = pixels(street, &street.draw(MTLPixelFormat::RGBA16Float, OUT, view));
            let grey = pixels(street, &made(street, det, [3, way], [3.0, 3.0], 0.5));
            let light = real
                .iter()
                .zip(&grey)
                .filter(|(a, b)| (a[0] - b[0]).abs() > 0.1)
                .count() as f64
                * 100.0
                / real.len() as f64;
            eprintln!(
                "drive {way}, more than 32 pixels off: {wrong:.2?} %, in another light: {light:.2} %"
            );
            assert!(
                way != 1 || wrong[0] < 10.0 && wrong[1] < 16.0 && light < 0.9,
                "{wrong:.2?}, {light:.2}"
            );
        }
    });
}

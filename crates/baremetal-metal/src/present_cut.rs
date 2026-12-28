//! Hard cuts for frame interpolation at present (`BAREMETAL_PRESENT_INTERPOLATION`, #153): a
//! midpoint between two pictures of different scenes (the intro video, a cutscene's camera cut)
//! is both of them at once, a double image.
//!
//! Each real picture is shrunk on the GPU to a 32 by 18 grid of mean luminances (8 by 8 taps a
//! cell). The mean absolute difference of two grids is the metric: 0 for the same picture, a few
//! hundredths for a pan of 48 pixels at 1080p, tenths for another scene (`present_cut_tests`). With
//! the title's motion it is taken along that ([`CutDetector::along`]): a fast turn is no cut.
//! Above [`CUT`] the same command buffer copies the real picture over the generated one, by an
//! indirect draw that has no vertices when there is no cut, so the picture shown first is the real
//! one and the CPU never waits. The CPU reads the difference a frame later, counts the cut and
//! drops MetalFX's history for the next encode ([`crate::present_pair::PresentPair::cut`]).
//! Cost: three tiny dispatches and an empty draw a frame.
//!
//! The interpolation's other passes are here too: the copy of the title's motion MetalFX can take
//! ([`CutDetector::motion`]), and what stands still at the picture's lower edge ([`LowerEdge`]),
//! in part ported from WinMac (sahib453/WinMac), tools/metal/bridge/fg-settle-source.h.

use crate::frame_time::{Metric, count};
use crate::present_interp::when_done;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The grid: 16 by 9 like the pictures, cells of 60 pixels at 1080p.
const CELLS: [usize; 2] = [32, 18];

/// How much smaller than the title's motion [`CutDetector::far_motion`]'s is.
pub(crate) const FAR: usize = 32;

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
static float light_at(texture2d<float, access::read> t, float2 uv) {
    float3 c = t.read(uint2(uv * float2(t.get_width(), t.get_height()))).rgb;
    return clamp(dot(c, float3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
}
// With the title's motion: the older picture's grid as far from the newer's as the two differ along it. A cell shows the
// same or it does not, and a fifth of them is a cut: in a turn some do not, by what is uncovered and by the exposure.
kernel void cut_along(texture2d<float, access::read> newer [[texture(0)]],
                      texture2d<float, access::read> older [[texture(1)]],
                      texture2d<float, access::read> motion [[texture(2)]],
                      device const float *now [[buffer(0)]],
                      device float *before [[buffer(1)]],
                      uint2 cell [[thread_position_in_grid]]) {
    if (cell.x >= CW || cell.y >= CH) return;
    float2 size = float2(motion.get_width(), motion.get_height());
    float sum = 0.0;
    for (uint j = 0; j < TAPS; j++) {
        for (uint i = 0; i < TAPS; i++) {
            float2 p = (float2(cell) + (float2(i, j) + 0.5) / float(TAPS)) / float2(CW, CH);
            float2 v = motion.read(uint2(p * size)).xy / size, q = p + v;
            if (any(abs(v) > 1.0)) sum += 1.0; // No turn goes so far.
            else if (all(q >= 0.0) && all(q < 1.0)) sum += light_at(newer, p) - light_at(older, q);
        }
    }
    uint n = cell.y * CW + cell.x;
    before[n] = now[n] + (abs(sum) > 0.15 * float(TAPS * TAPS) ? 0.5 : 0.0);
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
// The title's motion and depth as they are in the picture halfway to the older one.
kernel void halfway_inputs(texture2d<float> motion [[texture(0)]],
                           texture2d<float> depth [[texture(1)]],
                           texture2d<float, access::write> to_motion [[texture(2)]],
                           texture2d<float, access::write> to_depth [[texture(3)]],
                           uint2 at [[thread_position_in_grid]]) {
    constexpr sampler texel(filter::nearest, address::clamp_to_edge);
    float2 size = float2(motion.get_width(), motion.get_height()), uv = (float2(at) + 0.5) / size;
    float2 back = half_way(motion, uv);
    to_motion.write(float4(back * 2.0 * size, 0.0, 0.0), at);
    to_depth.write(float4(depth.sample(texel, uv - back, level(0)).r), at);
}
// The picture `t` moved on by a part of the title's motion: `way.x` of it lies between where it is to be and
// the newer real picture, `way.y` between there and where `t` is.
fragment float4 moved_fragment(Out in [[stage_in]],
                               texture2d<float> t [[texture(0)]],
                               texture2d<float> motion [[texture(1)]],
                               constant float2 &way [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    constexpr sampler texel(filter::nearest, address::clamp_to_edge);
    float2 size = float2(motion.get_width(), motion.get_height()), v = 0.0;
    for (int i = 0; i < 3; i++) v = motion.sample(texel, in.uv - v * way.x, level(0)).xy / size;
    return t.sample(s, in.uv + v * way.y, level(0));
}
// Where the camera looks: about there is what is farthest off.
constant float2 HORIZON = float2(0.5, 0.4);
// At each texel the motion of the nearest thing within two texels, and in `z` how near it is, so that a rim of hair or
// leaves, where the title has the motion of both by turns, goes as one.
kernel void near_motion(texture2d<float> motion [[texture(0)]],
                        texture2d<float> depth [[texture(1)]],
                        texture2d<float, access::write> to [[texture(2)]],
                        uint2 at [[thread_position_in_grid]]) {
    constexpr sampler texel(coord::pixel, filter::nearest, address::clamp_to_edge);
    float2 here = float2(at) + 0.5, best = here, behind = here;
    float most = -1.0, least = 2.0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++) {
            float2 p = here + float2(x, y);
            float d = depth.sample(texel, p, level(0)).r;
            if (d > most) { most = d; best = p; }
            if (d < least) { least = d; behind = p; }
        }
    float2 v = motion.sample(texel, best, level(0)).xy, away = motion.sample(texel, behind, level(0)).xy;
    // The title mixes a quarter of the motion behind into that of single hairs and of fuzz: they go with what is as
    // near beside them, or each would be a dot in a wrong place.
    if (least < 0.9 * most && length(away - v) > 4.0) {
        for (int y = -2; y <= 2; y++)
            for (int x = -2; x <= 2; x++) {
                float2 p = here + float2(x, y) * 3.0;
                if (depth.sample(texel, p, level(0)).r < 0.95 * most) continue;
                float2 m = motion.sample(texel, p, level(0)).xy;
                if (length(mix(m, away, 0.25) - v) < 1.0 + 0.02 * length(away - m)) v = m;
            }
    }
    to.write(float4(v, most, 0.0), at);
}
// Whether two depths are one thing's: 0 where one is less than half the other, 1 from 0.7 on.
static float alike(float a, float b) {
    return smoothstep(0.5, 0.7, (min(a, b) + 0.0003) / (max(a, b) + 0.0003));
}
// The motion of what is far off around each place, over some 100 texels, in `z` how much lighter the older picture is
// there than the newer: the exposure changes in a turn; and in `w` how far the camera went ahead, as what it adds to
// one over the depth of whatever stands: one number for the whole picture, cheaper here than by a pass of its own.
kernel void far_motion(texture2d<float> near [[texture(0)]],
                       texture2d<float> near_before [[texture(1)]],
                       texture2d<float> older [[texture(2)]],
                       texture2d<float> newer [[texture(3)]],
                       texture2d<float, access::write> to [[texture(4)]],
                       uint2 at [[thread_position_in_grid]]) {
    constexpr sampler texel(filter::nearest, address::clamp_to_edge);
    float2 size = float2(to.get_width(), to.get_height()), texels = float2(near.get_width(), near.get_height()), light = 0.1, ahead = float2(0.0, 1e-6);
    float3 sum = 0.0;
    for (int y = -8; y <= 8; y++)
        for (int x = -8; x <= 8; x++) {
            float2 p = (float2(at) + 0.5 + float2(x, y) / 2.0) / size;
            float3 m = near.sample(texel, p, level(0)).xyz;
            float close = exp(-float(x * x + y * y) / 32.0), far = 0.01 / (m.z + 0.001);
            sum += float3(m.xy, 1.0) * far * far * far * far * close;
            float2 q = p + m.xy / texels;
            if (any(q != saturate(q))) continue;
            close *= alike(near_before.sample(texel, q, level(0)).z, m.z);
            light.x += dot(older.sample(texel, q, level(0)).rgb, float3(1.0)) * close;
            light.y += dot(newer.sample(texel, p, level(0)).rgb, float3(1.0)) * close;
        }
    // One number for all, so only where it is read: over the whole picture, by how much more its distance goes on.
    bool read = all(abs(float2(at) + 0.5 - HORIZON * size) < 1.0);
    for (int i = 0; i < 144 && read; i++) {
        float2 p = (float2(i % 16, i / 16) + 0.5) / float2(16.0, 9.0);
        float3 m = near.sample(texel, p, level(0)).xyz;
        float2 q = p + m.xy / texels;
        float3 was = near_before.sample(texel, q, level(0)).xyz;
        if (all(q == saturate(q)) && dot(was.xy, m.xy) > 0.125 * dot(m.xy, m.xy))
            ahead += float2((m.z - was.z) / max(was.z, 1e-6), m.z) * length(m.xy) * alike(was.z, m.z);
    }
    to.write(float4(sum.xy / sum.z, clamp(light.x / light.y, 0.5, 2.0), ahead.x / ahead.y), at);
}
struct Between { float at; float before; };
// By how much of its distance in the newer picture a thing of that `depth` came nearer, if the camera went `ahead` and the
// thing stood. Less than half as far away as now nothing was: that is a turn's error.
static float nearer(float ahead, float depth) {
    return max(ahead * depth, -0.5);
}
// The part of its way that such a thing has before it at the time `at`: it goes faster and faster.
static float left(float at, float nearer) {
    return (1.0 - at) * (1.0 + nearer) / (1.0 + nearer * (1.0 - at));
}
// Every second texel of the newer picture to where it is at the time: of those that come to one cell the nearest stays,
// its depth above its number. A surface that is pulled apart stays closed up to its next texel, or what is behind it
// would shine through.
// shortcut: 21 bits hold the number for a motion of up to 3840 by 2160; more when the title renders larger.
kernel void placed(texture2d<float, access::read> near [[texture(0)]],
                   texture2d<float> far [[texture(1)]],
                   device atomic_uint *cells [[buffer(0)]],
                   constant Between &b [[buffer(1)]],
                   uint2 at [[thread_position_in_grid]]) {
    uint2 size = uint2(near.get_width(), near.get_height()), grid = (size + 1) / 2;
    float depth[3];
    float2 to[3];
    uint key[3];
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float ahead = far.sample(s, HORIZON, level(0)).w;
    for (int i = 0; i < 3; i++) {
        uint2 cell = min(at + uint2(i == 1, i == 2), grid - 1), from = min(cell * 2, size - 1);
        float3 m = near.read(from).xyz;
        float by = nearer(ahead, m.z) * smoothstep(4.0, 16.0, length(m.xy));
        depth[i] = m.z / (1.0 + by * (1.0 - b.at));
        to[i] = (float2(from) + 0.5 + m.xy * left(b.at, by)) / 2.0;
        key[i] = uint(as_type<ushort>(half(depth[i])) >> 4) << 21 | (cell.y * grid.x + cell.x + 1);
    }
    for (int i = 1; i < 3; i++) {
        float2 way = to[i] - to[0];
        float apart = max(abs(way.x), abs(way.y));
        bool one = apart < 9.0 && min(depth[0], depth[i]) > 0.9 * max(depth[0], depth[i]);
        for (int n = 0; n < 9; n++) {
            if (n > 0 && (!one || float(n) >= apart)) break;
            float2 p = to[0] + way * (float(n) / max(apart, 1.0));
            if (any(p < 0.0) || any(p >= float2(grid))) continue;
            uint2 cell = min(uint2(p), grid - 1);
            atomic_fetch_max_explicit(&cells[cell.y * grid.x + cell.x], float(n) * 2.0 <= apart ? key[0] : key[i], memory_order_relaxed);
        }
    }
}
// How far `uv` is inside the picture: 0 at its edge and outside, 1 from `band` of it on.
static float inside(float2 uv, float band) {
    float2 in = 0.5 - abs(uv - 0.5);
    return smoothstep(0.0, band, min(in.x, in.y));
}
// How light it is around a place: four samples 9 pixels apart at 1080p, each between four pixels.
static float light(texture2d<float> t, float2 uv) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float3 sum = 0.0;
    for (int i = 0; i < 4; i++)
        sum += t.sample(s, uv + (float2(i & 1, i >> 1) - 0.5) * 9.0 / float2(1920.0, 1080.0), level(0)).rgb;
    return max(dot(sum, float3(1.0)), 0.03);
}
// The picture at `at` of the way from the older real one to the newer: what `placed` found at each place, from both of
// them where both have it. The rest is what a thing in front uncovers, and what comes in at the side: that is taken to
// move like what is far off. No choice between the two pictures is made at a line: that was seen as a tear in a fast
// turn.
fragment float4 between_fragment(Out in [[stage_in]],
                                 texture2d<float> older [[texture(0)]],
                                 texture2d<float> newer [[texture(1)]],
                                 texture2d<float> near [[texture(2)]],
                                 texture2d<float> near_before [[texture(3)]],
                                 texture2d<float> far [[texture(4)]],
                                 texture2d<float> far_before [[texture(5)]],
                                 constant Between &b [[buffer(0)]],
                                 device const uint *cells [[buffer(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    constexpr sampler texel(filter::nearest, address::clamp_to_edge);
    float2 size = float2(near.get_width(), near.get_height()), back = (1.0 - b.at) / size, on = b.at / size;
    int2 grid = int2((uint2(size) + 1) / 2);
    // What is far off where the camera looks: how the camera turns, and how far it goes ahead.
    float4 ahead = far.sample(s, HORIZON, level(0));
    // The nearest and the farthest of what came to the four cells around.
    int2 corner = int2(floor(in.uv * size / 2.0 - 0.5));
    uint most = 0, least = ~0u;
    for (int i = 0; i < 4; i++) {
        int2 cell = clamp(corner + int2(i & 1, i >> 1), int2(0), grid - 1);
        uint key = cells[cell.y * grid.x + cell.x];
        if (key != 0) { most = max(most, key); least = min(least, key); }
    }
    // Its motion and depth in the newer picture where this very place comes from, if the same thing is there.
    float3 v = 0.0;
    float2 from = 0.0;
    bool there = false;
    for (int i = 0; i < 2 && !there && most != 0; i++) {
        int n = int((i == 0 ? most : least) & 0x1fffff) - 1;
        from = (float2(int2(n % grid.x, n / grid.x) * 2) + 0.5) / size;
        float3 first = near.sample(texel, from, level(0)).xyz;
        back = left(b.at, nearer(ahead.w, first.z)) / size;
        float2 then = near.sample(texel, in.uv - first.xy * back, level(0)).xy;
        v = near.sample(texel, in.uv - then * back, level(0)).xyz;
        there = length(then - first.xy) < 2.0 + 0.05 * length(first.xy) && length(v.xy - then) * (1.0 - b.at) < 1.0;
    }
    // At a rim neither is: the farthest of them as it came.
    if (!there && most != 0) { v = near.sample(texel, from, level(0)).xyz; there = true; }
    // On a drive the road rushes by, and what is far off ahead does not: how much this is so here.
    float3 here = there ? v : near.sample(texel, in.uv, level(0)).xyz;
    float drive = (1.0 - smoothstep(0.25, 0.5, length(ahead.xy) / max(length(here.xy), 0.1))) * smoothstep(0.02, 0.1, abs(ahead.w) * here.z);
    // What the older picture has there goes on as it came, with the turn's change; or, if that is what hides this
    // place in the newer, as what is far off does.
    float2 own = there ? v.xy : far.sample(s, in.uv, level(0)).xy, p = 0.0, q = 0.0;
    float3 was = 0.0;
    float by = nearer(ahead.w, here.z);
    bool hides = false, stands = false;
    for (int i = 0; i < (there ? 1 : 5); i++) {
        back = left(b.at, by) / size;
        on = 1.0 / size - back;
        p = in.uv - own * back;
        q = in.uv + own * on;
        was = near_before.sample(texel, q, level(0)).xyz;
        hides = inside(p, 0.01) > 0.0 && was.z > 0.85 * near.sample(texel, p, level(0)).z;
        // The own car, which stands in both pictures, hid the place in the older one.
        stands = b.before > 0.0 && drive > 0.5 && max(length(was.xy), length(near.sample(texel, q, level(0)).xy)) * 8.0 < length(here.xy);
        if ((!there && stands) || (i >= 3 && !hides)) break;
        own = mix(far.sample(s, p, level(0)).xy, ahead.xy, drive);
        if (b.before > 0.0 && i < 3) {
            // By as much of the turn as it took part in: what the camera goes round has none. The rest is the camera's way,
            // which grows as the thing comes nearer.
            float2 turn = mix(far_before.sample(s, q, level(0)), far_before.sample(s, HORIZON, level(0)), drive).xy;
            float part = dot(turn, turn) > 16.0 ? clamp(dot(was.xy, turn) / dot(turn, turn), -1.0, 1.0) : 1.0, much = min(nearer(ahead.w, was.z), 0.7);
            own = (was.xy - turn * part) * (b.before + much) / (1.0 - much) + own * part;
            by = much / (1.0 - much);
        }
    }
    // Both as light as it is at the time.
    float lighter = mix(far.sample(s, p, level(0)).z, ahead.z, drive), lift = pow(lighter, 1.0 - b.at), lower = pow(lighter, -b.at);
    float w = 0.0, o = 0.0;
    if (!there) {
        // What neither has is as beside the thing that hides it in the newer.
        w = hides ? 0.0 : inside(q, 0.005);
        p = in.uv - near.sample(texel, p, level(0)).xy * back;
    } else {
        // Each real picture counts by whether it has the thing; of two, the nearer in time.
        float n = max(inside(p, 0.04), 0.01);
        if (b.before > 0.0) {
            float fits = 1.0 - smoothstep(1.0, 2.0, length(own - v.xy) / (2.0 + 0.1 * length(v.xy)));
            o = inside(q, 0.04) * alike(was.z, v.z / (1.0 + nearer(ahead.w, v.z))) * (stands ? 0.0 : fits);
            // Towards the newer one's edge the way becomes the one that the older goes on beyond it.
            q = in.uv + mix(own, v.xy, inside(p, 0.04)) * on;
        }
        w = b.at < 0.5 ? o / max(o + (1.0 - o) * n, 1e-4) : (1.0 - n) * o / max(n + (1.0 - n) * o, 1e-4);
        // On a drive both by the time: the road is lighter the flatter it is seen.
        w = mix(w, o * (1.0 - b.at) / max(o * (1.0 - b.at) + n * b.at, 1e-4), drive);
    }
    float3 made = mix(newer.sample(s, p, level(0)).rgb * lift, older.sample(s, q, level(0)).rgb * lower, w);
    if (drive == 0.0) return float4(made, 1.0);
    // The own car's shadow stands while the road goes on under it. So what only one picture has, or both in another light,
    // gets the light that is seen here if that is the same in both; and where it is quite another, what is seen here stays.
    float3 stay = mix(older.sample(s, in.uv, level(0)).rgb * lower, newer.sample(s, in.uv, level(0)).rgb * lift, b.at);
    if (stands && !there) return float4(stay, 1.0);
    float a = light(older, in.uv) * lower, c = light(newer, in.uv) * lift, d = light(older, q) * lower, e = light(newer, p) * lift;
    float doubt = !there ? w : stands ? 1.0 - o : o * smoothstep(0.15, 0.45, abs(log(d / e))), r = mix(a, c, b.at) / mix(e, d, w);
    return float4(mix(made, mix(made * r, stay, smoothstep(0.3, 0.6, abs(log(r)))), drive * doubt * (1.0 - smoothstep(0.25, 0.6, abs(log(a / c))))), 1.0);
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
                              texture2d<float> motion [[texture(2)]],
                              constant float &part [[buffer(0)]]) {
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
        back = motion.sample(texel, in.uv - back * min3(1.0, inside.x, inside.y), level(0)).xy * part / size / 2.0;
    }
    // Fades in over the last rows and columns that the newer picture still has.
    float2 out = abs(in.uv - back - 0.5) - 0.5;
    float gone = smoothstep(-0.04, 0.0, max(out.x, out.y));
    // Whether the own car, which stands still, is where this came from: then the older picture does not have it.
    float2 now = back * size * 2.0, was = motion.sample(texel, in.uv + back, level(0)).xy * part;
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
    pub(crate) newer: &'a ProtocolObject<dyn MTLTexture>,
    /// The title's motion as [`CutDetector::motion`] leaves it.
    pub(crate) motion: &'a ProtocolObject<dyn MTLTexture>,
    /// How much of the title's motion lies between the two pictures (`road` alone looks at it).
    pub(crate) part: f32,
    /// Which of the two counts of changed pixels is this frame's; `None`: not counted.
    pub(crate) slot: Option<usize>,
    /// Draw the whole strip anew, those at the sides and what came out behind the own car.
    pub(crate) road: bool,
}

/// The pixels [`LowerEdge`] changed at slot `slot` of `kept`, once its command buffer is done.
fn changed(kept: &Buffer, slot: usize) -> u64 {
    // SAFETY: a shared buffer of two counts, the slot's written by the completed pass.
    unsafe { kept.contents().cast::<u64>().add(slot).read() }
}

/// Encodes `pipe` over `threads` with `textures`, `buffers` and after these the constant `way`.
fn kernel(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    pipe: &ProtocolObject<dyn MTLComputePipelineState>,
    textures: &[&ProtocolObject<dyn MTLTexture>],
    buffers: &[&Buffer],
    way: [f32; 2],
    [width, height]: [usize; 2],
) -> Option<()> {
    let e = cb.computeCommandEncoder()?;
    e.setComputePipelineState(pipe);
    // SAFETY: the kernel's textures and buffers, and its constant (8 bytes), which lives for the call.
    unsafe {
        for (n, t) in textures.iter().enumerate() {
            e.setTexture_atIndex(Some(t), n);
        }
        for (n, b) in buffers.iter().enumerate() {
            e.setBuffer_offset_atIndex(Some(b), 0, n);
        }
        e.setBytes_length_atIndex(NonNull::from(&way).cast(), 8, buffers.len());
    }
    let size = |width, height| MTLSize { width, height, depth: 1 };
    // As small as fills a core's lanes: of larger ones the small grids have fewer than the chip has cores.
    e.dispatchThreads_threadsPerThreadgroup(size(width, height), size(8, 4));
    e.endEncoding();
    Some(())
}

/// Encodes a draw over the whole of `to` with `textures`, a constant of `len` bytes and after it `cells`.
fn whole(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    pipe: &ProtocolObject<dyn MTLRenderPipelineState>,
    textures: &[&ProtocolObject<dyn MTLTexture>],
    cells: Option<&Buffer>,
    constant: NonNull<std::ffi::c_void>,
    len: usize,
    to: &ProtocolObject<dyn MTLTexture>,
) -> Result<(), String> {
    let pass = MTLRenderPassDescriptor::new();
    // SAFETY: colour attachment 0 always exists.
    let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    a.setTexture(Some(to));
    a.setLoadAction(MTLLoadAction::DontCare);
    a.setStoreAction(MTLStoreAction::Store);
    let e = cb.renderCommandEncoderWithDescriptor(&pass).ok_or("no render encoder")?;
    e.setRenderPipelineState(pipe);
    // SAFETY: the fragment's textures and its constant, which lives for the call; three vertices without buffers.
    unsafe {
        for (n, t) in textures.iter().enumerate() {
            e.setFragmentTexture_atIndex(Some(t), n);
        }
        e.setFragmentBytes_length_atIndex(constant, len, 0);
        e.setFragmentBuffer_offset_atIndex(cells.map(|c| &**c), 0, 1);
        e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    e.endEncoding();
    Ok(())
}

type Draw = (MTLPixelFormat, Retained<ProtocolObject<dyn MTLRenderPipelineState>>);

/// The GPU side of the cut detection of one surface.
pub(crate) struct CutDetector {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    luma_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    compare_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    motion_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    halfway_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    along_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    near_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    far_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    placed_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The hold's copy, made for the output's format.
    copy: Option<Draw>,
    /// [`LowerEdge`]'s draw, made for the output's format.
    edge: Option<Draw>,
    /// The same with [`LowerEdge::road`].
    road: Option<Draw>,
    /// [`Self::moved_on`]'s.
    moved: Option<Draw>,
    /// [`Self::between`]'s, and what came to each two by two texels of its picture.
    between: Option<Draw>,
    cells: Option<Buffer>,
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
            halfway_pipe: compute("halfway_inputs")?,
            along_pipe: compute("cut_along")?,
            near_pipe: compute("near_motion")?,
            far_pipe: compute("far_motion")?,
            placed_pipe: compute("placed")?,
            library,
            copy: None,
            edge: None,
            road: None,
            moved: None,
            between: None,
            cells: None,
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

    /// Encodes the other slot's grid anew, for [`Self::compare`] of the `newer` picture in slot `slot` with the `older`
    /// one: half the share of the cells that differ along the title's `motion` ([`Self::motion`]'s), so that a fast turn
    /// is no cut.
    pub(crate) fn along(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        newer_older_motion: [&ProtocolObject<dyn MTLTexture>; 3],
        slot: usize,
    ) -> Option<()> {
        kernel(cb, &self.along_pipe, &newer_older_motion, &[&self.luma[slot], &self.luma[slot ^ 1]], [0.0; 2], CELLS)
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

    /// Encodes the title's motion ([`Self::motion`]'s) and depth `to` where they are in the picture halfway to
    /// the older one, all of one size.
    pub(crate) fn halfway(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        from: [&ProtocolObject<dyn MTLTexture>; 2],
        to: [&ProtocolObject<dyn MTLTexture>; 2],
    ) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.halfway_pipe);
        for (n, t) in from.into_iter().chain(to).enumerate() {
            // SAFETY: the kernel's textures 0 to 3.
            unsafe { e.setTexture_atIndex(Some(t), n) };
        }
        let size = |width, height| MTLSize { width, height, depth: 1 };
        e.dispatchThreads_threadsPerThreadgroup(size(to[0].width(), to[0].height()), size(16, 16));
        e.endEncoding();
        Some(())
    }

    /// Encodes the motion and depth for [`Self::between`] `to` a texture of four halves of the size of the title's
    /// `motion` ([`Self::motion`]'s).
    pub(crate) fn near_motion(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        [motion, depth, to]: [&ProtocolObject<dyn MTLTexture>; 3],
    ) -> Option<()> {
        kernel(cb, &self.near_pipe, &[motion, depth, to], &[], [0.0; 2], [to.width(), to.height()])
    }

    /// Encodes the motion of what is far off `to` a texture of four halves, [`FAR`] times smaller. `from` are the last
    /// two of [`Self::near_motion`]'s, the newer first, and the older and the newer real picture.
    pub(crate) fn far_motion(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        [near, near_before, older, newer]: [&ProtocolObject<dyn MTLTexture>; 4],
        to: &ProtocolObject<dyn MTLTexture>,
    ) -> Option<()> {
        kernel(cb, &self.far_pipe, &[near, near_before, older, newer, to], &[], [0.0; 2], [to.width(), to.height()])
    }

    /// Encodes `picture` over the whole of `to`, a render target of any size, moved on by a part of the title's
    /// `motion`: `way[0]` of it lies between where it is to be and the newer real picture, `way[1]` between
    /// there and where it is.
    pub(crate) fn moved_on(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        picture: &ProtocolObject<dyn MTLTexture>,
        motion: &ProtocolObject<dyn MTLTexture>,
        to: &ProtocolObject<dyn MTLTexture>,
        way: [f32; 2],
    ) -> Result<(), String> {
        let format = to.pixelFormat();
        if self.moved.as_ref().is_none_or(|(f, _)| *f != format) {
            self.moved = Some((format, self.pipeline(&cb.device(), format, "moved_fragment", false)?));
        }
        let Some((_, pipe)) = &self.moved else { unreachable!("made above") };
        whole(cb, pipe, &[picture, motion], None, NonNull::from(&way).cast(), 8, to)
    }

    /// Encodes the picture `at` (0 to 1) of the way from the older real one to the newer `to` a render target.
    /// `from` are the older one, the newer, and of the newer and the older [`Self::near_motion`]'s and
    /// [`Self::far_motion`]'s. The older's motion times `before` is a step like the newer's (0: it is not known).
    pub(crate) fn between(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        from: [&ProtocolObject<dyn MTLTexture>; 6],
        to: &ProtocolObject<dyn MTLTexture>,
        [at, before]: [f32; 2],
    ) -> Result<(), String> {
        let format = to.pixelFormat();
        if self.between.as_ref().is_none_or(|(f, _)| *f != format) {
            self.between = Some((format, self.pipeline(&cb.device(), format, "between_fragment", false)?));
        }
        let Some((_, pipe)) = &self.between else { unreachable!("made above") };
        let grid = [from[2].width().div_ceil(2), from[2].height().div_ceil(2)];
        let len = grid[0] * grid[1] * 4;
        if self.cells.as_ref().is_none_or(|c| c.length() < len) {
            self.cells = cb.device().newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate);
        }
        let cells = self.cells.as_ref().ok_or("no buffer for a generated picture")?;
        let blit = cb.blitCommandEncoder().ok_or("no encoder")?;
        blit.fillBuffer_range_value(cells, NSRange::new(0, len), 0);
        blit.endEncoding();
        kernel(cb, &self.placed_pipe, &[from[2], from[4]], &[cells], [at, before], grid).ok_or("no encoder")?;
        whole(cb, pipe, &from, Some(cells), NonNull::from(&[at, before]).cast(), 8, to)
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
        if edge.as_ref().is_some_and(|edge| edge.slot.is_some()) {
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
            if let Some(slot) = edge.slot {
                e.setVisibilityResultMode_offset(MTLVisibilityResultMode::Counting, slot * 8);
            }
            // SAFETY: the fragment's textures 0 to 2 and its constant (4 bytes); the three vertices are made in
            // the shader.
            unsafe {
                e.setFragmentBytes_length_atIndex(NonNull::from(&edge.part).cast(), 4, 0);
                e.setFragmentTexture_atIndex(Some(edge.older), 0);
                e.setFragmentTexture_atIndex(Some(edge.newer), 1);
                e.setFragmentTexture_atIndex(Some(edge.motion), 2);
                e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            e.setScissorRect(below(0));
            if let Some(slot) = edge.slot {
                e.setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, 0);
                let kept = self.kept.clone();
                let metric = if edge.road { Metric::InterpRoadPx } else { Metric::InterpEdgePx };
                when_done(cb, move |_, _| count(metric, changed(&kept, slot)));
            }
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

#[cfg(test)]
#[path = "present_turn_tests.rs"]
mod turn_tests;

//! The title's index and vertex formats that no Metal structure build takes, decoded ahead of the
//! build (`structures.rs`). A read past `limit` words gives 0; a triangle with an index of `most` or
//! more becomes 0 0 0; a position that is not finite or lies past `FAR` becomes NaN, which Metal
//! leaves out of the structure.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), tools/macos/metal-bridge.sh.

pub(super) const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant float FAR = 100000.0f;

// `count` triangles or vertices; `arg` the corner swap or the vertex stride; `bias` the bytes from
// the bound offset to the source.
struct Args { uint count, arg, bias, limit, most; };

static uint word(const device uint *src, constant Args &a, uint byte) {
    uint i = (a.bias + byte) >> 2;
    return i < a.limit ? src[i] : 0u;
}

static uint half_word(const device uint *src, constant Args &a, uint byte) {
    return (word(src, a, byte) >> (((a.bias + byte) & 2u) * 8u)) & 0xFFFFu;
}

static uint3 inside(constant Args &a, uint3 i) {
    return any(i >= uint3(a.most)) ? uint3(0u) : i;
}

static void pair(device uint *out, uint p, uint3 x, uint3 y) {
    out[3u * p] = x.x | (x.y << 16);
    out[3u * p + 1u] = x.z | (y.x << 16);
    out[3u * p + 2u] = y.y | (y.z << 16);
}

static void position(device uint *out, uint v, float3 p) {
    bool good = all(isfinite(p)) && all(abs(p) <= FAR);
    uint3 bits = good ? as_type<uint3>(p) : uint3(0x7FC00000u);
    out[3u * v] = bits.x;
    out[3u * v + 1u] = bits.y;
    out[3u * v + 2u] = bits.z;
}

// Packed indices: a 12-byte header (dword 0 bits 16:0 the block records, dword 1 the triangle
// dwords), 16-byte block records, a dword a triangle (corners in bits 6:0, 13:7, 20:14, block in
// 31:21), then 16-bit indices from the block's base (its record's dword 0 bit 14 << 16 | dword 1
// bits 15:0).
static uint3 packed_triangle(const device uint *src, constant Args &a, uint t) {
    uint first = 12u + 16u * (word(src, a, 0u) & 0x1FFFFu);
    uint words = word(src, a, 4u);
    if (t >= a.count || t >= words) return uint3(0u);
    uint tri = word(src, a, first + 4u * t);
    uint rec = 12u + 16u * (tri >> 21);
    uint base = (((word(src, a, rec) >> 14) & 1u) << 16) | (word(src, a, rec + 4u) & 0xFFFFu);
    uint3 c = base + uint3(tri & 0x7Fu, (tri >> 7) & 0x7Fu, (tri >> 14) & 0x7Fu);
    if (a.arg != 0u) c = c.zyx;
    uint at = first + 4u * words;
    return inside(a, uint3(half_word(src, a, at + 2u * c.x), half_word(src, a, at + 2u * c.y), half_word(src, a, at + 2u * c.z)));
}

kernel void rt_packed_indices(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],
                              constant Args &a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    pair(out, p, packed_triangle(src, a, 2u * p), packed_triangle(src, a, 2u * p + 1u));
}

static uint3 short_triangle(const device uint *src, constant Args &a, uint t) {
    if (t >= a.count) return uint3(0u);
    return inside(a, uint3(half_word(src, a, 6u * t), half_word(src, a, 6u * t + 2u), half_word(src, a, 6u * t + 4u)));
}

kernel void rt_indices16(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],
                         constant Args &a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    pair(out, p, short_triangle(src, a, 2u * p), short_triangle(src, a, 2u * p + 1u));
}

kernel void rt_indices32(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],
                         constant Args &a [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint3 i = inside(a, uint3(word(src, a, 12u * t), word(src, a, 12u * t + 4u), word(src, a, 12u * t + 8u)));
    out[3u * t] = i.x;
    out[3u * t + 1u] = i.y;
    out[3u * t + 2u] = i.z;
}

// Quantised positions: a 32-byte header (offset, mode, scale), then two dwords a vertex holding
// 24, 24 and 16 bits; the mode orders the axes.
kernel void rt_quantised(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],
                         constant Args &a [[buffer(2)]], uint v [[thread_position_in_grid]]) {
    float3 offset = as_type<float3>(uint3(word(src, a, 0u), word(src, a, 4u), word(src, a, 8u)));
    uint mode = word(src, a, 12u);
    float3 scale = as_type<float3>(uint3(word(src, a, 16u), word(src, a, 20u), word(src, a, 24u)));
    uint d0 = word(src, a, 32u + a.arg * v), d1 = word(src, a, 36u + a.arg * v);
    float3 q = float3(uint3(d0 >> 8, ((d1 & 0xFFFFu) << 8) | (d0 & 0xFFu), d1 >> 16));
    float3 p = q * scale + offset;
    position(out, v, mode == 0u ? p.zyx : (mode == 1u ? p.yzx : p));
}

kernel void rt_float3(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],
                      constant Args &a [[buffer(2)]], uint v [[thread_position_in_grid]]) {
    position(out, v, as_type<float3>(uint3(word(src, a, a.arg * v), word(src, a, a.arg * v + 4u), word(src, a, a.arg * v + 8u))));
}
"#;

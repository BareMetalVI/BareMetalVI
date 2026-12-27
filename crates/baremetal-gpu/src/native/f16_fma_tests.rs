//! #708 on Metal: 16-bit float multiply-adds as native halves (`Options::native_f16`). Every lane
//! runs `v_fma_f16` (both halves of the destination), `v_fmac_f16`, `v_fma_f16` with `abs` and
//! `neg` modifiers, and `v_fma_f16` with `clamp`, on halves loaded from title memory; the results
//! must be the console's fused multiply-add: the exact `a * b + c` rounded once to nearest even,
//! with denormal halves kept. Assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030
//! -mattr=+wavefrontsize64`. Skipped without the Metal Shader Converter.

use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use baremetal_shader::emit::{HostShader, Options};

/// Pool offset of `src`, at `VA_A`.
const SRC: usize = 0x2_0000;
/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// Every lane: `v2 = src[tid]` (`a` low, `b` high) and `v3 = src[64 + tid]` (`c` low, `d` high);
/// `dst[tid] = (a*b + c) | (a*b + d) << 16`, `dst[64 + tid] = (a*a + c) | d << 16`,
/// `dst[128 + tid] = -|a|*b - c` and `dst[192 + tid] = clamp(a*b + c)`. `s[0:1]` is `src`,
/// `s[2:3]` is `dst`.
const FMA16: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000,
    0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xDC30_8100,
    0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E08_0280, // v_mov_b32_e32 v4, 0
    0xD74B_1004,
    0x040E_0502, // v_fma_f16 v4, v2, v2, v3 op_sel:[0,1,0,0]
    0xD74B_7004,
    0x040E_0502, // v_fma_f16 v4, v2, v2, v3 op_sel:[0,1,1,1]
    0x7E0A_0303, // v_mov_b32_e32 v5, v3
    0x6C0A_0502, // v_fmac_f16_e32 v5, v2, v2
    0x7E0C_0280, // v_mov_b32_e32 v6, 0
    0xD74B_1106,
    0xA40E_0502, // v_fma_f16 v6, -|v2|, v2, -v3 op_sel:[0,1,0,0]
    0x7E0E_0280, // v_mov_b32_e32 v7, 0
    0xD74B_9007,
    0x040E_0502, // v_fma_f16 v7, v2, v2, v3 op_sel:[0,1,0,0] clamp
    0xDC70_8000,
    0x0002_0401, // global_store_dword v1, v4, s[2:3]
    0xDC70_8100,
    0x0002_0501, // global_store_dword v1, v5, s[2:3] offset:256
    0xDC70_8200,
    0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:512
    0xDC70_8300,
    0x0002_0701, // global_store_dword v1, v7, s[2:3] offset:768
    0xBF81_0000, // s_endpgm
];

fn is_nan(h: u16) -> bool {
    h & 0x7C00 == 0x7C00 && h & 0x3FF != 0
}

fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, f) = (i32::from(h >> 10 & 0x1F), f64::from(h & 0x3FF));
    sign * match e {
        0 => f * 2f64.powi(-24),
        31 if f == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + f) * 2f64.powi(e - 25),
    }
}

/// `x` (positive) shifted right by `n`, rounded to nearest even.
fn round_shift(x: u128, n: u32) -> u128 {
    let (q, rest, half) = (x >> n, x & ((1 << n) - 1), 1 << (n - 1));
    if rest > half || rest == half && q & 1 == 1 {
        q + 1
    } else {
        q
    }
}

/// The console's `v_fma_f16`: the exact `a * b + c` rounded once to the nearest half, ties to
/// even, denormal halves kept; computed exactly in units of 2^-48 (a half is a multiple of 2^-24,
/// the product of two of 2^-48). NaNs are 0x7E00 (compared as NaNs).
fn fma16(a: u16, b: u16, c: u16) -> u16 {
    if [a, b, c].iter().any(|h| h & 0x7C00 == 0x7C00) {
        let r = f16_to_f64(a) * f16_to_f64(b) + f16_to_f64(c);
        return if r.is_nan() {
            0x7E00
        } else if r > 0.0 {
            0x7C00
        } else {
            0xFC00
        };
    }
    // In units of 2^-24.
    let units = |h: u16| -> i128 {
        let (e, f) = (h >> 10 & 0x1F, i128::from(h & 0x3FF));
        let m = if e == 0 { f } else { (f | 0x400) << (e - 1) };
        if h & 0x8000 != 0 { -m } else { m }
    };
    let sum = units(a) * units(b) + (units(c) << 24);
    if sum == 0 {
        // An exact zero: the sign both addends share, else +0.
        let (product, addend) = ((a ^ b) & 0x8000, c & 0x8000);
        return if product == addend { product } else { 0 };
    }
    let sign = if sum < 0 { 0x8000 } else { 0 };
    let mag = sum.unsigned_abs();
    let log2 = 127 - mag.leading_zeros();
    let bits = if log2 < 34 {
        // Below the smallest normal half (2^-14 = 2^34 units): a denormal, or that normal.
        round_shift(mag, 24) as u16
    } else {
        let (mut e, mut q) = (log2 - 33, round_shift(mag, log2 - 10));
        if q == 2048 {
            (e, q) = (e + 1, 1024);
        }
        if e >= 31 {
            0x7C00
        } else {
            (e << 10) as u16 | (q - 1024) as u16
        }
    };
    bits | sign
}

/// `n` halves, a fixed pseudo-random mix: a quarter special ones (zeros, denormals, the normal
/// limits, infinities, NaNs), a quarter of moderate size (2^-3 to 2^3, where products and sums
/// round), the rest any bits.
fn inputs(n: usize) -> Vec<u16> {
    const SPECIAL: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x3C00, 0xBC00, 0x3BFF,
        0x3C01, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0x3800, 0x0200, 0x1000, 0x5640,
    ];
    let mut x = 0x2545_F491u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let bits = (x >> 8) as u16;
            match x & 3 {
                0 => SPECIAL[(x >> 24) as usize % SPECIAL.len()],
                // Exponent field 12 to 18, any sign and mantissa.
                1 => bits & 0x83FF | (12 + (x >> 26) as u16 % 7) << 10,
                _ => bits,
            }
        })
        .collect()
}

/// The four results of [`FMA16`] for every set of halves in `cases` (`[a, b, c, d]`), 64 lanes a
/// dispatch.
fn run(cs: &HostShader, cases: &[[u16; 4]]) -> Vec<[u32; 4]> {
    let Some(mut t) = title() else {
        return Vec::new();
    };
    let f = Fixture::new(&t);
    let ([s0, s1], [s2, s3]) = (halves(VA_A), halves(VA_A + 0x4_0000));
    let mut out = Vec::with_capacity(cases.len());
    for group in cases.chunks(64) {
        let pack = |lo: u16, hi: u16| u32::from(lo) | u32::from(hi) << 16;
        let mut src = [0u32; 128];
        for (i, &[a, b, c, d]) in group.iter().enumerate() {
            (src[i], src[64 + i]) = (pack(a, b), pack(c, d));
        }
        f.put(SRC, &src);
        dispatch(&mut t, cs, &[s0, s1, s2, s3], false);
        let got = f.get(DST, 256);
        out.extend((0..group.len()).map(|i| [got[i], got[64 + i], got[128 + i], got[192 + i]]));
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    out
}

/// The results of [`FMA16`] that differ from the console's for `cases`, as `(case, operation,
/// got, wanted)`.
fn mismatches(cases: &[[u16; 4]], got: &[[u32; 4]]) -> Vec<([u16; 4], &'static str, u16, u16)> {
    let same = |g: u16, w: u16| g == w || is_nan(g) && is_nan(w);
    let mut bad = Vec::new();
    for (&[a, b, c, d], &[r0, r1, r2, r3]) in cases.iter().zip(got) {
        let mut check = |what, g: u32, w: u16| {
            if !same(g as u16, w) {
                bad.push(([a, b, c, d], what, g as u16, w));
            }
        };
        check("a*b + c", r0, fma16(a, b, c));
        check("a*b + d (high half)", r0 >> 16, fma16(a, b, d));
        check("v_fmac_f16 a*a + c", r1, fma16(a, a, c));
        check("v_fmac_f16 keeps the high half", r1 >> 16, d);
        check("-|a|*b - c", r2, fma16(a & 0x7FFF | 0x8000, b, c ^ 0x8000));
        // clamp: [0, 1]; a NaN clamps to 0 (DX10 clamp; DXIL's saturate) and is not checked.
        let w = fma16(a, b, c);
        if !is_nan(w) {
            let v = f16_to_f64(w);
            let clamped = if v >= 1.0 {
                0x3C00
            } else if v > 0.0 {
                w
            } else {
                0
            };
            let g = r3 as u16 & 0x7FFF; // +0 and -0 are both 0
            if g != clamped || r3 >> 16 != 0 {
                bad.push(([a, b, c, d], "clamp(a*b + c)", r3 as u16, clamped));
            }
        }
    }
    bad
}

/// One rounding tells the fused multiply-add from an f32 one narrowed to a half:
/// `(2^-11 + 2^-21) * -(1 - 2^-10) + (1 + 2^-10)` is `1 + 2^-11 + 2^-31`, just above the halfway
/// point between 1 and its next half, so 0x3C01; in f32 it is that halfway point, which narrows to
/// 0x3C00 (to even). A product rounded to a half first gives 0x3C00 too.
const TIE: [u16; 4] = [0x1001, 0xBBFE, 0x3C01, 0x3C01];

#[test]
fn the_reference_rounds_once() {
    assert_eq!(fma16(TIE[0], TIE[1], TIE[2]), 0x3C01);
    assert_eq!(fma16(0x3C00, 0x3C00, 0x3C00), 0x4000, "1*1 + 1");
    assert_eq!(
        fma16(0x0001, 0x3800, 0x0000),
        0x0000,
        "2^-24 * 0.5 ties to even 0"
    );
    assert_eq!(
        fma16(0x0001, 0x3E00, 0x0000),
        0x0002,
        "2^-24 * 1.5 rounds to 2^-23"
    );
    assert_eq!(
        fma16(0x7BFF, 0x3C00, 0x7BFF),
        0x7C00,
        "65504 + 65504 overflows"
    );
    assert_eq!(fma16(0x3C00, 0x8000, 0x8000), 0x8000, "-0 + -0");
    assert_eq!(fma16(0x3C00, 0x3C00, 0xBC00), 0x0000, "1 - 1 is +0");
    assert!(is_nan(fma16(0x7C00, 0x0000, 0x3C00)), "inf * 0");
    assert_eq!(
        fma16(0x03FF, 0x3C00, 0x0001),
        0x0400,
        "denormals sum to the smallest normal"
    );
}

#[test]
fn native_half_multiply_adds_round_once_on_the_gpu() {
    let n = 64 * 64;
    let v = inputs(4 * n);
    let mut cases: Vec<[u16; 4]> = v.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
    cases[0] = TIE;
    let native = translate_io(
        FMA16,
        4,
        0,
        64,
        Options {
            native_f16: true,
            ..shaders::options()
        },
    );
    let got = run(&native, &cases);
    if got.is_empty() {
        return; // no converter
    }
    let bad = mismatches(&cases, &got);
    assert!(
        bad.is_empty(),
        "{} of {} differ, first: {:x?}",
        bad.len(),
        5 * n,
        &bad[..bad.len().min(8)]
    );
}

#[test]
fn the_f32_path_double_rounds_where_native_halves_do_not() {
    if super::ran_without_shader_opt("f16_fma_tests::the_f32_path_double_rounds_where_native_halves_do_not") { return }
    // Without `native_f16`, the multiply-add is an f32 one narrowed to a half: TIE lands on the
    // halfway point and goes to even.
    let cs = translate_io(
        FMA16,
        4,
        0,
        64,
        Options {
            native_f16: false,
            ..shaders::options()
        },
    );
    let got = run(&cs, &[TIE]);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0][0] as u16, 0x3C00, "the f32 path rounds twice");
}

#[test]
fn native_halves_declare_native_16_bit_types() {
    if super::ran_without_shader_opt("f16_fma_tests::native_halves_declare_native_16_bit_types") { return }
    let sfi0 = |cs: &HostShader| {
        let c = baremetal_shader::Container::parse(&cs.dxil).expect("container");
        let data = c.part(baremetal_shader::FourCC::SFI0).expect("SFI0").data;
        u64::from_le_bytes(data[..8].try_into().unwrap())
    };
    let uses_native = |program: &[u32], native_f16| {
        let cs = translate_io(
            program,
            4,
            0,
            64,
            Options {
                native_f16,
                ..shaders::options()
            },
        );
        sfi0(&cs) & 0x4_0000 != 0 // D3D_SHADER_FEATURE_NATIVE_16BIT_SHADER_OPS
    };
    for program in [FMA16, PACKED_FMA] {
        assert!(uses_native(program, true));
        assert!(!uses_native(program, false));
    }
    let mut rtz = PACKED_FMA.to_vec();
    rtz.insert(6, 0xBFA4_000C); // s_round_mode 12: all four instructions round toward zero
    assert!(!uses_native(&rtz, true));
}

// Synthetic gfx1030 assembly, wave64. Same data and destination addresses as FMA16.
// Both op_sel arrays, both negate masks, VOP2 accumulation, and the final clamp are observable.
const PACKED_FMA: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000,
    0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xDC30_8100,
    0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xCC0E_5004,
    0x0C0E_0502, // v_pk_fma_f16 v4, v2, v2, v3 op_sel:[0,1,0] op_sel_hi:[1,0,1]
    0x7E0A_0303, // v_mov_b32_e32 v5, v3
    0x780A_0502, // v_pk_fmac_f16 v5, v2, v2
    0xCC0E_4206,
    0xBC0A_0702, // v_pk_fma_f16 v6, v2, v3, v2 neg_lo:[1,0,1] neg_hi:[0,1,0]
    0xCC0E_D007,
    0x0C0E_0702, // v_pk_fma_f16 v7, v2, v3, v3 op_sel:[0,1,0] op_sel_hi:[1,0,1] clamp
    0xDC70_8000,
    0x0002_0401, // global_store_dword v1, v4, s[2:3]
    0xDC70_8100,
    0x0002_0501, // global_store_dword v1, v5, s[2:3] offset:256
    0xDC70_8200,
    0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:512
    0xDC70_8300,
    0x0002_0701, // global_store_dword v1, v7, s[2:3] offset:768
    0xBF81_0000, // s_endpgm
];

// 47 * 47 + 2^-14 lies just above the midpoint between 2208 and 2210.
// Going through f32 erases the addend, so rounding again gives 2208.
const ACC_TIE: [u16; 4] = [0x51E0, 0x51E0, 0x0400, 0x0400];

#[test]
fn packed_multiply_add_preserves_the_f32_path_when_disabled() {
    if super::ran_without_shader_opt("f16_fma_tests::packed_multiply_add_preserves_the_f32_path_when_disabled") { return }
    let shader = translate_io(
        PACKED_FMA,
        4,
        0,
        64,
        Options {
            native_f16: false,
            ..shaders::options()
        },
    );
    let mut cases = [TIE; 64];
    cases[1] = ACC_TIE;
    let out = run(&shader, &cases);
    if out.is_empty() {
        return;
    }
    assert_eq!(out[0][0], 0x3C00_3C00);
    assert_eq!(out[1][1], 0x6850_6850);
}

#[test]
fn packed_multiply_add_rounds_once_with_native_halves() {
    let input = inputs(4 * 4096);
    let mut cases: Vec<[u16; 4]> = input
        .chunks_exact(4)
        .map(|h| [h[0], h[1], h[2], h[3]])
        .collect();
    cases[0] = TIE;
    cases[1] = [0x8000, 0x0000, 0x8000, 0x0000];
    cases[2] = [0x7BFF, 0x7BFF, 0xFBFF, 0x3555];
    cases[3] = [0x0001, 0x3E00, 0x0000, 0x8000];
    cases[4] = [0x3C01, 0xC001, 0xBC01, 0x3C02];
    cases[5] = ACC_TIE;
    let cs = translate_io(
        PACKED_FMA,
        4,
        0,
        64,
        Options {
            native_f16: true,
            ..shaders::options()
        },
    );
    let got = run(&cs, &cases);
    if got.is_empty() {
        return;
    }
    assert_eq!(got.len(), cases.len());
    assert_eq!(
        [got[0][0], got[5][1]],
        [0x3C01_3C01, 0x6851_6851],
        "v_pk_fma_f16 and v_pk_fmac_f16 should round once in both halves"
    );
    let clamp = |v: u16| {
        if is_nan(v) || v & 0x8000 != 0 {
            0
        } else {
            v.min(0x3c00)
        }
    };
    let mut mismatches = 0;
    let mut checked = 0;
    for (&[a, b, c, d], out) in cases.iter().zip(got) {
        let expected = [
            [fma16(a, b, c), fma16(b, a, d)],
            [fma16(a, a, c), fma16(b, b, d)],
            [fma16(a ^ 0x8000, c, a ^ 0x8000), fma16(b, d ^ 0x8000, b)],
            [clamp(fma16(a, d, c)), clamp(fma16(b, c, d))],
        ];
        for (op, (word, want)) in out.into_iter().zip(expected).enumerate() {
            for (lane, w) in want.into_iter().enumerate() {
                let v = (word >> (16 * lane)) as u16;
                checked += 1;
                if v == w || (is_nan(v) && is_nan(w)) || (op == 3 && w == 0 && v == 0x8000) {
                    continue;
                }
                if mismatches < 6 {
                    eprintln!(
                        "packed inputs {:x?} op={op} lane={lane} got={v:04x} expected={w:04x}",
                        [a, b, c, d]
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert_eq!(mismatches, 0, "{checked} half results");
}

/// A single shader changes mode in both directions. Both lanes and both the
/// three-source instruction and the accumulating form see a value 3/4 ULP above 1.
#[test]
fn packed_multiply_add_respects_round_mode_changes() {
    let mut program = PACKED_FMA.to_vec();
    program.insert(8, 0xBFA4_0000); // s_round_mode 0, before the accumulator
    program.insert(6, 0xBFA4_000C); // s_round_mode 12, before the first operation
    let shader = translate_io(
        &program,
        4,
        0,
        64,
        Options {
            native_f16: true,
            ..shaders::options()
        },
    );
    let cases = [[0x3c00, 0x3c00, 0x1200, 0x1200]; 64];
    let result = run(&shader, &cases);
    if result.is_empty() {
        return;
    }
    assert_eq!(result.len(), 64);
    for out in result {
        assert_eq!(out[0], 0x3c00_3c00, "RTZ");
        assert_eq!(out[1], 0x3c01_3c01, "back to nearest even");
    }
}

// Synthetic gfx1030 assembly, wave64. Same data and destination addresses as FMA16.
const SUMS: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000,
    0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xDC30_8100,
    0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E08_0303, // v_mov_b32_e32 v4, v3
    0xD532_0104,
    0x2202_0702, // v_add_f16_e64 v4, -|v2|, v3
    0x6608_06F9,
    0x0505_1502, // v_sub_f16_sdwa v4, v2, v3 (high halves, the low one preserved)
    0x7E0A_0303, // v_mov_b32_e32 v5, v3
    0xD534_0005,
    0x4202_0702, // v_subrev_f16_e64 v5, v2, -v3
    0x6A0A_06F9,
    0x0505_1502, // v_mul_f16_sdwa v5, v2, v3 (high halves, the low one preserved)
    0xCC0F_5206,
    0x2A02_0702, // v_pk_add_f16 v6, v2, v3 op_sel:[0,1] op_sel_hi:[1,0] neg_lo:[1,0] neg_hi:[0,1]
    0xCC10_5007,
    0x4A02_0702, // v_pk_mul_f16 v7, v2, v3 op_sel:[0,1] op_sel_hi:[1,0] neg_lo:[0,1]
    0xDC70_8000,
    0x0002_0401, // global_store_dword v1, v4, s[2:3]
    0xDC70_8100,
    0x0002_0501, // global_store_dword v1, v5, s[2:3] offset:256
    0xDC70_8200,
    0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:512
    0xDC70_8300,
    0x0002_0701, // global_store_dword v1, v7, s[2:3] offset:768
    0xBF81_0000, // s_endpgm
];

/// Sums, differences and products give the f32 path's bits as native halves, NaN payloads aside;
/// rounded toward zero, the native option changes nothing.
#[test]
fn native_half_sums_and_products_give_the_f32_paths_bits() {
    if super::ran_without_shader_opt("f16_fma_tests::native_half_sums_and_products_give_the_f32_paths_bits") { return }
    let cases: Vec<[u16; 4]> = inputs(4 * 64 * 256).chunks(4).map(|h| [h[0], h[1], h[2], h[3]]).collect();
    let made = |words: &[u32], native_f16| translate_io(words, 4, 0, 64, Options { native_f16, ..shaders::options() });
    let (plain, native) = (made(SUMS, false), made(SUMS, true));
    assert!(native.dxil != plain.dxil);
    let (want, got) = (run(&plain, &cases), run(&native, &cases));
    let mut finite = 0;
    for (case, (want, got)) in cases.iter().zip(want.iter().zip(&got)) {
        for op in 0..8 {
            let half = |r: &[u32; 4]| (r[op / 2] >> (16 * (op % 2))) as u16;
            let (w, g) = (half(want), half(got));
            finite += u32::from(w & 0x7C00 != 0x7C00);
            assert!(w == g || is_nan(w) && is_nan(g), "op {op} of {case:x?}: {g:04x}, not {w:04x}");
        }
    }
    assert!(got.is_empty() || finite > 10_000, "{finite} finite results");
    let mut rtz = SUMS.to_vec();
    rtz.insert(6, 0xBFA4_000C); // s_round_mode 12
    assert!(made(&rtz, true).dxil == made(&rtz, false).dxil, "toward zero");
    let mut rtz = FMA16.to_vec();
    rtz.insert(6, 0xBFA4_000C);
    assert!(made(&rtz, true).dxil == made(&rtz, false).dxil, "a multiply-add toward zero");
}

/// Bit 65536 of `BAREMETAL_SHADER_OPT` is `native_f16` for compute. Next to the launch form it makes no
/// infinity and no NaN of a number (near the largest half it makes a number of an infinity, as the
/// console does), and moves a number by one step at most.
#[test]
fn the_native_halves_of_the_bit_stay_next_to_the_launch_form() {
    if super::ran_without_shader_opt("f16_fma_tests::the_native_halves_of_the_bit_stay_next_to_the_launch_form") { return }
    // (2 - 2^-9) * (8 + 2^-7) + 65504 is 2^-16 below 65520, from where a half is an infinity.
    const UNDER: [u16; 4] = [0x3FFE, 0x4801, 0x7BFF, 0x7BFF];
    const EDGES: [u16; 14] = [
        0x0000, 0x0001, 0x01FF, 0x03FF, 0x0400, 0x0401, 0x3BFF, 0x3C00, 0x3C01, 0x4801, 0x7BFE, 0x7BFF, 0x7C00, 0x7E00,
    ];
    let mut cases = vec![UNDER];
    for a in EDGES {
        for b in EDGES {
            for c in EDGES {
                cases.extend([[a, b, c, c ^ 0x8000], [a ^ 0x8000, b, c, c ^ 0x8000]]);
            }
        }
    }
    cases.extend(inputs(4 * 8192).chunks(4).map(|h| [h[0], h[1], h[2], h[3]]));
    let made = |words: &[u32], native_f16, shader_opt| {
        translate_io(words, 4, 0, 64, Options { native_f16, shader_opt, ..shaders::options() })
    };
    // A half's place among all numbers from the lowest to the highest, both zeros at 0.
    let place = |h: u16| if h & 0x8000 != 0 { -i32::from(h & 0x7FFF) } else { i32::from(h) };
    let number = |h: u16| h & 0x7C00 != 0x7C00;
    let (mut moved, mut denormals) = (0, 0);
    for words in [FMA16, PACKED_FMA, SUMS] {
        let (today, bit) = (made(words, false, 0), made(words, false, 65536));
        assert!(bit.dxil != today.dxil && bit.dxil == made(words, true, 0).dxil);
        assert!(bit.dxil == made(words, false, 65536 | 8388608).dxil, "loose maths leaves halves alone");
        let (today, bit) = (run(&today, &cases), run(&bit, &cases));
        if today.is_empty() {
            return; // no converter
        }
        if words != SUMS {
            assert_eq!([today[0][0] as u16, bit[0][0] as u16], [0x7C00, 0x7BFF], "just under the first infinity");
        }
        for (case, (today, bit)) in cases.iter().zip(today.iter().zip(&bit)) {
            for op in 0..8 {
                let half = |r: &[u32; 4]| (r[op / 2] >> (16 * (op % 2))) as u16;
                let (t, b) = (half(today), half(bit));
                let right = match (number(t), number(b)) {
                    (true, true) => (place(t) - place(b)).abs() <= 1,
                    (true, false) => false,
                    (false, true) => t & 0x7FFF == 0x7C00 && b & 0x7FFF == 0x7BFF && (t ^ b) & 0x8000 == 0,
                    (false, false) => t == b || is_nan(t) && is_nan(b),
                };
                assert!(right, "op {op} of {case:x?}: {b:04x} next to {t:04x}");
                moved += u32::from(number(t) && t != b);
                denormals += u32::from(b & 0x7C00 == 0 && b & 0x3FF != 0);
            }
        }
    }
    assert!(moved > 0 && denormals > 1000, "{moved} moved, {denormals} denormal results");
}

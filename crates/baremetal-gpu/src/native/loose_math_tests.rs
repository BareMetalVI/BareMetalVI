//! The inexact bits of `BAREMETAL_SHADER_OPT` on Metal (#745; `lower/fast_math.rs` and
//! `bitcode/legacy_mul.rs` in `baremetal_shader`): each gives the exact form's values but where its
//! notes say it may not, and there it stays near. A synthetic program of our own (assembled with
//! `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`). Skipped without the Metal Shader
//! Converter.

use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use baremetal_shader::emit::Options;

/// Pool offset of `src`, at `VA_A`.
const SRC: usize = 0x2_0000;
/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
const ROWS: usize = 13;

const TESTED_MUL: u32 = 2048;
const LEGACY_MUL: u32 = 4194304;
const MATH: u32 = 8388608;
const MINMAX: u32 = 16777216;

/// `v2`, `v3` and `v4` are any floats; each result goes to its own 64-dword row of `dst`.
#[rustfmt::skip]
const RESULTS: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000, 0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xDC30_8100, 0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
    0xDC30_8200, 0x0400_0001, // global_load_dword v4, v1, s[0:1] offset:512
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x0614_0702, // v_add_f32_e32 v10, v2, v3
    0xDC70_8000, 0x0002_0A01, // global_store_dword v1, v10, s[2:3]
    0x1014_0702, // v_mul_f32_e32 v10, v2, v3
    0xDC70_8100, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:256
    0x0614_090A, // v_add_f32_e32 v10, v10, v4
    0xDC70_8200, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:512
    0x7E14_5502, // v_rcp_f32_e32 v10, v2
    0xDC70_8300, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:768
    0x2014_0702, // v_max_f32_e32 v10, v2, v3
    0xDC70_8400, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:1024
    0x1E14_0702, // v_min_f32_e32 v10, v2, v3
    0xDC70_8500, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:1280
    0xD557_000A, 0x0412_0702, // v_med3_f32 v10, v2, v3, v4
    0xDC70_8600, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:1536
    0xD557_000A, 0x03C9_0102, // v_med3_f32 v10, v2, 0, 1.0
    0xDC70_8700, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:1792
    0x4A02_02FF, 0x0000_0800, // v_add_nc_u32_e32 v1, 0x800, v1
    0xD557_000A, 0x03D6_04F6, // v_med3_f32 v10, 4.0, v2, -2.0
    0xDC70_8000, 0x0002_0A01, // global_store_dword v1, v10, s[2:3]
    0x0E14_0702, // v_mul_legacy_f32_e32 v10, v2, v3
    0xDC70_8100, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:256
    0xD5AE_010B, 0x0201_0102, // v_rsq_f32_e64 v11, |v2|
    0x0E14_070B, // v_mul_legacy_f32_e32 v10, v11, v3
    0xDC70_8200, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:512
    0x2018_0680, // v_max_f32_e32 v12, 0, v3
    0x0E14_190B, // v_mul_legacy_f32_e32 v10, v11, v12
    0xDC70_8300, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:768
    0x0E14_0702, // v_mul_legacy_f32_e32 v10, v2, v3
    0x7E14_550A, // v_rcp_f32_e32 v10, v10
    0xDC70_8400, 0x0002_0A01, // global_store_dword v1, v10, s[2:3] offset:1024
    0xBF81_0000, // s_endpgm
];

/// Whether `got`, made with `bits`, may stand for the exact form's `want` in `row` of `[a, b, c]`.
fn may(bits: u32, row: usize, [a, b, c]: [u32; 3], want: u32, got: u32) -> bool {
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    let finite = |x: u32| x & 0x7F80_0000 != 0x7F80_0000;
    // A zero, or a denormal the console reads as one.
    let zero = |x: u32| x & 0x7F80_0000 == 0;
    let value = |x: u32| if zero(x) { 0.0 } else { f64::from(f32::from_bits(x)) };
    if want == got || nan(want) && nan(got) {
        return true;
    }
    let zeros = zero(want) && zero(got);
    // A few of the last bits of `size`, or of the smallest normal float.
    let near = |size: f64| (value(want) - value(got)).abs() <= size * 5e-7 + 2.4e-38;
    match row {
        // A product and the sum it goes into: the product rounds, overflows and underflows alone in
        // the exact form only.
        2 if bits & MATH != 0 => {
            let product = (value(a) * value(b)).abs();
            finite(a) && finite(b) && product > 3.4e38 || zeros || near(product.max(value(c).abs()))
        }
        3 if bits & MATH != 0 => zero(a) || zeros || near(value(want).abs()),
        4..=8 if bits & MINMAX != 0 => zeros,
        // A zero for a factor's NaN. (In row 11 the loose maximum makes both factors what the converter
        // calls numbers. Metal's compiler would drop a test there, so that product stays as it was.)
        9..=11 if bits & TESTED_MUL != 0 => zeros || nan(want) && zero(got),
        // A zero times an infinity from memory gives a NaN; beside the inverse root of zero, which
        // the program makes itself, the test stays.
        9 if bits & LEGACY_MUL != 0 => zeros || zero(a) || zero(b),
        10 | 11 if bits & LEGACY_MUL != 0 => zeros || !finite(b),
        11 => zeros && bits & MINMAX != 0,
        // The inverse of row 9's: of its zero for a NaN, and of a product too small for a number.
        12 => {
            let none = zero(a) || zero(b);
            let small = !none && (value(a) * value(b)).abs() < 1.2e-38;
            bits & TESTED_MUL != 0 && (nan(want) || small && !finite(want)) && got & 0x7FFF_FFFF == 0x7F80_0000
                || bits & LEGACY_MUL != 0 && none
                || bits & MATH != 0 && (none || small || zeros || near(value(want).abs()))
        }
        _ => false,
    }
}

const EDGES: &[u32] = &[
    0, 0x8000_0000, 1, 0x807F_FFFF, 0x0080_0000, 0x8080_0000, 0x1F80_0000, 0xA000_0000, 0x3E80_0000,
    0x3F00_0000, 0xBF00_0000, 0x3F7F_FFFF, 0x3F80_0000, 0xBF80_0000, 0x3F80_0001, 0x4000_0000,
    0xC000_0000, 0x4080_0000, 0x40A0_0000, 0x5F80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000,
    0xFF80_0000, 0x7FC0_0000,
];

#[test]
fn inexact_forms_stay_near_the_exact_ones() {
    if super::ran_without_shader_opt("loose_math_tests::inexact_forms_stay_near_the_exact_ones") { return; }
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let made = |shader_opt| translate_io(RESULTS, 4, 0, 64, Options { shader_opt, ..shaders::options() });
    let exact = made(0);
    let loose = [LEGACY_MUL, MATH, MINMAX, LEGACY_MUL | MATH | MINMAX, TESTED_MUL, TESTED_MUL | MATH | MINMAX]
        .map(|bits| (bits, made(bits)));
    assert!(loose.iter().all(|(_, cs)| cs.dxil != exact.dxil));
    let mut x = 0x2545_F491u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    // Every pair of edges with an edge, then random floats, half of them of ordinary size.
    let mut cases: Vec<[u32; 3]> = Vec::new();
    for &a in EDGES {
        cases.extend(EDGES.iter().map(|&b| [a, b, 0]));
    }
    for case in &mut cases {
        case[2] = EDGES[next() as usize % EDGES.len()];
    }
    while cases.len() < 64 * 128 {
        let ordinary = |x: u32| x & 0x83FF_FFFF | 0x3C00_0000;
        let case = [next(), next(), next()];
        cases.push(if cases.len() % 2 == 0 { case.map(ordinary) } else { case });
    }
    let ([s0, s1], [s2, s3]) = (halves(VA_A), halves(VA_A + 0x4_0000));
    for group in cases.chunks(64) {
        let src: Vec<u32> = (0..3).flat_map(|k| group.iter().map(move |c| c[k])).collect();
        f.put(SRC, &src);
        let mut run = |cs| {
            dispatch(&mut t, cs, &[s0, s1, s2, s3], false);
            f.get(DST, ROWS * 64)
        };
        let want = run(&exact);
        for (bits, cs) in &loose {
            for (i, (&w, &g)) in want.iter().zip(&run(cs)).enumerate() {
                let (row, case) = (i / 64, group[i % 64]);
                assert!(may(*bits, row, case, w, g), "bits {bits}, row {row} of {case:x?}: {g:08x}, not {w:08x}");
            }
        }
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

//! `BAREMETAL_SHADER_OPT` bit 524288 on Metal (#745, `bitcode/legacy_mul.rs` in
//! `baremetal_shader`): `v_mul_legacy_f32` shortened gives the bits of the full form, for factors of
//! every known kind and any other. A synthetic program of our own (assembled with `llvm-mc
//! -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`). Skipped without the Metal Shader Converter.

use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use baremetal_shader::emit::Options;

/// Pool offset of `src`, at `VA_A`.
const SRC: usize = 0x2_0000;
/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
const ROWS: usize = 23;

/// `v2` and `v3` are any floats; `v10` to `v21` are made of them; each product goes to its own
/// 64-dword row of `dst`.
#[rustfmt::skip]
const PRODUCTS: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xDC30_8000, 0x0200_0001, // global_load_dword v2, v1, s[0:1]
    0xDC30_8100, 0x0300_0001, // global_load_dword v3, v1, s[0:1] offset:256
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xD510_800A, 0x0202_0502, // v_max_f32_e64 v10, v2, v2 clamp
    0xD557_000B, 0x03D9_EB02, // v_med3_f32 v11, v2, -2.0, 4.0
    0x7E18_0D02, // v_cvt_f32_u32_e32 v12, v2
    0x201A_04F0, // v_max_f32_e32 v13, 0.5, v2
    0x1E1C_1AF6, // v_min_f32_e32 v14, 4.0, v13
    0x7E1E_4102, // v_fract_f32_e32 v15, v2
    0x7E20_6B0A, // v_sin_f32_e32 v16, v10
    0x7E22_5D0E, // v_rsq_f32_e32 v17, v14
    0x7E24_670A, // v_sqrt_f32_e32 v18, v10
    0x0626_1D0B, // v_add_f32_e32 v19, v11, v14
    0x0E28_270B, // v_mul_legacy_f32_e32 v20, v11, v19
    0x0E2A_0702, // v_mul_legacy_f32_e32 v21, v2, v3
    0x0E2C_0702, // v_mul_legacy_f32_e32 v22, v2, v3
    0xDC70_8000, 0x0002_1601, // global_store_dword v1, v22, s[2:3]
    0x0E2C_070A, // v_mul_legacy_f32_e32 v22, v10, v3
    0xDC70_8100, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:256
    0x0E2C_070B, // v_mul_legacy_f32_e32 v22, v11, v3
    0xDC70_8200, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:512
    0x0E2C_070C, // v_mul_legacy_f32_e32 v22, v12, v3
    0xDC70_8300, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:768
    0x0E2C_070D, // v_mul_legacy_f32_e32 v22, v13, v3
    0xDC70_8400, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1024
    0x0E2C_070E, // v_mul_legacy_f32_e32 v22, v14, v3
    0xDC70_8500, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1280
    0x0E2C_070F, // v_mul_legacy_f32_e32 v22, v15, v3
    0xDC70_8600, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1536
    0x0E2C_0710, // v_mul_legacy_f32_e32 v22, v16, v3
    0xDC70_8700, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1792
    0x4A02_02FF, 0x0000_0800, // v_add_nc_u32_e32 v1, 0x800, v1
    0x0E2C_0711, // v_mul_legacy_f32_e32 v22, v17, v3
    0xDC70_8000, 0x0002_1601, // global_store_dword v1, v22, s[2:3]
    0x0E2C_0712, // v_mul_legacy_f32_e32 v22, v18, v3
    0xDC70_8100, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:256
    0x0E2C_0713, // v_mul_legacy_f32_e32 v22, v19, v3
    0xDC70_8200, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:512
    0x0E2C_0714, // v_mul_legacy_f32_e32 v22, v20, v3
    0xDC70_8300, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:768
    0x0E2C_0715, // v_mul_legacy_f32_e32 v22, v21, v3
    0xDC70_8400, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1024
    0x0E2C_0502, // v_mul_legacy_f32_e32 v22, v2, v2
    0xDC70_8500, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1280
    0xD507_0216, 0x4202_0502, // v_mul_legacy_f32_e64 v22, v2, -|v2|
    0xDC70_8600, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1536
    0x0E2C_1D0B, // v_mul_legacy_f32_e32 v22, v11, v14
    0xDC70_8700, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1792
    0x4A02_02FF, 0x0000_0800, // v_add_nc_u32_e32 v1, 0x800, v1
    0x0E2C_2914, // v_mul_legacy_f32_e32 v22, v20, v20
    0xDC70_8000, 0x0002_1601, // global_store_dword v1, v22, s[2:3]
    0x0E2C_06F0, // v_mul_legacy_f32_e32 v22, 0.5, v3
    0xDC70_8100, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:256
    0x0E2C_06FF, 0xFF7F_FFFF, // v_mul_legacy_f32_e32 v22, 0xff7fffff, v3
    0xDC70_8200, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:512
    0x0E2C_0680, // v_mul_legacy_f32_e32 v22, 0, v3
    0xDC70_8300, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:768
    0x0E2C_06FF, 0x7F80_0000, // v_mul_legacy_f32_e32 v22, 0x7f800000, v3
    0xDC70_8400, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1024
    0x0E2C_0681, // v_mul_legacy_f32_e32 v22, 1, v3
    0xDC70_8500, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1280
    0x0E2C_050A, // v_mul_legacy_f32_e32 v22, v10, v2
    0xDC70_8600, 0x0002_1601, // global_store_dword v1, v22, s[2:3] offset:1536
    0xBF81_0000, // s_endpgm
];

const EDGES: &[u32] = &[
    0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF, 0x0080_0000, 0x8080_0000, 0x0080_0001,
    0x0100_0000, 0x1F80_0000, 0x2000_0000, 0xA000_0000, 0x3E80_0000, 0x3F00_0000, 0xBF00_0000,
    0x3F7F_FFFF, 0x3F80_0000, 0xBF80_0000, 0x3F80_0001, 0x4000_0000, 0xC000_0000, 0x4080_0000,
    0x4F80_0000, 0x5F80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000,
    0xFFC0_0000, 0x7F80_0001,
];

#[test]
fn shorter_legacy_products_give_the_full_forms_bits() {
    if super::ran_without_shader_opt("legacy_mul_tests::shorter_legacy_products_give_the_full_forms_bits") { return; }
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let made = |short_legacy_mul| translate_io(PRODUCTS, 4, 0, 64, Options { short_legacy_mul, ..shaders::options() });
    let (full, short) = (made(false), made(true));
    assert_ne!(short.dxil, full.dxil);
    // BAREMETAL_SHADER_OPT_B's way to it.
    let second = translate_io(PRODUCTS, 4, 0, 64, Options { shader_opt: 524288, ..shaders::options() });
    assert_eq!(second.dxil, short.dxil);
    // Every pair of edges, then random pairs, one in four of them multiplying to about the
    // smallest normal float.
    let mut cases: Vec<[u32; 2]> = EDGES.iter().flat_map(|&a| EDGES.iter().map(move |&b| [a, b])).collect();
    let mut x = 0x2545_F491u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    while cases.len() < 64 * 512 {
        let (a, b) = (next(), next());
        let tiny = b & 0x807F_FFFF | 128u32.saturating_sub(a >> 23 & 0xFF) << 23;
        cases.push([a, if cases.len() % 4 == 0 { tiny } else { b }]);
    }
    let ([s0, s1], [s2, s3]) = (halves(VA_A), halves(VA_A + 0x4_0000));
    let is_nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    let mut results = std::collections::HashSet::new();
    for group in cases.chunks(64) {
        let src: Vec<u32> = (0..2).flat_map(|k| group.iter().map(move |c| c[k])).collect();
        f.put(SRC, &src);
        let mut run = |cs| {
            dispatch(&mut t, cs, &[s0, s1, s2, s3], false);
            f.get(DST, ROWS * 64)
        };
        let (want, got) = (run(&full), run(&short));
        for (i, (&w, &g)) in want.iter().zip(&got).enumerate() {
            let (row, case) = (i / 64, group[i % 64]);
            assert!(w == g || is_nan(w) && is_nan(g), "row {row} of {case:x?}: {g:08x}, not {w:08x}");
            results.insert(w);
        }
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert!(results.len() > 100_000 && results.contains(&0x8000_0000) && results.iter().any(|&r| is_nan(r)));
}

//! Float to integer of a NaN and of values out of range on Metal. On the hardware
//! `v_cvt_u32_f32` and `v_cvt_i32_f32` saturate and give 0 for a NaN; `v_cvt_flr_i32_f32` and
//! `v_cvt_rpi_i32_f32` saturate and give a NaN the end of its sign (the models of
//! `semantics_tests`). A bare `fptoui`/`fptosi` is poison there: an operand the converter sees
//! at compile time must not lose the store. Each case once with the operand a constant, once
//! loaded. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`; the 64 loaded operands 1792 bytes after it.
const DST: usize = 0x6_0000;
const SRC: usize = DST + 1792;

/// `v_cvt_* v3, v2` (VOP1, gfx1030).
const OPS: [(&str, u32); 4] = [
    ("v_cvt_u32_f32", 0x7E06_0F02),
    ("v_cvt_i32_f32", 0x7E06_1102),
    ("v_cvt_flr_i32_f32", 0x7E06_1B02),
    ("v_cvt_rpi_i32_f32", 0x7E06_1902),
];

fn nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

fn want(op: &str, x: u32) -> u32 {
    let x = if x & 0x7F80_0000 == 0 {
        x & 0x8000_0000
    } else {
        x
    };
    let f = f64::from(f32::from_bits(x));
    let (i32_lo, i32_hi) = (f64::from(i32::MIN), f64::from(i32::MAX));
    match op {
        "v_cvt_u32_f32" if nan(x) => 0,
        "v_cvt_u32_f32" => f.trunc().clamp(0.0, f64::from(u32::MAX)) as u32,
        "v_cvt_i32_f32" if nan(x) => 0,
        "v_cvt_i32_f32" => f.trunc().clamp(i32_lo, i32_hi) as i32 as u32,
        _ if nan(x) => {
            if x >> 31 != 0 {
                0x8000_0000
            } else {
                0x7FFF_FFFF
            }
        }
        "v_cvt_flr_i32_f32" => f.floor().clamp(i32_lo, i32_hi) as i32 as u32,
        _ => (f + 0.5).floor().clamp(i32_lo, i32_hi) as i32 as u32,
    }
}

const CASES: [u32; 10] = [
    0x7FC0_0000, // NaN
    0xFFC0_0000, // -NaN
    0x7F80_0000, // +inf
    0xFF80_0000, // -inf
    0x4F80_0000, // 2^32
    0xCF80_0000, // -2^32
    0x4F00_0000, // 2^31
    0xBFC0_0000, // -1.5
    0x4020_0000, // 2.5
    0x3F80_0000, // 1.0
];

const STORE: [u32; 3] = [
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xDC70_8000,
    0x0002_0301, // global_store_dword v1, v3, s[2:3]
];

#[test]
fn float_to_int_of_nan_and_out_of_range_saturates_as_the_hardware_does() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    let mut wrong = Vec::new();
    let mut checked = 0;
    for (op, enc) in OPS {
        // A constant operand per program.
        for &x in &CASES {
            let mut w = vec![0x7E04_02FF, x, enc];
            w.extend(STORE);
            w.push(0xBF81_0000);
            let cs = translate_io(&w, 5, 0, 64, shaders::options());
            f.put(DST, &[CANARY; 64]);
            dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
            assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
            let g = f.get(DST, 64);
            let e = want(op, x);
            checked += 1;
            if g.iter().any(|&v| v != e) {
                wrong.push(format!(
                    "{op} of constant {x:#010x}: got {:#010x}, want {e:#010x}",
                    g[0]
                ));
            }
        }
        // The same operands loaded, one per lane.
        let w = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xDC30_8700,
            0x0202_0001, // global_load_dword v2, v1, s[2:3] offset:1792
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            enc,
            0xDC70_8000,
            0x0002_0301, // global_store_dword v1, v3, s[2:3]
            0xBF81_0000,
        ];
        let cs = translate_io(&w, 5, 0, 64, shaders::options());
        let mut src = CASES.to_vec();
        src.resize(64, 0);
        f.put(SRC, &src);
        f.put(DST, &[CANARY; 64]);
        dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let g = f.get(DST, 64);
        for (i, &x) in CASES.iter().enumerate() {
            let e = want(op, x);
            checked += 1;
            if g[i] != e {
                wrong.push(format!(
                    "{op} of loaded {x:#010x}: got {:#010x}, want {e:#010x}",
                    g[i]
                ));
            }
        }
    }
    eprintln!("{checked} cases, {} wrong", wrong.len());
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

//! The loose bits of `BAREMETAL_SHADER_OPT` (`fast_math.rs`, `bitcode/legacy_mul.rs`; #745): which
//! operations each changes, and which programs none does. Values: `baremetal-gpu`
//! `loose_math_tests`.
use super::Lowered;
use super::shader_opt::{BITS, LOOSE_LEGACY_MUL, LOOSE_MATH, LOOSE_MINMAX, TESTED_LEGACY_MUL};
use crate::ShaderError;
use crate::emit::Options;
use crate::emit::console_tests::{lower_body, lower_body_options};
use crate::emit::export_tests::{element, lowered};
use crate::native::{HwStage, StageIo};

/// The DXIL `lower` makes with `bits` set.
fn dxil(bits: u32, lower: impl Fn() -> Result<Lowered, ShaderError>) -> Vec<u8> {
    let old = BITS.replace(Some(bits));
    let made = lower();
    BITS.set(old);
    made.unwrap().dxil
}

#[test]
fn each_loose_bit_changes_its_own_operations() {
    // `v2` from `v0` and `v1`, and the bits that change it.
    for (name, op, bits) in [
        ("v_mul_legacy_f32 v2, v0, v1", &[0x0E04_0300][..], TESTED_LEGACY_MUL | LOOSE_LEGACY_MUL | LOOSE_MATH),
        ("v_mul_f32 v2, v0, v1", &[0x1004_0300], LOOSE_MATH),
        ("v_add_f32 v2, v0, v1", &[0x0604_0300], LOOSE_MATH),
        ("v_rcp_f32 v2, v0", &[0x7E04_5500], LOOSE_MATH),
        ("v_max_f32 v2, v0, v1", &[0x2004_0300], LOOSE_MINMAX),
        ("v_med3_f32 v2, v0, 0, 1.0", &[0xD557_0002, 0x03C9_0100], LOOSE_MINMAX),
        ("v_fract_f32 v2, v0", &[0x7E04_4100], 0),
        ("v_cmp_lt_f32 vcc, v0, v1; v_cndmask_b32 v2, v0, v1, vcc", &[0x7C02_0300, 0x0204_0300], 0),
    ] {
        let mut body = vec![0x3A02_00AA]; // v_xor_b32 v1, 42, v0
        body.extend(op);
        let made = |bits| dxil(bits, || lower_body(&body, 64, false));
        let exact = made(0);
        for bit in [TESTED_LEGACY_MUL, LOOSE_LEGACY_MUL, LOOSE_MATH, LOOSE_MINMAX] {
            assert_eq!(made(bit) != exact, bits & bit != 0, "{name}, bit {bit}");
        }
    }
}

#[test]
fn exact_maths_leaves_out_every_loose_bit() {
    // v_xor_b32 v1, 42, v0; v_mul_legacy_f32 v2, v0, v1; v_add_f32 v2, v2, v1; v_max_f32 v2, v2, v1
    let body = [0x3A02_00AA, 0x0E04_0300, 0x0604_0302, 0x2004_0302];
    let made = |bits, exact_maths| {
        let options = Options { exact_maths, shader_opt: bits, ..Options::default() };
        dxil(bits, || lower_body_options(&body, 64, 0, options))
    };
    for bit in [TESTED_LEGACY_MUL, LOOSE_LEGACY_MUL, LOOSE_MATH, LOOSE_MINMAX] {
        assert_ne!(made(bit, false), made(0, false), "bit {bit}");
        assert_eq!(made(bit, true), made(0, false), "bit {bit}");
    }
}

/// The tested multiply gives 0 for a NaN, and a test of the two apart may be the title's own mark.
#[test]
fn a_program_that_tells_a_nan_from_a_zero_keeps_its_multiplies() {
    for (name, test, stays) in [
        ("v_cmp_class_f32 vcc, v0, 3", &[0xD488_006A, 0x0201_0700][..], true),
        ("v_cmp_class_f32 vcc, v0, 0x1f8", &[0xD488_006A, 0x0201_FF00, 0x1F8], true),
        ("v_cmp_class_f32 vcc, v0, v1", &[0x7D10_0300], true),
        ("v_cmp_class_f32 vcc, v0, 0x204", &[0xD488_006A, 0x0201_FF00, 0x204], false),
    ] {
        let mut body = vec![0x3A02_00AA, 0x0E04_0300]; // v_xor_b32 v1, 42, v0; v_mul_legacy_f32 v2, v0, v1
        body.extend(test);
        body.push(0x0204_0500); // v_cndmask_b32 v2, v0, v2, vcc
        let made = |bits| dxil(bits, || lower_body(&body, 64, false));
        assert_eq!(made(TESTED_LEGACY_MUL) == made(0), stays, "{name}");
    }
}

/// Another pass may draw the same surface and test its depth for equality.
#[test]
fn programs_that_place_a_vertex_or_write_depth_stay_exact() {
    let pixel = || StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] };
    let vertex = || StageIo::Vs { inputs: vec![], outputs: vec![] };
    let colour = element("SV_Target", 0, 16, 0, 4, false);
    let depth = element("SV_Depth", 0, 17, 0, 1, false);
    let position = element("SV_Position", 0, 3, 0, 4, false);
    const COLOUR: [u32; 2] = [0xF800_180F, 0x0404_0404]; // exp mrt0 v4, v4, v4, v4 done vm
    const DEPTH: [u32; 2] = [0xF800_0081, 0x0000_0004]; // exp mrtz v4, off, off, off
    const POSITION: [u32; 2] = [0xF800_08CF, 0x0404_0404]; // exp pos0 v4, v4, v4, v4 done
    for (stage, io, exports, outputs, loose) in [
        (HwStage::Ps, &pixel as &dyn Fn() -> StageIo, &[COLOUR][..], vec![colour.clone()], true),
        (HwStage::Ps, &pixel, &[DEPTH, COLOUR], vec![colour, depth], false),
        (HwStage::Vs, &vertex, &[POSITION], vec![position], false),
    ] {
        let mut words = vec![
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0x7E02_02F0, // v_mov_b32 v1, 0.5
            0x1004_0300, // v_mul_f32 v2, v0, v1
            0x0E06_0500, // v_mul_legacy_f32 v3, v0, v2
            0x2008_0303, // v_max_f32 v4, v3, v1
        ];
        words.extend(exports.concat());
        words.push(0xBF81_0000); // s_endpgm
        let made = |bits| dxil(bits, || lowered(stage, io(), &words, outputs.clone(), vec![]));
        for bit in [TESTED_LEGACY_MUL, LOOSE_LEGACY_MUL, LOOSE_MATH, LOOSE_MINMAX] {
            assert_eq!(made(bit) != made(0), loose, "{stage:?}, {} exports, bit {bit}", exports.len());
        }
    }
}

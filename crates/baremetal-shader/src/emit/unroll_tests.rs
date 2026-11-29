//! Pins for `unroll.rs`: a title barrier in a loop of a constant trip count, unrolled, on
//! hand-assembled programs.

use super::unroll::barrier_loops;
use super::{Options, lower};
use crate::ShaderError;
use crate::dxbc::Container;
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_NOP: u32 = 0xBF80_0000;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A wave64 program of `threads` lanes with LDS, as the native host translates it.
fn emit(words: &[u32], threads: u32) -> Result<super::HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 5,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 5 << 1, threads: [threads, 1, 1] }),
        code: bytes(words),
    };
    let p = ir::build(&native.code, true, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let c = Container::parse(&empty)?;
    super::emit_with(&c, &native, &p, &st, &io, &res, Options { wave32_host: true, ..Options::default() })
}

/// `s33` counts from `start` to 2 around a barrier and, in the lanes below 40, an LDS add of a
/// whole-wave vote (a cross-lane operation in divergent code: the scheduled form, which puts a
/// group barrier only where every thread arrives once).
fn counted(start: u32, limit_word: u32) -> Vec<u32> {
    vec![
        0xBEA1_0300 | start, // s_mov_b32 s33, start
        0x7E02_0280,         // v_mov_b32 v1, 0
        0x7E04_0281,         // v_mov_b32 v2, 1
        // loop (byte 12):
        0xBE9C_047E, // s_mov_b64 s[28:29], exec
        0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
        0xBF88_0005, // s_cbranch_execz over the add
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE82_106A, // s_bcnt1_i32_b64 s2, vcc
        0x7E04_0202, // v_mov_b32 v2, s2
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0xBEFE_041C, // s_mov_b64 exec, s[28:29]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x8121_8121, // s_add_i32 s33, s33, 1
        limit_word,  // s_cmp_eq_u32 s33, 2 (or another compare)
        0xBF84_FFF2, // s_cbranch_scc0 loop
        S_ENDPGM,
    ]
}

const CMP_EQ_2: u32 = 0xBF06_8221; // s_cmp_eq_u32 s33, 2

#[test]
fn a_counted_loop_with_a_barrier_is_copied_once_a_trip() {
    let w = counted(0x80, CMP_EQ_2); // s33 = 0: two trips
    let got = barrier_loops(&bytes(&w), true, 16).expect("unrolled");
    let mut want = w[..3].to_vec();
    for _ in 0..2 {
        want.extend(&w[3..17]);
        *want.last_mut().unwrap() = S_NOP;
    }
    want.push(S_ENDPGM);
    assert_eq!(got, bytes(&want));
    // s33 = 1: one trip, the back branch dropped.
    let one = barrier_loops(&bytes(&counted(0x81, CMP_EQ_2)), true, 16).expect("unrolled");
    assert_eq!(one.len(), w.len() * 4);
}

/// [`counted`] with `start` in place of its first word and `step` in place of its `s_add_i32`.
fn stepped(start: u32, step: u32, limit_word: u32) -> Vec<u32> {
    let mut w = counted(0x80, limit_word);
    w[0] = start;
    w[14] = step;
    w
}

#[test]
fn a_loop_halving_its_counter_is_copied_once_a_trip() {
    // From 512 by `s_lshr_b32` until 0: 10 trips (more than 8, the limit before #288).
    let lshr = stepped(0xB021_0200, 0x9021_8121, 0xBF06_8021);
    // From 48 by `s_ashr_i32` while not below 6: 4 trips.
    let ashr = stepped(0xBEA1_03B0, 0x9121_8121, 0xBF04_8621);
    for (w, trips) in [(lshr, 10), (ashr, 4)] {
        let got = barrier_loops(&bytes(&w), true, 16).expect("unrolled");
        let mut want = w[..3].to_vec();
        for _ in 0..trips {
            want.extend(&w[3..17]);
            *want.last_mut().unwrap() = S_NOP;
        }
        want.push(S_ENDPGM);
        assert_eq!(got, bytes(&want), "{trips} trips");
    }
    // An arithmetic shift of a negative counter keeps its sign: -16 >> 1 is below 6 at once (one
    // trip), where a logical shift would make it huge.
    let negative = stepped(0xBEA1_03D0, 0x9121_8121, 0xBF04_8621); // s_mov_b32 s33, -16
    let one = barrier_loops(&bytes(&negative), true, 16).expect("unrolled");
    assert_eq!(one.len(), negative.len() * 4);
}

#[test]
fn a_loop_whose_trips_are_not_constant_is_kept() {
    // s33 starts at the user SGPR s4 (`s_mov_b32 s33, s4`): each group may differ.
    let mut w = counted(0, CMP_EQ_2);
    w[0] = 0xBEA1_0304;
    assert_eq!(barrier_loops(&bytes(&w), true, 16), None);
    // `s_cmp_eq_u32 s33, 64` from 0: more trips than are copied.
    assert_eq!(barrier_loops(&bytes(&counted(0x80, 0xBF06_C021)), true, 16), None);
}

#[test]
fn a_counted_barrier_loop_in_a_group_of_two_console_waves_translates() {
    let w = counted(0x80, CMP_EQ_2);
    // Refused as before when the loop is not unrolled (its trip count is the user SGPR s4).
    let mut open = w.clone();
    open[0] = 0xBEA1_0304;
    let refused = emit(&open, 128).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(refused.contains(lower::UNPROVED_TITLE_BARRIER), "{refused}");
    emit(&w, 128).expect("translates unrolled");
}


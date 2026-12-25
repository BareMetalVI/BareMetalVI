//! A mesh program's first-lane reads without the hand-over between the halves of its console wave
//! (`bitcode/same_lanes.rs`, #745): gone where every lane holds the value already, and today's
//! program where one may not. The emitted graphs run in the test executor, in both arrival orders
//! of the host waves. Hand-assembled programs (`llvm-mc -mcpu=gfx1030` encodings).
use super::gfx_refusal_tests::lower_ms_with;
use super::lower::{Lowered, SHADER_OPT_BITS};
use crate::native::{RootParam, RootType};

const SAME: u32 = 67108864;
const CHECK: u32 = 268435456;

/// Two console waves: `v0` the lane, `v2` 8, `s[4:7]` the buffer view of the table in `s8`, root
/// constants [`USER`] in `s9` to `s11`.
const START: [u32; 11] = [
    0xBEFE_04C1, // s_mov_b64 exec, -1
    0xD765_0000, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0xD766_0000, 0x0202_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
    0xBE82_0308, // s_mov_b32 s2, s8
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF408_0101, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[2:3], 0x0
    0x7E04_0288, // v_mov_b32 v2, 8
    0x7E02_0282, // v_mov_b32 v1, 2
];
const USER: [u32; 4] = [0, 6, 17, 40];
/// The buffer, whose first two dwords are also the check's counts.
const MEMORY: [u32; 4] = [0, 0, 21, 5];

/// The vertex output is `v1` of the console wave's first lane, or (`own`) each lane's.
fn program(body: &[u32], own: bool) -> Vec<u32> {
    let read: &[u32] = if own {
        &[0x7E12_0301] // v_mov_b32 v9, v1
    } else {
        &[0x7E28_0501, 0x7E12_0214] // v_readfirstlane_b32 s20, v1; v_mov_b32 v9, s20
    };
    let exports = [
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_020F, 0x0909_0909, // exp param0 v9, v9, v9, v9
        0xF800_0941, 0x0000_0000, // exp prim v0, off, off, off done
        0xF800_08CF, 0x0707_0707, // exp pos0 v7, v7, v7, v7 done
        0xBF81_0000, // s_endpgm
    ];
    [&START, body, read, &exports].concat()
}

fn lowered(body: &[u32], own: bool, bits: u32) -> Lowered {
    let param = |root, sgprs, user_data| RootParam {
        root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot: 0,
    };
    let layout = vec![param(RootType::Table, 1, 0), param(RootType::Constants, 3, 1)];
    SHADER_OPT_BITS.set(Some(bits));
    let l = lower_ms_with(&program(body, own), layout, true);
    SHADER_OPT_BITS.set(None);
    l.unwrap_or_else(|e| panic!("{body:x?}: {e}"))
}

/// The vertices' values, the group barriers, and the check's counts: lanes that differed, checks.
fn run(l: &Lowered, reverse: bool) -> (Vec<u32>, usize, [u32; 2]) {
    let r = l.values.as_ref().unwrap().run_with_user_data(128, &MEMORY, reverse, &USER);
    ((0..128).map(|t| r.vertices[&(1, 0, t)]).collect(), r.barriers, [0, 1].map(|at| r.memory[&at]))
}

#[test]
fn a_value_every_lane_holds_needs_no_hand_over() {
    let cases: [(&str, u32, &[u32]); 4] = [
        ("a root constant", 1, &[0x7E02_0209]), // v_mov_b32 v1, s9
        ("maths on an earlier read", 2, &[
            0x7E02_0209, // v_mov_b32 v1, s9
            0x4A02_020A, // v_add_nc_u32 v1, s10, v1
            0x7E18_0501, // v_readfirstlane_b32 s12, v1
            0xD569_0001, 0x0200_120C, // v_mul_lo_u32 v1, s12, s9
        ]),
        ("memory the program only reads", 1, &[0xE030_1000, 0x8001_0102]), // buffer_load_dword v1, v2, s[4:7], 0 offen
        ("a branch every lane takes alike", 1, &[
            0xBF06_8509, // s_cmp_eq_u32 s9, 5
            0xBF85_0002, // s_cbranch_scc1 +2
            0x7E02_020A, // v_mov_b32 v1, s10
            0xBF82_0001, // s_branch +1
            0x7E02_020B, // v_mov_b32 v1, s11
        ]),
    ];
    for (name, reads, body) in cases {
        let [off, on, checked] = [0, SAME, SAME | CHECK].map(|bits| lowered(body, false, bits));
        assert_eq!((off.same_lanes, on.same_lanes, checked.same_lanes), ([0, 0], [reads as usize, 0], [reads as usize, 0]), "{name}");
        for reverse in [false, true] {
            let (want, barriers, _) = run(&off, reverse);
            assert_eq!(barriers, 2 * reads as usize, "{name}");
            assert_eq!(run(&on, reverse), (want.clone(), 0, [0, 0]), "{name}, reverse {reverse}");
            assert_eq!(run(&checked, reverse), (want, barriers, [0, reads]), "{name}, reverse {reverse}: the check");
        }
    }
}

#[test]
fn a_value_lanes_may_not_share_keeps_the_hand_over() {
    // Whether the lanes of a wave hold different values in the end, and the program.
    let cases: [(&str, bool, &[u32]); 8] = [
        ("the lane", true, &[0x7E02_0300]), // v_mov_b32 v1, v0
        ("a choice by lane", true, &[
            0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
            0xD501_0001, 0x01A9_0A83, // v_cndmask_b32 v1, 3, 5, vcc
        ]),
        ("a write some lanes make", true, &[
            0x7D82_0094, // v_cmp_lt_u32 vcc, 20, v0
            0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
            0x7E02_0287, // v_mov_b32 v1, 7
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        ]),
        ("a branch by lane", true, &[
            0x7D82_0094, 0xBE8E_246A,
            0xBF88_0001, // s_cbranch_execz +1
            0x7E02_0287, 0xBEFE_040E,
        ]),
        // Under a branch a first-lane read is one half's: lane 0's or lane 32's.
        ("a read of half the wave", true, &[
            0xBE90_0380, // s_mov_b32 s16, 0
            0xBF06_8509, // s_cmp_eq_u32 s9, 5
            0xBF85_0001, // s_cbranch_scc1 +1
            0x7E20_0500, // v_readfirstlane_b32 s16, v0
            0x7E02_0210, // v_mov_b32 v1, s16
        ]),
        ("a condition made from one", true, &[
            0xBE90_0380, 0xBF06_8509, 0xBF85_0001, 0x7E20_0500,
            0xBF08_9410, // s_cmp_gt_u32 s16, 20
            0x8511_8483, // s_cselect_b32 s17, 3, 4
            0x7E02_0211, // v_mov_b32 v1, s17
        ]),
        // Alike, but not proven: what a loop carries, and any read of a program that writes.
        ("a loop's value", false, &[
            0xBE92_0380, // s_mov_b32 s18, 0
            0x8012_8112, // s_add_u32 s18, s18, 1
            0xBF0A_0912, // s_cmp_lt_u32 s18, s9
            0xBF85_FFFD, // s_cbranch_scc1 -3
            0x7E02_0212, // v_mov_b32 v1, s18
        ]),
        ("a program that writes memory", false, &[
            0xE070_1000, 0x8001_0002, // buffer_store_dword v0, v2, s[4:7], 0 offen
            0x7E02_0209, // v_mov_b32 v1, s9
        ]),
    ];
    for (name, differ, body) in cases {
        let [off, on, checked] = [0, SAME, SAME | CHECK].map(|bits| lowered(body, false, bits));
        assert_eq!((on.same_lanes, checked.same_lanes), ([0, 1], [0, 1]), "{name}");
        assert_eq!(on.dxil, off.dxil, "{name}: today's program");
        for reverse in [false, true] {
            let today = run(&off, reverse);
            let want = &today.0;
            assert!(want.chunks(64).all(|w| w.iter().all(|x| *x == w[0])), "{name}: one value a wave");
            let own = run(&lowered(body, true, 0), reverse).0;
            assert_eq!(own != *want, differ, "{name}: what the lanes hold themselves");
            assert_eq!(run(&checked, reverse), today, "{name}: nothing to check");
        }
    }
}

/// The one thing the proof takes on trust is that memory the program only reads stays as it is
/// while it runs. Here the check's own count changes it: the first read's check adds 1 to dword 1,
/// which the lanes then load, some before and some after.
#[test]
fn the_check_counts_lanes_that_differ() {
    let body = [
        0x7E02_0209, // v_mov_b32 v1, s9
        0x7E18_0501, // v_readfirstlane_b32 s12, v1
        0xE030_0004, 0x8001_0100, // buffer_load_dword v1, off, s[4:7], 0 offset:4
    ];
    let checked = lowered(&body, false, SAME | CHECK);
    assert_eq!(checked.same_lanes, [2, 0]);
    let differ = [false, true].map(|reverse| {
        let (got, _, [differ, checks]) = run(&checked, reverse);
        assert!(got.chunks(64).all(|w| w.iter().all(|x| *x == w[0])), "the hand-over is still there");
        assert_eq!(checks, 2);
        differ
    });
    assert!(differ.iter().any(|&n| n > 0), "{differ:?}");
}

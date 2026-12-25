//! Branches each lane decides alone (`lower/lone_skip.rs`, #745) against the shared answer: the
//! emitted graphs of both run in the test executor, in both arrival orders of the host waves.
use super::Options;
use super::console_tests::lower_body_options;
use super::lower::{Lowered, SHADER_OPT_BITS};
use crate::ShaderError;

/// `body` with or without the option, whatever `BAREMETAL_SHADER_OPT` says.
fn lower(body: &[u32], threads: u32, lone_skips: bool) -> Result<Lowered, ShaderError> {
    SHADER_OPT_BITS.set(Some(0));
    let l = lower_body_options(body, threads, 0, Options { lone_skips, ..Options::default() });
    SHADER_OPT_BITS.set(None);
    l
}

/// `s9`: lane 40's `v0` in the first console wave, 77 in the second. The exchange under a branch
/// brings the console flow, and that branch must keep the shared answer.
const LANE_40: [u32; 8] = [
    0xBE89_03FF, 77, // s_mov_b32 s9, 77
    below(60),
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz +2
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0xBEFE_040A, // s_mov_b64 exec, s[10:11]
];

/// Runs `body` with and without the option, for one console wave, two (if-conversion), and two
/// with `body` in a loop of two passes (the schedule). Returns how many branches each lane
/// decided, which must be the same in all three.
fn compare(name: &str, body: &[u32]) -> usize {
    let mut looped = vec![0xBE8E_0382]; // s_mov_b32 s14, 2
    looped.extend(body);
    looped.extend([
        0x808E_810E, // s_sub_u32 s14, s14, 1
        0xBF07_800E, // s_cmp_lg_u32 s14, 0
        0xBF85_0000 | (0x1_0000 - (body.len() as u32 + 3)), // s_cbranch_scc1 body
    ]);
    let mut counts = Vec::new();
    for (form, body, threads) in [("one wave", body, 64), ("two waves", body, 128), ("loop", &looped, 128)] {
        let (shared, lone) = match (lower(body, threads, false), lower(body, threads, true)) {
            (Ok(a), Ok(b)) => (a, b),
            (a, b) => {
                assert_eq!(a.err().map(|e| e.to_string()), b.err().map(|e| e.to_string()), "{name}, {form}");
                continue;
            }
        };
        assert!(shared.console_flow && lone.console_flow, "{name}, {form}");
        assert_eq!(shared.lone_skips, 0);
        if lone.lone_skips == 0 {
            assert_eq!(shared.dxil, lone.dxil, "{name}, {form}: nothing proven, nothing changed");
        }
        counts.push(lone.lone_skips);
        for reverse in [false, true] {
            let run = |l: &Lowered| l.values.as_ref().unwrap().run(threads as usize, &[], reverse);
            let (a, b) = (run(&shared), run(&lone));
            assert_eq!(b.writes, vec![1; threads as usize], "{name}, {form}");
            assert_eq!(a.output, b.output, "{name}, {form}, reverse {reverse}");
            assert_eq!(b.barriers < a.barriers, lone.lone_skips != 0, "{name}, {form}: {} and {}", a.barriers, b.barriers);
        }
    }
    assert!(!counts.is_empty() && counts.iter().all(|&n| n == counts[0]), "{name}: {counts:?}");
    counts[0]
}

/// `v_cmp_gt_u32 vcc, k, v0`: the lanes below `k` of the group.
const fn below(k: u32) -> u32 { 0x7D88_0080 + k }

#[test]
fn a_lane_that_is_off_skips_vector_work_alone() {
    // No lane, some of one half, one whole half, one half and some of the other.
    for k in [0, 20, 32, 50, 64] {
        for skip in [0xBF88_0007, 0xBF84_0007] { // s_cbranch_execz, s_cbranch_scc0
            let mut body = LANE_40.to_vec();
            body.extend([
                0x7E04_0285, // v_mov_b32 v2, 5
                below(k),
                0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
                skip,
                0x4A04_0083, // v_add_nc_u32 v2, 3, v0
                below(9),
                0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
                0xBF88_0001, // s_cbranch_execz +1
                0x4A04_0502, // v_add_nc_u32 v2, v2, v2
                0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
                0x7E08_0302, // v_mov_b32 v4, v2
                0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
                // Both halves meet again here, in the same pass of a loop.
                0x7D88_049E, // v_cmp_gt_u32 vcc, 30, v2
                0xBE8F_106A, // s_bcnt1_i32_b64 s15, vcc
                0x4A04_040F, // v_add_nc_u32 v2, s15, v2
                0x4A04_0409, // v_add_nc_u32 v2, s9, v2
            ]);
            assert_eq!(compare(&format!("below {k}, {skip:#x}"), &body), 2);
        }
    }
}

#[test]
fn a_mask_joined_after_the_skip_keeps_every_lanes_bit() {
    for k in [0, 20, 50] {
        let mut body = LANE_40.to_vec();
        body.extend([
            0xBE8C_0480, // s_mov_b64 s[12:13], 0
            below(k),
            0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
            0xBF88_0001, // s_cbranch_execz +1
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
            0xBE8F_100C, // s_bcnt1_i32_b64 s15, s[12:13]
            0x8009_0F09, // s_add_u32 s9, s9, s15
            0x7E04_0209, // v_mov_b32 v2, s9
        ]);
        compare(&format!("mask join {k}"), &body);
    }
}

/// Metal's compiler took over a minute on programs with many such skips in a row while the guard
/// of each join was the OR of its edges, each made of the guard before.
#[test]
fn a_join_of_a_flattened_skip_runs_where_the_skip_ran() {
    let body = |skips| {
        let mut body = LANE_40.to_vec();
        body.push(0x7E04_0285); // v_mov_b32 v2, 5
        for _ in 0..skips {
            body.extend([
                below(20),
                0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
                0xBF88_0006, // s_cbranch_execz +6
                0x4A04_0483, // v_add_nc_u32 v2, 3, v2
                below(9),
                0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
                0xBF88_0001, // s_cbranch_execz +1
                0x4A04_0500, // v_add_nc_u32 v2, v0, v2
                0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
                0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
            ]);
        }
        body.push(0x4A04_0409); // v_add_nc_u32 v2, s9, v2
        body
    };
    assert_eq!(compare("a row of skips", &body(4)), 8);
    let ors = |skips| lower(&body(skips), 128, true).unwrap().values.unwrap().bit_ors();
    assert_eq!(ors(8) - ors(4), 8, "one for each s_or_b64");
}

#[test]
fn code_a_lane_that_is_off_needs_keeps_the_shared_answer() {
    let cases: [(&str, &[u32]); 5] = [
        // The scalar is read after the join, by lanes of both halves.
        ("scalar", &[
            0xBE8F_0381, // s_mov_b32 s15, 1
            below(20), 0xBE8A_246A, 0xBF88_0001,
            0xBE8F_0385, // s_mov_b32 s15, 5
            0x88FE_0A7E, 0x7E04_020F, // v_mov_b32 v2, s15
        ]),
        // VCC is tested, but every lane of EXEC runs the code.
        ("wider EXEC", &[
            0x7E04_0285, below(20), 0xBF86_0001, // s_cbranch_vccz +1
            0x4A04_0083,
        ]),
        // EXEC is widened again before the join.
        ("EXEC restored inside", &[
            0x7E04_0285, below(20), 0xBE8A_246A, 0xBF88_0002,
            0xBEFE_040A, // s_mov_b64 exec, s[10:11]
            0x4A04_0083,
            0xBEFE_040A,
        ]),
        // The complement of the mask is no lane's own "off" bit.
        ("mask complement", &[
            0xBE8C_0480, below(20), 0xBE8A_246A, 0xBF88_0001,
            0x8A8C_7E0A, // s_andn2_b64 s[12:13], s[10:11], exec
            0x88FE_0A7E, 0xBE8F_100C, 0x7E04_020F,
        ]),
        // The code reads another lane.
        ("lane read", &[
            0x7E04_0285, below(20), 0xBE8A_246A, 0xBF88_0003,
            0xD760_000F, 0x0001_1100, // v_readlane_b32 s15, v0, 8
            0x7E04_020F,
            0x88FE_0A7E,
        ]),
    ];
    for (name, tail) in cases {
        let mut body = LANE_40.to_vec();
        body.extend(tail);
        body.push(0x4A04_0409); // v_add_nc_u32 v2, s9, v2
        assert_eq!(compare(name, &body), 0, "{name}");
    }
}

#[test]
fn a_loops_exit_is_never_a_lanes_own() {
    let mut body = LANE_40.to_vec();
    body.extend([
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D8A_0080, // v_cmp_ne_u32 vcc, 0, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_0004, // s_cbranch_execz end
        0x4A04_0481, // loop: v_add_nc_u32 v2, 1, v2
        0x7D82_0102, // v_cmp_lt_u32 vcc, v2, v0
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        0xBF89_FFFC, // s_cbranch_execnz loop
        0x88FE_0A7E, // end: s_or_b64 exec, exec, s[10:11]
        0x4A04_0409,
    ]);
    let [shared, lone] = [false, true].map(|lone_skips| lower(&body, 128, lone_skips).unwrap());
    assert!(lone.synchronized);
    assert_eq!(lone.lone_skips, 0);
    assert_eq!(shared.dxil, lone.dxil);
}

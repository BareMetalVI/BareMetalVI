//! Real branches in groups the host splits (`lower/walk.rs`, #745) against the forms of today: the
//! emitted graphs of both run in the test executor, in both arrival orders of the host waves. It
//! stops at a group barrier some thread does not come to.
use super::Options;
use super::console_tests::{body_native, lower_body_options, lower_native_program};
use super::lower::Lowered;

/// What the scalar loads of the fixtures read.
const INPUT: [u32; 32] = [3, 9, 27, 6, 1, 0, 5, 70, 2, 4, 8, 16, 32, 64, 11, 13, 7, 7, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

/// `body` as it is translated today, if it is: with the lanes of an early out kept to the end where
/// it must be so, as `emit_fast` does.
fn today(body: &[u32], threads: u32) -> Option<Lowered> {
    lower_body_options(body, threads, 1024, Options::default()).ok().or_else(|| {
        let native = body_native(body, threads, 1024);
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        lower_native_program(&native, &crate::ir::keep_lanes_to_end(&p)?).ok()
    })
}

/// Runs `body` in today's form and with real branches, and compares what each lane stores and which
/// memory is read. The group barriers of both, if this form was taken.
fn compare(name: &str, body: &[u32], threads: u32) -> Option<(usize, usize)> {
    let options = Options { shader_opt: 33554432, ..Default::default() };
    let new = lower_body_options(body, threads, 1024, options).ok().filter(|n| n.walked)?;
    let old = today(body, threads).unwrap_or_else(|| panic!("{name}, {threads}: only translated in this form"));
    let mut barriers = (0, 0);
    for reverse in [false, true] {
        let run = |l: &Lowered| {
            let mut e = l.values.as_ref().unwrap().run(threads as usize, &INPUT, reverse);
            e.reads.sort_unstable();
            e.reads.dedup();
            e
        };
        let (a, b) = (run(&old), run(&new));
        assert_eq!((&a.output, &a.writes), (&b.output, &b.writes), "{name}, {threads}, reverse {reverse}");
        assert!(b.reads.iter().all(|r| a.reads.contains(r)), "{name}, {threads}: reads {:?}, today {:?}", b.reads, a.reads);
        barriers = (a.barriers, b.barriers);
    }
    Some(barriers)
}

/// `body` with the lanes below `k` in its (first) `if`.
fn below(body: &[u32], k: u32) -> Vec<u32> {
    let mut body = body.to_vec();
    if let Some(at) = body.iter().position(|&w| w == 0x7D88_0094) {
        body[at] = 0x7D88_0080 + k; // v_cmp_gt_u32 vcc, k, v0
    }
    body
}

/// `body` in a loop of two passes.
fn twice(body: &[u32]) -> Vec<u32> {
    let mut words = vec![0xBE96_0382]; // s_mov_b32 s22, 2
    words.extend(body);
    words.extend([
        0x8096_8116, // s_sub_u32 s22, s22, 1
        0xBF07_8016, // s_cmp_lg_u32 s22, 0
        0xBF85_0000 | (0x1_0000 - (body.len() as u32 + 3)), // s_cbranch_scc1 body
    ]);
    words
}

/// Compares `body` for the groups of `sizes`, with no lane, some of one half, a whole half, some of
/// both and all of the first wave in its `if`: how often this form was taken with it once and in a loop.
fn everywhere(name: &str, body: &[u32], sizes: &[u32]) -> (usize, usize) {
    let mut taken = (0, 0);
    for k in [0, 1, 20, 32, 50, 64] {
        for &threads in sizes {
            let once = below(body, k);
            taken.0 += usize::from(compare(&format!("{name} below {k}"), &once, threads).is_some());
            taken.1 += usize::from(compare(&format!("{name} below {k}, twice"), &twice(&once), threads).is_some());
        }
    }
    taken
}

/// One console wave, one and three quarters, two and four.
const SIZES: &[u32] = &[64, 112, 128, 256];

#[test]
fn an_if_round_a_lane_read_is_walked_by_the_whole_group_or_skipped_by_it() {
    let mut got = Vec::new();
    for k in [0, 20] {
        got.push(compare("if", &below(IN_AN_IF, k), 128).expect("taken"));
    }
    // The vote alone where no lane is in it; with a lane in it, the vote and the read.
    assert_eq!((got[0].1, got[1].1), (2, 4), "{got:?}");
    assert_eq!(everywhere("if", IN_AN_IF, SIZES), (24, 24));
}

#[test]
fn ifs_and_loops_lanes_leave_on_their_own_give_what_they_gave_in_step() {
    for (name, body, twice) in [
        ("nested ifs", NESTED, 24),
        // (in a loop its lanes would leave at different passes)
        ("an early out", EARLY_OUT, 0),
        ("lanes leaving a loop", LEAVING, 24),
        ("a counted loop", COUNTED, 24),
        ("a loop tested at the top", TESTED_AT_THE_TOP, 24),
        ("scalar loads", LOADS, 24),
    ] {
        assert_eq!(everywhere(name, body, SIZES), (24, twice), "{name}");
    }
}

#[test]
fn shared_memory_is_written_and_read_in_the_same_order() {
    // (every thread's partner in the other half is there)
    assert_eq!(everywhere("both halves", SHARED, &[64, 128, 256]), (18, 18));
    // (a title barrier in a loop is left to `emit::unrolled`)
    assert_eq!(everywhere("one thread", ONE_THREAD, SIZES), (24, 0));
}

/// What a wave with no lane in the `if` would do wrong there: change a scalar it reads later, loop
/// without end, read memory at a place it made up.
#[test]
fn an_if_a_lane_outside_it_cannot_walk_keeps_todays_form() {
    for (name, body) in [("read after", READ_AFTER), ("its own count", ITS_OWN_COUNT), ("its own place", ITS_OWN_PLACE)] {
        assert_eq!(everywhere(name, body, SIZES), (0, 0), "{name}");
    }
}

/// An `if` round a read of another lane.
const IN_AN_IF: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0009, // v_add_nc_u32 v2, s9, v0
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// An `if` in an `if`, both round reads of the lanes that are in it, and a count of the outer ones after the inner.
const NESTED: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_000D, // s_cbranch_execz join
    0x7E12_0500, // v_readfirstlane_b32 s9, v0
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    0xBF88_0005, // s_cbranch_execz inner
    0x7E1E_0500, // v_readfirstlane_b32 s15, v0
    0xD760_0009, 0x0001_5B00, // v_readlane_b32 s9, v0, 45
    0x4A04_040F, // v_add_nc_u32 v2, s15, v2
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
    0xBE8F_107E, // s_bcnt1_i32_b64 s15, exec
    0x4A04_040F, // v_add_nc_u32 v2, s15, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// The lanes that are off end the program at once, before two reads of the others.
const EARLY_OUT: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0009, // s_cbranch_execz out
    0x7E12_0500, // v_readfirstlane_b32 s9, v0
    0x4A04_0009, // v_add_nc_u32 v2, s9, v0
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8F_106A, // s_bcnt1_i32_b64 s15, vcc
    0x4A04_040F, // v_add_nc_u32 v2, s15, v2
];
/// In an `if`, a loop each lane leaves after its own number of passes, then a read across lanes.
const LEAVING: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_000A, // s_cbranch_execz join
    0x3608_0087, // v_and_b32 v4, 7, v0
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
    0x7D06_0880, // v_cmp_le_i32 vcc, 0, v4
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF89_FFFB, // s_cbranch_execnz loop
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7E12_0502, // v_readfirstlane_b32 s9, v2
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// In an `if`, a loop of three passes with a read across lanes and an `if` of its own in each.
const COUNTED: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_000C, // s_cbranch_execz join
    0xBE90_0383, // s_mov_b32 s16, 3
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    0xBF88_0001, // s_cbranch_execz inner
    0x4A04_0500, // v_add_nc_u32 v2, v0, v2
    0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
    0x8090_8110, // s_sub_u32 s16, s16, 1
    0xBF07_8010, // s_cmp_lg_u32 s16, 0
    0xBF85_FFF5, // s_cbranch_scc1 loop
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// A loop with its test at the top and a jump back, left after each lane's own number of passes, before an `if` round a read across lanes.
const TESTED_AT_THE_TOP: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3608_0087, // v_and_b32 v4, 7, v0
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x7D8A_0880, // v_cmp_ne_u32 vcc, 0, v4
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0003, // s_cbranch_execz done
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
    0xBF82_FFFA, // s_branch loop
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009, 0x0001_5102, // v_readlane_b32 s9, v2, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// Every lane writes its slot of shared memory; in an `if`, the lanes write it again and read the other half's; then every lane reads it.
const SHARED: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7E08_0287, // v_mov_b32 v4, 7
    0xD834_0000, 0x0000_0401, // ds_write_b32 v1, v4
    0x3A0A_02FF, 0x0000_0080, // v_xor_b32 v5, 0x80, v1
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0005, // s_cbranch_execz join
    0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
    0xD8D8_0000, 0x0200_0005, // ds_read_b32 v2, v5
    0x4A04_0500, // v_add_nc_u32 v2, v0, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0xD8D8_0000, 0x0400_0005, // ds_read_b32 v4, v5
    0x4A04_0504, // v_add_nc_u32 v2, v4, v2
];
/// One thread alone writes, reads and writes a slot of shared memory, and reads itself as the first lane; the group reads the slot after the title's own barrier.
const ONE_THREAD: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E0A_0280, // v_mov_b32 v5, 0
    0xBE8A_047E, // s_mov_b64 s[10:11], exec
    0x7DA4_0083, // v_cmpx_eq_u32 3, v0
    0xBF88_000A, // s_cbranch_execz join
    0x7E08_0287, // v_mov_b32 v4, 7
    0xD834_0000, 0x0000_0405, // ds_write_b32 v5, v4
    0xD8D8_0000, 0x0600_0005, // ds_read_b32 v6, v5
    0x4A0C_0106, // v_add_nc_u32 v6, v6, v0
    0xD834_0000, 0x0000_0605, // ds_write_b32 v5, v6
    0x7E12_0506, // v_readfirstlane_b32 s9, v6
    0x7E04_0209, // v_mov_b32 v2, s9
    0xBEFE_040A, // s_mov_b64 exec, s[10:11]
    0xBF8A_0000, // s_barrier
    0xD8D8_0000, 0x0400_0005, // ds_read_b32 v4, v5
    0x4A04_0504, // v_add_nc_u32 v2, v4, v2
];
/// In an `if`, a scalar load at a fixed place and one where that sends the whole group.
const LOADS: &[u32] = &[
    0xF408_0401, 0xFA00_0010, // s_load_dwordx4 s[16:19], s[2:3], 0x10
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0009, // s_cbranch_execz join
    0xF420_03C8, 0xFA00_000C, // s_buffer_load_dword s15, s[16:19], 0xc
    0x8F0F_820F, // s_lshl_b32 s15, s15, 2
    0xF420_03C8, 0x1E00_0000, // s_buffer_load_dword s15, s[16:19], s15
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_000F, // v_add_nc_u32 v2, s15, v0
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// A scalar of the `if` read after it, in the lanes that went round it too.
const READ_AFTER: &[u32] = &[
    0xBE89_03FF, 0x0000_004D, // s_mov_b32 s9, 0x4d
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz join
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7E04_0209, // v_mov_b32 v2, s9
];
/// In the `if`, a loop of as many passes as the first lane in it says: a wave with none has no count.
const ITS_OWN_COUNT: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3606_0083, // v_and_b32 v3, 3, v0
    0x4A06_0681, // v_add_nc_u32 v3, 1, v3
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0008, // s_cbranch_execz join
    0x7E20_0503, // v_readfirstlane_b32 s16, v3
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x8090_8110, // s_sub_u32 s16, s16, 1
    0xBF07_8010, // s_cmp_lg_u32 s16, 0
    0xBF85_FFFC, // s_cbranch_scc1 loop
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
/// In the `if`, a scalar load where the first lane in it says.
const ITS_OWN_PLACE: &[u32] = &[
    0xF408_0401, 0xFA00_0010, // s_load_dwordx4 s[16:19], s[2:3], 0x10
    0x7E04_0285, // v_mov_b32 v2, 5
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0007, // s_cbranch_execz join
    0x7E1E_0503, // v_readfirstlane_b32 s15, v3
    0xF420_03C8, 0x1E00_0000, // s_buffer_load_dword s15, s[16:19], s15
    0xD760_0009, 0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_000F, // v_add_nc_u32 v2, s15, v0
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

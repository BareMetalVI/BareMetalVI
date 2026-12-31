//! Which loops around atomics on LDS may be one console wave waiting for another (`waits.rs`).
//! Synthetic programs, encoded with `llvm-mc -arch=amdgcn -mcpu=gfx1030`.
use super::waits::no_wave_waits;

mod cases {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/lds_atomic_cases.rs"
    ));
}

const V1_IS_0: u32 = 0x7E02_0280;
const V8_IS_1: u32 = 0x7E10_0281;
const V5_IS_0: u32 = 0x7E0A_0280;
const V5_UP: u32 = 0x4A0A_0A81; // v_add_nc_u32 v5, 1, v5
const DS_READ_V6_AT_V1: [u32; 2] = [0xD8D8_0000, 0x0600_0001];
const DS_ADD_V8_AT_V1: [u32; 2] = [0xD800_0000, 0x0000_0801];
/// `v7 = v6 + 1`, and `ds_cmpst_rtn_b32 v8, v1, v6, v7`: 1 more if the word is still v6.
const V7_IS_V6_PLUS_1: u32 = 0x4A0E_0C81;
const DS_SWAP_V6_FOR_V7: [u32; 2] = [0xD8C0_0000, 0x0807_0601];
const V8_IS_NOT_V6: u32 = 0x7D8A_0D08;
const V6_IS_NOT_0: u32 = 0x7D8A_0C80;
const AND_EXEC_VCC: u32 = 0x87FE_6A7E;
const S_BARRIER: u32 = 0xBF8A_0000;

fn ends_by_itself(words: &[u32]) -> bool {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, true, 16).unwrap();
    no_wave_waits(&p, &crate::structure::structure(&p).unwrap())
}

/// `before`, then a loop of `body` in which the lanes whose VCC `body` sets go on, then `after`.
fn looping(before: &[u32], body: &[u32], after: &[u32]) -> Vec<u32> {
    let mut w = before.to_vec();
    w.extend(body);
    w.push(AND_EXEC_VCC);
    w.push(0xBF89_0000 | (0xFFFF - body.len() as u32 - 1)); // s_cbranch_execnz the loop
    w.extend(after);
    w.push(0xBF81_0000); // s_endpgm
    w
}

#[test]
fn counted_turns_and_failed_swaps_end_by_themselves() {
    assert!(
        ends_by_itself(&cases::POOLS),
        "swaps tried again in a counted loop"
    );
    let add = cases::kind([0xD880_0000, 0x0600_0801], [0xD800_0004, 0x0000_0801]);
    assert!(ends_by_itself(&add), "atomics in a counted loop");
    let mut swap = DS_READ_V6_AT_V1.to_vec();
    swap.push(V7_IS_V6_PLUS_1);
    swap.extend(DS_SWAP_V6_FOR_V7);
    swap.push(V8_IS_NOT_V6);
    assert!(
        ends_by_itself(&looping(&[V1_IS_0], &swap, &[])),
        "a swap tried again"
    );
    // The word read before the loop: after one failure it waits for the old number to come back.
    let mut before = vec![V1_IS_0];
    before.extend(&swap[..3]);
    assert!(
        !ends_by_itself(&looping(&before, &swap[3..], &[])),
        "an old number"
    );
}

#[test]
fn a_loop_that_may_wait_for_another_wave_is_not_taken() {
    let one = [V1_IS_0, V8_IS_1];
    // ds_write_b32 v1, v1: gives the lock back.
    let free = [0xD834_0000, 0x0000_0101];
    // ds_cmpst_rtn_b32 v6, v1, v1, v8: from 0 to 1.
    let lock = [0xD8C0_0000, 0x0608_0101, V6_IS_NOT_0];
    assert!(
        !ends_by_itself(&looping(&one, &lock, &free)),
        "a lock taken by a swap"
    );
    // ds_wrxchg_rtn_b32 v6, v1, v8
    let lock = [0xD8B4_0000, 0x0600_0801, V6_IS_NOT_0];
    assert!(
        !ends_by_itself(&looping(&one, &lock, &free)),
        "a lock taken by an exchange"
    );
    let lock = [
        0x7E0E_0281, // v_mov_b32 v7, 1
        DS_READ_V6_AT_V1[0],
        DS_READ_V6_AT_V1[1],
        0x7D84_0C80, // v_cmp_eq_u32 vcc, 0, v6
        0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
        0xD8C0_0000,
        0x0708_0601, // ds_cmpst_rtn_b32 v7, v1, v6, v8: only the lanes that read 0
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7D8A_0D07, // v_cmp_ne_u32 vcc, v7, v6
    ];
    assert!(
        !ends_by_itself(&looping(&one, &lock, &free)),
        "a lock looked at first"
    );
    let ticket = [V1_IS_0, V8_IS_1, 0xD880_0000, 0x0700_0801]; // ds_add_rtn_u32 v7, v1, v8
    // ds_read_b32 v6, v1 offset:4; v_cmp_ne_u32 vcc, v6, v7
    let turn = [0xD8D8_0004, 0x0600_0001, 0x7D8A_0F06];
    assert!(
        !ends_by_itself(&looping(&ticket, &turn, &DS_ADD_V8_AT_V1)),
        "a ticket"
    );
    let arrive = [
        V1_IS_0,
        V8_IS_1,
        V5_IS_0,
        DS_ADD_V8_AT_V1[0],
        DS_ADD_V8_AT_V1[1],
    ];
    let all_here = [
        DS_READ_V6_AT_V1[0],
        DS_READ_V6_AT_V1[1],
        V5_UP, // turns counted, but not what lets a lane out
        0x7D88_0CFF,
        0x0000_0080, // v_cmp_gt_u32 vcc, 128, v6
    ];
    assert!(
        !ends_by_itself(&looping(&arrive, &all_here, &[])),
        "all lanes awaited"
    );
}

/// `before` with v5 = 0, then a loop that `body` leaves with the lanes it takes out of EXEC, and
/// that goes on while the number after v5 += 1 holds `on` (a compare into VCC).
fn searching(before: &[u32], body: &[u32], on: &[u32]) -> Vec<u32> {
    let out = 0xBF88_0000 | (on.len() as u32 + 3); // s_cbranch_execz past the loop
    let turn = [body, &[AND_EXEC_VCC, out, V5_UP], on].concat();
    looping(&[before, &[V5_IS_0]].concat(), &turn, &[])
}

/// A counter ends a loop only if it runs towards a limit that stays or is a number in LDS.
#[test]
fn a_counter_that_runs_from_its_limit_or_after_it_does_not_end_a_loop() {
    let one = [V1_IS_0, V8_IS_1, V5_IS_0];
    let arrived = [&one[..], &DS_ADD_V8_AT_V1].concat();
    let counts = |on: &[u32]| {
        let turn = [&[V5_UP][..], &DS_READ_V6_AT_V1, on].concat();
        ends_by_itself(&looping(&arrived, &turn, &[]))
    };
    assert!(
        counts(&[0x7D88_0B06]),
        "v_cmp_gt_u32 vcc, v6, v5: up to a number in LDS"
    );
    assert!(
        !counts(&[0x7D88_0D05]),
        "v_cmp_gt_u32 vcc, v5, v6: until v6 lanes arrived"
    );
    assert!(
        !counts(&[0x7D82_0B06]),
        "v_cmp_lt_u32 vcc, v6, v5: the same"
    );
    // v_add_nc_u32 v7, 1, v5; v_cmp_gt_u32 vcc, v7, v5
    assert!(
        !counts(&[0x4A0E_0A81, 0x7D88_0B07]),
        "a limit that runs ahead"
    );
    // v_add_nc_u32 v5, -1, v5: down to 3, and down while below 3
    let down = |on: u32| {
        let turn = [&[0x4A0A_0AC1][..], &DS_ADD_V8_AT_V1, &[on]].concat();
        ends_by_itself(&looping(&one, &turn, &[]))
    };
    assert!(down(0x7D82_0A83), "v_cmp_lt_u32 vcc, 3, v5");
    assert!(!down(0x7D88_0A83), "v_cmp_gt_u32 vcc, 3, v5");
}

/// A loop that a lane may leave before its counter is through must look at another word on every
/// turn: 64 looks at one word are a wait that gives up.
#[test]
fn a_wait_that_gives_up_is_not_taken() {
    let one = [V1_IS_0, V8_IS_1];
    let below_64 = [0x7D88_0AC0]; // v_cmp_gt_u32 vcc, 64, v5
    let waits = [
        ("a lock taken by a swap", vec![0xD8C0_0000, 0x0608_0101]),
        (
            "a lock taken by an exchange",
            vec![0xD8B4_0000, 0x0600_0801],
        ),
        ("a lock taken by an or", vec![0xD8A8_0000, 0x0600_0801]),
        ("a flag", DS_READ_V6_AT_V1.to_vec()),
        // global_load_dword v6, v1, s[2:3]
        ("a flag in a buffer", vec![0xDC30_8000, 0x0602_0001]),
    ];
    for (name, mut look) in waits {
        look.push(V6_IS_NOT_0);
        // An atomic of the same phase, for those that only read.
        let before = [&one[..], &DS_ADD_V8_AT_V1].concat();
        assert!(
            !ends_by_itself(&searching(&before, &look, &below_64)),
            "{name}"
        );
    }
    // v_lshlrev_b32 v7, 2, v5; ds_wrxchg_rtn_b32 v6, v7, v8: the first word of 64 that is free
    let next = [0x340E_0A82, 0xD8B4_0000, 0x0600_0807, V6_IS_NOT_0];
    assert!(
        ends_by_itself(&searching(&one, &next, &below_64)),
        "a search"
    );
    // Its limit may be in LDS: ds_read_b32 v9, v1 offset:4; v_cmp_gt_u32 vcc, v9, v5
    let limit = [0xD8D8_0004, 0x0900_0001, 0x7D88_0B09];
    assert!(
        ends_by_itself(&searching(&one, &next, &limit)),
        "as far as LDS says"
    );
}

/// What a loop does in another barrier phase than the atomics is not looked at: a program without
/// an atomic may do it too, and takes the paired form all the same.
#[test]
fn only_loops_in_the_atomics_own_barrier_phases_count() {
    // ds_read_b32 v1, v1; v_cmp_ne_u32 vcc, 0, v1: follows links in LDS
    let links = [0xD8D8_0000, 0x0100_0001, 0x7D8A_0280];
    let add = [V8_IS_1, DS_ADD_V8_AT_V1[0], DS_ADD_V8_AT_V1[1]];
    let after = [&[S_BARRIER][..], &add].concat();
    assert!(ends_by_itself(&looping(&[V1_IS_0], &links, &after)));
    assert!(!ends_by_itself(&looping(&[V1_IS_0], &links, &add)));
}

/// Atomics that are the whole wave's, or on other memory, are not taken.
#[test]
fn only_a_lanes_own_atomics_on_lds_are_taken() {
    let with =
        |atomic: [u32; 2]| ends_by_itself(&[V1_IS_0, V8_IS_1, atomic[0], atomic[1], 0xBF81_0000]);
    assert!(with(DS_ADD_V8_AT_V1));
    assert!(!with([0xD8F8_0000, 0x0600_0000]), "ds_append v6");
    assert!(
        !with([0xDCC8_8000, 0x0002_0801]),
        "global_atomic_add v1, v8, s[2:3]"
    );
}

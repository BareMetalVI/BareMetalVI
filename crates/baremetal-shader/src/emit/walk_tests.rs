//! Real branches in groups the host splits (`lower/walk.rs`, #745) against the forms of today: the
//! emitted graphs of both run in the test executor, in both arrival orders of the host waves. It
//! stops at a group barrier some thread does not come to.
use super::Options;
use super::console_tests::{body_native, lower_body_options, lower_native_options};
use super::lower::{Lowered, SHADER_OPT_BITS};
use cases::{
    CASES, Case, ENDED_EARLY, IN_AN_IF, LAST_LANE, LEFT_TWO_WAYS, LOADS, ONE_OF_A_WAVE, PLACE_IN_IT,
    REFUSED, REFUSED_BEFORE, THEN_ACROSS, THEN_ADDED_TO, THEN_PAST_A_WAY_OUT, WAVE_SUM, twice,
    with_lanes,
};

mod cases {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/walk_cases.rs"
    ));
}

/// What the scalar loads of the fixtures read.
const INPUT: [u32; 32] = [
    3, 9, 27, 6, 1, 0, 5, 70, 2, 4, 8, 16, 32, 64, 11, 13, 7, 7, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14,
];

/// The bit of this form, with that by which a group of one console wave votes on more branches, and with
/// that for lanes that end early in groups of several.
const WALK: u32 = 33554432;
const ONE_WAVE: u32 = WALK | 131072;
const EARLY_ENDS: u32 = WALK | 16;

/// `body` as it is translated, if it is: with the lanes of an early out kept to the end where it must
/// be so, as `emit_fast` does. With `shader_opt` alone, whatever `BAREMETAL_SHADER_OPT` says: each test
/// names the forms it compares.
fn translated(body: &[u32], threads: u32, shader_opt: u32) -> Option<Lowered> {
    let options = Options {
        shader_opt,
        ..Default::default()
    };
    SHADER_OPT_BITS.set(Some(0));
    let lowered = lower_body_options(body, threads, 1024, options)
        .ok()
        .or_else(|| {
            let native = body_native(body, threads, 1024);
            let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            lower_native_options(&native, &crate::ir::keep_lanes_to_end(&p)?, options).ok()
        });
    SHADER_OPT_BITS.set(None);
    lowered
}

/// Runs `body` in today's form and with real branches, and compares what each lane stores and which
/// memory is read. The group barriers of both, if this form was taken.
fn compare(name: &str, body: &[u32], threads: u32) -> Option<(usize, usize)> {
    compare_with(WALK, name, body, threads)
}

fn compare_with(bits: u32, name: &str, body: &[u32], threads: u32) -> Option<(usize, usize)> {
    let new = translated(body, threads, bits).filter(|n| n.walked)?;
    let old = translated(body, threads, 0)
        .unwrap_or_else(|| panic!("{name}, {threads}: only translated in this form"));
    let mut barriers = (0, 0);
    for reverse in [false, true] {
        let run = |l: &Lowered| {
            let mut e = l
                .values
                .as_ref()
                .unwrap()
                .run(threads as usize, &INPUT, reverse);
            e.reads.sort_unstable();
            e.reads.dedup();
            e
        };
        let (a, b) = (run(&old), run(&new));
        assert_eq!(
            (&a.output, &a.writes),
            (&b.output, &b.writes),
            "{name}, {threads}, reverse {reverse}"
        );
        assert!(
            b.reads.iter().all(|r| a.reads.contains(r)),
            "{name}, {threads}: reads {:?}, today {:?}",
            b.reads,
            a.reads
        );
        barriers = (a.barriers, b.barriers);
    }
    Some(barriers)
}

/// `body` with the lanes below `k` in its `if`.
fn below(body: &[u32], k: u32) -> Vec<u32> {
    with_lanes(body, 0x7D88_0080 + k)
}

/// Compares the program of `case` in groups of one console wave, one and three quarters, two and four,
/// with no lane, some of one half, a whole half, some of both and all of the first wave in its `if`: how
/// often this form was taken with it once and in a loop.
fn everywhere(case: &Case) -> (usize, usize) {
    let mut taken = (0, 0);
    for k in [0, 1, 20, 32, 50, 64] {
        for &threads in case.sizes {
            let once = below(case.body, k);
            taken.0 +=
                usize::from(compare(&format!("{} below {k}", case.name), &once, threads).is_some());
            taken.1 += usize::from(
                compare(
                    &format!("{} below {k}, twice", case.name),
                    &twice(&once),
                    threads,
                )
                .is_some(),
            );
        }
    }
    taken
}

#[test]
fn an_if_round_a_lane_read_is_walked_by_the_whole_group_or_skipped_by_it() {
    let got = [0, 20].map(|k| compare("if", &below(IN_AN_IF, k), 128).expect("taken"));
    // The vote alone where no lane is in it; with a lane in it, the vote and the read. Each has slots
    // of its own, so one barrier does.
    assert_eq!((got[0].1, got[1].1), (1, 2), "{got:?}");
}

#[test]
fn lanes_on_their_own_branches_store_what_they_stored_in_step() {
    let loads = Case {
        name: "scalar loads",
        body: LOADS,
        sizes: &[64, 112, 128, 256],
        looped: true,
    };
    for case in CASES.iter().chain([&loads]) {
        let all = 6 * case.sizes.len();
        assert_eq!(
            everywhere(case),
            (all, if case.looped { all } else { 0 }),
            "{}",
            case.name
        );
    }
}

/// (Today's form is not run: it reads at the place itself, which the executor does not have.)
#[test]
fn a_lane_outside_a_read_of_shared_memory_reads_inside_it() {
    const NOT_STORED: u32 = 0xCCCC_CCCC;
    let past = [PLACE_IN_IT, THEN_PAST_A_WAY_OUT].concat();
    for (k, threads) in [(1, 64), (20, 64), (20, 128), (50, 256), (64, 128)] {
        for (body, way_out) in [(PLACE_IN_IT, false), (&past, true)] {
            let new = translated(&below(body, k), threads, WALK).unwrap();
            assert!(new.walked, "below {k}, {threads}");
            for reverse in [false, true] {
                let run = new
                    .values
                    .as_ref()
                    .unwrap()
                    .run(threads as usize, &INPUT, reverse);
                let read = |t: u32| if t < k { (t ^ 32) + 40 } else { 0 };
                let want = |t: u32| match (way_out, t < 20) {
                    (false, _) => read(t),
                    (true, true) => read(t) + (t ^ 32),
                    (true, false) => NOT_STORED,
                };
                let want: Vec<_> = (0..threads).map(want).collect();
                assert_eq!(run.output, want, "below {k}, {threads}, reverse {reverse}");
            }
        }
    }
}

/// What a lane on its own branches would miss of its wave, or do without it: a group of one console wave
/// votes there and goes that wave's way, with its lanes in the lower half alone, in the upper, in both
/// or in none. A group of more threads or fewer keeps today's form.
#[test]
fn one_wave_votes_where_its_lanes_would_miss_something() {
    // v_mov_b32 v5, 1, and after the sum v_mov_b32 v2, v5
    let sum = [&[0x7E0A_0281], WAVE_SUM, &THEN_ADDED_TO[1..]].concat();
    let cases = REFUSED.iter().map(|c| (c.name, c.body.to_vec()));
    let before = REFUSED_BEFORE
        .iter()
        .map(|c| (c.name, [c.body, THEN_ACROSS].concat()));
    let below = [0, 1, 20, 32, 50, 64].map(|k| 0x7D88_0080 + k); // v_cmp_gt_u32 vcc, k, v0
    let above = [31, 40, 62, 63].map(|k| 0x7D82_0080 + k); // v_cmp_lt_u32 vcc, k, v0
    for (name, body) in cases.chain(before).chain([("whole-wave results", sum)]) {
        for lanes in below.into_iter().chain(above) {
            let once = with_lanes(&body, lanes);
            for (passes, body) in [(1, &once), (2, &twice(&once))] {
                let name = format!("{name}, lanes {lanes:x}, {passes} passes");
                let (step, own) = compare_with(ONE_WAVE, &name, body, 64).expect(&name);
                assert!(own <= step, "{name}: {own} barriers, {step} in step");
                for threads in [40, 128] {
                    assert_eq!(compare_with(ONE_WAVE, &name, body, threads), None, "{name}");
                }
            }
        }
    }
}

/// The bit alone changes nothing, nor what the lanes take on their own branches without it.
#[test]
fn one_wave_adds_to_the_other_form_only_what_that_refuses() {
    let dxil = |body: &[u32], bits| translated(body, 64, bits).unwrap().dxil;
    for case in CASES {
        let alone = [0, ONE_WAVE ^ WALK].map(|bits| dxil(case.body, bits));
        let own = [WALK, ONE_WAVE].map(|bits| dxil(case.body, bits));
        assert!(alone[0] == alone[1] && own[0] == own[1], "{}", case.name);
    }
}

/// In groups of several waves too, with the lanes that go on in one wave, in half of it, in several or
/// in none. Without the bit such lanes are kept to the end and take today's form.
#[test]
fn lanes_that_end_early_take_their_own_way_out() {
    let below = [0, 1, 20, 32, 50, 64].map(|k| 0x7D88_0080 + k); // v_cmp_gt_u32 vcc, k, v0
    let above = [31, 40, 63].map(|k| 0x7D82_0080 + k); // v_cmp_lt_u32 vcc, k, v0
    for case in ENDED_EARLY {
        for lanes in below.into_iter().chain(above) {
            let body = with_lanes(case.body, lanes);
            for &threads in case.sizes {
                let name = format!("{}, lanes {lanes:x}, {threads}", case.name);
                assert_eq!(compare(&name, &body, threads), None, "{name}");
                compare_with(EARLY_ENDS, &name, &body, threads).expect(&name);
            }
        }
    }
}

/// More than one lane of a wave past the last way out: they need the wave's first.
#[test]
fn several_last_lanes_of_a_wave_keep_todays_form() {
    let at = LAST_LANE.iter().position(|&w| w == ONE_OF_A_WAVE).unwrap();
    let mut body = LAST_LANE.to_vec();
    body[at] = 0x7D26_0609; // v_cmpx_le_i32 s9, v3
    assert_eq!(compare_with(EARLY_ENDS, "last lanes", &body, 128), None);
}

/// The bit does nothing without that of this form, and to programs no lane ends early in. Bit 1 alone
/// does nothing to a program that is not on its list (`ENDS_EARLY`).
#[test]
fn early_ends_change_no_other_program() {
    let dxil = |body: &[u32], bits| translated(body, 128, bits).unwrap().dxil;
    for case in CASES.iter().chain(ENDED_EARLY) {
        assert!(dxil(case.body, 0) == dxil(case.body, 1 | 16), "{}", case.name);
        assert!(dxil(case.body, WALK) == dxil(case.body, WALK | 1), "{}", case.name);
        if case.sizes.contains(&128) && case.looped {
            assert!(dxil(case.body, WALK) == dxil(case.body, EARLY_ENDS), "{}", case.name);
        }
    }
}

#[test]
fn an_if_a_lane_outside_it_cannot_walk_keeps_todays_form() {
    for case in REFUSED {
        assert_eq!(everywhere(case), (0, 0), "{}", case.name);
    }
}

#[test]
fn what_a_lane_would_miss_of_its_wave_keeps_todays_form() {
    let before = REFUSED_BEFORE
        .iter()
        .map(|c| (c, [c.body, THEN_ACROSS].concat()));
    let sum = Case {
        name: "whole-wave results added to",
        body: &[],
        sizes: &[64, 128, 256],
        looped: true,
    };
    let sum = (&sum, [&[0x7E0A_02F2], WAVE_SUM, THEN_ADDED_TO].concat()); // v_mov_b32 v5, 1.0
    for (case, body) in before.chain([sum]) {
        let body = body.leak();
        assert_eq!(everywhere(&Case { body, ..*case }), (0, 0), "{}", case.name);
    }
}

/// `Module::settle_joins`: with bit 134217728 in the per-lane form of today, and always in this one.
#[test]
fn a_way_out_of_a_loop_brings_what_its_branch_chose() {
    const SETTLED: u32 = 134217728;
    let alone = &LEFT_TWO_WAYS[..LEFT_TWO_WAYS.len() - THEN_ACROSS.len()];
    let [old, new] = [0, SETTLED].map(|bits| translated(alone, 64, bits).unwrap());
    let stored = |l: &Lowered| l.values.as_ref().unwrap().run(64, &INPUT, false).output;
    assert_eq!(stored(&old), stored(&new));
    // (the choices themselves are gone)
    assert!(new.dxil.len() < old.dxil.len());
    let own = [WALK, WALK | SETTLED].map(|bits| translated(LEFT_TWO_WAYS, 128, bits).unwrap());
    assert!(own[0].walked && own[0].dxil == own[1].dxil);
}

//! Real branches in groups the host splits (`lower/walk.rs`, #745) against the forms of today: the
//! emitted graphs of both run in the test executor, in both arrival orders of the host waves. It
//! stops at a group barrier some thread does not come to.
use super::Options;
use super::console_tests::{body_native, lower_body_options, lower_native_program};
use super::lower::Lowered;
use cases::{CASES, Case, IN_AN_IF, LOADS, REFUSED, twice, with_lanes};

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

/// `body` as it is translated today, if it is: with the lanes of an early out kept to the end where
/// it must be so, as `emit_fast` does.
fn today(body: &[u32], threads: u32) -> Option<Lowered> {
    lower_body_options(body, threads, 1024, Options::default())
        .ok()
        .or_else(|| {
            let native = body_native(body, threads, 1024);
            let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            lower_native_program(&native, &crate::ir::keep_lanes_to_end(&p)?).ok()
        })
}

/// Runs `body` in today's form and with real branches, and compares what each lane stores and which
/// memory is read. The group barriers of both, if this form was taken.
fn compare(name: &str, body: &[u32], threads: u32) -> Option<(usize, usize)> {
    let options = Options {
        shader_opt: 33554432,
        ..Default::default()
    };
    let new = lower_body_options(body, threads, 1024, options)
        .ok()
        .filter(|n| n.walked)?;
    let old = today(body, threads)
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
    // The vote alone where no lane is in it; with a lane in it, the vote and the read.
    assert_eq!((got[0].1, got[1].1), (2, 4), "{got:?}");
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

#[test]
fn an_if_a_lane_outside_it_cannot_walk_keeps_todays_form() {
    for case in REFUSED {
        assert_eq!(everywhere(case), (0, 0), "{}", case.name);
    }
}

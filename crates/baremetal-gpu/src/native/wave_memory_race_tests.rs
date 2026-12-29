//! A console wave of 64 lanes that reads a buffer and then overwrites it in place, run as two
//! 32-lane host waves. On the console every lane of the wave has loaded before any lane stores:
//! the wave runs one instruction at a time. Two host waves have no such order between them, so
//! one half may store before the other has loaded. Group memory has a rule for this
//! (`split_wave_barriers`, #254); `BAREMETAL_SHADER_OPT` bit 32768 (`lower/wave_memory.rs` in
//! `baremetal_shader`) is the same for title memory reached through `global_load_dword` and
//! `global_store_dword`. With the bit every group must come out as on the console; without it
//! the halves race, and one test prints how often.
//!
//! Synthetic GFX10 programs of our own (assembled with
//! `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`), one console wave a group, each
//! group on 64 dwords of its own. `s[2:3]` is `dst`, `s5` the group id. Skipped without the Metal
//! Shader Converter.

use super::addr_tests::{Fixture, VA_A, halves, title, translate_wave};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::title::Pipe;
use baremetal_shader::emit::Options;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
const LANES: usize = 64;
/// 128 KiB of the 256 KiB the fixture shows from `dst`.
const GROUPS: usize = 512;
const ROUNDS: usize = 20;
const ADDED: u32 = 0x1_0000;
/// The bit of the wave's order in memory.
const WAVE_MEMORY: u32 = 32768;
/// Bytes from a group's dwords to its dwords in the second table of [`STORE_THEN_LOAD`].
const SECOND: u32 = (GROUPS * LANES * 4) as u32;

/// Lane `i` loads the dword of lane `63 - i`, in the other half, adds [`ADDED`] and stores it
/// in its own.
const MIRROR: &[u32] = &[
    0x8F07_8805, // s_lshl_b32 s7, s5, 8
    0x4C02_00BF, // v_sub_nc_u32 v1, 63, v0
    0x3402_0282, // v_lshlrev_b32 v1, 2, v1
    0x4A02_0207, // v_add_nc_u32 v1, s7, v1
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0x4A06_0607, // v_add_nc_u32 v3, s7, v3
    0xDC30_8000,
    0x0202_0001, // global_load_dword v2, v1, s[2:3]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x4A04_04FF,
    ADDED, // v_add_nc_u32 v2, 0x10000, v2
    0xDC70_8000,
    0x0002_0203, // global_store_dword v3, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

/// Each lane sums the 64 dwords of its group, one a trip of a scalar loop, and stores the sum
/// plus its index in its own: a table read whole and then overwritten.
const SUM: &[u32] = &[
    0x8F07_8805, // s_lshl_b32 s7, s5, 8
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0x4A06_0607, // v_add_nc_u32 v3, s7, v3
    0xBE88_0380, // s_mov_b32 s8, 0
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0A_0207, // v_mov_b32 v5, s7
    0xDC30_8000,
    0x0202_0005, // header: global_load_dword v2, v5, s[2:3]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x4A08_0504, // v_add_nc_u32 v4, v4, v2
    0x4A0A_0A84, // v_add_nc_u32 v5, 4, v5
    0x8008_8108, // s_add_u32 s8, s8, 1
    0xBF0A_C008, // s_cmp_lt_u32 s8, 64
    0xBF85_FFF8, // s_cbranch_scc1 header
    0x4A04_0104, // v_add_nc_u32 v2, v4, v0
    0xDC70_8000,
    0x0002_0203, // global_store_dword v3, v2, s[2:3]
    0xBF81_0000, // s_endpgm
];

/// Lane `i` stores its place plus [`SECOND`] in its own dword, then loads the dword of lane
/// `63 - i` and stores that in a second table: a table written and then read by other lanes.
const STORE_THEN_LOAD: &[u32] = &[
    0x8F07_8805, // s_lshl_b32 s7, s5, 8
    0x4C02_00BF, // v_sub_nc_u32 v1, 63, v0
    0x3402_0282, // v_lshlrev_b32 v1, 2, v1
    0x4A02_0207, // v_add_nc_u32 v1, s7, v1
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0x4A06_0607, // v_add_nc_u32 v3, s7, v3
    0x4A04_06FF,
    SECOND, // v_add_nc_u32 v2, 0x20000, v3
    0xDC70_8000,
    0x0002_0203, // global_store_dword v3, v2, s[2:3]
    0xDC30_8000,
    0x0402_0001, // global_load_dword v4, v1, s[2:3]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x4A06_06FF,
    SECOND, // v_add_nc_u32 v3, 0x20000, v3
    0xDC70_8000,
    0x0002_0403, // global_store_dword v3, v4, s[2:3]
    0xBF81_0000, // s_endpgm
];

fn before() -> Vec<u32> {
    (0..(2 * GROUPS * LANES) as u32).collect()
}

/// `table` with the second one as it was.
fn first_only(mut table: Vec<u32>) -> Vec<u32> {
    table.extend((GROUPS * LANES) as u32..(2 * GROUPS * LANES) as u32);
    table
}

fn mirrored() -> Vec<u32> {
    let lanes = LANES as u32;
    first_only(
        (0..(GROUPS * LANES) as u32)
            .map(|at| at / lanes * lanes + (lanes - 1 - at % lanes) + ADDED)
            .collect(),
    )
}

fn summed() -> Vec<u32> {
    let lanes = LANES as u32;
    let sum = |group: u32| lanes * lanes * group + lanes * (lanes - 1) / 2;
    first_only(
        (0..(GROUPS * LANES) as u32)
            .map(|at| sum(at / lanes) + at % lanes)
            .collect(),
    )
}

fn stored_then_loaded() -> Vec<u32> {
    let lanes = LANES as u32;
    let all = (GROUPS * LANES) as u32;
    let mut table: Vec<_> = (0..all).map(|at| at * 4 + SECOND).collect();
    table.extend((0..all).map(|at| (at / lanes * lanes + (lanes - 1 - at % lanes)) * 4 + SECOND));
    table
}

const PROGRAMS: [(&str, &[u32], fn() -> Vec<u32>); 3] = [
    ("mirror", MIRROR, mirrored),
    ("sum", SUM, summed),
    ("store then load", STORE_THEN_LOAD, stored_then_loaded),
];

/// [`ROUNDS`] dispatches of [`GROUPS`] groups of `words`, each over fresh data: the rounds and
/// groups in all whose dwords in either table are not `want`'s. `None`: skipped.
fn wrong(words: &[u32], options: Options, want: &[u32]) -> Option<(usize, usize)> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let options = Options {
        thread_counts: true,
        ..options
    };
    let cs = translate_wave(words, 5, 1 << 7, LANES as u32, true, options);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "race") else {
        panic!("not made: {:?}", t.shaders)
    };
    let [c, d] = halves(VA_A + 0x4_0000);
    let of = |table: &[u32], g: usize| {
        [
            table[g * LANES..][..LANES].to_vec(),
            table[(GROUPS + g) * LANES..][..LANES].to_vec(),
        ]
    };
    let (mut rounds, mut groups) = (0, 0);
    for _ in 0..ROUNDS {
        f.put(DST, &before());
        let mut l = NativeList::default();
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[0, 0, c, d, 0]);
        l.dispatch_threads([(GROUPS * LANES) as u32, 1, 1]).unwrap();
        super::run(&t.host, &[&l]);
        let got = f.get(DST, 2 * GROUPS * LANES);
        let bad = (0..GROUPS).filter(|&g| of(&got, g) != of(want, g)).count();
        rounds += usize::from(bad != 0);
        groups += bad;
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    Some((rounds, groups))
}

/// The three forms a group of one console wave may take here.
fn forms(shader_opt: u32) -> [(&'static str, Options); 3] {
    let usual = Options {
        shader_opt,
        ..shaders::options()
    };
    [
        ("as the host translates", usual),
        (
            "32-lane waves of their own",
            Options {
                native_wave32: true,
                ..usual
            },
        ),
        (
            "no paired retry",
            Options {
                paired_waves: false,
                ..usual
            },
        ),
    ]
}

#[test]
fn the_expected_tables_are_what_one_wave_at_a_time_gives() {
    // The console's order, on the CPU: every lane loads, then every lane stores.
    let old = before();
    let (mut mirror, mut sum, mut both) = (old.clone(), old.clone(), old.clone());
    for group in 0..GROUPS {
        let at = group * LANES;
        let total = old[at..][..LANES]
            .iter()
            .fold(0u32, |a, &b| a.wrapping_add(b));
        for lane in 0..LANES {
            mirror[at + lane] = old[at + LANES - 1 - lane] + ADDED;
            sum[at + lane] = total + lane as u32;
            both[at + lane] = ((at + lane) * 4) as u32 + SECOND;
        }
        for lane in 0..LANES {
            both[GROUPS * LANES + at + lane] = both[at + LANES - 1 - lane];
        }
    }
    assert_eq!(mirror, mirrored());
    assert_eq!(sum, summed());
    assert_eq!(both, stored_then_loaded());
}

#[test]
fn with_the_bit_each_half_sees_memory_as_the_whole_wave_left_it() {
    for (name, words, want) in PROGRAMS {
        for (form, options) in forms(WAVE_MEMORY) {
            let Some(got) = wrong(words, options, &want()) else {
                return;
            };
            assert_eq!(
                got,
                (0, 0),
                "{name}, {form}: rounds of {ROUNDS} and groups of {} wrong",
                ROUNDS * GROUPS
            );
        }
    }
}

/// Not a check: the halves race without the bit, so a count of 0 proves nothing and no count is
/// asked for. Run with `--nocapture` for the numbers of this Mac.
#[test]
fn without_the_bit_the_race_is_counted() {
    for (name, words, want) in PROGRAMS {
        for (form, options) in forms(0) {
            let Some((rounds, groups)) = wrong(words, options, &want()) else {
                return;
            };
            println!(
                "{name}, {form}: {rounds} of {ROUNDS} rounds and {groups} of {} groups wrong",
                ROUNDS * GROUPS
            );
        }
    }
}

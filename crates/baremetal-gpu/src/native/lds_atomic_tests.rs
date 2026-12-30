//! Atomics on LDS in groups of four console waves, on the GPU: our own programs, each in lockstep's
//! paired form and in the communicating schedule. The order the lanes come in is free, as on the
//! console, so the checks hold for any order. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, title, try_translate_native};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::title::Pipe;
use baremetal_shader::emit::{HostShader, Options};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

mod cases {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../baremetal-shader/tests/fixtures/lds_atomic_cases.rs"
    ));
}
use cases::{FIRST, POOL, POOL_LEFT, POOLS, TAKEN, kind, operand};

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// `words` as a group of 256 threads with 512 bytes of LDS, constants in `s[0:3]` and the buffer it
/// writes, a root view, in `s[4:5]`.
fn translate(words: &[u32], options: Options) -> HostShader {
    let constants = RootParam {
        root: RootType::Constants,
        table_offset_dwords: 0,
        sgprs: 4,
        base_register: 0,
        user_data: 0,
        slot: 0,
    };
    let view = RootParam {
        root: RootType::Descriptor,
        sgprs: 2,
        user_data: 4,
        slot: 1,
        ..constants
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![constants, view],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 2,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 6 << 1 | 1 << 15,
            threads: [256, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    try_translate_native(&native, options).unwrap()
}

/// `words` in the paired form and in the communicating schedule.
fn both_forms(words: &[u32]) -> [(&'static str, HostShader); 2] {
    let host = shaders::options();
    let paired = Options {
        paired_waves: true,
        no_comm_waves: true,
        ..host
    };
    let schedule = Options {
        paired_waves: false,
        no_comm_waves: false,
        ..host
    };
    [
        ("paired", translate(words, paired)),
        ("schedule", translate(words, schedule)),
    ]
}

/// The GPU's wall time for `groups` groups of `shader`, and `dwords` of what they stored.
fn run(shader: &HostShader, groups: u32, dwords: usize) -> Option<(std::time::Duration, Vec<u32>)> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let Pipe::Compute(pso) = t.compute_pipe(shader, "lds atomics") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[0; 4]);
    l.set_compute_root_view(1, VA_A + 0x4_0000);
    l.dispatch(groups, 1, 1).unwrap();
    let start = std::time::Instant::now();
    super::run(&t.host, &[&l]);
    let took = start.elapsed();
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    Some((took, f.get(DST, dwords)))
}

/// The lanes that go round the loop, and on which turns: (thread, turn).
fn turns() -> impl Iterator<Item = (u32, u32)> {
    (0..200).flat_map(|t| (t / 64..4).map(move |n| (t, n)))
}

/// The host takes the paired form for [`POOLS`]. In either form no unit is taken twice, none is
/// lost and every number is given once.
#[test]
fn pools_shared_by_swaps_lose_and_double_nothing_in_either_form() {
    let forms = both_forms(&POOLS);
    let host = translate(&POOLS, shaders::options());
    assert!(forms[0].1.dxil != forms[1].1.dxil, "two forms");
    assert!(
        host.dxil == forms[0].1.dxil,
        "the host takes the paired form"
    );
    for (form, shader) in forms {
        let Some((_, got)) = run(&shader, 1, 0xC01) else {
            return;
        };
        let mut taken: [Vec<(u32, u32)>; 4] = Default::default();
        let mut numbers = Vec::new();
        for (t, n) in turns() {
            let at = (n * 512 + t * 2) as usize;
            // The lane took `size` units off the top of what the pool held.
            let size = (t >> 2 & 7) + 1;
            taken[t as usize % 4].push((got[at] - size, got[at]));
            numbers.push(got[at + 1]);
        }
        for units in &mut taken {
            units.sort_unstable();
            assert_eq!(
                (units[0].0, units.last().unwrap().1),
                (POOL_LEFT, POOL),
                "{form}"
            );
            assert!(
                units.windows(2).all(|w| w[0].1 == w[1].0),
                "{form}: {units:?}"
            );
        }
        numbers.sort_unstable();
        assert_eq!(numbers, (0..TAKEN).collect::<Vec<_>>(), "{form}");
        assert_eq!(got[0x800..0xA00], [POOL_LEFT, TAKEN].repeat(256), "{form}");
        assert_eq!(got[0xC00], CANARY, "{form}");
    }
}

/// [`POOLS`] in 4,096 groups at once, where lanes of many groups fight for the GPU: every group
/// checks what it has left, and one that is wrong marks it.
#[test]
fn pools_shared_by_swaps_are_right_at_world_scale_in_either_form() {
    for (form, shader) in both_forms(&POOLS) {
        let Some((_, got)) = run(&shader, 4_096, 0xC01) else {
            return;
        };
        assert_eq!(got[0x800..0xA00], [POOL_LEFT, TAKEN].repeat(256), "{form}");
        assert_eq!(got[0xC00], CANARY, "{form}: a group with another result");
    }
}

/// Every kind of atomic the paired form is let have (`waits::lds_atomic`), with a result and
/// without, in a loop each wave goes round a different number of times. Each atomic finds what the
/// one before it left, so what they found and what is left at the end is what was there first and
/// what each of them made.
#[test]
fn each_kind_of_lds_atomic_happens_once_a_lane_in_either_form() {
    type Kind = (&'static str, u32, fn(u32, u32) -> u32);
    // The first word of the instruction with a result, and what it makes of the word.
    let kinds: [Kind; 11] = [
        ("ds_add_rtn_u32", 0xD880_0000, |a, b| a.wrapping_add(b)),
        ("ds_sub_rtn_u32", 0xD884_0000, |a, b| a.wrapping_sub(b)),
        ("ds_min_rtn_i32", 0xD894_0000, |a, b| {
            (a as i32).min(b as i32) as u32
        }),
        ("ds_max_rtn_i32", 0xD898_0000, |a, b| {
            (a as i32).max(b as i32) as u32
        }),
        ("ds_min_rtn_u32", 0xD89C_0000, u32::min),
        ("ds_max_rtn_u32", 0xD8A0_0000, u32::max),
        ("ds_and_rtn_b32", 0xD8A4_0000, |a, b| a & b),
        ("ds_or_rtn_b32", 0xD8A8_0000, |a, b| a | b),
        ("ds_xor_rtn_b32", 0xD8AC_0000, |a, b| a ^ b),
        ("ds_wrxchg_rtn_b32", 0xD8B4_0000, |_, b| b),
        ("ds_cmpst_rtn_b32", 0xD8C0_0000, |a, b| {
            if a == FIRST { b } else { a }
        }),
    ];
    for (name, op, make) in kinds {
        let swap = name.starts_with("ds_cmpst");
        // The operand v8; ds_cmpst compares with v9 and stores v8.
        let data = if swap { 0x0008_0901 } else { 0x0000_0801 };
        // Without a result, on the word at 4. An exchange always has one: into v10.
        let without = match name {
            "ds_wrxchg_rtn_b32" => [op | 4, 0x0A00_0000 | data],
            _ => [op & !0x0080_0000 | 4, data],
        };
        let words = kind([op, 0x0600_0000 | data], without);
        let forms = both_forms(&words);
        assert!(forms[0].1.dxil != forms[1].1.dxil, "{name}: two forms");
        for (form, shader) in forms {
            let Some((_, got)) = run(&shader, 1, 0x600) else {
                return;
            };
            let (mut found, mut made) = (Vec::new(), vec![FIRST]);
            for (t, n) in turns() {
                let old = got[(n * 256 + t) as usize];
                found.push(old);
                made.push(make(old, operand(t, n)));
            }
            let left = got[0x400];
            found.push(left);
            found.sort_unstable();
            made.sort_unstable();
            assert_eq!(found, made, "{name}, {form}");
            assert_eq!(
                got[0x400..0x600],
                got[0x400..0x402].repeat(256),
                "{name}, {form}"
            );
            // Where the order does not matter, the word without results comes to the same. Else it
            // holds one lane's operand: the first one's to swap, the last one's to exchange.
            if !swap && name != "ds_wrxchg_rtn_b32" {
                let all = turns().fold(FIRST, |a, (t, n)| make(a, operand(t, n)));
                assert_eq!([left, got[0x401]], [all, all], "{name}, {form}");
            } else {
                let mut operands = turns().map(|(t, n)| operand(t, n));
                assert!(operands.all(|o| o != FIRST));
                let mut operands = turns().map(|(t, n)| operand(t, n));
                assert!(operands.any(|o| o == got[0x401]), "{name}, {form}");
            }
        }
    }
}

/// [`POOLS`] in both forms by the number of groups (a measurement): the least of 9 runs each, taken
/// in turns.
#[test]
#[ignore = "measurement"]
fn pools_shared_by_swaps_by_group_count() {
    let forms = both_forms(&POOLS);
    for groups in [1u32, 16, 256, 1_024, 4_096, 16_384] {
        let mut least = [std::time::Duration::MAX; 2];
        for _ in 0..9 {
            for (n, (_, shader)) in forms.iter().enumerate() {
                let Some((took, _)) = run(shader, groups, 1) else {
                    return;
                };
                least[n] = least[n].min(took);
            }
        }
        eprintln!(
            "groups {groups:5}: {} {:?}, {} {:?}",
            forms[0].0, least[0], forms[1].0, least[1]
        );
    }
}

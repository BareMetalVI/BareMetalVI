#![cfg(target_os = "macos")]

mod common;

use baremetal_metal::backend::{ComputeBackend, Dispatch, Heaps, RootArgs, RootLayout, RootParam};
use baremetal_metal::resources::{HeapKind, ResourceBackend};
use baremetal_shader::emit::{HostShader, MEMORY_SPACE, Options, USER_DATA_SPACE, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NativeRoot, RootType, StageIo,
    UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};
use common::{Arena, backend, run};

fn shader(body: &[u32]) -> HostShader {
    let words = [
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0200, // v_mov_b32 v1, s0
    ];
    let end = [0xE070_0000, 0x8002_0000, 0xBF81_0000]; // buffer_store_dword v0; s_endpgm
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            NativeRoot {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            NativeRoot {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 2,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: words
            .iter()
            .chain(body)
            .chain(&end)
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let mut empty = [0; 32];
    empty[..4].copy_from_slice(b"DXBC");
    empty[20] = 1;
    empty[24] = 32;
    let c = Container::parse(&empty).unwrap();
    emit_with(&c, &native, &p, &st, &io, &res, Options::default()).unwrap()
}

#[test]
fn float_shortcuts_preserve_gpu_output_bits() {
    let Some(m) = backend() else { return };
    let arena = Arena::new(&m, 1);
    let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
    m.write_buffer(&heap, 0, &arena.buf, arena.at(0), 4);
    let layout = RootLayout {
        params: vec![
            RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: 4,
            },
            RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            },
        ],
        bounds_checked: true,
        static_samplers: vec![],
    };
    let both_v1 = 257 | (257 << 9);
    let inputs = [
        0,
        0x8000_0000,
        1,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_1234,
        0xffc0_5678,
        0x7f80_0203,
    ];
    let cases: &[&[u32]] = &[
        &[0xD510_0000, both_v1], // v_max_f32 v0, v1, v1
        &[0xD50F_0000, both_v1], // v_min_f32 v0, v1, v1
        &[0x7E04_02FF, 0x3f80_0000, 0xD510_0000, 257 | (258 << 9)], // max(v1, 1.0)
        &[0x7E04_02FF, 0xbf80_0000, 0xD50F_0000, 258 | (257 << 9)], // min(-1.0, v1)
        &[(0x07 << 25) | (1 << 9) | 0x80], // v_mul_legacy_f32 v0, 0, v1
        &[0xD510_0002, both_v1, 0xD50F_0000, 257 | (258 << 9)], // min(v1, max(v1, v1))
    ];
    let mut results = blake3::Hasher::new();
    let mut translated = blake3::Hasher::new();
    for (case, body) in cases.iter().enumerate() {
        let cs = shader(body);
        translated.update(&cs.dxil);
        let pso = m.create_compute_pipeline_with(&cs.dxil, &layout).unwrap();
        for input in inputs {
            let mut data = [0; 4];
            for u in &cs.user_data {
                if (u.slot, u.dword) == (0, 0) {
                    data[u.index as usize] = input;
                }
            }
            arena.write(0, &[0xdead_beefu32]);
            run(
                &m,
                &[Dispatch {
                    pipeline: &pso,
                    root: RootArgs::default()
                        .constants(&data)
                        .address(m.gpu_address(&arena.buf, arena.at(16).cast())),
                    resources: vec![],
                    heaps: Heaps {
                        resource: Some(&heap),
                        sampler: None,
                    },
                    heap_access: Default::default(),
                    groups: [1, 1, 1],
                    threads_per_group: [1, 1, 1],
                    indirect: None,
                    count: None,
                    barrier_before: false,
                }],
            );
            let value = arena.read::<u32>(0, 1)[0];
            assert_ne!(
                value, 0xdead_beef,
                "case {case} input {input:#010x} did not write"
            );
            let flushed = if input & 0x7f80_0000 == 0 {
                input & 0x8000_0000
            } else {
                input
            };
            let operand = f32::from_bits(flushed);
            let expected = match case {
                4 => 0,
                _ if operand.is_nan() => {
                    if matches!(case, 0 | 1 | 5) {
                        assert!(f32::from_bits(value).is_nan());
                    }
                    // Compare the hardware's NaN result bit for bit between the switch arms.
                    value
                }
                2 => operand.max(1.0).to_bits(),
                3 => operand.min(-1.0).to_bits(),
                _ => flushed,
            };
            assert_eq!(value, expected, "case {case} input {input:#010x}");
            results.update(&value.to_le_bytes());
        }
    }
    println!("float GPU output bits {}", results.finalize().to_hex());
    println!("float GPU fixture DXIL {}", translated.finalize().to_hex());
}

const SIGN: u32 = 0x8000_0000;
const EXPONENT: u32 = 0x7f80_0000;

/// A 32-bit denormal read as a zero of its sign, as the console's float mode reads it.
fn flush(bits: u32) -> u32 {
    if bits & EXPONENT == 0 {
        bits & SIGN
    } else {
        bits
    }
}

fn is_nan(bits: u32) -> bool {
    f32::from_bits(bits).is_nan()
}

/// `v_max_f32`/`v_min_f32` on two non-NaN operands as the translation defines them: denormals
/// flushed, and -0 ordered below +0.
fn max_min(max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (flush(a), flush(b));
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x == y {
        // Equal values (two zeros of either sign): max takes the positive one, min the negative.
        return if max == (a & SIGN != 0) { b } else { a };
    }
    if (x > y) == max { a } else { b }
}

/// `v_med3_f32(x, -1, 1)` for a non-NaN `x`: `x` flushed and clamped to [-1, 1].
fn med3_unit(x: u32) -> u32 {
    let x = flush(x);
    let f = f32::from_bits(x);
    if f < -1.0 {
        (-1.0f32).to_bits()
    } else if f > 1.0 {
        1.0f32.to_bits()
    } else {
        x
    }
}

/// The paths of bits 1024 and 2048 that `float_shortcuts_preserve_gpu_output_bits` does not
/// reach (a constant that does not beat denormals, infinities, a constant denormal, a negative
/// zero for the legacy multiply, flushed values through `clamp` and `v_med3_f32`), on about 2,600
/// inputs: every class edge, then random bits, random denormals and random NaNs. Non-NaN results
/// are checked against the console's rules; NaN results (and the clamp of a zero, whose sign the
/// host decides) go into the printed hash, which must be the same for every `BAREMETAL_SHADER_OPT`
/// arm (0, 1024, 2048, 3072).
#[test]
fn float_shortcuts_match_the_console_on_many_inputs() {
    let Some(m) = backend() else { return };
    let arena = Arena::new(&m, 1);
    let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
    m.write_buffer(&heap, 0, &arena.buf, arena.at(0), 4);
    let layout = RootLayout {
        params: vec![
            RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: 4,
            },
            RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            },
        ],
        bounds_checked: true,
        static_samplers: vec![],
    };
    let mut inputs: Vec<u32> = vec![
        0,
        SIGN,
        1,
        2,
        0x0040_0000,
        0x007f_ffff,
        0x8000_0001,
        0x807f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x8080_0000,
        0x3f00_0000,
        0xbf00_0000,
        0x3f80_0000,
        0x3f80_0001,
        0xbf80_0000,
        0xbf7f_ffff,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7f80_0001,
        0x7fc0_0000,
        0x7fff_ffff,
        0xffc0_5678,
        0xffff_ffff,
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 32) as u32
    };
    for _ in 0..2_000 {
        inputs.push(next());
    }
    for _ in 0..500 {
        inputs.push(next() & !EXPONENT); // denormals and zeros of both signs
    }
    for _ in 0..100 {
        inputs.push(next() | EXPONENT | 1); // NaNs (and never infinity: the low bit is set)
    }
    let v = |n: u32| 256 + n;
    let op3 = |opcode: u32, clamp: bool, dst: u32| {
        0xD400_0000 | opcode << 16 | (clamp as u32) << 15 | dst
    };
    let src = |a: u32, b: u32, c: u32| a | b << 9 | c << 18;
    let mov_v2 = |bits: u32| [0x7E04_02FF, bits]; // v_mov_b32 v2, literal
    let mov_v3 = |bits: u32| [0x7E06_02FF, bits]; // v_mov_b32 v3, literal
    let (max, min, med3) = (0x110, 0x10F, 0x157);
    let with_v2 = |bits: u32, rest: &[u32]| [&mov_v2(bits)[..], rest].concat();
    type Expect = fn(u32) -> Option<u32>;
    let cases: Vec<(&str, Vec<u32>, Expect)> = vec![
        (
            "max(x, -1)",
            with_v2(0xbf80_0000, &[op3(max, false, 0), src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| max_min(true, x, 0xbf80_0000)),
        ),
        (
            "min(x, 1)",
            with_v2(0x3f80_0000, &[op3(min, false, 0), src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| max_min(false, x, 0x3f80_0000)),
        ),
        (
            "max(+inf, x)",
            with_v2(EXPONENT, &[op3(max, false, 0), src(v(2), v(1), 0)]),
            |_| Some(EXPONENT),
        ),
        (
            "min(x, -inf)",
            with_v2(SIGN | EXPONENT, &[op3(min, false, 0), src(v(1), v(2), 0)]),
            |_| Some(SIGN | EXPONENT),
        ),
        (
            "max(x, -inf)",
            with_v2(SIGN | EXPONENT, &[op3(max, false, 0), src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| flush(x)),
        ),
        (
            "min(+inf, x)",
            with_v2(EXPONENT, &[op3(min, false, 0), src(v(2), v(1), 0)]),
            |x| (!is_nan(x)).then(|| flush(x)),
        ),
        (
            "max(x, denormal)",
            with_v2(1, &[op3(max, false, 0), src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| max_min(true, x, 0)),
        ),
        (
            "min(-denormal, x)",
            with_v2(SIGN | 1, &[op3(min, false, 0), src(v(2), v(1), 0)]),
            |x| (!is_nan(x)).then(|| max_min(false, SIGN, x)),
        ),
        // v_mul_legacy_f32 v0, v2, v1 with v2 = -0: zero times anything is +0.
        (
            "mul_legacy(-0, x)",
            with_v2(SIGN, &[(0x07 << 25) | (1 << 9) | v(2)]),
            |_| Some(0),
        ),
        (
            "min(clamp(max(x, x)), same)",
            vec![
                op3(max, true, 2),
                src(v(1), v(1), 0),
                op3(min, false, 0),
                src(v(2), v(2), 0),
            ],
            |x| {
                let f = f32::from_bits(flush(x));
                (!f.is_nan() && f != 0.0).then(|| f.clamp(0.0, 1.0).to_bits())
            },
        ),
        (
            "max(med3(x, -1, 1), same)",
            [
                &mov_v2(0xbf80_0000)[..],
                &mov_v3(0x3f80_0000),
                &[
                    op3(med3, false, 2),
                    src(v(1), v(2), v(3)),
                    op3(max, false, 0),
                    src(v(2), v(2), 0),
                ],
            ]
            .concat(),
            |x| (!is_nan(x)).then(|| med3_unit(x)),
        ),
        // The forms of BAREMETAL_SHADER_OPT bit 4096 (#834): a max or min against a +-0 constant,
        // and of two operands under `abs` (VOP3 abs bits 8 and 9 for sources 0 and 1).
        (
            "max(x, +0)",
            with_v2(0, &[op3(max, false, 0), src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| max_min(true, x, 0)),
        ),
        (
            "max(-0, x)",
            with_v2(SIGN, &[op3(max, false, 0), src(v(2), v(1), 0)]),
            |x| (!is_nan(x)).then(|| max_min(true, x, SIGN)),
        ),
        (
            "min(x, -0)",
            with_v2(SIGN, &[op3(min, false, 0), src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| max_min(false, x, SIGN)),
        ),
        (
            "min(+0, x)",
            with_v2(0, &[op3(min, false, 0), src(v(2), v(1), 0)]),
            |x| (!is_nan(x)).then(|| max_min(false, x, 0)),
        ),
        (
            "max(|x|, |-0.5|)",
            with_v2(
                0xbf00_0000,
                &[op3(max, false, 0) | 0x300, src(v(1), v(2), 0)],
            ),
            |x| (!is_nan(x)).then(|| max_min(true, x & !SIGN, 0x3f00_0000)),
        ),
        (
            "min(|x|, |-0|)",
            with_v2(SIGN, &[op3(min, false, 0) | 0x300, src(v(1), v(2), 0)]),
            |x| (!is_nan(x)).then(|| max_min(false, x & !SIGN, 0)),
        ),
        (
            "max(|x|, |x|) of two reads",
            vec![op3(max, false, 0) | 0x300, src(v(1), v(1), 0)],
            |x| (!is_nan(x)).then(|| flush(x & !SIGN)),
        ),
    ];
    let mut results = blake3::Hasher::new();
    let mut translated = blake3::Hasher::new();
    let mut checked = 0;
    for (name, body, expect) in &cases {
        let cs = shader(body);
        translated.update(&cs.dxil);
        let pso = m.create_compute_pipeline_with(&cs.dxil, &layout).unwrap();
        for &input in &inputs {
            let mut data = [0; 4];
            for u in &cs.user_data {
                if (u.slot, u.dword) == (0, 0) {
                    data[u.index as usize] = input;
                }
            }
            arena.write(0, &[0xdead_beefu32]);
            run(
                &m,
                &[Dispatch {
                    pipeline: &pso,
                    root: RootArgs::default()
                        .constants(&data)
                        .address(m.gpu_address(&arena.buf, arena.at(16).cast())),
                    resources: vec![],
                    heaps: Heaps {
                        resource: Some(&heap),
                        sampler: None,
                    },
                    heap_access: Default::default(),
                    groups: [1, 1, 1],
                    threads_per_group: [1, 1, 1],
                    indirect: None,
                    count: None,
                    barrier_before: false,
                }],
            );
            let value = arena.read::<u32>(0, 1)[0];
            if let Some(want) = expect(input) {
                assert_eq!(value, want, "{name}, x = {input:#010x}: got {value:#010x}");
                checked += 1;
            }
            results.update(&value.to_le_bytes());
        }
    }
    println!(
        "{} cases x {} inputs, {checked} checked against the console's rules; GPU output bits {}",
        cases.len(),
        inputs.len(),
        results.finalize().to_hex()
    );
    println!("many-input DXIL {}", translated.finalize().to_hex());
}

/// `v_max_f32`/`v_min_f32` as the console computes them, NaN included (RDNA2 ISA, IEEE mode
/// off): denormals read as zeros, -0 below +0, a NaN operand gives the other operand.
fn console_max_min(max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (flush(a), flush(b));
    match (is_nan(a), is_nan(b)) {
        (true, true) | (false, true) => a,
        (true, false) => b,
        _ => max_min(max, a, b),
    }
}

/// `v_med3_f32` as the console computes it: with a NaN among the three, their minimum.
fn console_med3(a: u32, b: u32, c: u32) -> u32 {
    if is_nan(a) || is_nan(b) || is_nan(c) {
        return console_max_min(false, console_max_min(false, a, b), c);
    }
    let lo = console_max_min(false, a, b);
    let hi = console_max_min(true, a, b);
    console_max_min(true, lo, console_max_min(false, hi, c))
}

type Expect = Box<dyn Fn(u32, u32) -> u32>;

/// Bit 4096's forms (B2.4, #745): a maximum or minimum against ±0, in either operand order; of
/// two operands under `abs`; and a median of three with two ±0 or normal constants, the other
/// operand in each position. Every result is checked against the console's rules, a NaN operand
/// included; where the rules give a NaN (the abs pair of two NaNs), only that the result is a NaN.
/// The checks are the same under every `BAREMETAL_SHADER_OPT` arm (0, 4096, 7168).
#[test]
fn zero_abs_and_clamp_forms_match_the_console() {
    let Some(m) = backend() else { return };
    let arena = Arena::new(&m, 1);
    let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
    m.write_buffer(&heap, 0, &arena.buf, arena.at(0), 4);
    let layout = RootLayout {
        params: vec![
            RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: 4,
            },
            RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            },
        ],
        bounds_checked: true,
        static_samplers: vec![],
    };
    let edges: Vec<u32> = vec![
        0,
        SIGN,
        1,
        0x0040_0000,
        0x007f_ffff,
        0x8000_0001,
        0x807f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x8080_0000,
        0x8080_0001,
        0x3f00_0000,
        0xbf00_0000,
        0x3f80_0000,
        0x3f7f_ffff,
        0x3f80_0001,
        0xbf80_0000,
        0x477f_8000,
        0x7f7f_ffff,
        0xff7f_ffff,
        EXPONENT,
        SIGN | EXPONENT,
        0x7f80_0001,
        0xff80_0001,
        0x7fc0_0000,
        0xffc0_0000,
        0x7fff_ffff,
        0xffff_ffff,
    ];
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 32) as u32
    };
    let mut inputs = edges.clone();
    for _ in 0..1_000 {
        inputs.push(next());
    }
    for _ in 0..300 {
        inputs.push(next() & !EXPONENT); // denormals and zeros of both signs
    }
    for _ in 0..100 {
        inputs.push(next() | EXPONENT | 1); // NaNs of both signs
    }
    let mut pairs: Vec<[u32; 2]> = edges
        .iter()
        .flat_map(|&x| edges.iter().map(move |&y| [x, y]))
        .collect();
    for _ in 0..500 {
        pairs.push([next(), next()]);
    }
    let v = |n: u32| 256 + n;
    let op3 = |opcode: u32, abs: u32| 0xD400_0000 | opcode << 16 | abs << 8; // to v0
    let src = |a: u32, b: u32, c: u32| a | b << 9 | c << 18;
    let mov = |dst: u32, bits: u32| [0x7E00_02FF | dst << 17, bits]; // v_mov_b32 v<dst>, literal
    let (max, min, med3) = (0x110, 0x10F, 0x157);
    let (zero, half, one, minus_two) = (128, 240, 242, 245); // inline 0, 0.5, 1.0, -2.0
    let neg_zero = mov(2, SIGN);
    // (name, body, whether y is read from s1, the console's result for x and y)
    let mut cases: Vec<(String, Vec<u32>, bool, Expect)> = Vec::new();
    for (op, is_max) in [(max, true), (min, false)] {
        let name = if is_max { "max" } else { "min" };
        let one_op = |a: u32, b: u32| [&neg_zero[..], &[op3(op, 0), src(a, b, 0)]].concat();
        cases.push((
            format!("{name}(x, 0)"),
            one_op(v(1), zero),
            false,
            Box::new(move |x, _| console_max_min(is_max, x, 0)),
        ));
        cases.push((
            format!("{name}(0, x)"),
            one_op(zero, v(1)),
            false,
            Box::new(move |x, _| console_max_min(is_max, 0, x)),
        ));
        cases.push((
            format!("{name}(x, -0)"),
            one_op(v(1), v(2)),
            false,
            Box::new(move |x, _| console_max_min(is_max, x, SIGN)),
        ));
        cases.push((
            format!("{name}(-0, x)"),
            one_op(v(2), v(1)),
            false,
            Box::new(move |x, _| console_max_min(is_max, SIGN, x)),
        ));
        cases.push((
            format!("{name}(|x|, |y|)"),
            vec![0x7E04_0201, op3(op, 3), src(v(1), v(2), 0)], // v_mov_b32 v2, s1
            true,
            Box::new(move |x, y| console_max_min(is_max, x & !SIGN, y & !SIGN)),
        ));
    }
    let f = |x: f32| x.to_bits();
    let med3_cases: [(&str, [u32; 3], [u32; 3]); 6] = [
        ("med3(x, 0, 1)", [v(1), zero, one], [1, 0, f(1.0)]),
        ("med3(1, x, 0)", [one, v(1), zero], [f(1.0), 1, 0]),
        (
            "med3(0.5, -2, x)",
            [half, minus_two, v(1)],
            [f(0.5), f(-2.0), 1],
        ),
        (
            "med3(x, -0, 65280)",
            [v(1), v(2), v(3)],
            [1, SIGN, 0x477f_8000],
        ),
        ("med3(-0, x, 0)", [v(2), v(1), zero], [SIGN, 1, 0]),
        ("med3(1, 0.5, x)", [one, half, v(1)], [f(1.0), f(0.5), 1]),
    ];
    for (name, [a, b, c], args) in med3_cases {
        // `args` holds the constants, with 1 where x goes (1 is never one of them).
        let body = [
            &neg_zero[..],
            &mov(3, 0x477f_8000),
            &[op3(med3, 0), src(a, b, c)],
        ]
        .concat();
        cases.push((
            name.to_string(),
            body,
            false,
            Box::new(move |x, _| {
                let [a, b, c] = args.map(|k| if k == 1 { x } else { k });
                console_med3(a, b, c)
            }),
        ));
    }
    let mut results = blake3::Hasher::new();
    let mut translated = blake3::Hasher::new();
    let mut checked = 0;
    for (name, body, two, expect) in &cases {
        let cs = shader(body);
        translated.update(&cs.dxil);
        let pso = m.create_compute_pipeline_with(&cs.dxil, &layout).unwrap();
        let runs: Vec<[u32; 2]> = if *two {
            pairs.clone()
        } else {
            inputs.iter().map(|&x| [x, 0]).collect()
        };
        for [x, y] in runs {
            let mut data = [0; 4];
            for u in &cs.user_data {
                match (u.slot, u.dword) {
                    (0, 0) => data[u.index as usize] = x,
                    (0, 1) => data[u.index as usize] = y,
                    _ => {}
                }
            }
            arena.write(0, &[0xdead_beefu32]);
            run(
                &m,
                &[Dispatch {
                    pipeline: &pso,
                    root: RootArgs::default()
                        .constants(&data)
                        .address(m.gpu_address(&arena.buf, arena.at(16).cast())),
                    resources: vec![],
                    heaps: Heaps {
                        resource: Some(&heap),
                        sampler: None,
                    },
                    heap_access: Default::default(),
                    groups: [1, 1, 1],
                    threads_per_group: [1, 1, 1],
                    indirect: None,
                    count: None,
                    barrier_before: false,
                }],
            );
            let value = arena.read::<u32>(0, 1)[0];
            let want = expect(x, y);
            if is_nan(want) {
                assert!(
                    is_nan(value),
                    "{name}, x = {x:#010x}, y = {y:#010x}: got {value:#010x}, want a NaN"
                );
            } else {
                assert_eq!(
                    value, want,
                    "{name}, x = {x:#010x}, y = {y:#010x}: got {value:#010x}"
                );
                checked += 1;
            }
            results.update(&value.to_le_bytes());
        }
    }
    println!(
        "{} cases, {checked} results checked against the console's rules; GPU output bits {}",
        cases.len(),
        results.finalize().to_hex()
    );
    println!("zero/abs/clamp DXIL {}", translated.finalize().to_hex());
}

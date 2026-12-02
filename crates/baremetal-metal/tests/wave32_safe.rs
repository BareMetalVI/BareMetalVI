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

/// Wave64 `[64, 1, 1]` compute shader with 0 LDS, divergent cross-half lane range guard
/// (`s1 < v0 && v0 < s2`), and a wave-uniform `v_readfirstlane_b32` (reciprocal of `s0`,
/// matching `59d5a7c9d0e8475c`).
fn wave64_uniform_first_lane_shader() -> HostShader {
    let words: [u32; 22] = [
        0xBE84_0303, 0xBE85_0380, 0xF408_0202, 0xFA00_0000, 0xBF8C_C07F,
        0x7D82_0001, 0xBE8C_246A, // v0 > s1
        0x7D88_0002, 0xBE8E_246A, // v0 < s2
        0xBF88_000A,              // s_cbranch_execz +10
        0x7E04_0C00, 0x7E04_5502, 0x1004_04FF, 0x4F7F_FFFE, 0x7E04_0F02, 0x7E20_0502,
        0x4A06_0010, 0x3402_0082, 0xE070_1000, 0x8002_0301,
        0x88FE_0C7E, 0xBF81_0000,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs, wave64: true, vgprs: 4,
        layout: vec![
            NativeRoot { root: RootType::Constants, table_offset_dwords: 0, sgprs: 3, base_register: 0, user_data: 0, slot: 0 },
            NativeRoot { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 1 },
        ],
        used: vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 3, slot: 1 }],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let mut empty = [0u8; 32];
    empty[..4].copy_from_slice(b"DXBC");
    empty[20] = 1;
    empty[24] = 32;
    let c = Container::parse(&empty).unwrap();
    emit_with(&c, &native, &p, &st, &io, &res, Options { wave32_host: true, zero_copy_memory: true, ..Default::default() }).unwrap()
}

#[test]
fn wave32_safe_matches_wave64_across_active_lane_masks() {
    let Some(m) = backend() else { return };
    let arena = Arena::new(&m, 1);
    let heap = m.create_heap(HeapKind::Resource, 1).unwrap();
    m.write_buffer(&heap, 0, &arena.buf, arena.at(0), 64 * 4);
    let layout = RootLayout {
        params: vec![
            RootParam::Constants { register: 0, space: USER_DATA_SPACE, dwords: 4 },
            RootParam::Srv { register: 1, space: MEMORY_SPACE },
        ],
        bounds_checked: true,
        static_samplers: vec![],
    };
    let cs = wave64_uniform_first_lane_shader();
    let pso = m.create_compute_pipeline_with(&cs.dxil, &layout).unwrap();

    // Full both halves, inactive upper half, inactive lower half, cross-half window, empty mask.
    let cases: &[(u32, u32, u32)] = &[(7, 0, 64), (13, 0, 17), (29, 36, 64), (101, 20, 45), (5, 64, 64)];
    let mut all_bits = blake3::Hasher::new();
    for &(divisor, lo_ex, hi_ex) in cases {
        let mut data = [0u32; 4];
        for u in &cs.user_data {
            if u.slot == 0 {
                data[u.index as usize] = match u.dword { 0 => divisor, 1 => lo_ex, 2 => hi_ex, _ => 0 };
            }
        }
        let sentinel = 0xDEAD_BEEFu32;
        arena.write(0, &[sentinel; 64]);
        run(&m, &[Dispatch {
            pipeline: &pso,
            root: RootArgs::default().constants(&data).address(m.gpu_address(&arena.buf, arena.at(256).cast())),
            resources: vec![],
            heaps: Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            groups: [1, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None, count: None, barrier_before: false,
        }]);
        let got = arena.read::<u32>(0, 64);
        let rec = ((1.0f32 / (divisor as f32)) * f32::from_bits(0x4F7F_FFFE)) as u32;
        for (lane, &val) in got.iter().enumerate() {
            let l = lane as u32;
            if l > lo_ex && l < hi_ex {
                assert!(val.wrapping_sub(l).abs_diff(rec) <= 2, "divisor={divisor} lane={l}");
            } else {
                assert_eq!(val, sentinel, "inactive lane {l} overwritten");
            }
            all_bits.update(&val.to_le_bytes());
        }
    }
    let mode = std::env::var("BAREMETAL_WAVE32_SAFE").unwrap_or_else(|_| "off".into());
    println!("C3.1 wave32_safe ({mode}): dxil={}B output_hash={}", cs.dxil.len(), all_bits.finalize().to_hex());
}

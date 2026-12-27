//! Test resource shape, direction, face and slice independently on the Metal converter.
//! Instruction words assembled from scratch with llvm-mc -mcpu=gfx1010.
#![cfg(target_os = "macos")]
mod common;
use baremetal_metal::{
    backend::{BarrierBefore, ComputeBackend, Dispatch, Heaps, RootArgs, RootLayout, RootParam},
    metal::Metal,
    resources::*,
};
use baremetal_shader::{
    Container,
    emit::{self, HostShader, MEMORY_SPACE, USER_DATA_SPACE},
    io, ir,
    native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as Table, RootType, StageIo,
        UsedResource,
    },
    resource, structure,
};
use common::{Arena, run};
const LANES: usize = 32;
#[derive(Clone, Copy, Debug)]
enum Shape {
    Single,
    Layers,
    Array3,
    Array5,
}
impl Shape {
    fn array(self) -> bool {
        matches!(self, Self::Array3 | Self::Array5)
    }
}
const STEPS: [(&str, &[u32]); 5] = [
    ("mac", &[0x3e16101c]),
    ("fmac", &[0x5616101c]),
    ("fma", &[0xd54b000b, 0x042e101c]),
    ("mad", &[0xd541000b, 0x042c3908]),
    ("mul_add", &[0x1010101c, 0x06161708]),
];
fn program(shape: Shape, combine: &[u32]) -> HostShader {
    let mut words = vec![
        0xbe850380, // s_mov_b32 s5, 0
        0xbe870380, // s_mov_b32 s7, 0
        0xf40c0202, 0xfa000000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
        0xf4080403, 0xfa000000, // s_load_dwordx4 s[16:19], s[6:7], 0x0
        0xf4080502, 0xfa000020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        0xf4080602, 0xfa000040, // s_load_dwordx4 s[24:27], s[4:5], 0x40
        0xbf8cc07f, // s_waitcnt lgkmcnt(0)
        0x34080084, // v_lshlrev_b32_e32 v4, 4, v0
        0xe0381000, 0x80060504, // buffer_load_dwordx4 v[5:8], v4, s[24:27], 0 offen
        0xbf8c3f70, // s_waitcnt vmcnt(0)
        0xd5450009, 0x041e0d05, // v_cubesc_f32 v9, v5, v6, v7
        0xd546000a, 0x041e0d05, // v_cubetc_f32 v10, v5, v6, v7
        0xd5470001, 0x041e0d05, // v_cubema_f32 v1, v5, v6, v7
        0xd544000b, 0x041e0d05, // v_cubeid_f32 v11, v5, v6, v7
        0xd5aa0101, 0x02010101, // v_rcp_f32_e64 v1, |v1|
    ];
    // Divide the projected coordinates by twice the largest component.
    // A plain 2D array uses normalized xy. Cubes carry one more in each component.
    let flat = matches!(shape, Shape::Layers);
    words.extend([0xbe9d03ff, if flat { 0.5f32 } else { 1.5 }.to_bits()]);
    words.extend([
        0xd54b0009, 0x00760309, // v_fma_f32 v9, v9, v1, s29
        0xd54b000a, 0x0076030a, // v_fma_f32 v10, v10, v1, s29
    ]);
    if !matches!(shape, Shape::Single) {
        words.extend([0xbe9c03ff, if flat { 6.0f32 } else { 8.0 }.to_bits()]);
        words.extend_from_slice(combine);
    }
    if matches!(shape, Shape::Single | Shape::Array3) {
        words.extend([0xf09c0f18, 0x00820c09]);
    } else {
        words.extend([0xf09c0f28, 0x00820c09]);
    }
    words.extend([
        0xbf8c3f70, // s_waitcnt vmcnt(0)
        0xe0781000, 0x80050c04, // buffer_store_dwordx4 v[12:15], v4, s[20:23], 0 offen
        0xbf810000, // s_endpgm
    ]);
    let table = |user_data, slot| Table {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |user_data, slot, kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![table(4, 1), table(6, 2)],
        used: vec![
            used(4, 1, ResourceType::Srv, 0, 8),
            used(4, 1, ResourceType::Uav, 8, 4),
            used(4, 1, ResourceType::Srv, 16, 4),
            used(6, 2, ResourceType::Sampler, 0, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [LANES as u32, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let refs = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let inputs = io::raise(&p, &native).unwrap();
    let empty = Container {
        digest: [0; 16],
        version: (1, 0),
        parts: vec![],
    };
    emit::emit(&empty, &native, &p, &st, &inputs, &refs)
        .expect("emit synthetic face and slice program")
}
fn coords(lane: usize) -> ([f32; 4], usize, usize, usize) {
    // Across 32 lanes sample all twelve faces at multiple interior texel centers.
    let layer = lane % 12;
    let x = (lane / 12 + lane) % 4;
    let y = (lane / 12 * 2 + lane / 2 + 1) % 4;
    let u = (x as f32 - 1.5) * 0.5;
    let v = (y as f32 - 1.5) * 0.5;
    let [a, b, c] = match layer % 6 {
        0 => [1., -v, -u],
        1 => [-1., -v, u],
        2 => [u, 1., v],
        3 => [u, -1., -v],
        4 => [u, -v, 1.],
        _ => [-u, -v, -1.],
    };
    ([a, b, c, (layer / 6) as f32], layer, x, y)
}
fn pixel(layer: usize, x: usize, y: usize) -> [u8; 4] {
    [
        (layer + 1) as u8,
        (x * 60 + 13) as u8,
        (y * 55 + 32) as u8,
        247,
    ]
}
fn test(m: &Metal, shape: Shape, steps: &[u32]) -> Vec<[i32; 4]> {
    let cs = program(shape, steps);
    assert!(!cs.memory && !cs.sampler_words && cs.static_samplers.is_empty());
    let mut args = [0u32; 8];
    for u in &cs.user_data {
        args[u.index as usize] = match (u.slot, u.dword) {
            (1, 0) => 5 * 32,
            (2, 0) => 2 * 16,
            _ => panic!("unrecognized root {u:?}"),
        };
    }
    let mut params = vec![RootParam::Constants {
        register: 0,
        space: USER_DATA_SPACE,
        dwords: 8,
    }];
    if cs.view_addresses {
        params.push(RootParam::Srv {
            register: 1,
            space: MEMORY_SPACE,
        })
    }
    for &slot in &cs.root_srvs {
        assert_eq!(slot, emit::VIEW_STRIDES);
        params.push(RootParam::Srv {
            register: u32::from(slot),
            space: emit::ROOT_CBV_SPACE,
        });
    }
    let layout = RootLayout {
        params,
        bounds_checked: true,
        static_samplers: vec![],
    };
    let pipeline = m.create_compute_pipeline_with(&cs.dxil, &layout).unwrap();
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
    desc.dim = TexDim::D2Array;
    desc.depth_or_layers = 12;
    let backing = m.create_texture(&desc).unwrap();
    for layer in 0..12 {
        let data: Vec<u8> = (0..16).flat_map(|n| pixel(layer, n % 4, n / 4)).collect();
        m.upload_texture(&backing, 0, layer, &data, 16, 0);
    }
    let view = match shape {
        Shape::Layers => None,
        _ => Some(
            m.create_texture_view(
                &backing,
                &ViewDesc {
                    format: desc.format,
                    dim: Some(if shape.array() {
                        ViewDim::CubeArray
                    } else {
                        ViewDim::Cube
                    }),
                    mips: (0, 1),
                    slices: (0, if shape.array() { 12 } else { 6 }),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap(),
        ),
    };
    let arena = Arena::new(m, 1);
    const N: usize = LANES * 16;
    let coords: Vec<[f32; 4]> = (0..LANES).map(|i| coords(i).0).collect();
    arena.write(0, &coords);
    arena.write(N, &[0xdead_beefu32; LANES * 4]);
    let res = m.create_heap(HeapKind::Resource, 16).unwrap();
    let smp = m.create_heap(HeapKind::Sampler, 8).unwrap();
    let point = m
        .create_sampler(&SamplerDesc {
            min: Filter::Nearest,
            mag: Filter::Nearest,
            ..Default::default()
        })
        .unwrap();
    m.write_sampler(&smp, 2, &point, 0.);
    m.write_texture(&res, 5, view.as_ref().unwrap_or(&backing), 0.);
    m.write_buffer(&res, 6, &arena.buf, arena.at(N), N as u32);
    m.write_buffer(&res, 7, &arena.buf, arena.at(0), N as u32);
    let mut root = RootArgs::default().constants(&args);
    // View minimum LODs are zero, including the far end of the descriptor metadata table.
    let table = (cs.view_addresses || !cs.root_srvs.is_empty()).then(|| {
        Arena::new(
            m,
            (16usize << 20).div_ceil(baremetal_metal::mem::page_size()),
        )
    });
    if let Some(t) = &table {
        for _ in 0..(usize::from(cs.view_addresses) + cs.root_srvs.len()) {
            root = root.address(m.gpu_address(&t.buf, t.at(0).cast()));
        }
    }
    let dispatch = Dispatch {
        pipeline: &pipeline,
        root: &root.0,
        resources: &[],
        heaps: Heaps {
            resource: Some(&res),
            sampler: Some(&smp),
        },
        heap_access: Default::default(),
        root_heap_views: None,
        groups: [1, 1, 1],
        threads_per_group: [LANES, 1, 1],
        indirect: None,
        count: None,
        barrier_before: BarrierBefore::None,
    };
    run(m, &[dispatch]);
    let values = arena.read::<[f32; 4]>(N, LANES);
    values
        .into_iter()
        .map(|v| {
            v.map(|channel| {
                assert!(channel.is_finite() && channel.to_bits() != 0xdead_beef);
                (channel * 255.).round() as i32
            })
        })
        .collect()
}
fn expected(shape: Shape, lane: usize) -> [i32; 4] {
    let (_, layer, x, y) = coords(lane);
    let layer = if matches!(shape, Shape::Single) {
        layer % 6
    } else {
        layer
    };
    pixel(layer, x, y).map(i32::from)
}
fn exercise(m: &Metal) {
    let mut failed = 0;
    for shape in [Shape::Single, Shape::Layers, Shape::Array3, Shape::Array5] {
        for (method, step) in STEPS {
            if !shape.array() && method != "mac" {
                continue;
            }
            let values = test(m, shape, step);
            let mut errors = [0usize; 2];
            let mut zeros = 0;
            let mut sample = None;
            for (i, v) in values.into_iter().enumerate() {
                let reference = expected(shape, i);
                if reference != v {
                    errors[(i % 12) / 6] += 1;
                    if v == [0; 4] {
                        zeros += 1;
                    }
                    sample.get_or_insert((i, v, reference));
                }
            }
            eprintln!(
                "faces {shape:?} {method} count={LANES} errors={errors:?} zero={zeros} first_mismatch={sample:?}"
            );
            failed += errors.into_iter().sum::<usize>();
        }
    }
    assert_eq!(failed, 0);
}
#[test]
fn sample_faces_and_layers_through_the_converter() {
    for m in common::backends() {
        exercise(&m);
    }
}

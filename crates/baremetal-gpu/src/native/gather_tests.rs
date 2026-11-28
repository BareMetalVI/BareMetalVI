//! A 16-bit unsigned integer texture read through GFX10 `image_gather4_lz` and `image_load`,
//! via DXIL, MSC and Metal. Programs that pack several small fields in such a texel take its
//! bits apart with `v_bfe_u32` and `v_and_b32`, so the read must return the texel's integer
//! bits, not a float made from them. Our lowering reads every texture through a float-typed
//! handle (see `lower.rs`, the d16 note), so this checks what Metal returns on that path.
//! One wave64 covers an 8 x 8 texture. No instructions or data come from a title.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::{list::NativeList, shaders, title::Pipe};
use baremetal_backend::resources::{HeapKind, ResourceBackend};
use baremetal_shader::emit::{HostShader, emit_with};
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, io, ir, resource, structure};

const SIDE: u32 = 8;
const TEXELS: usize = (SIDE * SIDE) as usize;
const OUTPUT: usize = 0x6_0000; // Fixture: VA_A + 0x4_0000.
const R16_UINT: u32 = 57;

fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7e00_0000 | dst << 17 | op << 9 | src
}
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}
fn smem(dst: u32, base: u32, offset: u32, eight: bool) -> [u32; 2] {
    [
        0xf400_0000 | (if eight { 3 } else { 2 }) << 18 | dst << 6 | base / 2,
        0xfa00_0000 | offset,
    ]
}
/// A 2D MIMG instruction (dim 1); loads take texel coordinates (unorm).
fn image(op: u32, data: u32, addr: u32, resource: u32, sampler: u32, mask: u32) -> [u32; 2] {
    [
        0xf000_0000 | op << 18 | mask << 8 | 1 << 3 | if op == 0 { 1 << 12 } else { 0 },
        addr | data << 8 | (resource / 4) << 16 | (sampler / 4) << 21,
    ]
}

fn program(gather: bool) -> NativeProgram {
    // s0: 1 / SIDE; s4: resource table; s5: sampler table; s6..8: group xyz. v0, v1: thread xy.
    let mut w = vec![0xbe8a_0304, 0xbe8b_0380]; // s[10:11] = resource table, 0
    w.extend(smem(16, 10, 0, false)); // output buffer
    w.extend(smem(24, 10, 32, true)); // the integer texture at the second slot
    w.extend([0xbe8c_0305, 0xbe8d_0380]); // s[12:13] = sampler table, 0
    w.extend(smem(32, 12, 0, false));
    w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
    for k in 4..8 {
        w.push(vop1(1, k, 0x80)); // v_mov_b32 0
    }
    // Output byte offset = (y * 8 + x) * 16.
    w.extend([
        vop2(0x1a, 8, 0x83, 1),  // v_lshlrev_b32 v8, 3, v1
        vop2(0x25, 8, 0x100, 8), // v_add_nc_u32 v8, v0, v8
        vop2(0x1a, 8, 0x84, 8),  // v_lshlrev_b32 v8, 4, v8
    ]);
    if gather {
        // (x + 1, y + 1) / 8: the corner between texels x, x + 1 and y, y + 1.
        for k in 0..2 {
            w.push(vop1(6, 9 + k, 0x100 + k)); // v_cvt_f32_u32
            w.push(vop2(3, 9 + k, 0xf2, 9 + k)); // v_add_f32 1.0
            w.push(vop2(8, 9 + k, 0, 9 + k)); // v_mul_f32 by s0
        }
        w.extend(image(0x47, 4, 9, 24, 32, 1)); // image_gather4_lz, red
    } else {
        w.extend(image(0, 4, 0, 24, 0, 1)); // image_load, red
    }
    w.push(0xbf8c_3f70); // s_waitcnt vmcnt(0)
    w.extend([0xe07c_1000, 0x8004_0408]); // buffer_store_dwordx4 v[4:7], v8, s[16:19], 0 offen
    // Channel 3 again on its own: through this output view the x4 store's last dword does not
    // land (as in `volume_tests`' ignored load test; not yet understood).
    w.extend([0xe070_100c, 0x8004_0708]); // buffer_store_dword v7, v8, s[16:19], 0 offen offset:12
    w.push(0xbf81_0000);
    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            param(RootType::Constants, 0, 4, 0),
            param(RootType::Table, 4, 1, 1),
            param(RootType::Table, 5, 1, 2),
        ],
        used: vec![
            used(ResourceType::Uav, 0, 4, 4, 1),
            used(ResourceType::Srv, 8, 8, 4, 1),
            used(ResourceType::Sampler, 0, 4, 5, 2),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 6 << 1 | 1 << 7 | 1 << 8 | 1 << 9 | 2 << 11,
            threads: [SIDE, SIDE, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate(gather: bool) -> HostShader {
    let native = program(gather);
    let mut p = ir::build(&native.code, true, native.vgprs).expect("gather IR");
    let options = shaders::options();
    p.thread_counts = options.thread_counts;
    let st = structure::structure(&p).expect("gather structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("gather resources");
    let io = io::raise(&p, &native).expect("gather IO");
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    emit_with(
        &Container::parse(&empty).unwrap(),
        &native,
        &p,
        &st,
        &io,
        &res,
        options,
    )
    .expect("gather DXIL")
}

/// Texel bits with the top bit and every 5- and 6-bit field varying, some all ones: a float
/// conversion of any of them would not keep these bits.
fn texel(x: u32, y: u32) -> u32 {
    (0x8000 | x << 11 | y << 6 | (x * 7 + y * 3) & 63) ^ if (x + y) % 5 == 0 { 0x7fff } else { 0 }
}

fn run(gather: bool) -> Option<Vec<u32>> {
    let mut t = title()?;
    let f = Fixture::new(&t);
    let cs = translate(gather);
    let swizzle = baremetal_formats::texture::Swizzle::LINEAR.0;
    let object =
        crate::resource::test_texture_at(VA_A, (SIDE.into(), SIDE), 1, R16_UINT, swizzle, 0);
    let key = object as usize;
    let info = crate::resource::texture_info(object).unwrap();
    t.texture_created(key, info);
    let tex = t.texture_of(key).expect("realize the integer texture");
    let bytes: Vec<u8> = (0..TEXELS as u32)
        .flat_map(|i| (texel(i % SIDE, i / SIDE) as u16).to_le_bytes())
        .collect();
    let row = SIDE as usize * 2;
    t.host
        .backend
        .upload_texture(&tex, 0, 0, &bytes, row, row * SIDE as usize);
    let slots = [0u32; 16];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 2).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, (TEXELS * 16) as u32, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    let srv = [R16_UINT, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // TEXTURE2D, mips 0..1
    crate::descriptor::create_srv(std::ptr::null(), object, &srv, handle + 32);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());
    let samplers = [0u32; 4];
    let sampler_handle = samplers.as_ptr() as u64;
    let sampler_heap = t.host.heap(HeapKind::Sampler, sampler_handle, 1).unwrap();
    let mut sampler = [0u32; 27]; // point min/mag/mip, clamp xyz
    sampler[6..9].fill(3);
    crate::descriptor::create_sampler_x(std::ptr::null(), &sampler, sampler_handle);
    assert!(t.host.mirror(sampler_handle).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "gather") else {
        panic!("gather pipeline: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), Some(&sampler_heap));
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[(1.0f32 / SIDE as f32).to_bits(), 0, 0, 0]);
    l.set_compute_root_table(1, &heap, 0);
    l.set_compute_root_table(2, &sampler_heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let result = f.get(OUTPUT, TEXELS * 4);
    t.host.drop_heap(handle);
    t.host.drop_heap(sampler_handle);
    t.host.forget_resource(key);
    t.texture_released(key);
    crate::descriptor::forget(key);
    Some(result)
}

#[test]
fn integer_texture_programs_translate() {
    translate(true);
    translate(false);
}

#[test]
fn a_load_of_a_16_bit_integer_texture_returns_its_bits() {
    let Some(got) = run(false) else { return };
    for (i, texel4) in got.chunks_exact(4).enumerate() {
        let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
        assert_eq!(texel4[0], texel(x, y), "load at {x}, {y}: {:#x?}", texel4);
    }
}

#[test]
fn a_gather_of_a_16_bit_integer_texture_returns_its_bits() {
    let Some(got) = run(true) else { return };
    for (i, texel4) in got.chunks_exact(4).enumerate() {
        let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
        let [x1, y1] = [x, y].map(|n| (n + 1).min(SIDE - 1)); // clamped at the edge
        // Gather order: (x, y + 1), (x + 1, y + 1), (x + 1, y), (x, y).
        let want = [texel(x, y1), texel(x1, y1), texel(x1, y), texel(x, y)];
        assert_eq!(texel4, want, "gather at {x}, {y}");
    }
}

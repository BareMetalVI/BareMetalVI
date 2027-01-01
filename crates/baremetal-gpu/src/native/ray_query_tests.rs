//! A walk replaced by a host ray query (`Options::ray_queries`, `baremetal_shader` `emit/queries.rs`)
//! tracing what `BAREMETAL_METAL_RT` built from the title's descriptions: translated, converted,
//! bound and run on Metal. Skipped without the Metal Shader Converter or a GPU that builds
//! structures.

use super::addr_tests::{Fixture, VA_A, dispatch_table, halves, title_with, try_translate_native};
use crate::native::list::{Cmd, NativeList};
use crate::native::{rt, shaders};
use crate::native::title::Title;
use baremetal_backend::resources::{GraphicsBackend, HeapKind};
use baremetal_backend::structures::{Geometry, Job, Level, StructureOp};
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::queries::{Bounds, COUNT_WALKS, COUNT_WORDS};
use baremetal_shader::emit::{ATOMIC_LOCKS_AT, HostShader, Options};
use baremetal_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use std::rc::Rc;

/// The walk of `baremetal_shader`'s `emit::queries` tests: lane n's ray from (n, 0, 0) along z to
/// the closest triangle of the structure at dword 8 of the table at root parameter 1; its t and
/// whether it hit go to `s[2:3] + 8n`.
const WALK: &[u32] = &[
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF408_0500, 0xFA00_0020, // s_load_dwordx4 s[20:23], s[0:1], 0x20
    0x8715_FF15, 0x0000_FFFF, // s_and_b32 s21, s21, 0xffff
    0x9088_8814, // s_lshr_b64 s[8:9], s[20:21], 8
    0x8809_FF09, 0x8000_0000, // s_or_b32 s9, s9, 0x80000000
    0xBE8A_03C1, // s_mov_b32 s10, -1
    0xBE8B_03FF, 0x8900_03FF, // s_mov_b32 s11, 0x890003ff
    0x3438_0083, // v_lshlrev_b32_e32 v28, 3, v0
    0x7E02_02FF, 0x7149_F2CA, // v_mov_b32_e32 v1, 0x7149f2ca
    0x7E04_0D00, // v_cvt_f32_u32_e32 v2, v0
    0x7E06_0280, // v_mov_b32_e32 v3, 0
    0x7E08_0280, // v_mov_b32_e32 v4, 0
    0x7E0A_0280, // v_mov_b32_e32 v5, 0
    0x7E0C_0280, // v_mov_b32_e32 v6, 0
    0x7E0E_02F2, // v_mov_b32_e32 v7, 1.0
    0x7E10_5505, // v_rcp_f32_e32 v8, v5
    0x7E12_5506, // v_rcp_f32_e32 v9, v6
    0x7E14_5507, // v_rcp_f32_e32 v10, v7
    0x7E16_0285, // v_mov_b32_e32 v11, 5
    0x7E28_0280, // v_mov_b32_e32 v20, 0
    0xBE8E_037E, // s_mov_b32 s14, exec_lo
    // image_bvh_intersect_ray v[16:19], [v11, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10], s[8:11]
    0xF198_9F07, 0x0002_100B, 0x0403_0201, 0x0807_0605, 0x0000_0A09,
    0xDC38_8000, 0x1804_001C, // global_load_dwordx4 v[24:27], v28, s[4:5]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x361A_1684, // v_and_b32_e32 v13, 4, v11
    0xBE8F_037E, // s_mov_b32 s15, exec_lo
    0x7D84_1A80, // v_cmp_eq_u32_e32 vcc_lo, 0, v13
    0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
    0x7E2A_5511, // v_rcp_f32_e32 v21, v17
    0x102C_2B10, // v_mul_f32_e32 v22, v16, v21
    0x7C02_2C80, // v_cmp_lt_f32_e32 vcc_lo, 0, v22
    0xD404_0011, 0x0002_2D01, // v_cmp_gt_f32_e64 s17, v1, v22
    0x876A_116A, // s_and_b32 vcc_lo, vcc_lo, s17
    0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    0x7E02_0316, // v_mov_b32_e32 v1, v22
    0x7E28_030B, // v_mov_b32_e32 v20, v11
    0xBEFE_030F, // s_mov_b32 exec_lo, s15
    0x2C30_3098, // v_lshrrev_b32_e32 v24, 24, v24
    0x7D8A_3080, // v_cmp_ne_u32_e32 vcc_lo, 0, v24
    0x021C_20C1, // v_cndmask_b32_e32 v14, -1, v16, vcc_lo
    0x7D8A_1A80, // v_cmp_ne_u32_e32 vcc_lo, 0, v13
    0x0216_1CC1, // v_cndmask_b32_e32 v11, -1, v14, vcc_lo
    0x7D8A_16C1, // v_cmp_ne_u32_e32 vcc_lo, -1, v11
    0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    0xBF89_FFE2, // s_cbranch_execnz loop
    0xBEFE_030E, // s_mov_b32 exec_lo, s14
    0x7D8A_2880, // v_cmp_ne_u32_e32 vcc_lo, 0, v20
    0xD501_0002, 0x01A9_0280, // v_cndmask_b32_e64 v2, 0, 1, vcc_lo
    0xDC74_8000, 0x0002_011C, // global_store_dwordx2 v28, v[1:2], s[2:3]
    0xBF81_0000, // s_endpgm
];

/// The same with a rule of the program's own: a triangle that is not opaque counts only from its
/// front, and what is stored of a hit is its kind, 0xFE or 0xFF.
const RULED: &[u32] = &[
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF408_0600, 0xFA00_0020, // s_load_dwordx4 s[24:27], s[0:1], 0x20
    0x8719_FF19, 0x0000_FFFF, // s_and_b32 s25, s25, 0xffff
    0x9088_8818, // s_lshr_b64 s[8:9], s[24:25], 8
    0x8809_FF09, 0x8000_0000, // s_or_b32 s9, s9, 0x80000000
    0xBE8A_03C1, // s_mov_b32 s10, -1
    0xBE8B_03FF, 0x8900_03FF, // s_mov_b32 s11, 0x890003ff
    0x3438_0083, // v_lshlrev_b32_e32 v28, 3, v0
    0x7E02_02FF, 0x7149_F2CA, // v_mov_b32_e32 v1, 0x7149f2ca
    0x7E04_0D00, // v_cvt_f32_u32_e32 v2, v0
    0x7E06_0280, // v_mov_b32_e32 v3, 0
    0x7E08_0280, // v_mov_b32_e32 v4, 0
    0x7E0A_0280, // v_mov_b32_e32 v5, 0
    0x7E0C_0280, // v_mov_b32_e32 v6, 0
    0x7E0E_02F2, // v_mov_b32_e32 v7, 1.0
    0x7E10_5505, // v_rcp_f32_e32 v8, v5
    0x7E12_5506, // v_rcp_f32_e32 v9, v6
    0x7E14_5507, // v_rcp_f32_e32 v10, v7
    0x7E16_0285, // v_mov_b32_e32 v11, 5
    0x7E28_0280, // v_mov_b32_e32 v20, 0
    0x7E3A_0280, // v_mov_b32_e32 v29, 0
    0xBE93_037E, // s_mov_b32 s19, exec_lo
    0xBE92_037E, // s_mov_b32 s18, exec_lo
    0xBF82_0001, // s_branch loop
    0xBEFE_0312, // s_mov_b32 exec_lo, s18
    0xBE8E_037E, // s_mov_b32 s14, exec_lo
    // image_bvh_intersect_ray v[16:19], [v11, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10], s[8:11]
    0xF198_9F07, 0x0002_100B, 0x0403_0201, 0x0807_0605, 0x0000_0A09,
    0xDC38_8000, 0x1804_001C, // global_load_dwordx4 v[24:27], v28, s[4:5]
    0xDC38_8030, 0x1E04_001C, // global_load_dwordx4 v[30:33], v28, s[4:5] offset:48
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x361A_1687, // v_and_b32_e32 v13, 7, v11
    0x2C30_3098, // v_lshrrev_b32_e32 v24, 24, v24
    0x7D8A_3080, // v_cmp_ne_u32_e32 vcc_lo, 0, v24
    0x021C_20C1, // v_cndmask_b32_e32 v14, -1, v16, vcc_lo
    0x7D82_1A83, // v_cmp_lt_u32_e32 vcc_lo, 3, v13
    0x0244_1CC1, // v_cndmask_b32_e32 v34, -1, v14, vcc_lo
    0xBE8F_037E, // s_mov_b32 s15, exec_lo
    0x7DA8_1A84, // v_cmpx_gt_u32_e32 4, v13
    0xBF88_0019, // s_cbranch_execz join
    0x7E2A_5511, // v_rcp_f32_e32 v21, v17
    0x102C_2B10, // v_mul_f32_e32 v22, v16, v21
    0x7C02_2C80, // v_cmp_lt_f32_e32 vcc_lo, 0, v22
    0xD404_0011, 0x0002_2D01, // v_cmp_gt_f32_e64 s17, v1, v22
    0x876A_116A, // s_and_b32 vcc_lo, vcc_lo, s17
    0xD401_0011, 0x0002_2280, // v_cmp_lt_f32_e64 s17, 0, v17
    0x7E46_02FF, 0x0000_00FF, // v_mov_b32_e32 v35, 0xff
    // v_cndmask_b32_e64 v23, v35, 0xfe, s17
    0xD501_0017, 0x0045_FF23, 0x0000_00FE,
    // v_cmp_eq_u32_e64 s17, 0xfe, v23
    0xD4C2_0011, 0x0002_2EFF, 0x0000_00FE,
    0x3648_3C81, // v_and_b32_e32 v36, 1, v30
    0xD4C2_0014, 0x0002_4881, // v_cmp_eq_u32_e64 s20, 1, v36
    0x8811_1411, // s_or_b32 s17, s17, s20
    0x876A_116A, // s_and_b32 vcc_lo, vcc_lo, s17
    0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
    0x7E02_0316, // v_mov_b32_e32 v1, v22
    0x7E28_030B, // v_mov_b32_e32 v20, v11
    0x7E3A_0317, // v_mov_b32_e32 v29, v23
    0xBEFE_030F, // s_mov_b32 exec_lo, s15
    0x7E16_0322, // v_mov_b32_e32 v11, v34
    0x7D8A_44C1, // v_cmp_ne_u32_e32 vcc_lo, -1, v34
    0xD501_0025, 0x01A9_0280, // v_cndmask_b32_e64 v37, 0, 1, vcc_lo
    0xBF88_0000, // s_cbranch_execz latch
    0xBEFE_030E, // s_mov_b32 exec_lo, s14
    0x7DAA_4A81, // v_cmpx_ne_u32_e32 1, v37
    0x8A12_7E12, // s_andn2_b32 s18, s18, exec_lo
    0xBF85_FFC8, // s_cbranch_scc1 back
    0xBEFE_0313, // s_mov_b32 exec_lo, s19
    0x7D8A_2880, // v_cmp_ne_u32_e32 vcc_lo, 0, v20
    0x0204_3A80, // v_cndmask_b32_e32 v2, 0, v29, vcc_lo
    0xDC74_8000, 0x0002_011C, // global_store_dwordx2 v28, v[1:2], s[2:3]
    0xBF81_0000, // s_endpgm
];

/// In place of [`WALK`]'s last six words: a lane that hit stores the triangle's vertices, from slots
/// 1, 3 and 2 of its node, to `s[2:3] + 48n`, 16 bytes each.
const CORNERS: &[u32] = &[
    0x7DAA_2880, // v_cmpx_ne_u32_e32 0, v20
    0x2C2C_2883, // v_lshrrev_b32_e32 v22, 3, v20
    0x7E2E_0280, // v_mov_b32_e32 v23, 0
    0xD6FF_0016, 0x0002_2C86, // v_lshlrev_b64 v[22:23], 6, v[22:23]
    0x1638_00B0, // v_mul_u32_u24_e32 v28, 48, v0
    0x7E30_0281, // v_mov_b32_e32 v24, 1
    0x1630_308C, // v_mul_u32_u24_e32 v24, 12, v24
    0xD70F_6A19, 0x0002_3116, // v_add_co_u32 v25, vcc_lo, v22, v24
    0x5034_2E80, // v_add_co_ci_u32_e32 v26, vcc_lo, 0, v23, vcc_lo
    0xDC3C_8000, 0x1F7D_0019, // global_load_dwordx3 v[31:33], v[25:26], off
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xDC7C_8000, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3]
    0x7E30_0283, // v_mov_b32_e32 v24, 3
    0x1630_308C, // v_mul_u32_u24_e32 v24, 12, v24
    0xD70F_6A19, 0x0002_3116, // v_add_co_u32 v25, vcc_lo, v22, v24
    0x5034_2E80, // v_add_co_ci_u32_e32 v26, vcc_lo, 0, v23, vcc_lo
    0xDC3C_8000, 0x1F7D_0019, // global_load_dwordx3 v[31:33], v[25:26], off
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xDC7C_8010, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3] offset:16
    0x7E30_0282, // v_mov_b32_e32 v24, 2
    0x1630_308C, // v_mul_u32_u24_e32 v24, 12, v24
    0xD70F_6A19, 0x0002_3116, // v_add_co_u32 v25, vcc_lo, v22, v24
    0x5034_2E80, // v_add_co_ci_u32_e32 v26, vcc_lo, 0, v23, vcc_lo
    0xDC3C_8000, 0x1F7D_0019, // global_load_dwordx3 v[31:33], v[25:26], off
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xDC7C_8020, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3] offset:32
    0xBF81_0000, // s_endpgm
];

/// [`WALK`] that keeps the pointer of a triangle's node only, as the title's do, and ends with
/// [`CORNERS`].
fn corners() -> Vec<u32> {
    let mut words = WALK[..WALK.len() - 6].to_vec();
    let keep = words.iter().position(|&w| w == 0x7E28_030B).unwrap();
    // v_and_b32_e32 v30, 7, v11; v_cmp_eq_u32_e32 vcc_lo, 6, v30; v_cndmask_b32_e32 v20, v11, v20, vcc_lo
    words.splice(keep..=keep, [0x363C_1687, 0x7D84_3C86, 0x0228_290B]);
    // The loop is two words longer.
    *words.iter_mut().find(|w| **w == 0xBF89_FFE2).unwrap() -= 2;
    words.extend(CORNERS);
    words
}

/// [`corners`]'s walk with the node of the instance kept too: a lane that hit stores the instance's
/// index, ID and contribution to `s[2:3] + 48n`.
fn numbers() -> Vec<u32> {
    let mut words = corners();
    words.truncate(words.len() - CORNERS.len());
    // After v20's: v_mov_b32_e32 v29, 0; v_cndmask_b32_e32 v29, v29, v11, vcc_lo
    for (after, word) in [(0x7E28_0280, 0x7E3A_0280), (0x0228_290B, 0x023A_171D)] {
        let at = words.iter().position(|&w| w == after).unwrap();
        words.insert(at + 1, word);
    }
    // The loop is a word longer.
    *words.iter_mut().find(|w| **w == 0xBF89_FFE0).unwrap() -= 1;
    words.extend([
        0x7DAA_2880, // v_cmpx_ne_u32_e32 0, v20
        0x2C2C_3A83, // v_lshrrev_b32_e32 v22, 3, v29
        0x7E2E_0280, // v_mov_b32_e32 v23, 0
        0xD6FF_0016, 0x0002_2C86, // v_lshlrev_b64 v[22:23], 6, v[22:23]
        0x1638_00B0, // v_mul_u32_u24_e32 v28, 48, v0
        0xDC30_8070, 0x1F7D_0016, // global_load_dword v31, v[22:23], off offset:112
        0xDC30_8030, 0x207D_0016, // global_load_dword v32, v[22:23], off offset:48
        0xDC30_8034, 0x217D_0016, // global_load_dword v33, v[22:23], off offset:52
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC7C_8000, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3]
        0xBF81_0000, // s_endpgm
    ]);
    words
}

/// [`RULED`] whose rule also takes a triangle only where the first lane's is of the same geometry: in
/// the title's walk of a whole wave in one instance that is a constant, in a query each lane's own.
fn first_lanes() -> Vec<u32> {
    const RULE: [u32; 4] = [
        0x7E2A_051E, // v_readfirstlane_b32 s21, v30
        0xD4C2_0014, 0x0002_3C15, // v_cmp_eq_u32_e64 s20, s21, v30
        0x8711_1411, // s_and_b32 s17, s17, s20
    ];
    let mut words = RULED.to_vec();
    // The jumps over the triangle's code and back to the loop's start.
    *words.iter_mut().find(|w| **w == 0xBF88_0019).unwrap() += RULE.len() as u32;
    *words.iter_mut().find(|w| **w == 0xBF85_FFC8).unwrap() -= RULE.len() as u32;
    let after = words.iter().position(|&w| w == 0x8811_1411).unwrap() + 1;
    words.splice(after..after, RULE);
    words
}

const VERTICES: usize = 0x2_0000;
const OUT: usize = 0x3_0000;
const BOTTOM: u64 = 0xB000;
const TOP: u64 = 0xA000;

fn build(dest: u64, bottom: u32, descs: &[u32], count: u32) -> [u32; 20] {
    let mut d = [0u32; 20];
    (d[0], d[2], d[4]) = (dest as u32, bottom, count);
    [d[6], d[7]] = halves(descs.as_ptr() as u64);
    d
}

/// A row-major 3x4 transform that moves by `by`, the ID and mask, and the bottom level.
fn instance(by: [f32; 3], id: u32, mask: u32) -> [u32; 16] {
    let mut d = [0u32; 16];
    for k in 0..3 {
        d[5 * k] = 1.0f32.to_bits();
        d[4 * k + 3] = by[k].to_bits();
    }
    (d[12], d[14]) = (id | mask << 24, BOTTOM as u32);
    d
}

/// The walk as a ray query within `bounds`.
fn queries(bounds: Bounds) -> Options {
    Options { ray_queries: Some(bounds), ..shaders::options() }
}

/// A device that builds structures, and the walk translated with `options`.
fn query(words: &[u32], vgprs: u16, options: Options) -> Option<(Title<Metal>, HostShader)> {
    let refits = if options.ray_queries.is_some_and(|b| b.seated) { 12 } else { 0 };
    let t = title_with(|metal| metal.with_residency_sets(true).with_top_refits(refits))?;
    if t.host.backend.structure_header(None).is_none() {
        baremetal_metal::msc::skip_or_fail("no GPU builds structures here");
        return None;
    }
    let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs,
        layout: vec![param(RootType::Table, 1, 0, 1), param(RootType::Constants, 4, 2, 0)],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cs = try_translate_native(&native, options).expect("emit");
    assert_eq!(cs.root_srvs.contains(&248), options.ray_queries.is_some(), "{:?}", cs.root_srvs);
    Some((t, cs))
}

#[test]
fn a_walk_as_a_ray_query_finds_the_closest_triangle_of_the_titles_structure() {
    let Some((mut t, cs)) = query(WALK, 32, queries(Bounds::default())) else { return };
    let fx = Fixture::new(&t);
    // Crosses y = 0 for x from about 1.9 to 5.1, at z = 5.
    fx.put(VERTICES, &[1.4f32, -10.0, 5.0, 5.6, -10.0, 5.0, 3.5, 30.0, 5.0]);
    let mut geometry = [0u32; 14];
    // Opaque; no indices, three FLOAT3 vertices of 12 bytes.
    (geometry[1], geometry[5], geometry[7], geometry[12]) = (1, 6, 3, 12);
    [geometry[10], geometry[11]] = halves(VA_A);
    // As it is, behind itself (never the closest), to the right and further, and masked out.
    let instances = [
        instance([0.0, 0.0, 3.0], 1, 0xFF),
        instance([0.0; 3], 2, 0xFF),
        instance([10.0, 0.0, 7.0], 3, 0xFF),
        instance([20.0, 0.0, 0.0], 4, 0),
    ];
    let descs = [build(BOTTOM, 1, &geometry, 1), build(TOP, 0, instances.as_flattened(), 4)];
    let mut list = NativeList::default();
    list.cmds.push(Cmd::Structures(Rc::new(rt::builds(2, descs.as_ptr() as u64, 80))));
    super::run(&t.host, &[&list]);

    let records = [0u32; 8 * 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
    for (entry, location) in [(2, TOP), (4, 0xDEAD_0000)] {
        let mut srv = [0u32; 10];
        (srv[1], srv[4]) = (11, location as u32);
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32 * entry);
    }
    let [lo, hi] = halves(VA_A + (OUT - VERTICES) as u64);
    let far = 0x7149_F2CAu32;
    // (The table's entry 1 is the structure: a table at heap entry 1, then one at entry 3 whose
    // structure nobody built, which every ray misses.)
    for (table, built) in [(1, true), (3, false)] {
        fx.put(OUT, &[0xEEEE_EEEEu32; 64]);
        dispatch_table(&mut t, &cs, &[lo, hi, lo, hi], &heap, table);
        let got = fx.get(OUT, 64);
        for x in 0..32 {
            let want = match x {
                2..=5 if built => [5.0f32.to_bits(), 1],
                12..=15 if built => [12.0f32.to_bits(), 1],
                _ => [far, 0],
            };
            assert_eq!(got[2 * x..2 * x + 2], want, "ray {x}, built {built}");
        }
    }
}

/// The vertices of a hit, read from the title's index and vertex buffers in each form its geometry
/// has: packed and 16-bit indices, three floats and quantised positions in their three orders.
#[test]
fn a_ray_query_gives_the_vertices_of_the_triangle_it_hit() {
    check_corners(false, false);
}

/// A hit exposes the corners after the bottom-level geometry transform. The top-level instance
/// translation is separate. Exercise both plain and packed indices, and both position formats.
#[test]
fn ray_query_corners_apply_only_the_geometry_transform() {
    check_corners(true, false);
}

#[test]
fn ray_query_corners_with_transforms_and_refit_seats() {
    check_corners(true, true);
}

fn check_corners(moved: bool, seated: bool) {
    let bounds = Bounds { seated, ..Bounds::default() };
    let Some((mut t, cs)) = query(&corners(), 40, queries(bounds)) else { return };
    let fx = Fixture::new(&t);
    let free = std::cell::Cell::new(0);
    let put = |words: &[u32]| {
        let at = free.replace(free.get() + 4 * words.len().next_multiple_of(4));
        fx.put(VERTICES + at, words);
        VA_A + at as u64
    };
    // Triangle k is met by lanes 3k to 3k + 2; its corners as they are stored. The second bottom
    // level's instance moves it by 12.
    let triangle = |k: usize| {
        let (x, z) = ((3 * k + 1) as f32 - if k < 4 { 0.0 } else { 12.0 }, 5.0 + k as f32);
        [[x - 1.5, -10.0, z], [x + 1.5, -10.0, z], [x, 30.0, z]]
    };
    let halfwords = |n: usize| {
        let all: Vec<u32> = (0..n as u32).flat_map(|t| [3 * t + 1, 3 * t + 2, 3 * t]).chain([0]).collect();
        all.chunks_exact(2).map(|c| c[0] | c[1] << 16).collect::<Vec<u32>>()
    };
    // A block a triangle, whose indices are its three; something in every unused bit.
    let packed = |n: usize| {
        let blocks = n as u32;
        let mut words = vec![0xABC0_0000 | blocks, blocks, !0];
        words.extend((0..blocks).flat_map(|b| [!(1 << 14), 0xABCD_0000 | 3 * b, !0, !0]));
        words.extend((0..blocks).map(|b| b << 21 | 2 << 14 | 1 << 7));
        words.extend(halfwords(n));
        words
    };
    let floats = |k: usize, n: usize| {
        let of = |v: [f32; 3]| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), !0];
        put(&(k..k + n).flat_map(triangle).flat_map(of).collect::<Vec<u32>>())
    };
    // Half units from -100; stored axis a holds the position's axis `order[a]`.
    let quantised = |k: usize, n: usize, mode: u32, order: [usize; 3]| {
        let (offset, scale) = ((-100.0f32).to_bits(), 0.5f32.to_bits());
        let mut words = vec![offset, offset, offset, mode, scale, scale, scale, !0];
        for v in (k..k + n).flat_map(triangle) {
            let [a, b, c] = order.map(|axis| ((v[axis] + 100.0) * 2.0) as u32);
            words.extend([a << 8 | b & 0xFF, c << 16 | b >> 8]);
        }
        put(&words) + 32
    };
    let geometry = |n: usize, index_format, swap, vertex_format, vb| {
        let index = if index_format == 53 { packed(n) } else { halfwords(n) };
        let (stride, bytes) = if vertex_format == 6 { (16, 12) } else { (8, 8) };
        let count = 3 * n as u32;
        Geometry {
            opaque: true,
            index_format,
            vertex_format,
            indices: count,
            vertices: count,
            ib: put(&index),
            vb,
            stride,
            swap,
            vertex_len: u64::from(count - 1) * stride + bytes,
            index_len: 4 * index.len() as u64,
            transform: None,
        }
    };
    let mut first = vec![geometry(2, 53, true, 6, floats(0, 2)), geometry(2, 57, false, 6, floats(2, 2))];
    let mut second = vec![
        geometry(2, 53, false, 16, quantised(4, 2, 0, [2, 1, 0])),
        geometry(1, 57, false, 16, quantised(6, 1, 1, [2, 0, 1])),
        geometry(1, 57, false, 16, quantised(7, 1, 2, [0, 1, 2])),
    ];
    if moved {
        // Keep the same three ray lanes inside each triangle. Different rows catch transposition,
        // and the binary fractions keep the expected coordinates exact even with contraction.
        let slant = [1., 0., 0., 0.0625, 0., 2., 0., 2., 0.5, -0.25, 2., 16.];
        let shift = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 8.];
        first[0].transform = Some(slant);
        first[1].transform = Some(shift);
        second[0].transform = Some(shift);
        second[1].transform = Some(slant);
        // Leave one geometry untransformed in the same bottom level.
    }
    let other = BOTTOM + 0x1000;
    let mut instances = [instance([0.0; 3], 1, 0xFF), instance([0.0; 3], 2, 0xFF), instance([12.0, 0.0, 0.0], 3, 0xFF)];
    // The first names a bottom level nobody built.
    (instances[0][14], instances[2][14]) = (0xDEAD_0000, other as u32);
    let build = |dest, level| StructureOp::Build(Job { dest, flags: 0, source: None, level });
    let ops = vec![
        build(BOTTOM, Level::Bottom(first)),
        build(other, Level::Bottom(second)),
        build(TOP, Level::Top(instances.to_vec())),
    ];
    let mut list = NativeList::default();
    list.cmds.push(Cmd::Structures(Rc::new(ops)));
    super::run(&t.host, &[&list]);

    // create_srv writes the descriptor through its integer address. Keep that storage mutable.
    let mut records = [0u32; 8 * 4];
    let start = records.as_mut_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut srv = [0u32; 10];
    (srv[1], srv[4]) = (11, TOP as u32);
    crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32 * 2);
    let [lo, hi] = halves(VA_A + (OUT - VERTICES) as u64);
    const NONE: u32 = 0xEEEE_EEEE;
    fx.put(OUT, &[NONE; 12 * 32]);
    dispatch_table(&mut t, &cs, &[lo, hi, lo, hi], &heap, 1);
    let got = fx.get(OUT, 12 * 32);
    for (lane, got) in got.chunks_exact(12).enumerate() {
        let k = lane / 3;
        let mut want = [NONE; 12];
        if k < 8 {
            // Stored as 1, 2, 0; the first geometry's corners 0 and 2 change places.
            let order = if k < 2 { [0, 2, 1] } else { [1, 2, 0] };
            for (corner, v) in order.into_iter().enumerate() {
                let [x, y, z] = triangle(k)[v];
                let p = match (moved, k) {
                    (true, 0 | 1 | 6) => [x + 0.0625, 2. * y + 2., 0.5 * x - 0.25 * y + 2. * z + 16.],
                    (true, 2..=5) => [x, y, z + 8.],
                    _ => [x, y, z],
                };
                want[4 * corner..][..3].copy_from_slice(&p.map(f32::to_bits));
            }
        }
        assert_eq!(got, want, "lane {lane}");
    }
    std::hint::black_box(&records);
}

/// A hit's instance has the title's index, ID and contribution, also in a structure whose instances
/// keep their seats (`BAREMETAL_METAL_RT_TOP_REFIT`) while the title gives them in another order.
#[test]
fn a_ray_query_gives_the_title_s_numbers_of_the_instance_it_hit() {
    for seated in [false, true] {
        let bounds = Bounds { seated, ..Bounds::default() };
        let Some((mut t, cs)) = query(&numbers(), 40, queries(bounds)) else { return };
        let fx = Fixture::new(&t);
        // Met by lanes 2 to 5; instance k, of seven among 300 that no ray can meet, by the four 4k on.
        fx.put(VERTICES, &[1.4f32, -10.0, 5.0, 5.6, -10.0, 5.0, 3.5, 30.0, 5.0]);
        let mut geometry = [0u32; 14];
        (geometry[1], geometry[5], geometry[7], geometry[12]) = (1, 6, 3, 12);
        [geometry[10], geometry[11]] = halves(VA_A);
        let mut instances = vec![instance([0.0; 3], 99, 0); 300];
        for k in 0..7 {
            let d = &mut instances[40 * k + 17];
            *d = instance([4.0 * k as f32, 0.0, 0.0], 0xAB_CD00 + k as u32, 0xFF);
            d[13] = 0x92_3400 + k as u32;
        }
        let records = [0u32; 8 * 4];
        let start = records.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
        let mut srv = [0u32; 10];
        (srv[1], srv[4]) = (11, TOP as u32);
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32 * 2);
        let [lo, hi] = halves(VA_A + (OUT - VERTICES) as u64);
        for turn in 0..3 {
            let descs = [build(BOTTOM, 1, &geometry, 1), build(TOP, 0, instances.as_flattened(), 300)];
            let mut list = NativeList::default();
            list.cmds.push(Cmd::Structures(Rc::new(rt::builds(2, descs.as_ptr() as u64, 80))));
            super::run(&t.host, &[&list]);
            const NONE: u32 = 0xEEEE_EEEE;
            fx.put(OUT, &[NONE; 12 * 32]);
            dispatch_table(&mut t, &cs, &[lo, hi, lo, hi], &heap, 1);
            let got = fx.get(OUT, 12 * 32);
            for (lane, got) in got.chunks_exact(12).enumerate() {
                let want = if (2..30).contains(&lane) {
                    let k = (lane - 2) / 4;
                    let at = if turn % 2 == 0 { 40 * k + 17 } else { 299 - (40 * k + 17) };
                    [at as u32, 0xAB_CD00 + k as u32, 0x92_3400 + k as u32]
                } else {
                    [NONE; 3]
                };
                assert_eq!(got[..3], want, "lane {lane}, turn {turn}, seated {seated}");
            }
            instances.reverse();
        }
    }
}

/// `BAREMETAL_RAY_COUNT`'s counters say the same of the title's own walk of a tree in its memory and
/// of the ray query that takes its place, for one triangle in both.
#[test]
fn a_walk_and_its_ray_query_count_the_same_rays_and_hits() {
    const TREE: usize = OUT + 0x1_0000;
    let software = Options { bvh_no_hit: false, ray_queries: None, ray_count: Some(1), ..shaders::options() };
    let hardware = Options { ray_count: Some(1), ..queries(Bounds::default()) };
    let mut results = Vec::new();
    for options in [software, hardware] {
        let Some((mut t, cs)) = query(WALK, 32, options) else { return };
        let fx = Fixture::new(&t);
        let triangle = [1.4f32, -10.0, 5.0, 5.6, -10.0, 5.0, 3.5, 30.0, 5.0];
        fx.put(VERTICES, &triangle);
        // A box32 root whose one child is the triangle's node, 128 bytes on.
        let mut tree = [0u32; 48];
        tree[..4].copy_from_slice(&[128 / 8, u32::MAX, u32::MAX, u32::MAX]);
        for (word, x) in tree[4..10].iter_mut().zip([1.4f32, -10.0, 4.9, 5.6, 30.0, 5.1]) {
            *word = x.to_bits();
        }
        for (word, x) in tree[32..41].iter_mut().zip(triangle) {
            *word = x.to_bits();
        }
        fx.put(TREE, &tree);
        let mut geometry = [0u32; 14];
        (geometry[1], geometry[5], geometry[7], geometry[12]) = (1, 6, 3, 12);
        [geometry[10], geometry[11]] = halves(VA_A);
        let instances = [instance([0.0; 3], 1, 0xFF)];
        let descs = [build(BOTTOM, 1, &geometry, 1), build(TOP, 0, instances.as_flattened(), 1)];
        let mut list = NativeList::default();
        list.cmds.push(Cmd::Structures(Rc::new(rt::builds(2, descs.as_ptr() as u64, 80))));
        super::run(&t.host, &[&list]);

        let records = [0u32; 8 * 4];
        let start = records.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
        let mut srv = [0u32; 10];
        srv[1] = 11;
        [srv[4], srv[5]] = halves(if options.ray_queries.is_some() { TOP } else { VA_A + (TREE - VERTICES) as u64 });
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32 * 2);
        let [lo, hi] = halves(VA_A + (OUT - VERTICES) as u64);
        dispatch_table(&mut t, &cs, &[lo, hi, lo, hi], &heap, 1);
        let words = t.host.lock_words().unwrap();
        let first = ATOMIC_LOCKS_AT as usize / 4 + (COUNT_WALKS * COUNT_WORDS) as usize;
        // SAFETY: inside the host's lock words, and the GPU is idle.
        let count = unsafe { std::slice::from_raw_parts(words.ptr().cast::<u32>().add(first), COUNT_WORDS as usize) };
        assert_eq!(count.iter().sum::<u32>(), 2 * 32, "each ray is counted, and is a hit or a miss");
        results.push((fx.get(OUT, 64), shaders::RayCount::of(count)));
    }
    let want: Vec<u32> = (0..32).flat_map(|x| if (2..=5).contains(&x) { [5.0f32.to_bits(), 1] } else { [0x7149_F2CA, 0] }).collect();
    let count = || shaders::RayCount { rays: 32, hits: 4, share: 0.125, mean: 5.5, at: [5.5; 3] };
    assert_eq!(results, [(want.clone(), count()), (want, count())]);
}

/// A back face at z = 5 (counterclockwise from the rays' origin) before a front face at 8.
const BEHIND: [[f32; 9]; 2] =
    [[1.4, -10.0, 5.0, 5.6, -10.0, 5.0, 3.5, 30.0, 5.0], [5.6, -10.0, 8.0, 1.4, -10.0, 8.0, 3.5, 30.0, 8.0]];

/// What the rays of `words`, [`RULED`] or like it, meet of two triangles, each a geometry of its own,
/// both opaque and both not: `hit` of 1 or 0 and the ray's number; `None`, nothing.
fn ruled(words: &[u32], bounds: Bounds, triangles: [[f32; 9]; 2], hit: impl Fn(u32, u32) -> Option<(f32, u32)>) {
    let Some((mut t, cs)) = query(words, 40, queries(bounds)) else { return };
    let fx = Fixture::new(&t);
    fx.put(VERTICES, triangles.as_flattened());
    let records = [0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut srv = [0u32; 10];
    (srv[1], srv[4]) = (11, TOP as u32);
    crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32 * 2);
    let [lo, hi] = halves(VA_A + (OUT - VERTICES) as u64);
    for opaque in [1, 0] {
        let mut geometries = [[0u32; 14]; 2];
        for (k, g) in geometries.iter_mut().enumerate() {
            (g[1], g[5], g[7], g[12]) = (opaque, 6, 3, 12);
            [g[10], g[11]] = halves(VA_A + 36 * k as u64);
        }
        let instances = [instance([0.0; 3], 1, 0xFF)];
        let descs = [build(BOTTOM, 1, geometries.as_flattened(), 2), build(TOP, 0, instances.as_flattened(), 1)];
        let mut list = NativeList::default();
        list.cmds.push(Cmd::Structures(Rc::new(rt::builds(2, descs.as_ptr() as u64, 80))));
        super::run(&t.host, &[&list]);
        fx.put(OUT, &[0xEEEE_EEEEu32; 64]);
        dispatch_table(&mut t, &cs, &[lo, hi, lo, hi], &heap, 1);
        for (x, got) in (0..32).zip(fx.get(OUT, 64).chunks(2)) {
            // (Metal's distance was up to 2 float steps off, at ray 15.)
            let [t, kind] = hit(opaque, x).map_or([0x7149_F2CA, 0], |(t, kind)| [t.to_bits(), kind]);
            assert!(got[0].abs_diff(t) <= 4 && got[1] == kind, "opaque {opaque}, {bounds:?}, ray {x}: {got:x?}, not {:x?}", [t, kind]);
        }
    }
}

#[test]
fn a_ruled_walk_asks_its_own_code_of_every_candidate() {
    ruled(RULED, Bounds::default(), BEHIND, |opaque, x| matches!(x, 2..=5).then_some(if opaque == 1 { (5.0, 0xFF) } else { (8.0, 0xFE) }));
}

#[test]
fn a_ray_query_keeps_its_bounds() {
    // With no candidate allowed only what the host commits itself is met; within 6, only the first.
    let first = |opaque, x| (opaque == 1 && matches!(x, 2..=5)).then_some((5.0, 0xFF));
    ruled(RULED, Bounds { candidates: 0, ..Bounds::default() }, BEHIND, first);
    ruled(RULED, Bounds { reach: Some(6.0f32.to_bits()), ..Bounds::default() }, BEHIND, first);
}

#[test]
fn a_querys_lanes_read_each_its_own_candidate() {
    // Side by side: rays 2 to 5 meet the one geometry in the same pass as rays 12 to 15 the other.
    let right = BEHIND[1].iter().enumerate().map(|(k, x)| if k % 3 == 0 { x + 10.0 } else { *x }).collect::<Vec<_>>();
    ruled(&first_lanes(), Bounds::default(), [BEHIND[1], right.try_into().unwrap()], |_, x| matches!(x, 2..=5 | 12..=15).then_some((8.0, 0xFE)));
}

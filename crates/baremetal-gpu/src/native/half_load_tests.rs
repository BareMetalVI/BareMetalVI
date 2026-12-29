//! 16-bit loads at a dword's last byte on Metal: `global_load_ushort`/`sshort` through title
//! memory, `buffer_load_ushort`/`sshort` through a raw buffer view and `ds_read_u16`/`i16` (and
//! their `_d16` forms) from LDS, at byte offsets 0 to 3 of a known pattern, and the 16-bit LDS
//! stores there. A half at byte 3 has its low byte in one dword and its high byte in the next.
//! The halves straddling two title pages are in `addr_tests` (`*_half_*_straddling_*`).
//! Skipped without the Metal Shader Converter.

use super::addr_tests::{
    Fixture, VA_A, dispatch, halves, title, translate_io, translate_wave, try_translate_native,
};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::title::Pipe;
use baremetal_backend::resources::HeapKind;
use baremetal_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

/// Pool offset of the destination `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// The bytes 11 22 33 44 85 66 77 88 ..., as dwords.
const PATTERN: [u32; 4] = [0x4433_2211, 0x8877_6685, 0xAABB_CCDD, 0x1122_3344];

/// What the loads at byte offsets 0, 1, 2 and 3 (unsigned) and 3 (signed) must give: the two
/// bytes from that offset, little-endian.
const WANT: [u32; 5] = [0x2211, 0x3322, 0x4433, 0x8544, 0xFFFF_8544];

fn check(rows: &[u32]) {
    for (row, want) in WANT.iter().enumerate() {
        assert_eq!(
            rows[64 * row..64 * (row + 1)],
            [*want; 64],
            "{} at byte offset {}",
            if row == 4 { "sshort" } else { "ushort" },
            if row == 4 { 3 } else { row }
        );
    }
}

/// Case A: `global_load_ushort` at byte offsets 0 to 3 of `src` (`s[0:1]`) and `global_load_sshort`
/// at 3, each result stored to its own 64-dword row of `dst` (`s[2:3]`).
#[test]
fn a_half_at_a_dwords_last_byte_reads_the_next_dword_in_a_global_load_on_the_gpu() {
    let w = [
        0x3406_0082, // v_lshlrev_b32_e32 v3, 2, v0
        0x7E02_0280, // v_mov_b32_e32 v1, 0
        0xDC28_8000, 0x0400_0001, // global_load_ushort v4, v1, s[0:1]
        0xDC28_8001, 0x0500_0001, // global_load_ushort v5, v1, s[0:1] offset:1
        0xDC28_8002, 0x0600_0001, // global_load_ushort v6, v1, s[0:1] offset:2
        0xDC28_8003, 0x0700_0001, // global_load_ushort v7, v1, s[0:1] offset:3
        0xDC2C_8003, 0x0800_0001, // global_load_sshort v8, v1, s[0:1] offset:3
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC70_8000, 0x0002_0403, // global_store_dword v3, v4, s[2:3]
        0xDC70_8100, 0x0002_0503, // global_store_dword v3, v5, s[2:3] offset:256
        0xDC70_8200, 0x0002_0603, // global_store_dword v3, v6, s[2:3] offset:512
        0xDC70_8300, 0x0002_0703, // global_store_dword v3, v7, s[2:3] offset:768
        0xDC70_8400, 0x0002_0803, // global_store_dword v3, v8, s[2:3] offset:1024
        0xBF81_0000, // s_endpgm
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(0x2_0000, &PATTERN);
    let cs = translate_io(&w, 4, 0, 64, shaders::options());
    let [a, b] = halves(VA_A);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[a, b, c, d], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    check(&f.get(DST, 5 * 64));
}

/// Case B: `buffer_load_ushort` at byte offsets 0 to 3 (`offen` with a VGPR of 0, the rest in
/// the instruction's offset) and `buffer_load_sshort` at 3, through a raw UAV the program loads
/// the descriptor of from the title's table, each result stored to its own 64-dword row of a
/// second raw UAV.
#[test]
fn a_half_at_a_dwords_last_byte_reads_the_next_dword_in_a_buffer_load_on_the_gpu() {
    const BUFFER: &[u32] = &[
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E04_0280, // v_mov_b32_e32 v2, 0
        0xE028_1000, 0x8002_0302, // buffer_load_ushort v3, v2, s[8:11], 0 offen
        0xE028_1001, 0x8002_0402, // buffer_load_ushort v4, v2, s[8:11], 0 offen offset:1
        0xE028_1002, 0x8002_0502, // buffer_load_ushort v5, v2, s[8:11], 0 offen offset:2
        0xE028_1003, 0x8002_0602, // buffer_load_ushort v6, v2, s[8:11], 0 offen offset:3
        0xE02C_1003, 0x8002_0702, // buffer_load_sshort v7, v2, s[8:11], 0 offen offset:3
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000, 0x8003_0301, // buffer_store_dword v3, v1, s[12:15], 0 offen
        0xE070_1100, 0x8003_0401, // buffer_store_dword v4, v1, s[12:15], 0 offen offset:256
        0xE070_1200, 0x8003_0501, // buffer_store_dword v5, v1, s[12:15], 0 offen offset:512
        0xE070_1300, 0x8003_0601, // buffer_store_dword v6, v1, s[12:15], 0 offen offset:768
        0xE070_1400, 0x8003_0701, // buffer_store_dword v7, v1, s[12:15], 0 offen offset:1024
        0xBF81_0000, // s_endpgm
    ];
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(0x2_1000, &PATTERN);
    f.put(0x2_2000, &[0u32; 5 * 64]);
    // The title's heap: two raw UAVs of 4 KiB, the source and the destination.
    let records = [0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    let (rs, rd) = (0x57D_0011usize, 0x57D_0012usize);
    t.host.register_buffer(rs, VA_A + 0x1000, 4096);
    t.host.register_buffer(rd, VA_A + 0x2000, 4096);
    let mut uav = [0u32; 10];
    (uav[1], uav[4], uav[8]) = (1, 1024, 1);
    crate::descriptor::create_uav(std::ptr::null(), rs as _, std::ptr::null(), &uav, start);
    crate::descriptor::create_uav(std::ptr::null(), rd as _, std::ptr::null(), &uav, start + 32);
    assert!(t.host.mirror(start).unwrap() && t.host.mirror(start + 32).unwrap());
    let used = |table_offset_dwords| UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: vec![used(0), used(8)],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
        code: BUFFER.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cs = try_translate_native(&native, shaders::options()).expect("emit");
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "half") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    // 32 lanes ran (a wave of 32 in a group of 32): rows of 64 dwords, the lanes' first 32.
    let got = f.get(0x2_2000, 5 * 64);
    for (row, want) in WANT.iter().enumerate() {
        assert_eq!(
            got[64 * row..64 * row + 32],
            [*want; 32],
            "{} at byte offset {}",
            if row == 4 { "sshort" } else { "ushort" },
            if row == 4 { 3 } else { row }
        );
    }
}

/// A wave of 32 (one a group) with 512 bytes of LDS, `s[2:3]` = `dst`, run once: `dst`'s first
/// `rows` rows of 32 dwords.
fn run_lds(words: &[u32], rows: usize) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_wave(words, 4, 1 << 15, 32, false, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 32 * rows)
}

/// Case C: `ds_read_u16` at byte offsets 0 to 3 of the pattern in LDS and `ds_read_i16` at 3
/// (#5: the high byte at 3 read 0).
#[test]
fn a_half_at_a_dwords_last_byte_reads_the_next_dword_in_an_lds_read_on_the_gpu() {
    let w = [
        0x7E14_02FF, 0x4433_2211, // v_mov_b32 v10, 0x44332211
        0x7E16_02FF, 0x8877_6685, // v_mov_b32 v11, 0x88776685
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000, 0x0000_0A01, // ds_write_b32 v1, v10
        0xD834_0004, 0x0000_0B01, // ds_write_b32 v1, v11 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8F0_0000, 0x0400_0001, // ds_read_u16 v4, v1
        0xD8F0_0001, 0x0500_0001, // ds_read_u16 v5, v1 offset:1
        0xD8F0_0002, 0x0600_0001, // ds_read_u16 v6, v1 offset:2
        0xD8F0_0003, 0x0700_0001, // ds_read_u16 v7, v1 offset:3
        0xD8EC_0003, 0x0800_0001, // ds_read_i16 v8, v1 offset:3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000, 0x0002_0403, // global_store_dword v3, v4, s[2:3]
        0xDC70_8080, 0x0002_0503, // global_store_dword v3, v5, s[2:3] offset:128
        0xDC70_8100, 0x0002_0603, // global_store_dword v3, v6, s[2:3] offset:256
        0xDC70_8180, 0x0002_0703, // global_store_dword v3, v7, s[2:3] offset:384
        0xDC70_8200, 0x0002_0803, // global_store_dword v3, v8, s[2:3] offset:512
        0xBF81_0000, // s_endpgm
    ];
    let got = run_lds(&w, 5);
    if got.is_empty() {
        return;
    }
    for (row, want) in WANT.iter().enumerate() {
        assert_eq!(got[32 * row..32 * (row + 1)], [*want; 32], "row {row}");
    }
}

/// Case D: `ds_write_b16` of 0x8544 at byte 3 and `ds_write_b16_d16_hi` of it at byte 11, over
/// LDS filled with 0xEE: the low byte ends the first dword, the high byte starts the next, the
/// other bytes keep theirs (#5: the high byte was dropped). Then `ds_read_u16_d16` and
/// `ds_read_u16_d16_hi` read the half at 3 back into the halves of one register, and
/// `ds_write_b16` at bytes 16, 21 and 26 (a dword's bytes 0, 1 and 2) stays in its dword.
#[test]
fn a_half_at_a_dwords_last_byte_writes_the_next_dword_in_an_lds_store_on_the_gpu() {
    let w = [
        0x7E14_02FF, 0xEEEE_EEEE, // v_mov_b32 v10, 0xeeeeeeee
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000, 0x0000_0A01, // ds_write_b32 v1, v10
        0xD834_0004, 0x0000_0A01, // ds_write_b32 v1, v10 offset:4
        0xD834_0008, 0x0000_0A01, // ds_write_b32 v1, v10 offset:8
        0xD834_000C, 0x0000_0A01, // ds_write_b32 v1, v10 offset:12
        0xD834_0010, 0x0000_0A01, // ds_write_b32 v1, v10 offset:16
        0xD834_0014, 0x0000_0A01, // ds_write_b32 v1, v10 offset:20
        0xD834_0018, 0x0000_0A01, // ds_write_b32 v1, v10 offset:24
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E04_02FF, 0x0000_8544, // v_mov_b32 v2, 0x8544
        0xD87C_0003, 0x0000_0201, // ds_write_b16 v1, v2 offset:3
        0xD87C_0010, 0x0000_0201, // ds_write_b16 v1, v2 offset:16
        0xD87C_0015, 0x0000_0201, // ds_write_b16 v1, v2 offset:21
        0xD87C_001A, 0x0000_0201, // ds_write_b16 v1, v2 offset:26
        0x7E12_02FF, 0x8544_0000, // v_mov_b32 v9, 0x85440000
        0xDA84_000B, 0x0000_0901, // ds_write_b16_d16_hi v1, v9 offset:11
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000, 0x0400_0001, // ds_read_b32 v4, v1
        0xD8D8_0004, 0x0500_0001, // ds_read_b32 v5, v1 offset:4
        0xD8D8_0008, 0x0600_0001, // ds_read_b32 v6, v1 offset:8
        0xD8D8_000C, 0x0700_0001, // ds_read_b32 v7, v1 offset:12
        0xD8D8_0010, 0x0A00_0001, // ds_read_b32 v10, v1 offset:16
        0xD8D8_0014, 0x0B00_0001, // ds_read_b32 v11, v1 offset:20
        0xD8D8_0018, 0x0C00_0001, // ds_read_b32 v12, v1 offset:24
        0x7E10_02FF, 0x1111_1111, // v_mov_b32 v8, 0x11111111
        0xDA98_0003, 0x0800_0001, // ds_read_u16_d16 v8, v1 offset:3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xDA9C_0003, 0x0800_0001, // ds_read_u16_d16_hi v8, v1 offset:3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000, 0x0002_0403, // global_store_dword v3, v4, s[2:3]
        0xDC70_8080, 0x0002_0503, // global_store_dword v3, v5, s[2:3] offset:128
        0xDC70_8100, 0x0002_0603, // global_store_dword v3, v6, s[2:3] offset:256
        0xDC70_8180, 0x0002_0703, // global_store_dword v3, v7, s[2:3] offset:384
        0xDC70_8200, 0x0002_0803, // global_store_dword v3, v8, s[2:3] offset:512
        0xDC70_8280, 0x0002_0A03, // global_store_dword v3, v10, s[2:3] offset:640
        0xDC70_8300, 0x0002_0B03, // global_store_dword v3, v11, s[2:3] offset:768
        0xDC70_8380, 0x0002_0C03, // global_store_dword v3, v12, s[2:3] offset:896
        0xBF81_0000, // s_endpgm
    ];
    let got = run_lds(&w, 8);
    if got.is_empty() {
        return;
    }
    // Then the half at bytes 0, 1 and 2 of a dword: inside it.
    let want = [
        0x44EE_EEEE, 0xEEEE_EE85, 0x44EE_EEEE, 0xEEEE_EE85, 0x8544_8544,
        0xEEEE_8544, 0xEE85_44EE, 0x8544_EEEE,
    ];
    for (row, want) in want.iter().enumerate() {
        assert_eq!(got[32 * row..32 * (row + 1)], [*want; 32], "row {row}");
    }
}

/// Synthetic raw SRVs over an initialized 4 KiB allocation. The view includes a prefix
/// word and zero to four readable words. Even the last lane addresses initialized backing.
/// The output occupies the first half of each 64-word row. Verify every inactive lane.
#[test]
fn partial_raw_buffer_reads_zero_each_missing_word_on_metal() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const SOURCE: [u32; 6] = [
        0x3f80_0000,
        0x4000_0011,
        0x4100_0022,
        0x4200_0033,
        0x4300_0044,
        0x4400_0055,
    ];
    const EMPTY: u32 = 0xeeee_eeee;
    f.put(0x2_1000, &SOURCE);
    let mut records = [0u32; 8 * 10];
    let start = records.as_mut_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 10).unwrap();
    let (rs, rd) = (0x5cd_0081usize, 0x5cd_0082usize);
    t.host.register_buffer(rs, VA_A + 0x1000, 4096);
    t.host.register_buffer(rd, VA_A + 0x2000, 4096);
    for n in 0..=4 {
        let mut srv = [0u32; 10];
        (srv[1], srv[6], srv[8]) = (1, n + 1, 1);
        let mut uav = [0u32; 10];
        (uav[1], uav[4], uav[8]) = (1, 1024, 1);
        let at = start + 64 * u64::from(n);
        crate::descriptor::create_srv(std::ptr::null(), rs as _, &srv, at);
        crate::descriptor::create_uav(std::ptr::null(), rd as _, std::ptr::null(), &uav, at + 32);
        assert!(t.host.mirror(at).unwrap() && t.host.mirror(at + 32).unwrap());
    }
    let used = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 0,
    };
    for (op, width, per_lane, load) in [
        (
            "s_buffer_load_dwordx4",
            4,
            false,
            &[
                0xf428_0404,
                0xfa00_0004, // s_buffer_load_dwordx4 s[16:19], s[8:11], 4
                0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
                0x7e06_0210,
                0x7e08_0211,
                0x7e0a_0212,
                0x7e0c_0213, // v_mov_b32 v3..v6, s16..s19
            ][..],
        ),
        (
            "buffer_load_dwordx4",
            4,
            false,
            &[
                0xe038_0004,
                0x8002_0300, // buffer_load_dwordx4 v[3:6], off, s[8:11], 0 offset:4
                0xbf8c_3f70, // s_waitcnt vmcnt(0)
            ][..],
        ),
        // Per-lane address v1 = lane * 4. One more word is in range for
        // the next lower lane, up to the instruction's width.
        (
            "buffer_load_dwordx2",
            2,
            true,
            &[0xe034_1004, 0x8002_0301, 0xbf8c_3f70][..],
        ),
        (
            "buffer_load_dwordx3",
            3,
            true,
            &[0xe03c_1004, 0x8002_0301, 0xbf8c_3f70][..],
        ),
        (
            "buffer_load_dwordx4",
            4,
            true,
            &[0xe038_1004, 0x8002_0301, 0xbf8c_3f70][..],
        ),
    ] {
        let mut code: Vec<u32> = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xbe85_0380, // s_mov_b32 s5, 0
            0xf408_0202,
            0xfa00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xf408_0302,
            0xfa00_0020, // s_load_dwordx4 s[12:15], s[4:5], 32
            0xbf8c_c07f,
        ];
        code.extend_from_slice(load);
        for k in 0..width as u32 {
            // buffer_store_dword v(3+k), v1, s[12:15], 0 offen offset:(256*k)
            code.extend([0xe070_1000 + 256 * k, 0x8003_0301 + 256 * k]);
        }
        code.push(0xbf81_0000); // s_endpgm
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            }],
            used: vec![used(ResourceType::Srv, 0), used(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [32, 1, 1],
            }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let cs = try_translate_native(&native, shaders::options()).expect("emit fixture");
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "word test") else {
            panic!("compute pipeline missing {:?}", t.shaders)
        };
        for n in [4, 0, 1, 2, 3] {
            f.put(0x2_2000, &[EMPTY; 4 * 64]);
            let mut l = NativeList::default();
            l.set_heaps(Some(&heap), None);
            l.set_compute_pipeline(&pso);
            l.set_compute_root_table(0, &heap, n * 2);
            l.dispatch(1, 1, 1).unwrap();
            super::run(&t.host, &[&l]);
            assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
            assert_eq!(f.get(0x2_1000, SOURCE.len()), SOURCE);
            let got = f.get(0x2_2000, 4 * 64);
            for (index, &word) in got.iter().enumerate() {
                let (row, lane) = (index / 64, index % 64);
                let slot = if per_lane { lane + row } else { row };
                let expected = if lane >= 32 || row >= width {
                    EMPTY
                } else if slot < n {
                    SOURCE[1 + slot]
                } else {
                    0
                };
                assert_eq!(
                    word, expected,
                    "{op} per_lane={per_lane} visible={n} lane={lane} component={row}"
                );
            }
        }
    }
}

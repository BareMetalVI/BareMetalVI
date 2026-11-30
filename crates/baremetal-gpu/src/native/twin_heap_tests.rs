//! What shaders take from the resource heap themselves, at indices they compute, which no table
//! names: hand-assembled GFX10 (our own programs, no title data) translated to DXIL, as the host
//! scans it.

use crate::native::list::{Binding, StageHeapAccess};
use crate::native::shaders;

/// A compute program of the title's shape (a raw UAV in the table at user data 4, the heap's base
/// in s6) that takes the heap index from dword 1 of its UAV and stores 0.75 to texel (0, 0) of
/// that entry: a write through a heap index no table or constant gives.
const CS_WRITE_COMPUTED: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305,
    0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0086,
    0xFA00_0004, // s_buffer_load_dword s2, s[12:15], 0x4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8F02_8502, // s_lshl_b32 s2, s2, 5
    0xF40C_0400,
    0x0400_0000, // s_load_dwordx8 s[16:23], s[0:1], s2
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0x7E04_02FF,
    0x3F40_0000, // v_mov_b32 v2, 0.75
    0x7E06_0302, // v_mov_b32 v3, v2
    0x7E08_0302, // v_mov_b32 v4, v2
    0x7E0A_0302, // v_mov_b32 v5, v2
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF020_1F08,
    0x0004_0200, // image_store v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF81_0000, // s_endpgm
];

/// [`CS_WRITE_COMPUTED`], but what it takes from the entry its UAV's dword 1 names is a buffer
/// descriptor, and it stores 0.75 to that buffer's dword 2: a write through a computed heap index
/// that no twin's plane can take.
const CS_BUFFER_COMPUTED: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305,
    0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0086,
    0xFA00_0004, // s_buffer_load_dword s2, s[12:15], 0x4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8F02_8502, // s_lshl_b32 s2, s2, 5
    0xF408_0400,
    0x0400_0000, // s_load_dwordx4 s[16:19], s[0:1], s2
    0x7E04_02FF,
    0x3F40_0000, // v_mov_b32 v2, 0.75
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_0008,
    0x8004_0200, // buffer_store_dword v2, off, s[16:19], 0 offset:8
    0xBF81_0000, // s_endpgm
];

/// What compute program `code` takes from the heap itself.
fn heap_access(code: &[u32]) -> StageHeapAccess {
    // A raw UAV (kind 3) in a table (root type 3) at user data 4, slot 0.
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(code, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap);
    Binding::of(&cs).heap_access
}

/// A store to a 2D texture at a computed heap index may write any plane of a twin the heap shows;
/// a buffer store at one is a write too, but a buffer cannot show a plane.
#[test]
fn computed_index_writes_say_whether_they_can_reach_a_2d_texture() {
    let image = heap_access(CS_WRITE_COMPUTED);
    assert!(image.unbounded && image.unbounded_writes, "{image:?}");
    assert!(image.unbounded_texture_writes, "{image:?}");
    let buffer = heap_access(CS_BUFFER_COMPUTED);
    assert!(buffer.unbounded && buffer.unbounded_writes, "{buffer:?}");
    assert!(!buffer.unbounded_texture_writes, "{buffer:?}");
}

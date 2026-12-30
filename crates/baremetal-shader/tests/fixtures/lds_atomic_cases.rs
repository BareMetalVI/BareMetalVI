// Our own programs with atomics on LDS in loops, for groups of 256 threads (four console waves).
// Encoded with `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`. They write the
// buffer whose address is in `s[4:5]` (a root view). Threads below 200 go round a loop 4 - w times,
// w being their wave.

/// Four pools of units in LDS, one for each lane number mod 4. A lane takes 1 to 8 units from its
/// pool by `ds_cmpst_rtn_b32`, reading the pool again after a failure, then a number for what it
/// took by `ds_add_rtn_u32`. It writes the units the pool held before and the number at
/// `16 * 128 * turn + 8 * thread`. After a barrier every lane writes what its pool and the counter
/// hold from 0x2000 on, and at 0x3000 how they differ from [`POOL_LEFT`] and [`TAKEN`] if they do.
pub const POOLS: [u32; 75] = [
    0xBE88_0304, // s_mov_b32 s8, s4
    0xBE89_0305, // s_mov_b32 s9, s5
    0xBE8A_03C1, // s_mov_b32 s10, -1
    0xBE8B_03FF,
    0x0001_4FAC, // s_mov_b32 s11, 0x14fac
    0x7E02_0280, // v_mov_b32 v1, 0
    0x3604_0083, // v_and_b32 v2, 3, v0
    0x3404_0482, // v_lshlrev_b32 v2, 2, v2
    0x7E06_02FF,
    0x0000_4000, // v_mov_b32 v3, 0x4000
    0xD834_0000,
    0x0000_0302, // ds_write_b32 v2, v3
    0xD834_0010,
    0x0000_0101, // ds_write_b32 v1, v1 offset:16
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBF8A_0000, // s_barrier
    0xD548_0004,
    0x020D_0500, // v_bfe_u32 v4, v0, 2, 3
    0x4A08_0881, // v_add_nc_u32 v4, 1, v4
    0x2C0A_0086, // v_lshrrev_b32 v5, 6, v0
    0x3406_0083, // v_lshlrev_b32 v3, 3, v0
    0xD746_0003,
    0x040D_1705, // v_lshl_add_u32 v3, v5, 11, v3
    0x7D88_00FF,
    0x0000_00C8, // v_cmp_gt_u32 vcc, 200, v0
    0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
    0xBF88_0018, // s_cbranch_execz gather
    0xBE86_047E, // turn: s_mov_b64 s[6:7], exec
    0xD8D8_0000,
    0x0600_0002, // retry: ds_read_b32 v6, v2
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x4C0E_0906, // v_sub_nc_u32 v7, v6, v4
    0xD8C0_0000,
    0x0807_0602, // ds_cmpst_rtn_b32 v8, v2, v6, v7
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7D8A_0D08, // v_cmp_ne_u32 vcc, v8, v6
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF89_FFF6, // s_cbranch_execnz retry
    0xBEFE_0406, // s_mov_b64 exec, s[6:7]
    0x7E12_0281, // v_mov_b32 v9, 1
    0xD880_0010,
    0x0700_0901, // ds_add_rtn_u32 v7, v1, v9 offset:16
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE074_1000,
    0x8002_0603, // buffer_store_dwordx2 v[6:7], v3, s[8:11], 0 offen
    0x4A06_06FF,
    0x0000_0800, // v_add_nc_u32 v3, 0x800, v3
    0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
    0x7D88_0A84, // v_cmp_gt_u32 vcc, 4, v5
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF89_FFE8, // s_cbranch_execnz turn
    0xBEFE_0404, // gather: s_mov_b64 exec, s[4:5]
    0xBF8A_0000, // s_barrier
    0xD8D8_0000,
    0x0600_0002, // ds_read_b32 v6, v2
    0xD8D8_0010,
    0x0700_0001, // ds_read_b32 v7, v1 offset:16
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x3406_0083, // v_lshlrev_b32 v3, 3, v0
    0x4A06_06FF,
    0x0000_2000, // v_add_nc_u32 v3, 0x2000, v3
    0xE074_1000,
    0x8002_0603, // buffer_store_dwordx2 v[6:7], v3, s[8:11], 0 offen
    0x3A0C_0CFF,
    POOL_LEFT, // v_xor_b32 v6, POOL_LEFT, v6
    0x3A0E_0EFF,
    TAKEN,       // v_xor_b32 v7, TAKEN, v7
    0x380C_0F06, // v_or_b32 v6, v6, v7
    0x7D8A_0C80, // v_cmp_ne_u32 vcc, 0, v6
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0x7E06_02FF,
    0x0000_3000, // v_mov_b32 v3, 0x3000
    0xE070_1000,
    0x8002_0603, // buffer_store_dword v6, v3, s[8:11], 0 offen
    0xBF81_0000, // s_endpgm
];
/// What a pool holds first, and after 9 turns of whole waves (72 units each) and wave 3's one turn
/// of two lanes, taking 1 and 2 units.
#[allow(dead_code)]
pub const POOL: u32 = 0x4000;
pub const POOL_LEFT: u32 = POOL - 9 * 72 - 3;
/// How often a lane takes units: 9 turns of whole waves, and wave 3's 8 lanes once.
pub const TAKEN: u32 = 9 * 64 + 8;

/// The first number in both LDS words of [`kind`].
#[allow(dead_code)]
pub const FIRST: u32 = 0x5A5A_5A5A;

/// The operand of thread `t` on turn `n` of [`kind`].
#[allow(dead_code)]
pub fn operand(t: u32, n: u32) -> u32 {
    t.wrapping_mul(0x9E37_79B1)
        .wrapping_add((n - t / 64) * 0x0123_4567)
}

/// Every lane's atomic `with_result` on the word at 0 (its result at `1024 * turn + 4 * thread`)
/// and `without` on the word at 4, each turn with [`operand`] in v8 and [`FIRST`] in v9. After a
/// barrier every lane writes both words from 0x1000 on.
#[allow(dead_code)]
pub fn kind(with_result: [u32; 2], without: [u32; 2]) -> Vec<u32> {
    let mut w = vec![
        0xBE88_0304, // s_mov_b32 s8, s4
        0xBE89_0305, // s_mov_b32 s9, s5
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF,
        0x0001_4FAC, // s_mov_b32 s11, 0x14fac
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E06_02FF,
        FIRST, // v_mov_b32 v3, FIRST
        0xD838_0100,
        0x0003_0301, // ds_write2_b32 v1, v3, v3 offset1:1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x2C0A_0086, // v_lshrrev_b32 v5, 6, v0
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xD746_0003,
        0x040D_1505, // v_lshl_add_u32 v3, v5, 10, v3
        0xD569_0008,
        0x0201_FF00,
        0x9E37_79B1, // v_mul_lo_u32 v8, v0, 0x9e3779b1
        0x7E12_02FF,
        FIRST, // v_mov_b32 v9, FIRST
        0x7D88_00FF,
        0x0000_00C8, // v_cmp_gt_u32 vcc, 200, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_000F, // s_cbranch_execz gather
    ];
    w.extend(with_result); // turn:
    w.extend(without);
    w.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000,
        0x8002_0603, // buffer_store_dword v6, v3, s[8:11], 0 offen
        0x4A10_10FF,
        0x0123_4567, // v_add_nc_u32 v8, 0x1234567, v8
        0x4A06_06FF,
        0x0000_0400, // v_add_nc_u32 v3, 0x400, v3
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7D88_0A84, // v_cmp_gt_u32 vcc, 4, v5
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        0xBF89_FFF1, // s_cbranch_execnz turn
        0xBEFE_0404, // gather: s_mov_b64 exec, s[4:5]
        0xBF8A_0000, // s_barrier
        0xD8DC_0100,
        0x0600_0001, // ds_read2_b32 v[6:7], v1 offset1:1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3406_0083, // v_lshlrev_b32 v3, 3, v0
        0x4A06_06FF,
        0x0000_1000, // v_add_nc_u32 v3, 0x1000, v3
        0xE074_1000,
        0x8002_0603, // buffer_store_dwordx2 v[6:7], v3, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

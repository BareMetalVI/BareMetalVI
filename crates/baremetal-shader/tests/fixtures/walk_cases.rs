// Synthetic GFX10 programs for lanes on their own branches (`emit/lower/walk.rs`, #745), assembled with
// LLVM's `llvm-mc -mcpu=gfx1030 -mattr=+wavefrontsize64`. No title words. v0 is the thread's number, v2
// the output, stored by what follows a body: four words, then `s_endpgm`, where an early out goes.
// Lanes with a number below the compare's constant (`LANES_BELOW_20`) run the `if`.

pub const LANES_BELOW_20: u32 = 0x7D88_0094; // v_cmp_gt_u32 vcc, 20, v0

pub struct Case {
    pub name: &'static str,
    pub body: &'static [u32],
    // The groups it runs in, and whether it is taken in a loop too.
    pub sizes: &'static [u32],
    pub looped: bool,
}

const SIZES: &[u32] = &[64, 112, 128, 256];

pub const CASES: &[Case] = &[
    Case {
        name: "an if",
        body: IN_AN_IF,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "nested ifs",
        body: NESTED,
        sizes: SIZES,
        looped: true,
    },
    // (in a loop its lanes would leave at different passes; in larger groups they are kept to the end,
    // `ir::keep_lanes_to_end`, and no skip is left round the reads)
    Case {
        name: "an early out",
        body: EARLY_OUT,
        sizes: &[64],
        looped: false,
    },
    Case {
        name: "lanes leaving a loop",
        body: LEAVING,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a counted loop",
        body: COUNTED,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a loop tested at the top",
        body: TESTED_AT_THE_TOP,
        sizes: SIZES,
        looped: true,
    },
    // (whole waves: the test executor has no lane to read where one is missing)
    Case {
        name: "a sum over the wave",
        body: WAVE_SUM,
        sizes: &[64, 128, 256],
        looped: true,
    },
    Case {
        name: "memory of both halves",
        body: SHARED,
        sizes: &[64, 128, 256],
        looped: true,
    },
    Case {
        name: "a test a wave answers as one",
        body: ONE_ANSWER,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a loop that counts its lanes",
        body: LANES_LEFT,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a loop left two ways",
        body: LEFT_TWO_WAYS,
        sizes: SIZES,
        looped: true,
    },
    // (a title barrier in a loop is left to `emit::unrolled`)
    Case {
        name: "memory of one thread",
        body: ONE_THREAD,
        sizes: SIZES,
        looped: false,
    },
];

// Lanes that end early in groups of several waves (bit 16 of `BAREMETAL_SHADER_OPT`).
pub const ENDED_EARLY: &[Case] = &[
    Case {
        name: "an early out of several waves",
        body: EARLY_OUT,
        sizes: &[112, 128, 256],
        looped: false,
    },
    Case {
        name: "the last lane of each wave",
        body: LAST_LANE,
        sizes: &[112, 128, 256],
        looped: false,
    },
];

// What a wave with no lane in the `if` would do wrong there: change a scalar it reads later, loop
// without end, read memory at a place it made up. And what a lane in it would: take the register of
// one that went round it, wait for it at the title's own barrier.
pub const REFUSED: &[Case] = &[
    Case {
        name: "the lanes around",
        body: AROUND,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a scalar read after",
        body: READ_AFTER,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "its own count",
        body: ITS_OWN_COUNT,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "its own place",
        body: ITS_OWN_PLACE,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a loop its wave leaves",
        body: LEFT_BY_THE_WAVE,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a barrier in an if",
        body: BARRIER_IN_AN_IF,
        sizes: SIZES,
        looped: true,
    },
];

// What each lane would do by its own answer where its wave does one thing, each before `THEN_ACROSS`: miss
// a scalar the wave has written since, go the other way at a test of the whole wave's.
pub const REFUSED_BEFORE: &[Case] = &[
    Case {
        name: "a scalar of an if",
        body: SCALAR_OF_AN_IF,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a scalar of one lane",
        body: OF_ONE_LANE,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a scalar of two ways",
        body: OF_TWO_WAYS,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a loop's count",
        body: COUNT_OF_A_LOOP,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a test of VCC",
        body: SOME_LANE,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a test of SCC",
        body: SOME_LANE_IN_SCC,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a test of all lanes",
        body: EVERY_LANE,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a test of lanes that are off",
        body: LANES_OFF,
        sizes: SIZES,
        looped: true,
    },
    Case {
        name: "a way round what follows",
        body: WAY_ROUND,
        sizes: SIZES,
        looped: true,
    },
];

// `body` with `compare` for the lanes of its `if`.
pub fn with_lanes(body: &[u32], compare: u32) -> Vec<u32> {
    let mut body = body.to_vec();
    if let Some(at) = body.iter().position(|&w| w == LANES_BELOW_20) {
        body[at] = compare;
    }
    body
}

// `body` in a loop of two passes.
pub fn twice(body: &[u32]) -> Vec<u32> {
    let mut words = vec![0xBE96_0382]; // s_mov_b32 s22, 2
    words.extend(body);
    words.extend([
        0x8096_8116,                                        // s_sub_u32 s22, s22, 1
        0xBF07_8016,                                        // s_cmp_lg_u32 s22, 0
        0xBF85_0000 | (0x1_0000 - (body.len() as u32 + 3)), // s_cbranch_scc1 body
    ]);
    words
}

// An `if` round a read of another lane.
pub const IN_AN_IF: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0009, // v_add_nc_u32 v2, s9, v0
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// An `if` in an `if`, both round reads of the lanes that are in it, and a count of the outer ones after the inner.
pub const NESTED: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_000D, // s_cbranch_execz join
    0x7E12_0500, // v_readfirstlane_b32 s9, v0
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    0xBF88_0005, // s_cbranch_execz inner
    0x7E1E_0500, // v_readfirstlane_b32 s15, v0
    0xD760_0009,
    0x0001_5B00, // v_readlane_b32 s9, v0, 45
    0x4A04_040F, // v_add_nc_u32 v2, s15, v2
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
    0xBE8F_107E, // s_bcnt1_i32_b64 s15, exec
    0x4A04_040F, // v_add_nc_u32 v2, s15, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// The lanes that are off end the program at once, before two reads of the others.
pub const EARLY_OUT: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0009, // s_cbranch_execz out
    0x7E12_0500, // v_readfirstlane_b32 s9, v0
    0x4A04_0009, // v_add_nc_u32 v2, s9, v0
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8F_106A, // s_bcnt1_i32_b64 s15, vcc
    0x4A04_040F, // v_add_nc_u32 v2, s15, v2
];

// The same, and a second way out for the whole wave; then its first lane alone goes on, past a third.
pub const LAST_LANE: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0011, // s_cbranch_execz out
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8F_106A, // s_bcnt1_i32_b64 s15, vcc
    0xBF84_000E, // s_cbranch_scc0 out
    0xD765_0003,
    0x0001_00C1, // v_mbcnt_lo_u32_b32 v3, -1, 0
    0xBE89_147E, // s_ff1_i32_b64 s9, exec
    0xD766_0003,
    0x0002_06C1,  // v_mbcnt_hi_u32_b32 v3, -1, v3
    ONE_OF_A_WAVE, // v_cmpx_eq_i32 s9, v3
    0xBF88_0007,  // s_cbranch_execz out
    0x7E14_0500,  // v_readfirstlane_b32 s10, v0
    0x4A04_040A,  // v_add_nc_u32 v2, s10, v2
    0x4A04_040F,  // v_add_nc_u32 v2, s15, v2
];
pub const ONE_OF_A_WAVE: u32 = 0x7D24_0609; // v_cmpx_eq_i32 s9, v3

// In an `if`, a loop each lane leaves after its own number of passes, then a read across lanes.
pub const LEAVING: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_000A, // s_cbranch_execz join
    0x3608_0087, // v_and_b32 v4, 7, v0
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
    0x7D06_0880, // v_cmp_le_i32 vcc, 0, v4
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF89_FFFB, // s_cbranch_execnz loop
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7E12_0502, // v_readfirstlane_b32 s9, v2
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// A loop each lane leaves by one of two ways: at its own pass with 0, or after its own number of passes
// with 1. Then `THEN_ACROSS`.
pub const LEFT_TWO_WAYS: &[u32] = &[
    0x7E04_0281, // v_mov_b32 v2, 1
    0x360A_0087, // v_and_b32 v5, 7, v0
    0xD548_0004,
    0x020D_0700, // v_bfe_u32 v4, v0, 3, 3
    0xBE92_047E, // s_mov_b64 s[18:19], exec
    0x7DAA_0A80, // v_cmpx_ne_u32 0, v5
    0xBF88_0011, // s_cbranch_execz done
    0xBE8A_047E, // s_mov_b64 s[10:11], exec
    0xBE8E_0380, // s_mov_b32 s14, 0
    0xBF82_0001, // s_branch first
    0x87FE_0A0C, // s_and_b64 exec, s[12:13], s[10:11]
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x4A04_000E, // v_add_nc_u32 v2, s14, v0
    0x7DA4_080E, // v_cmpx_eq_u32 s14, v4
    0x7E04_0280, // v_mov_b32 v2, 0
    0x8A8A_7E0A, // s_andn2_b64 s[10:11], s[10:11], exec
    0xBF84_0007, // s_cbranch_scc0 done
    0x87FE_0A0C, // s_and_b64 exec, s[12:13], s[10:11]
    0x810E_810E, // s_add_i32 s14, s14, 1
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x7DAC_0A0E, // v_cmpx_ge_u32 s14, v5
    0x7E04_0281, // v_mov_b32 v2, 1
    0x8A8A_7E0A, // s_andn2_b64 s[10:11], s[10:11], exec
    0xBF85_FFF2, // s_cbranch_scc1 again
    0xBEFE_0412, // s_mov_b64 exec, s[18:19]
    0x7D88_0094,
    0xBE8A_246A,
    0xBF88_0003,
    0xD760_0009,
    0x0001_5100,
    0x4A04_0409,
    0x88FE_0A7E,
];

// In an `if`, a loop of three passes with a read across lanes and an `if` of its own in each.
pub const COUNTED: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_000C, // s_cbranch_execz join
    0xBE90_0383, // s_mov_b32 s16, 3
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
    0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    0xBF88_0001, // s_cbranch_execz inner
    0x4A04_0500, // v_add_nc_u32 v2, v0, v2
    0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
    0x8090_8110, // s_sub_u32 s16, s16, 1
    0xBF07_8010, // s_cmp_lg_u32 s16, 0
    0xBF85_FFF5, // s_cbranch_scc1 loop
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// A loop with its test at the top and a jump back, left after each lane's own number of passes, before an `if` round a read across lanes.
pub const TESTED_AT_THE_TOP: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3608_0087, // v_and_b32 v4, 7, v0
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x7D8A_0880, // v_cmp_ne_u32 vcc, 0, v4
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0003, // s_cbranch_execz done
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
    0xBF82_FFFA, // s_branch loop
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5102, // v_readlane_b32 s9, v2, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// In an `if`, a sum over its lanes in whole-wave code, whose registers nothing reads after it.
pub const WAVE_SUM: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0016, // s_cbranch_execz join
    0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
    0xD501_0004,
    0x0032_0080, // v_cndmask_b32 v4, 0, v0, s[12:13]
    0x4A08_08FA,
    0xFF00_B104, // v_add_nc_u32_dpp v4, v4, v4 quad_perm:[1,0,3,2]
    0x4A08_08FA,
    0xFF00_4E04, // v_add_nc_u32_dpp v4, v4, v4 quad_perm:[2,3,0,1]
    0x4A08_08FA,
    0xFF01_4104, // v_add_nc_u32_dpp v4, v4, v4 row_half_mirror
    0x4A08_08FA,
    0xFF01_4004, // v_add_nc_u32_dpp v4, v4, v4 row_mirror
    0xD778_0005,
    0x0305_8304, // v_permlanex16_b32 v5, v4, -1, -1
    0x4A08_0B04, // v_add_nc_u32 v4, v4, v5
    0xD760_000E,
    0x0001_0104, // v_readlane_b32 s14, v4, 0
    0xD760_000F,
    0x0001_4104, // v_readlane_b32 s15, v4, 32
    0xD525_0005,
    0x0000_1E0E, // v_add_nc_u32 v5, s14, s15
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x4A04_0505, // v_add_nc_u32 v2, v5, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// Every lane writes its slot of shared memory; in an `if`, the lanes write it again and read the other half's; then every lane reads it.
pub const SHARED: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x7E08_0287, // v_mov_b32 v4, 7
    0xD834_0000,
    0x0000_0401, // ds_write_b32 v1, v4
    0x3A0A_02FF,
    0x0000_0080, // v_xor_b32 v5, 0x80, v1
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0005, // s_cbranch_execz join
    0xD834_0000,
    0x0000_0001, // ds_write_b32 v1, v0
    0xD8D8_0000,
    0x0200_0005, // ds_read_b32 v2, v5
    0x4A04_0500, // v_add_nc_u32 v2, v0, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0xD8D8_0000,
    0x0400_0005, // ds_read_b32 v4, v5
    0x4A04_0504, // v_add_nc_u32 v2, v4, v2
];

// In an `if`, the lanes read the other half's shared memory at a place that is far outside it in the lanes that went round.
pub const PLACE_IN_IT: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xD834_0000,
    0x0000_0001, // ds_write_b32 v1, v0
    0x7E0A_02C1, // v_mov_b32 v5, -1
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0007, // s_cbranch_execz join
    0x3A0A_02FF,
    0x0000_0080, // v_xor_b32 v5, 0x80, v1
    0xD8D8_0000,
    0x0200_0005, // ds_read_b32 v2, v5
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
// The same after a way out: a lane that is out walks on without its EXEC bit in groups of over 64.
pub const THEN_PAST_A_WAY_OUT: &[u32] = &[
    0x7E0A_02C1, // v_mov_b32 v5, -1
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF88_0009, // s_cbranch_execz out
    0x3A0A_02FF,
    0x0000_0080, // v_xor_b32 v5, 0x80, v1
    0xD8D8_0000,
    0x0600_0005, // ds_read_b32 v6, v5
    0x4A04_0506, // v_add_nc_u32 v2, v6, v2
];

// One thread alone writes, reads and writes a slot of shared memory, and reads itself as the first lane; the group reads the slot after the title's own barrier.
pub const ONE_THREAD: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E0A_0280, // v_mov_b32 v5, 0
    0xBE8A_047E, // s_mov_b64 s[10:11], exec
    0x7DA4_0083, // v_cmpx_eq_u32 3, v0
    0xBF88_000A, // s_cbranch_execz join
    0x7E08_0287, // v_mov_b32 v4, 7
    0xD834_0000,
    0x0000_0405, // ds_write_b32 v5, v4
    0xD8D8_0000,
    0x0600_0005, // ds_read_b32 v6, v5
    0x4A0C_0106, // v_add_nc_u32 v6, v6, v0
    0xD834_0000,
    0x0000_0605, // ds_write_b32 v5, v6
    0x7E12_0506, // v_readfirstlane_b32 s9, v6
    0x7E04_0209, // v_mov_b32 v2, s9
    0xBEFE_040A, // s_mov_b64 exec, s[10:11]
    0xBF8A_0000, // s_barrier
    0xD8D8_0000,
    0x0400_0005, // ds_read_b32 v4, v5
    0x4A04_0504, // v_add_nc_u32 v2, v4, v2
];

// In an `if`, a scalar load at a fixed place and one where that sends the whole group.
pub const LOADS: &[u32] = &[
    0xF408_0401,
    0xFA00_0010, // s_load_dwordx4 s[16:19], s[2:3], 0x10
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0009, // s_cbranch_execz join
    0xF420_03C8,
    0xFA00_000C, // s_buffer_load_dword s15, s[16:19], 0xc
    0x8F0F_820F, // s_lshl_b32 s15, s15, 2
    0xF420_03C8,
    0x1E00_0000, // s_buffer_load_dword s15, s[16:19], s15
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_000F, // v_add_nc_u32 v2, s15, v0
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// A scalar of the `if` read after it, in the lanes that went round it too.
pub const READ_AFTER: &[u32] = &[
    0xBE89_03FF,
    0x0000_004D, // s_mov_b32 s9, 0x4d
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7E04_0209, // v_mov_b32 v2, s9
];

// In an `if` each lane takes or not, a register of the lane beside it; then an `if` round a read across lanes.
pub const AROUND: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz join
    0xD8D4_80B1,
    0x0200_0000, // ds_swizzle_b32 v2, v0 quad_perm:[1,0,3,2]
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// In the `if`, a loop of as many passes as the first lane in it says: a wave with none has no count.
pub const ITS_OWN_COUNT: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3606_0083, // v_and_b32 v3, 3, v0
    0x4A06_0681, // v_add_nc_u32 v3, 1, v3
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0008, // s_cbranch_execz join
    0x7E20_0503, // v_readfirstlane_b32 s16, v3
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x8090_8110, // s_sub_u32 s16, s16, 1
    0xBF07_8010, // s_cmp_lg_u32 s16, 0
    0xBF85_FFFC, // s_cbranch_scc1 loop
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// In the `if`, a scalar load where the first lane in it says.
pub const ITS_OWN_PLACE: &[u32] = &[
    0xF408_0401,
    0xFA00_0010, // s_load_dwordx4 s[16:19], s[2:3], 0x10
    0x7E04_0285, // v_mov_b32 v2, 5
    0x3406_0082, // v_lshlrev_b32 v3, 2, v0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0007, // s_cbranch_execz join
    0x7E1E_0503, // v_readfirstlane_b32 s15, v3
    0xF420_03C8,
    0x1E00_0000, // s_buffer_load_dword s15, s[16:19], s15
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_000F, // v_add_nc_u32 v2, s15, v0
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// A test of the whole wave that all its lanes in EXEC answer alike, each wave its own way; then `THEN_ACROSS`.
pub const ONE_ANSWER: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7E12_0500, // v_readfirstlane_b32 s9, v0
    0x7E06_0209, // v_mov_b32 v3, s9
    0x7D82_0689, // v_cmp_lt_u32 vcc, 9, v3
    0x0206_0680, // v_cndmask_b32 v3, 0, v3, vcc
    0x7D8A_0680, // v_cmp_ne_u32 vcc, 0, v3
    0xBF86_0001, // s_cbranch_vccz other
    0x7E04_0287, // v_mov_b32 v2, 7
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// A loop that goes on while lanes are left, its test made by the lanes that are done; then `THEN_ACROSS`.
pub const LANES_LEFT: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x3608_0087, // v_and_b32 v4, 7, v0
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0xBE8E_047E, // s_mov_b64 s[14:15], exec
    0x4A04_0483, // v_add_nc_u32 v2, 3, v2
    0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
    0x7D08_0880, // v_cmp_gt_i32 vcc, 0, v4
    0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc
    0x8A8E_7E0E, // s_andn2_b64 s[14:15], s[14:15], exec
    0xBF84_0002, // s_cbranch_scc0 done
    0x87FE_0E10, // s_and_b64 exec, s[16:17], s[14:15]
    0xBF82_FFF8, // s_branch loop
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// An `if` round a read across lanes, for which this form is asked for.
pub const THEN_ACROSS: &[u32] = &[
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// A scalar written in an `if`, read by every lane after it.
pub const SCALAR_OF_AN_IF: &[u32] = &[
    0xBE89_03FF,
    0x0000_004D, // s_mov_b32 s9, 0x4d
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0001, // s_cbranch_execz join
    0xBE89_0387, // s_mov_b32 s9, 7
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7E04_0209, // v_mov_b32 v2, s9
];

// What the wave's third lane alone finds, for all of them.
pub const OF_ONE_LANE: &[u32] = &[
    0xD765_0003,
    0x0201_00C1, // v_mbcnt_lo_u32_b32 v3, -1, 0
    0xD766_0003,
    0x0202_06C1, // v_mbcnt_hi_u32_b32 v3, -1, v3
    0xBE89_03FF,
    0x0000_004D, // s_mov_b32 s9, 0x4d
    0x7D84_0683, // v_cmp_eq_u32 vcc, 3, v3
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz join
    0x4A08_00B2, // v_add_nc_u32 v4, 50, v0
    0x7E12_0504, // v_readfirstlane_b32 s9, v4
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7E04_0209, // v_mov_b32 v2, s9
];

// A scalar each of two ways writes, neither a branch straight to where they meet.
pub const OF_TWO_WAYS: &[u32] = &[
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz other
    0xBE89_0387, // s_mov_b32 s9, 7
    0xBF82_0001, // s_branch join
    0xBE89_0388, // s_mov_b32 s9, 8
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7E04_0209, // v_mov_b32 v2, s9
];

// How many passes the longest of the wave's lanes stayed in a loop.
pub const COUNT_OF_A_LOOP: &[u32] = &[
    0x3606_0087, // v_and_b32 v3, 7, v0
    0xBE89_0380, // s_mov_b32 s9, 0
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x8009_8109, // s_add_u32 s9, s9, 1
    0x7D82_0609, // v_cmp_lt_u32 vcc, s9, v3
    0x87FE_6A7E, // s_and_b64 exec, exec, vcc
    0xBF89_FFFC, // s_cbranch_execnz loop
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7E04_0209, // v_mov_b32 v2, s9
];

// What every lane does if some lane of the wave is below the constant.
pub const SOME_LANE: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBF86_0001, // s_cbranch_vccz none
    0x7E04_0287, // v_mov_b32 v2, 7
];
pub const SOME_LANE_IN_SCC: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0x878C_6A7E, // s_and_b64 s[12:13], exec, vcc
    0xBF84_0001, // s_cbranch_scc0 none
    0x7E04_0287, // v_mov_b32 v2, 7
];
// What every lane does unless all of them are.
pub const EVERY_LANE: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBF12_7E6A, // s_cmp_eq_u64 vcc, exec
    0xBF85_0001, // s_cbranch_scc1 all
    0x7E04_0287, // v_mov_b32 v2, 7
];
// What the lanes of an `if` do if some lane is not in it.
pub const LANES_OFF: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0x8AEA_7E0A, // s_andn2_b64 vcc, s[10:11], exec
    0xBF86_0001, // s_cbranch_vccz join
    0x7E04_0287, // v_mov_b32 v2, 7
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];
// What every lane does if none is below the constant; those that are on are off after it.
pub const WAY_ROUND: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBF87_0001, // s_cbranch_vccnz some
    0x7E04_0287, // v_mov_b32 v2, 7
    0x8AFE_7E0C, // s_andn2_b64 exec, s[12:13], exec
    0x7E04_0289, // v_mov_b32 v2, 9
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
];

// In an `if`, a read of lane 40 in a loop that goes on until some lane says so, which one outside the
// `if` never does.
pub const LEFT_BY_THE_WAVE: &[u32] = &[
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0008, // s_cbranch_execz join
    0xBE90_0380, // s_mov_b32 s16, 0
    0x8010_8110, // s_add_u32 s16, s16, 1
    0xD760_0009, // v_readlane_b32 s9, v0, 40
    0x0001_5100,
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x7E06_0210, // v_mov_b32 v3, s16
    0x7D82_0683, // v_cmp_lt_u32 vcc, 3, v3
    0xBF86_FFF9, // s_cbranch_vccz loop
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// In an `if`, the title's own barrier, which the lanes that are off come to with their wave; then `THEN_ACROSS`.
pub const BARRIER_IN_AN_IF: &[u32] = &[
    0x7E04_0285, // v_mov_b32 v2, 5
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0002, // s_cbranch_execz join
    0xBF8A_0000, // s_barrier
    0x7E04_0287, // v_mov_b32 v2, 7
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
    0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
    0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    0xBF88_0003, // s_cbranch_execz join
    0xD760_0009,
    0x0001_5100, // v_readlane_b32 s9, v0, 40
    0x4A04_0409, // v_add_nc_u32 v2, s9, v2
    0x88FE_0A7E, // s_or_b64 exec, exec, s[10:11]
];

// After `WAVE_SUM`, an instruction that adds to the register its whole-wave code leaves.
pub const THEN_ADDED_TO: &[u32] = &[
    0x3E0A_0100, // v_mac_f32 v5, v0, v0
    0x7E04_0305, // v_mov_b32 v2, v5
];

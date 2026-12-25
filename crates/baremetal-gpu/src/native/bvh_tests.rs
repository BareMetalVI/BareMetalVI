//! Ray node tests (`image_bvh64_intersect_ray`, `baremetal_shader` `lower/bvh.rs`) on Metal, in the
//! form the title's probe tracers use them (`CS_IrradianceCache_GatherVBuffer_WithFar`
//! and the screen probes' `TraceRays`): the descriptor is made in code with base 0 (`s_mov` of 0,
//! `0x80000000`, -1, `0x890003ff`: box sorting, barycentrics, no bound), and the node pointer is a
//! 64-bit sum `(structure address >> 8 << 5) + child pointer` in VGPRs, so its high dword is not 0
//! for a structure above 32 GiB / 8. A tiny structure of our own in title memory (a box32 root over
//! two triangle nodes and a box16 node) and rays with known hits walk two levels: the root, then
//! the nearest child it returns. Assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030
//! -mattr=+wavefrontsize32`. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, translate_wave};
use crate::native::{list::NativeList, shaders, title::Pipe};

/// Per lane n: the ray at `s[0:1] + 64n` (extent, origin xyz, direction xyz, inverse direction
/// xyz); the root (a box32 node at the structure's start, pointer type 5) of the structure at
/// `s[2:3]` tested, then the first child it returned; the two results stored to `s[4:5] + 32n`.
const WALK: &[u32] = &[
    0x3402_0086, // v_lshlrev_b32_e32 v1, 6, v0
    0xDC38_8000, 0x0200_0001, // global_load_dwordx4 v[2:5], v1, s[0:1]
    0xDC38_8010, 0x0600_0001, // global_load_dwordx4 v[6:9], v1, s[0:1] offset:16
    0xDC34_8020, 0x0A00_0001, // global_load_dwordx2 v[10:11], v1, s[0:1] offset:32
    0x9086_8802, // s_lshr_b64 s[6:7], s[2:3], 8
    0x7E18_0206, // v_mov_b32_e32 v12, s6
    0x7E1A_0207, // v_mov_b32_e32 v13, s7
    0xD6FF_000C, 0x0202_1885, // v_lshlrev_b64 v[12:13], 5, v[12:13]
    0xD70F_6A0E, 0x0201_0B0C, // v_add_co_u32 v14, vcc_lo, v12, 5
    0x501E_1A80, // v_add_co_ci_u32_e32 v15, vcc_lo, 0, v13, vcc_lo
    0xBE88_0380, // s_mov_b32 s8, 0
    0xBE89_0B81, // s_brev_b32 s9, 1
    0xBE8A_03C1, // s_mov_b32 s10, -1
    0xBE8B_03FF, 0x8900_03FF, // s_mov_b32 s11, 0x890003ff
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    // image_bvh64_intersect_ray v[16:19], [v14, v15, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11], s[8:11]
    0xF19C_9F07, 0x0002_100E, 0x0403_020F, 0x0807_0605, 0x000B_0A09,
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xD70F_6A14, 0x0202_210C, // v_add_co_u32 v20, vcc_lo, v12, v16
    0x502A_1A80, // v_add_co_ci_u32_e32 v21, vcc_lo, 0, v13, vcc_lo
    // image_bvh64_intersect_ray v[22:25], [v20, v21, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11], s[8:11]
    0xF19C_9F07, 0x0002_1614, 0x0403_0215, 0x0807_0605, 0x000B_0A09,
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x3434_0085, // v_lshlrev_b32_e32 v26, 5, v0
    0xDC78_8000, 0x0004_101A, // global_store_dwordx4 v26, v[16:19], s[4:5]
    0xDC78_8010, 0x0004_161A, // global_store_dwordx4 v26, v[22:25], s[4:5] offset:16
    0xBF81_0000, // s_endpgm
];

/// Pool offsets (the fixture shows pool offset 0x2_0000 at [`VA_A`]): rays, the structure (at
/// `VA_A + 0x1_0000`, so its pointers' high dword is 2), the results.
const RAYS: usize = 0x2_0000;
const BVH: usize = 0x3_0000;
const OUT: usize = 0x4_0000;
const INVALID: u32 = u32::MAX;

/// Child pointers relative to the structure: byte offset / 8, the node type in the low 3 bits.
const TRI_A: u32 = 128 / 8; // type 0 at +128
const TRI_B: u32 = (192 / 8) | 1; // type 1 at +192
const BOX16: u32 = (256 / 8) | 4; // box16 at +256

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// f16 bits of the few values the box16 node holds.
fn h(x: f32) -> u32 {
    match x {
        0.0 => 0x0000,
        1.0 => 0x3C00,
        -1.0 => 0xBC00,
        4.875 => 0x44E0,
        5.125 => 0x4520,
        _ => unreachable!("{x}"),
    }
}

/// The structure: a box32 root (+0) over triangle A (type 0, z = 5 around the axis), triangle B
/// (type 1, z = 10 around x = 3) and a box16 node (+256) whose only box holds triangle A again;
/// the root's fourth box is empty.
fn structure() -> Vec<u32> {
    let mut w = vec![0u32; 80];
    w[..4].copy_from_slice(&[TRI_A, TRI_B, BOX16, INVALID]);
    let boxes: [[f32; 6]; 4] = [
        [-1.0, -1.0, 4.9, 1.0, 1.0, 5.1],
        [2.0, -1.0, 9.9, 4.0, 1.0, 10.1],
        [-1.0, -1.0, 14.0, 1.0, 1.0, 16.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    ];
    for (i, b) in boxes.iter().enumerate() {
        for (j, &x) in b.iter().enumerate() {
            w[4 + 6 * i + j] = f(x);
        }
    }
    // Triangle A, type 0: (V0 V1 V2); the triangle id's bits 0-3 pick barycentrics I = the
    // second vertex's weight, J = the third's (9, as GPURT writes them).
    let a = [[-1.0f32, -1.0, 5.0], [1.0, -1.0, 5.0], [0.0, 1.0, 5.0]];
    for (k, x) in a.iter().flatten().enumerate() {
        w[32 + k] = f(*x);
    }
    w[32 + 15] = 9;
    // Triangle B, type 1: (V1 V3 V2); its id's bits 8-11 pick the same.
    for (v, p) in [(1, [2.0f32, -1.0, 10.0]), (3, [4.0, -1.0, 10.0]), (2, [3.0, 1.0, 10.0])] {
        for k in 0..3 {
            w[48 + 3 * v + k] = f(p[k]);
        }
    }
    w[48 + 15] = 9 << 8;
    // The box16 node: children, then per box (minx|miny, minz|maxx, maxy|maxz) as f16.
    w[64..68].copy_from_slice(&[TRI_A, INVALID, INVALID, INVALID]);
    let pair = |lo: f32, hi: f32| h(lo) | h(hi) << 16;
    w[68..71].copy_from_slice(&[pair(-1.0, -1.0), pair(4.875, 1.0), pair(1.0, 5.125)]);
    for i in 1..4 {
        // Empty: min 1 above max 0.
        w[68 + 3 * i..71 + 3 * i].copy_from_slice(&[pair(1.0, 1.0), pair(1.0, 0.0), pair(0.0, 0.0)]);
    }
    w
}

/// What a lane's two results must be.
#[derive(Debug, Clone, Copy)]
enum Second {
    /// The node test of a pointer made from an invalid child: four invalid dwords.
    Invalid,
    /// A box node's sorted children.
    Children([u32; 4]),
    /// A triangle hit at `t` with barycentrics I and J (ratios to the denominator).
    Hit(f32, f32, f32),
}

/// A ray: origin, direction, extent, the root's sorted children, the first child's result.
type Ray = ([f32; 3], [f32; 3], f32, [u32; 4], Second);

/// The rays.
fn rays() -> Vec<Ray> {
    let inf = f32::INFINITY;
    vec![
        // Up the axis: triangle A's box (4.9), then the box16 node's (14).
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], inf, [TRI_A, BOX16, INVALID, INVALID], Second::Hit(5.0, 0.25, 0.5)),
        // Up x = 3: triangle B's box only.
        ([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], inf, [TRI_B, INVALID, INVALID, INVALID], Second::Hit(10.0, 0.25, 0.5)),
        // Down from the origin: every box is behind.
        ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], inf, [INVALID; 4], Second::Invalid),
        // Down from z = 20: the box16 node's box (t 4), then triangle A's (14.9); the box16
        // node's own box around triangle A is hit.
        ([0.0, 0.0, 20.0], [0.0, 0.0, -1.0], inf, [BOX16, TRI_A, INVALID, INVALID], Second::Children([TRI_A, INVALID, INVALID, INVALID])),
        // Up the axis, but the ray ends at 3, before every box.
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 3.0, [INVALID; 4], Second::Invalid),
        // A slanted ray (direction not of unit length) meeting triangle A at (0, 0, 5).
        ([0.5, 0.0, 0.0], [-0.1, 0.0, 1.0], inf, [TRI_A, BOX16, INVALID, INVALID], Second::Hit(5.0, 0.25, 0.5)),
    ]
}

/// Installs the ray inputs and returns the BVH's title address.
fn prepare_walk(fx: &Fixture) -> u64 {
    let rays = rays();
    let mut data = vec![0u32; 32 * 16];
    for n in 0..32 {
        let (o, d, extent, ..) = rays[n % rays.len()];
        let r = &mut data[16 * n..16 * n + 10];
        r[0] = f(extent);
        for k in 0..3 {
            r[1 + k] = f(o[k]);
            r[4 + k] = f(d[k]);
            r[7 + k] = f(1.0 / d[k]);
        }
    }
    fx.put(RAYS, &data);
    fx.put(BVH, &structure());
    let base = VA_A + (BVH - RAYS) as u64;
    assert_eq!((base >> 8 << 5) >> 32, 2, "the node pointers' high dword is used");
    base
}

/// Walks the rays on the GPU and returns each node test's result.
fn walk(no_hit: bool) -> Option<Vec<[u32; 8]>> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut t = title()?;
    let fx = Fixture::new(&t);
    let options = baremetal_shader::emit::Options {
        bvh_no_hit: no_hit,
        shadow_occlusion: true,
        ..shaders::options()
    };
    let cs = translate_wave(WALK, 6, 0, 32, false, options);
    assert!(cs.memory, "the program reads title memory");
    let base = prepare_walk(&fx);
    let [a, b] = halves(VA_A);
    let [c, d] = halves(base);
    let [e, g] = halves(VA_A + (OUT - RAYS) as u64);
    dispatch(&mut t, &cs, &[a, b, c, d, e, g], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert_eq!(fx.get(OUT + 32 * 32, 4), [CANARY; 4], "nothing written past the results");
    let out = fx.get(OUT, 32 * 8);
    Some((0..32).map(|n| std::array::from_fn(|k| out[8 * n + k])).collect())
}

/// Whether lane `n`'s results are what the structure gives its ray; why not otherwise.
fn check(n: usize, got: &[u32; 8]) -> Result<(), String> {
    let rays = rays();
    let (o, d, extent, children, second) = rays[n % rays.len()];
    let say = |what: &str| format!("lane {n} (ray {o:?} {d:?} to {extent}): {what}, got {got:08x?}");
    if got[..4] != children {
        return Err(say(&format!("the root's children should be {children:08x?}")));
    }
    match second {
        Second::Invalid if got[4..] != [INVALID; 4] => Err(say("the second test should be invalid")),
        Second::Children(c) if got[4..] != c => Err(say(&format!("the box16 node's children should be {c:08x?}"))),
        Second::Hit(t, i, j) => {
            let [num, den, bi, bj] = [got[4], got[5], got[6], got[7]].map(f32::from_bits);
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs().max(1.0);
            if den == 0.0 || !close(num / den, t) || !close(bi / den, i) || !close(bj / den, j) {
                Err(say(&format!("a hit at t {t}, barycentrics {i} {j}")))
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
}

/// The probe tracers' node tests find the hits a tiny structure in title memory holds, through a
/// pointer above 32 bits and a descriptor made in code with base 0.
#[test]
fn node_tests_find_the_hits_of_a_structure_in_title_memory_on_the_gpu() {
    let Some(lanes) = walk(false) else { return };
    let wrong: Vec<String> = lanes.iter().enumerate().filter_map(|(n, l)| check(n, l).err()).collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// With the builder off (`Options::bvh_no_hit`, the default) the same rays find nothing: every
/// root test enters no child, and the probes' rays all miss.
#[test]
fn with_no_hit_the_probe_rays_find_nothing_on_the_gpu() {
    let Some(lanes) = walk(true) else { return };
    for (n, l) in lanes.iter().enumerate() {
        assert_eq!(l, &[INVALID; 8], "lane {n}");
        let rays = rays();
        if rays[n % rays.len()].3 != [INVALID; 4] {
            assert!(check(n, l).is_err(), "lane {n} must miss its hit");
        }
    }
}

#[test]
fn shadow_rays_publish_occlusion_with_the_builder_off() {
    use baremetal_backend::resources::HeapKind;

    let Some(mut t) = title() else { return };
    let fx = Fixture::new(&t);
    let base = prepare_walk(&fx);

    // Walk the same two nodes as the geometry fixture. Publish a packed
    // visibility record only when the triangle is inside the ray extent.
    let mut code = WALK[..WALK.len() - 6].to_vec();
    code.extend([
        0x7C22_0516, // v_cmpx_lt_f32 v22, v2 (distance < extent)
        0xBF88_000D, // s_cbranch_execz END
        0xBE9C_0304, // s_mov_b32 s28, s4
        0xBE9D_0380, // s_mov_b32 s29, 0
        0xF408_070E, 0xFA00_0000, // s_load_dwordx4 s[28:31], s[28:29], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD772_0016, 0x03FD_0100, 0x8000, // v_or3_b32 v22, v0, 0, 0x8000
        0x7E2E_0316, // v_mov_b32 v23, v22
        0x7E30_0316, // v_mov_b32 v24, v22
        0x7E32_0316, // v_mov_b32 v25, v22
        0xE01C_2000, 0x8007_1600, // buffer_store_format_xyzw v[22:25], v0, s[28:31], 0 idxen
        0xBF81_0000, // END: s_endpgm
    ]);
    let mut root = [0u8; 32];
    root[0] = 0x41;
    root[4..6].copy_from_slice(&[2, 0]); // root constants
    root[16] = 1;
    root[20] = 4;
    let mut table = root;
    table[4..6].copy_from_slice(&[3, 3]); // table UAV
    table[20..23].copy_from_slice(&[4, 4, 1]);
    let container = crate::pipeline::test_compute_container_of(&code, &[root, table], 5, 32, false);

    let slots = [0u32; 8 * 8];
    let start = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1; // buffer
    let mut view = [0u32; 16];
    (view[0], view[1], view[4]) = (3, 1, 32); // R32G32B32A32_UINT
    [view[10], view[11]] = halves(VA_A + (OUT - RAYS) as u64);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());
    let [a, b] = halves(VA_A);
    let [c, d] = halves(base);

    for shadow_occlusion in [false, true] {
        fx.put(OUT, &[CANARY; 128]);
        let cs = baremetal_shader::emit::translate_with(
            &container,
            baremetal_shader::emit::Options {
                bvh_no_hit: true,
                shadow_occlusion,
                ..shaders::options()
            },
        ).unwrap();
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "visibility") else {
            panic!("{:?}", t.shaders);
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_constants(0, &[a, b, c, d]);
        list.set_compute_root_table(1, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        for (lane, entry) in fx.get(OUT, 128).chunks_exact(4).enumerate() {
            let expected = if shadow_occlusion { 0x8000 | lane as u32 } else { CANARY };
            assert_eq!(entry, [expected; 4], "lane {lane}, fallback {shadow_occlusion}");
        }
    }
}

/// The ray-tracing structure builder's compute pipelines (`crate::pipeline::is_builder`) are made
/// even once the frame has spent its budget for new pipelines, where another pipeline whose shader
/// is not translated yet is put off (its dispatches dropped); the same for dispatches of thread
/// counts. Once one of the builder's pipelines is not made, all of its dispatches are held back.
/// Without the fix the builder's pipelines are put off like the ordinary one.
#[test]
fn the_bvh_builders_pipelines_are_made_past_the_frames_budget_or_held_back_together() {
    use crate::native::glue::{self, with_title};
    use crate::pipeline::{is_builder, test_compute, test_compute_container};
    if title().is_none() || with_title(|_| ()).is_none() {
        return;
    }
    // A root constant buffer past the 2 hardware user SGPRs, at user data 16: the layout the
    // builder's programs have (`NativeProgram::is_spilled`).
    let mut spilled = [0u8; 32];
    spilled[0] = 0x41;
    spilled[4..6].copy_from_slice(&[2, 0]);
    spilled[16] = 2;
    spilled[20..23].copy_from_slice(&[2, 16, 0]);
    // `v_mov_b32 v1, <n>; s_endpgm`: a program of its own for each n.
    let code = |n: u32, records: &[[u8; 32]]| test_compute_container(&[0x7E02_02FF, 0x5EED_0000 | n, 0xBF81_0000], records, 5);
    let (a, b, c) = (code(1, &[spilled]), code(2, &[spilled]), code(3, &[]));
    // An instruction the decoder does not know: the translation is refused.
    let refused = test_compute_container(&[0xBFFF_0000, 0xBF81_0000], &[spilled], 5);
    let (groups, threads, ordinary, broken) = (test_compute(&a), test_compute(&b), test_compute(&c), test_compute(&refused));
    assert!(is_builder(groups) && is_builder(threads) && is_builder(broken));
    assert!(!is_builder(ordinary), "no spilled root parameters");

    with_title(|t| {
        // The frame's budget spent, under the title's lock (every test reads it under it).
        glue::spend_frame_budget();
        assert!(matches!(glue::test_compute_pipe(t, ordinary, false), Pipe::Refused(_)), "an ordinary pipeline is put off");
        assert!(matches!(glue::test_compute_pipe(t, groups, false), Pipe::Compute(_)), "made at once: {:?}", t.shaders);
        assert!(matches!(glue::test_compute_pipe(t, threads, true), Pipe::Compute(_)), "by thread counts too: {:?}", t.shaders);
        assert!(!glue::test_builder_held(false));
        // One that is not made holds every dispatch of the builder back.
        assert!(matches!(glue::test_compute_pipe(t, broken, false), Pipe::Refused(_)));
        assert!(glue::test_builder_held(true), "held back once one is not made");
        glue::test_whole_frame_budget();
    });
    drop((a, b, c, refused));
}

/// Per lane n: the ray at `s[0:1] + 64n` (extent, origin, direction, inverse direction, node
/// pointer) tested against its node; the result stored to `s[2:3] + 16n`.
const NODE: &[u32] = &[
    0x3402_0086, // v_lshlrev_b32_e32 v1, 6, v0
    0xDC38_8000, 0x0200_0001, // global_load_dwordx4 v[2:5], v1, s[0:1]
    0xDC38_8010, 0x0600_0001, // global_load_dwordx4 v[6:9], v1, s[0:1] offset:16
    0xDC38_8020, 0x0A00_0001, // global_load_dwordx4 v[10:13], v1, s[0:1] offset:32
    0xBE88_0380, // s_mov_b32 s8, 0
    0xBE89_0B81, // s_brev_b32 s9, 1
    0xBE8A_03C1, // s_mov_b32 s10, -1
    0xBE8B_03FF, 0x8900_03FF, // s_mov_b32 s11, 0x890003ff
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    // image_bvh64_intersect_ray v[16:19], [v12, v13, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11], s[8:11]
    0xF19C_9F07, 0x0002_100C, 0x0403_020D, 0x0807_0605, 0x000B_0A09,
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x3434_0084, // v_lshlrev_b32_e32 v26, 4, v0
    0xDC78_8000, 0x0002_101A, // global_store_dwordx4 v26, v[16:19], s[2:3]
    0xBF81_0000, // s_endpgm
];

/// Random nodes and rays, dense in edge cases: every coordinate is a small multiple of 1/2, so
/// planes run through origins, directions have zeros and triangles have no area often enough, and
/// one in 32 is a NaN, an infinity, a negative zero or a huge number.
struct Random(u32);

impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(0x915F_77F5).wrapping_add(0x3C6E_F35F);
        (self.0 >> 12) % n
    }

    fn grid(&mut self) -> f32 {
        self.below(17) as f32 / 2.0 - 4.0
    }

    fn value(&mut self) -> f32 {
        match self.below(160) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 3e38,
            _ => self.grid(),
        }
    }

    /// A ray's ten dwords and a node of type `ty` around a point on it.
    fn case(&mut self, ty: u32) -> ([u32; 10], [u32; 28]) {
        let origin: [f32; 3] = std::array::from_fn(|_| self.value());
        let on: [f32; 3] = std::array::from_fn(|_| self.grid());
        let dir: [f32; 3] = std::array::from_fn(|k| match self.below(5) {
            0 => [0.0, -0.0][self.below(2) as usize],
            _ => on[k] - origin[k],
        });
        let extent = [f32::INFINITY, 1.0, 40.0, self.value()][self.below(4) as usize];
        let mut ray = [f(extent); 10];
        for k in 0..3 {
            (ray[1 + k], ray[4 + k], ray[7 + k]) = (f(origin[k]), f(dir[k]), f(1.0 / dir[k]));
        }
        let mut w: [u32; 28] = std::array::from_fn(|_| self.below(1 << 20) << 12 | self.below(1 << 12));
        if ty < 4 {
            let mut v: [[f32; 3]; 5] = std::array::from_fn(|_| std::array::from_fn(|_| self.value()));
            if self.below(4) > 0 {
                // The tested triangle's centroid on the ray.
                let [p, q, r] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][ty as usize];
                v[r] = std::array::from_fn(|k| 3.0 * on[k] - v[p][k] - v[q][k]);
            }
            v.iter().flatten().zip(&mut w).for_each(|(x, w)| *w = f(*x));
            return (ray, w);
        }
        for i in 0..4 {
            // An empty slot is a box of min above max, one of NaNs, or an invalid child.
            let slot = self.below(12);
            let b: [f32; 6] = std::array::from_fn(|j| match slot {
                0 => [1.0, -1.0][j / 3],
                1 => f32::NAN,
                2 => self.value(),
                _ => on[j % 3] + [-1.0, 1.0][j / 3] * self.below(5) as f32 / 2.0,
            });
            if slot == 3 {
                w[i] = INVALID;
            }
            for (j, x) in b.into_iter().enumerate() {
                if ty == 5 {
                    w[4 + 6 * i + j] = f(x);
                } else {
                    let (at, shift) = (4 + 3 * i + j / 2, 16 * (j % 2));
                    w[at] = w[at] & !(0xFFFF << shift) | to_half(x) << shift;
                }
            }
        }
        (ray, w)
    }
}

/// f16 bits of a multiple of 1/2 below 32, an infinity or a NaN; another number is infinite.
fn to_half(x: f32) -> u32 {
    let (bits, sign) = (x.to_bits(), x.to_bits() >> 16 & 0x8000);
    sign | match x.abs() {
        0.0 => 0,
        a if a.is_nan() => 0x7E00,
        a if a >= 32.0 => 0x7C00,
        _ => ((bits >> 23 & 0xFF) - 112) << 10 | bits >> 13 & 0x3FF,
    }
}

/// The node tests of `BAREMETAL_BVH_BRANCH` 1 and 2 give the dwords of the tests they replace, bit
/// for bit, for every node type, and for a box32 node whose tail is on the next 64 KiB page, which
/// other memory backs than the page after its head's.
#[test]
fn node_tests_by_kind_equal_the_tests_of_both_kinds_on_the_gpu() {
    const LANES: usize = 512;
    const NODES_VA: u64 = 0x13_0000_0000;
    const PAGE: usize = 0x1_0000;
    let Some(mut t) = title() else { return };
    let fx = Fixture::new(&t);
    // Two pages of nodes, in the pool in the other order.
    let pages = [0xD_0000, 0xB_0000];
    for (n, at) in pages.into_iter().enumerate() {
        fx.show(&t, NODES_VA + (n * PAGE) as u64, PAGE, at);
    }
    let modes = [0, 1, 2].map(|bvh_branch| {
        let options = baremetal_shader::emit::Options { bvh_no_hit: false, bvh_branch, ..shaders::options() };
        translate_wave(NODE, 4, 0, LANES as u32, false, options)
    });
    assert!(modes[0].dxil != modes[1].dxil);
    let mut random = Random(7);
    let (mut boxes, mut triangles, mut across) = (0, 0, 0);
    for batch in 0..64 {
        let (mut rays, mut nodes) = (vec![0u32; 16 * LANES], vec![0u32; 2 * PAGE / 4]);
        for n in 0..LANES {
            // The last lane's node starts 64 bytes before the page's end: a box32 one.
            let ty = if n == LANES - 1 { 5 } else { [0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 7][random.below(11) as usize] };
            let (ray, node) = random.case(ty);
            let at = 64 + 128 * n;
            rays[16 * n..16 * n + 10].copy_from_slice(&ray);
            rays[16 * n + 10..16 * n + 12].copy_from_slice(&halves((NODES_VA + at as u64) >> 3 | u64::from(ty)));
            nodes[at / 4..at / 4 + 28].copy_from_slice(&node);
        }
        fx.put(RAYS, &rays);
        for (n, at) in pages.into_iter().enumerate() {
            fx.put(at, &nodes[n * PAGE / 4..(n + 1) * PAGE / 4]);
        }
        let [a, b] = halves(VA_A);
        let [c, d] = halves(VA_A + (OUT - RAYS) as u64);
        let [today, by_kind, shared] = [&modes[0], &modes[1], &modes[2]].map(|cs| {
            fx.put(OUT, &[CANARY; 4 * LANES]);
            dispatch(&mut t, cs, &[a, b, c, d], false);
            fx.get(OUT, 4 * LANES)
        });
        for n in 0..LANES {
            let (at, ty) = (4 * n..4 * n + 4, rays[16 * n + 10] & 7);
            let want = &today[at.clone()];
            for (mode, got) in [(1, &by_kind), (2, &shared)] {
                assert_eq!(want, &got[at.clone()], "mode {mode}, batch {batch}, lane {n}, type {ty}: ray {:08x?}, node {:08x?}", &rays[16 * n..16 * n + 10], &nodes[16 + 32 * n..44 + 32 * n]);
            }
            match ty {
                0..=3 => triangles += usize::from(want[0] != f(f32::INFINITY)),
                4 | 5 => boxes += want.iter().filter(|&&c| c != INVALID).count(),
                _ => assert_eq!(want, [INVALID; 4]),
            }
            across += usize::from(n == LANES - 1 && want[0] != INVALID);
        }
    }
    assert!(boxes > 5_000 && triangles > 1_000 && across > 16, "{boxes} boxes, {triangles} triangles, {across} across a page");
}

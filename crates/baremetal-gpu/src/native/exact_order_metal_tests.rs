//! `BAREMETAL_EXACT_ORDER` on Metal: waves that share memory keep their order while others run
//! beside them. Each copies one resource to another; some first spin for about a tenth of a
//! millisecond, so whatever does not wait for them comes before them. Programs of our own; skipped
//! without the Metal Shader Converter.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::command_verify::PrepMode;
use crate::native::host::exact_order::{FORCED, LEFT};
use crate::native::list::{ComputePso, NativeHeap, NativeList};
use crate::native::shaders;
use crate::native::title::{Pipe, Title};
use baremetal_backend::backend::BarrierBefore;
use baremetal_backend::resources::*;
use baremetal_core::switches::{COMPUTE_BARRIER_AFTER, Switch};
use baremetal_metal::metal::Metal;
use std::rc::Rc;

#[path = "exact_fences_metal_tests.rs"]
mod exact_fences_metal_tests;

/// Spins for the rounds in s0, an even number, and leaves 0 in v6, which only spinning tells.
const SPIN: [u32; 12] = [
    0xBE8C_0300, // s_mov_b32 s12, s0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E0E_02FF,
    0x0019_660D, // v_mov_b32 v7, 1664525
    // AGAIN:
    0xD569_0006,
    0x0002_0F06, // v_mul_lo_u32 v6, v6, v7
    0x4A0C_0CFF,
    0x3C6E_F35F, // v_add_nc_u32 v6, 1013904223, v6
    0x808C_810C, // s_sub_u32 s12, s12, 1
    0xBF07_800C, // s_cmp_lg_u32 s12, 0
    0xBF85_FFF9, // s_cbranch_scc1 AGAIN
    0x360C_0C81, // v_and_b32 v6, 1, v6
];

/// Copies a word a thread from the buffer in the table at s4 to the one in the table at s6.
const BUFFER: [u32; 16] = [
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBE8E_0306, // s_mov_b32 s14, s6
    0xBE8F_0380, // s_mov_b32 s15, 0
    0xF408_0405,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[10:11], 0x0
    0xF408_0507,
    0xFA00_0000, // s_load_dwordx4 s[20:23], s[14:15], 0x0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x4A02_0D01, // v_add_nc_u32 v1, v1, v6
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE030_1000,
    0x8004_0201, // buffer_load_dword v2, v1, s[16:19], 0 offen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_1000,
    0x8005_0201, // buffer_store_dword v2, v1, s[20:23], 0 offen
];

/// Copies texel (0, 0) of the image in the table at s4 to the one in the table at s6.
const IMAGE: [u32; 16] = [
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBE8E_0306, // s_mov_b32 s14, s6
    0xBE8F_0380, // s_mov_b32 s15, 0
    0xF40C_0405,
    0xFA00_0000, // s_load_dwordx8 s[16:23], s[10:11], 0x0
    0xF40C_0607,
    0xFA00_0000, // s_load_dwordx8 s[24:31], s[14:15], 0x0
    0x7E00_0306, // v_mov_b32 v0, v6
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08,
    0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF020_1F08,
    0x0006_0200, // image_store v[2:5], v[0:1], s[24:31] dmask:0xf dim:2D unorm
];

/// The resources, each with a value of its own at first.
const A: usize = 0;
const B: usize = 1;
const C: usize = 2;
const X: usize = 3;
const Y: usize = 4;
const Z: usize = 5;
const V: usize = 6;
const U: usize = 7;
const N: usize = 8;

/// The translator ends a loop after 16,384 rounds.
const LONG: u32 = 16_000;
/// The waves: what each writes, what it reads, and how long it spins first.
const WAVES: [(usize, usize, u32); 7] = [
    (X, A, LONG),
    (Y, B, 2),
    (Z, X, 2), // reads what the first wrote
    (V, A, LONG),
    (A, B, 2), // writes what the first and the fourth have read
    (U, C, LONG),
    (U, B, 2), // writes over the one before
];
/// Whose first value each holds at the end.
const AFTER: [usize; N] = [B, B, C, A, B, A, A, B];
/// All that must wait can do so at one barrier.
const LEFT_OUT: usize = WAVES.len() - 1 - 1;

const TEXTURES: usize = N;
const STORED: usize = 2 * N;
const KEY: usize = 0xE0AC_0000;
/// Title memory of buffer `i`: this far apart, at `VA_A` (pool offset 0x2_0000).
const APART: usize = 0x1000;
const LANES: usize = 32;

struct Scene {
    t: Title<Metal>,
    pool: Fixture,
    textures: Vec<Rc<<Metal as ResourceBackend>::Texture>>,
    heap: Rc<NativeHeap<Metal>>,
    _slots: Vec<u32>,
    /// For buffers, for textures.
    programs: [Rc<ComputePso<Metal>>; 2],
}

impl Scene {
    fn new() -> Option<Self> {
        let mut t = title()?;
        let pool = Fixture::new(&t);
        let slots = vec![0u32; 8 * 3 * N];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 3 * N).unwrap();
        let mut textures = Vec::new();
        for i in 0..N {
            let at = |entry: usize| start + 32 * (entry + i) as u64;
            let mut buffer = [0u32; 14];
            buffer[0] = 1;
            let mut view = [0u32; 16];
            (view[1], view[4], view[8]) = (1, LANES as u32, 1);
            [view[10], view[11]] = halves(VA_A + (APART * i) as u64);
            crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &view, at(0));

            let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
            desc.unordered_access = true;
            desc.render_target = true;
            let made = t.host.texture(&desc).unwrap();
            let key = (KEY + i) as crate::object::This;
            t.host.register_texture(KEY + i, &made);
            textures.push(made);
            let null = std::ptr::null_mut();
            let shown = [28, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // R8G8B8A8_UNORM, TEXTURE2D, one mip
            crate::descriptor::create_srv(null, key, &shown, at(TEXTURES));
            let stored = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
            crate::descriptor::create_uav(null, key, null, &stored, at(STORED));
            for entry in [0, TEXTURES, STORED] {
                assert!(t.host.mirror(at(entry)).unwrap());
            }
        }
        let programs =
            [("buffers", &BUFFER, 4), ("textures", &IMAGE, 8)].map(|(name, copy, size)| {
                // What the program takes: a resource type, how, its descriptor's dwords, where in the
                // user data, and the root slot.
                let record = |kind: u8, root: u8, dwords: u8, sgpr: u8, slot: u8| {
                    let mut r = [0u8; 32];
                    (r[0], r[16]) = (0x41, 1);
                    r[4..6].copy_from_slice(&[kind, root]);
                    r[20..23].copy_from_slice(&[dwords, sgpr, slot]);
                    r[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
                    r
                };
                let records = [
                    record(2, 0, 4, 0, 0),
                    record(0, 3, size, 4, 1),
                    record(3, 3, size, 6, 2),
                ];
                let end = [0xBF81_0000]; // s_endpgm
                let code = [&SPIN[..], &copy[..], &end].concat();
                let container = crate::pipeline::test_compute_container(&code, &records, 8);
                let Pipe::Compute(pso) =
                    t.compute_pipe(&shaders::translate(&container).unwrap(), name)
                else {
                    panic!("{:?}", t.shaders)
                };
                pso
            });
        Some(Scene {
            t,
            pool,
            textures,
            heap,
            _slots: slots,
            programs,
        })
    }

    /// The first value of resource `i`: a buffer's words, a texture's texels.
    fn first(i: usize, textures: bool) -> Vec<u32> {
        let own = 0xFF00_0000 | 0x11 * (i as u32 + 1);
        match textures {
            true => vec![own; 16],
            false => (0..LANES as u32).map(|lane| own + (lane << 8)).collect(),
        }
    }

    /// Gives each resource its first value. The list that is to use them.
    fn start(&self, textures: bool) -> NativeList<Metal> {
        let b = &self.t.host.backend;
        for i in 0..N {
            let first = Self::first(i, textures);
            let bytes: Vec<u8> = first.iter().flat_map(|w| w.to_le_bytes()).collect();
            match textures {
                true => b.upload_texture(&self.textures[i], 0, 0, &bytes, 16, 0),
                false => self.pool.put(0x2_0000 + APART * i, &first),
            }
        }
        let mut l = NativeList::default();
        l.set_heaps(Some(&self.heap), None);
        l.set_compute_pipeline(&self.programs[usize::from(textures)]);
        l
    }

    /// A job that spins for `rounds`, then copies `from` to `to`. It has groups enough for every core
    /// of the GPU: a write that is still in the cache of another core would hide a missing wait.
    fn job(
        &self,
        l: &mut NativeList<Metal>,
        textures: bool,
        (to, from, rounds): (usize, usize, u32),
    ) {
        let (read, write) = if textures { (TEXTURES, STORED) } else { (0, 0) };
        l.set_compute_root_constants(0, &[rounds, 0, 0, 0]);
        l.set_compute_root_table(1, &self.heap, read + from);
        l.set_compute_root_table(2, &self.heap, write + to);
        l.dispatch(64, 1, 1).unwrap();
    }

    /// What each resource holds after the waves, with the title's barriers between them or without.
    fn after(&self, mode: PrepMode, textures: bool, barriers: bool) -> Vec<Vec<u32>> {
        let mut l = self.start(textures);
        for wave in WAVES {
            self.job(&mut l, textures, wave);
            if barriers {
                l.barrier_of(BarrierBefore::Title);
            }
        }
        FORCED.set(Some(mode));
        let after = self.run(&l, textures);
        FORCED.set(None);
        after
    }

    /// What each resource holds after the list.
    fn run(&self, l: &NativeList<Metal>, textures: bool) -> Vec<Vec<u32>> {
        super::run(&self.t.host, &[l]);
        let b = &self.t.host.backend;
        let shaders = &self.t.shaders;
        assert_eq!(shaders.refusals(), 0, "{:?}", shaders.refused);
        (0..N)
            .map(|i| match textures {
                true => {
                    let mut texels = vec![0u8; 64];
                    b.read_texture(&self.textures[i], 0, 0, &mut texels, 16, 0);
                    let texels = texels
                        .chunks(4)
                        .map(|t| u32::from_le_bytes(t.try_into().unwrap()));
                    // The waves write the first texel only.
                    texels.take(1).collect()
                }
                false => self.pool.get(0x2_0000 + APART * i, LANES),
            })
            .collect()
    }
}

/// Whether this process has these `switches` at 1, as a game run does; if not, the `test` has run
/// in one that has. Without `COMPUTE_BARRIER_AFTER` the backend adds a wait where one is missing.
fn runs_here(test: &str, switches: &[&Switch]) -> bool {
    if switches.iter().all(|s| s.is_set()) {
        return true;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "--include-ignored", "--nocapture"])
        .arg(format!("native::tests::exact_order_metal_tests::{test}"))
        .envs(switches.iter().map(|s| (s.name, "1")))
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && said.contains("1 passed"),
        "{said}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    false
}

#[test]
fn waves_that_share_memory_wait_while_others_run_beside_them() {
    if !runs_here(
        "waves_that_share_memory_wait_while_others_run_beside_them",
        &[&COMPUTE_BARRIER_AFTER],
    ) {
        return;
    }
    let Some(s) = Scene::new() else { return };
    for textures in [false, true] {
        let take = if textures { 1 } else { LANES };
        let want = AFTER.map(|i| Scene::first(i, textures)[..take].to_vec());
        assert_eq!(
            s.after(PrepMode::Off, textures, true),
            want,
            "one after the other"
        );
        assert_eq!(
            s.after(PrepMode::Verify, textures, true),
            want,
            "with `verify`"
        );
        for round in 0..20 {
            assert_eq!(
                s.after(PrepMode::On, textures, true),
                want,
                "round {round}, textures: {textures}"
            );
            assert_eq!(LEFT.get(), LEFT_OUT);
        }
    }
}

/// Runs a race until each of its `cases` has come too early once, at most 200 times, and says which
/// never did: for those a test of the order proves nothing.
fn too_early<const C: usize>(kind: &str, cases: [&str; C], race: impl Fn() -> [bool; C]) {
    let (mut early, mut rounds) = ([false; C], 0);
    while early.contains(&false) && rounds < 200 {
        rounds += 1;
        for (early, now) in early.iter_mut().zip(race()) {
            *early |= now;
        }
    }
    for (case, early) in cases.iter().zip(early) {
        match early {
            true => println!("{kind}: {case}: too early without a wait"),
            false => println!("{kind}: {case}: NEVER too early, nothing proved for it"),
        }
    }
    println!("{kind}: {rounds} rounds");
    assert!(early.contains(&true));
}

/// The test above can fail: with no barrier at all, those that must wait come too early.
#[test]
#[ignore = "a race: checks that the test of the order can fail"]
fn waves_without_a_barrier_find_the_wrong_values() {
    if !runs_here(
        "waves_without_a_barrier_find_the_wrong_values",
        &[&COMPUTE_BARRIER_AFTER],
    ) {
        return;
    }
    let Some(s) = Scene::new() else { return };
    let cases = [
        "a read behind a write",
        "a write behind a read",
        "a write behind a write",
    ];
    for (kind, textures) in [("buffers", false), ("textures", true)] {
        too_early(kind, cases, || {
            let got = s.after(PrepMode::Off, textures, false);
            [Z, V, U].map(|i| got[i][0] != Scene::first(AFTER[i], textures)[0])
        });
    }
}

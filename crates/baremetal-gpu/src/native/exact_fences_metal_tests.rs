//! `BAREMETAL_EXACT_FENCES` on Metal: passes that share memory keep their order while others run
//! beside them. Some passes take about a tenth of a millisecond, so whatever does not wait for
//! them comes before them.

use super::super::addr_tests::SCREEN_TRIANGLE;
use super::*;
use crate::native::host::exact_fences::{FORCED, LEFT};
use crate::native::list::Binding;
use crate::native::state::Graphics;
use baremetal_core::switches::{EXACT_FENCES, METAL_RESIDENCY_SETS};
use baremetal_shader::native::HwStage;

#[derive(Clone, Copy)]
enum Kind {
    /// A compute job that spins for this long.
    Job(u32),
    Copy,
    /// Paints a texture the colour of the one it "reads"; for buffers a copy.
    Clear,
    /// The same with a draw that takes long; for buffers a job that does.
    Draw,
}
use Kind::*;

/// The passes: what each writes, what it reads, and what it is.
const PASSES: [(usize, usize, Kind); 8] = [
    (X, A, Job(LONG)),
    (Y, C, Copy),
    (Z, X, Job(2)), // reads what the first wrote
    (A, B, Clear),  // writes what the first has read
    (V, C, Draw),
    (U, V, Copy),   // reads what the one before wrote
    (V, B, Job(2)), // writes what the one before has read
    (Y, A, Copy),   // reads what the fourth wrote, and writes over the second
];
/// Whose first value each holds at the end.
const AFTER: [usize; N] = [B, B, C, A, B, A, B, C];
/// All but the sixth and the seventh can start before the one ahead of them has ended.
const LEFT_OUT: usize = 5;

type Pipeline = (
    Rc<<Metal as GraphicsBackend>::RenderPipeline>,
    Option<Rc<Binding>>,
);

/// Draws C's first texel over a whole target after a long loop in every pixel.
fn long_draw(s: &mut Scene) -> Pipeline {
    let paint = [
        0x7E02_0D06, // v_cvt_f32_u32 v1, v6
        0x0602_02FF,
        0x3E4C_CCCD, // v_add_f32 v1, 0.2, v1
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0x7E06_0280, // v_mov_b32 v3, 0
        0xF800_180F,
        0x0203_0301, // exp mrt0 v1, v3, v3, v2 done vm
        0xBF81_0000, // s_endpgm
    ];
    let rounds = [0xBE8C_03FF, LONG]; // s_mov_b32 s12, LONG
    let pixel = [&rounds, &SPIN[1..], &paint].concat();
    let translate = |stage, words: &[u32]| {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let container = baremetal_shader::emit::graphics::container(stage, &bytes, &[0; 0x10]);
        shaders::translate(&container.unwrap()).unwrap()
    };
    let vs = translate(HwStage::Vs, &SCREEN_TRIANGLE);
    let ps = translate(HwStage::Ps, &pixel);
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    match s.t.render_pipe(&vs, Some(&ps), &state, "a long draw") {
        Pipe::Render(pso, binding) => (pso, binding),
        _ => panic!("{:?}", s.t.shaders),
    }
}

/// The list of the passes, with the title's barriers between them.
fn list(s: &Scene, draw: &Pipeline, textures: bool) -> NativeList<Metal> {
    let mut l = s.start(textures);
    for (to, from, kind) in PASSES {
        match (kind, textures) {
            (Job(rounds), _) => s.job(&mut l, textures, (to, from, rounds)),
            (Draw, false) => s.job(&mut l, textures, (to, from, LONG)),
            (Draw, true) => {
                l.set_render_targets(std::slice::from_ref(&s.textures[to]), None);
                l.set_graphics_pipeline(&draw.0, Topology::Triangles);
                l.set_graphics_binding(draw.1.clone());
                l.draw_instanced(3, 1, 0, 0).unwrap();
            }
            (Clear, true) => {
                let color = Scene::first(from, true)[0].to_le_bytes();
                l.clear_render_target(&s.textures[to], color.map(|c| f32::from(c) / 255.0));
            }
            (Copy, true) => {
                let (from, to) = (&s.textures[from], &s.textures[to]);
                l.copy_texture_region(from, 0, 0, [0; 3], [4, 4, 1], to, 0, 0, [0; 3]);
            }
            (Copy | Clear, false) => {
                let at = |i: usize| VA_A + (APART * i) as u64;
                l.copy_buffer_region(at(to), at(from), 4 * LANES);
            }
        }
        l.barrier_of(BarrierBefore::Title);
    }
    l
}

/// Metal must not see to the order itself, as in a game run: it does for the title's memory unless
/// that is in a residency set of the queue.
const SWITCHES: [&Switch; 3] = [&COMPUTE_BARRIER_AFTER, &EXACT_FENCES, &METAL_RESIDENCY_SETS];

#[test]
fn passes_that_share_memory_wait_while_others_run_beside_them() {
    let test =
        "exact_fences_metal_tests::passes_that_share_memory_wait_while_others_run_beside_them";
    if !runs_here(test, &SWITCHES) {
        return;
    }
    let Some(mut s) = Scene::new() else { return };
    let draw = long_draw(&mut s);
    for textures in [false, true] {
        let take = if textures { 1 } else { LANES };
        let want = AFTER.map(|i| Scene::first(i, textures)[..take].to_vec());
        for round in 0..22 {
            let mode = match round {
                0 => PrepMode::Off,
                1 => PrepMode::Verify,
                _ => PrepMode::On,
            };
            println!("round {round}, {mode:?}, textures: {textures}");
            FORCED.set(Some(mode));
            let got = s.run(&list(&s, &draw, textures), textures);
            FORCED.set(None);
            assert_eq!(got, want);
            if mode != PrepMode::Off {
                assert_eq!(LEFT.get(), LEFT_OUT);
            }
        }
    }
}

/// The test above can fail: where no pass waits for another, the clear comes before the job that
/// still reads its target. What else comes too early depends on which kinds of pass the GPU runs
/// at once.
#[test]
#[ignore = "a race: checks that the test of the fences can fail"]
fn passes_that_wait_for_nothing_find_the_wrong_values() {
    let test = "exact_fences_metal_tests::passes_that_wait_for_nothing_find_the_wrong_values";
    if !runs_here(test, &SWITCHES) {
        return;
    }
    let Some(mut s) = Scene::new() else { return };
    let draw = long_draw(&mut s);
    let cases = [
        "a job behind a long job",
        "a clear (or copy) behind a long job",
        "a copy behind a long draw (or job)",
        "a job behind that copy",
    ];
    for (kind, textures) in [("buffers", false), ("textures", true)] {
        too_early(kind, cases, || {
            let l = list(&s, &draw, textures);
            FORCED.set(Some(PrepMode::Off));
            let nothing = vec![Vec::new(); PASSES.len()];
            s.t.host.backend.order_passes(nothing);
            let got = s.run(&l, textures);
            FORCED.set(None);
            [Z, X, U, V].map(|i| got[i][0] != Scene::first(AFTER[i], textures)[0])
        });
    }
}

//! Clears that the pass drawing next does as it loads its target ([`super::host::fold_clears`]).
//! Each list runs on Metal from the same contents with every clear in a pass of its own, with them
//! folded, and with `verify`: all must leave the same texels, and folding must take as many passes
//! fewer as the case says. Programs of our own; skipped without the Metal Shader Converter.

use super::addr_tests::{SCREEN_TRIANGLE, title};
use crate::native::command_verify::PrepMode;
use crate::native::host::fold_clears::FORCED;
use crate::native::list::{Binding, ComputePso, NativeHeap, NativeList};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use baremetal_backend::resources::*;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use baremetal_shader::native::HwStage;
use std::rc::Rc;

type Texture = <Metal as ResourceBackend>::Texture;
type Drawing = (
    Rc<<Metal as GraphicsBackend>::RenderPipeline>,
    Option<Rc<Binding>>,
);
type List = NativeList<Metal>;
type Part = (usize, (usize, usize));

const W: usize = 4;

/// The textures, each also the heap entry of its shader view; `STORE` further is its unordered one.
const A: usize = 0;
const B: usize = 1;
const OUT: usize = 2;
/// 8 x 8.
const WIDE: usize = 3;
/// Two mips and two slices.
const PARTS: usize = 4;
const DEPTH: usize = 5;
/// A depth texture with unordered views: they show its twin (`native/twin.rs`).
const TWIN: usize = 6;
const STORE: usize = 8;
/// The title's name of the first texture.
const KEY: usize = 0xC1EA_0000;

/// What a run leaves is compared of each: the texture, a mip and slice of it, its size.
const LEVELS: [(usize, usize, usize, usize); 10] = [
    (A, 0, 0, W),
    (B, 0, 0, W),
    (OUT, 0, 0, W),
    (WIDE, 0, 0, 2 * W),
    (DEPTH, 0, 0, W),
    (TWIN, 0, 0, W),
    (PARTS, 0, 0, W),
    (PARTS, 0, 1, W),
    (PARTS, 1, 0, W / 2),
    (PARTS, 1, 1, W / 2),
];

const STALE: [u8; 4] = [0x33; 4];
/// What `B` holds.
const GREEN: [u8; 4] = [64, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const RED: [u8; 4] = [255, 128, 128, 255];
const CLEAR_BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// Where a draw lands: the first 2 x 2 texels, or the last.
const FIRST: [i32; 4] = [0, 0, 2, 2];
const LAST: [i32; 4] = [2, 2, 4, 4];

/// Writes (1.0, 0.5, 0.5, 1.0) to mrt0.
const PS_RED: &[u32] = &[
    0x7E00_02F2, // v_mov_b32 v0, 1.0
    0x7E02_02F0, // v_mov_b32 v1, 0.5
    0xF800_180F,
    0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
    0xBF81_0000, // s_endpgm
];

/// Writes texel (0, 0) of the image at byte 0 of s[2:3] to mrt0.
const PS_TEXEL: &[u32] = &[
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0101,
    0xFA00_0000, // s_load_dwordx8 s[4:11], s[2:3], 0x0
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08,
    0x0001_0000, // image_load v[0:3], v[0:1], s[4:11] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF800_180F,
    0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
    0xBF81_0000, // s_endpgm
];

/// Copies texel (0, 0) of the image in table 0 (s4) to the one in table 1 (s6).
const CS_COPY: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBE8E_0306, // s_mov_b32 s14, s6
    0xBE8F_0380, // s_mov_b32 s15, 0
    0xF40C_0405,
    0xFA00_0000, // s_load_dwordx8 s[16:23], s[10:11], 0x0
    0xF40C_0607,
    0xFA00_0000, // s_load_dwordx8 s[24:31], s[14:15], 0x0
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08,
    0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF020_1F08,
    0x0006_0200, // image_store v[2:5], v[0:1], s[24:31] dmask:0xf dim:2D unorm
    0xBF81_0000, // s_endpgm
];

fn graphics(stage: HwStage, words: &[u32], meta: &[u8]) -> HostShader {
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    shaders::translate(&baremetal_shader::emit::graphics::container(stage, &bytes, meta).unwrap())
        .unwrap()
}

/// [`PS_RED`], which reads nothing.
fn red() -> HostShader {
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    graphics(HwStage::Ps, PS_RED, &meta)
}

/// [`PS_TEXEL`] of root table 0: the entry it reads is known.
fn named() -> HostShader {
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14..0x16].copy_from_slice(&[2, 3]);
    meta[0x20] = 1;
    meta[0x24..0x27].copy_from_slice(&[8, 2, 0]);
    graphics(HwStage::Ps, PS_TEXEL, &meta)
}

/// [`PS_TEXEL`] of the resource heap's first entry, `A`.
fn first() -> HostShader {
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    graphics(HwStage::Ps, PS_TEXEL, &meta)
}

/// [`PS_TEXEL`] at the byte offset in root constant 0 from the resource heap: nothing says which.
fn indexed() -> HostShader {
    let mut words = vec![0x8002_0402]; // s_add_u32 s2, s2, s4
    words.extend_from_slice(PS_TEXEL);
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2;
    meta[0x24..0x26].copy_from_slice(&[1, 4]);
    graphics(HwStage::Ps, &words, &meta)
}

/// `D3D12_COMPARISON_FUNC` and `D3D12_STENCIL_OP`.
const EQUAL: u32 = 3;
const ALWAYS: u32 = 8;
const KEEP: u32 = 1;
const REPLACE: u32 = 3;

/// The depth test (whether it writes, and its function), and the stencil's (operation of a texel
/// that passes, its function and write mask), as a pipeline stream describes them.
fn tests(g: &mut Graphics, (write, func): (bool, u32), stencil: Option<(u32, u32, u8)>) {
    let (op, compare, mask) = stencil.unwrap_or((KEEP, ALWAYS, 0));
    let face = [KEEP, KEEP, op, compare];
    let mut words = vec![
        11,
        1,
        u32::from(write),
        func,
        u32::from(stencil.is_some()),
        0xff | u32::from(mask) << 8,
    ];
    words.extend(face.iter().chain(&face));
    // SAFETY: a whole D3D12_DEPTH_STENCIL_DESC subobject, which holds no pointer.
    unsafe { g.read(11, words.as_ptr().cast()) };
}

struct Scene {
    t: Title<Metal>,
    tex: Vec<Rc<Texture>>,
    heap: Rc<NativeHeap<Metal>>,
    /// The title's descriptors, which the heap reads by their address.
    slots: Vec<u32>,
}

impl Scene {
    fn new() -> Option<Scene> {
        let t = title()?;
        let slots = vec![0u32; 8 * 16];
        let start = slots.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 16).unwrap();
        let color = |size| TextureDesc::d2(Format::Rgba8Unorm, size, size);
        let depth = TextureDesc::d2(Format::D32Float, W, W);
        let parts = TextureDesc {
            dim: TexDim::D2Array,
            depth_or_layers: 2,
            mips: 2,
            ..color(W)
        };
        let mut tex = Vec::new();
        for (i, mut desc) in [
            color(W),
            color(W),
            color(W),
            color(2 * W),
            parts,
            depth,
            depth,
        ]
        .into_iter()
        .enumerate()
        {
            desc.render_target = true;
            desc.unordered_access = i != DEPTH;
            let made = t.host.texture(&desc).unwrap();
            let key = KEY + i;
            t.host.register_texture(key, &made);
            let format = if i >= DEPTH { 41 } else { 28 }; // R32_FLOAT, R8G8B8A8_UNORM
            if i == TWIN {
                t.host.register_depth(key, &made, &desc);
            }
            if i != PARTS {
                let srv = [format, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // TEXTURE2D, one mip
                crate::descriptor::create_srv(
                    std::ptr::null(),
                    key as _,
                    &srv,
                    start + 32 * i as u64,
                );
                assert!(t.host.mirror(start + 32 * i as u64).unwrap());
                if desc.unordered_access {
                    let slot = start + 32 * (STORE + i) as u64;
                    let uav = [format, 4, 0, 0, 0, 0, 0, 0, 0, 0];
                    crate::descriptor::create_uav(
                        std::ptr::null(),
                        key as _,
                        std::ptr::null(),
                        &uav,
                        slot,
                    );
                    assert!(t.host.mirror(slot).unwrap());
                }
            }
            tex.push(made);
        }
        Some(Scene {
            t,
            tex,
            heap,
            slots,
        })
    }

    /// A pipeline of a triangle over the whole target at depth `z` (0.0 or 0.5).
    fn pipe(
        &mut self,
        ps: &HostShader,
        z: f32,
        colors: usize,
        depth: Option<Format>,
        state: impl FnOnce(&mut Graphics),
    ) -> Drawing {
        let mut vs = SCREEN_TRIANGLE;
        if z == 0.5 {
            vs[8] = 0x7E06_02F0; // v_mov_b32 v3, 0.5
        }
        let mut meta = [0u8; 0x10];
        meta[12] = 0x40;
        let vs = graphics(HwStage::Vs, &vs, &meta);
        let mut g = Graphics::guess_base().for_draw(
            vec![Format::Rgba8Unorm; colors],
            depth,
            vec![],
            &[],
            false,
        );
        state(&mut g);
        let Pipe::Render(pso, binding) = self.t.render_pipe(&vs, Some(ps), &g, "fold") else {
            panic!("{:?}", self.t.shaders)
        };
        (pso, binding)
    }

    fn copy_pipe(&mut self) -> ComputePso<Metal> {
        let table = |kind: u8, sgpr: u8, writes: u8| {
            let mut r = [0u8; 32];
            r[0] = 0x41;
            r[4..6].copy_from_slice(&[kind, 3]);
            (r[6], r[16]) = (writes, 1);
            r[20..23].copy_from_slice(&[8, sgpr, writes]);
            r
        };
        let records = [table(2, 4, 0), table(3, 6, 1)];
        let cs = shaders::translate(&crate::pipeline::test_compute_container(
            CS_COPY, &records, 8,
        ))
        .unwrap();
        let Pipe::Compute(pso) = self.t.compute_pipe(&cs, "copy") else {
            panic!("{:?}", self.t.shaders)
        };
        self.t.libraries = Default::default();
        Rc::into_inner(pso).expect("the library let go of it")
    }

    /// One draw of `pipe` into `at` of these targets. `read`: the entry its program is told to read,
    /// by an index for [`indexed`] and by a table for the others.
    fn draw(
        &self,
        l: &mut List,
        pipe: &Drawing,
        colors: &[usize],
        depth: Option<&Rc<Texture>>,
        read: Option<usize>,
        at: [i32; 4],
    ) {
        let colors: Vec<_> = colors.iter().map(|&c| self.tex[c].clone()).collect();
        let access = pipe.1.as_ref().and_then(|b| b.ps_heap_access.as_ref());
        let index = access.is_some_and(|a| a.unbounded);
        self.draw_into(l, pipe, &colors, depth, at, |l| match read {
            Some(i) if index => l.set_graphics_root_constants(0, &[32 * i as u32]),
            Some(i) => l.set_graphics_root_table(0, &self.heap, i),
            None => {}
        });
    }

    fn draw_into(
        &self,
        l: &mut List,
        pipe: &Drawing,
        colors: &[Rc<Texture>],
        depth: Option<&Rc<Texture>>,
        at: [i32; 4],
        args: impl FnOnce(&mut List),
    ) {
        l.set_heaps(Some(&self.heap), None);
        l.set_render_targets(colors, depth);
        l.set_graphics_pipeline(&pipe.0, Topology::Triangles);
        l.set_graphics_binding(pipe.1.clone());
        args(l);
        l.set_scissor(Some(at));
        l.draw_instanced(3, 1, 0, 0).unwrap();
    }

    /// A dispatch of [`CS_COPY`]: the first texel of `from` to `to`.
    fn copy(&self, l: &mut List, pso: &Rc<ComputePso<Metal>>, from: usize, to: usize) {
        l.set_heaps(Some(&self.heap), None);
        l.set_compute_pipeline(pso);
        l.set_compute_root_table(0, &self.heap, from);
        l.set_compute_root_table(1, &self.heap, STORE + to);
        l.dispatch(1, 1, 1).unwrap();
    }

    /// One mip of `slices` (the first, and how many) of the array texture, as a target.
    fn part(&self, (mip, slices): Part) -> Rc<Texture> {
        let view = ViewDesc {
            format: Format::Rgba8Unorm,
            dim: None,
            mips: (mip, 1),
            slices,
            swizzle: ViewDesc::IDENTITY,
        };
        let (b, whole) = (&self.t.host.backend, &self.tex[PARTS]);
        let part = match slices.1 {
            1 => b.create_texture_view(whole, &view),
            _ => b.create_layered_target_view(whole, &view),
        };
        Rc::new(part.unwrap())
    }

    /// Every texel after the list `record` makes ran from the same contents, and the passes it took.
    fn after(&self, mode: PrepMode, record: &impl Fn(&mut List)) -> (Vec<Vec<[u8; 4]>>, u64) {
        let b = &self.t.host.backend;
        for (i, mip, slice, size) in LEVELS {
            let texel = match i {
                B => GREEN,
                DEPTH | TWIN => 0.75f32.to_le_bytes(),
                _ => STALE,
            };
            b.upload_texture(
                &self.tex[i],
                mip,
                slice,
                &texel.repeat(size * size),
                4 * size,
                0,
            );
        }
        // A copy between a depth texture and its twin is a pass which only the first run may need.
        let passes = || self.t.host.passes() - self.t.host.twin_copies();
        FORCED.set(Some(mode));
        let (mut l, before) = (NativeList::default(), passes());
        record(&mut l);
        super::run(&self.t.host, &[&l]);
        FORCED.set(None);
        assert_eq!(self.t.shaders.refusals(), 0, "{:?}", self.t.shaders.refused);
        let read = |(i, mip, slice, size): (usize, usize, usize, usize)| {
            let mut out = vec![0; 4 * size * size];
            b.read_texture(&self.tex[i], mip, slice, &mut out, 4 * size, 0);
            out.chunks(4).map(|t| t.try_into().unwrap()).collect()
        };
        (LEVELS.map(read).to_vec(), passes() - before)
    }

    /// The first and the last texel of each of [`LEVELS`] after the list, which folds `folds`
    /// clears and leaves the same texels without.
    #[track_caller]
    fn check(&self, folds: u64, record: impl Fn(&mut List)) -> Vec<[[u8; 4]; 2]> {
        let [(own, passes), (folded, fewer), (shown, kept)] =
            [PrepMode::Off, PrepMode::On, PrepMode::Verify].map(|mode| self.after(mode, &record));
        let gone = passes - fewer;
        assert_eq!(
            (gone, kept),
            (folds, passes),
            "clears folded, passes with `verify`"
        );
        assert_eq!(
            folded, own,
            "other texels than with every clear in a pass of its own"
        );
        assert_eq!(shown, own, "something saw the wrong value of `verify`");
        folded.iter().map(|t| [t[0], t[t.len() - 1]]).collect()
    }
}

const D32: Option<Format> = Some(Format::D32Float);
const HALF: [u8; 4] = 0.5f32.to_le_bytes();
const ZERO: [u8; 4] = [0; 4];

#[test]
fn a_pass_clears_the_targets_it_draws_into_next() {
    let Some(mut s) = Scene::new() else { return };
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    let t = s.tex.clone();
    let got = s.check(1, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &paint, &[A], None, None, FIRST);
    });
    assert_eq!(got[A], [RED, BLUE]);

    // Every target of the pass, the depth target among them.
    let both = s.pipe(&red(), 0.0, 2, D32, |g| tests(g, (true, ALWAYS), None));
    let got = s.check(3, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        l.clear_render_target(&t[B], [1.0; 4]);
        l.clear_depth(&t[DEPTH], 0.5);
        s.draw(l, &both, &[A, B], Some(&t[DEPTH]), None, FIRST);
    });
    assert_eq!(
        (got[A], got[B], got[4]),
        ([RED, BLUE], [[255; 4]; 2], [ZERO, HALF])
    );

    // Of two clears, the later one is what the pass starts from.
    let got = s.check(1, |l| {
        l.clear_render_target(&t[A], [1.0; 4]);
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &paint, &[A], None, None, FIRST);
    });
    assert_eq!(got[A], [RED, BLUE]);
}

#[test]
fn work_that_cannot_reach_the_target_may_come_between() {
    let Some(mut s) = Scene::new() else { return };
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    let mut pso = s.copy_pipe();
    // As a program that takes buffers from the heap at indices of its own: its one texture read
    // is still the table's.
    let access = pso.binding.as_mut().unwrap();
    (access.heap_access.unbounded, access.unbounded_textures) = (true, false);
    let pso = Rc::new(pso);
    let t = s.tex.clone();
    let got = s.check(1, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        l.barrier();
        s.draw(l, &paint, &[WIDE], None, None, FIRST);
        s.copy(l, &pso, B, OUT);
        l.copy_texture_region(&t[B], 0, 0, [0; 3], [2, 2, 1], &t[OUT], 0, 0, [2, 2, 0]);
        l.barrier();
        s.draw(l, &paint, &[A], None, None, FIRST);
    });
    assert_eq!(
        (got[A], got[OUT], got[WIDE][0]),
        ([RED, BLUE], [GREEN; 2], RED)
    );

    // The same dispatch reading the target.
    let got = s.check(0, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.copy(l, &pso, A, OUT);
        s.draw(l, &paint, &[A], None, None, FIRST);
    });
    assert_eq!((got[A], got[OUT]), ([RED, BLUE], [BLUE, STALE]));
}

/// Each plane of a depth-stencil target is cleared or kept as the clear says: red only where the
/// depth is 0.5 and the stencil 0x5A.
#[test]
fn a_pass_clears_the_planes_the_clear_names() {
    let Some(mut s) = Scene::new() else { return };
    let planes = Some(Format::D32FloatS8);
    let equal = s.pipe(&red(), 0.5, 1, planes, |g| {
        tests(g, (false, EQUAL), Some((KEEP, EQUAL, 0)))
    });
    let ds =
        s.t.host
            .texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::D32FloatS8, W, W)
            })
            .unwrap();
    let t = s.tex.clone();
    for (before, clear) in [
        ((0.5, 7), (None, Some(0x5A))),
        ((0.75, 0x5A), (Some(0.5), None)),
        ((0.75, 7), (Some(0.5), Some(0x5A))),
    ] {
        let got = s.check(1, |l| {
            // In a submission of its own, for the pass to start from.
            let mut first = NativeList::default();
            first.clear_depth_stencil(&ds, Some(before.0), Some(before.1));
            super::run(&s.t.host, &[&first]);
            l.clear_depth_stencil(&ds, clear.0, clear.1);
            l.set_stencil_ref(0x5A);
            s.draw(l, &equal, &[A], Some(&ds), None, FIRST);
        });
        assert_eq!(got[A], [RED, STALE], "{before:?} {clear:?}");
    }

    // A program that may read any texture must write what the pass clears, each plane of it.
    for (write, stencil, folds) in [
        (true, Some((REPLACE, ALWAYS, 0xff)), 1),
        (true, Some((REPLACE, ALWAYS, 0)), 0),
        (true, Some((KEEP, ALWAYS, 0xff)), 0),
        (true, None, 0),
        (false, Some((REPLACE, ALWAYS, 0xff)), 0),
    ] {
        let any = s.pipe(&indexed(), 0.0, 1, planes, |g| {
            tests(g, (write, ALWAYS), stencil)
        });
        let got = s.check(folds, |l| {
            l.clear_depth_stencil(&ds, Some(0.5), Some(0x5A));
            s.draw(l, &any, &[A], Some(&ds), Some(B), FIRST);
        });
        assert_eq!(got[A], [GREEN, STALE]);
    }
}

#[test]
fn a_program_that_may_read_any_texture_clears_only_what_it_writes() {
    let Some(mut s) = Scene::new() else { return };
    let any = s.pipe(&indexed(), 0.0, 1, None, |_| {});
    let t = s.tex.clone();
    let got = s.check(1, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &any, &[A], None, Some(B), FIRST);
    });
    assert_eq!(got[A], [GREEN, BLUE]);

    // Bound as the second target of a program with one output, and read.
    let second = s.pipe(&indexed(), 0.0, 2, None, |_| {});
    let got = s.check(0, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &second, &[OUT, A], None, Some(A), FIRST);
    });
    assert_eq!((got[OUT], got[A]), ([BLUE, STALE], [BLUE; 2]));

    // Depth it tests and reads; then depth it writes.
    for (write, folds) in [(false, 0), (true, 1)] {
        let depth = s.pipe(&indexed(), 0.0, 1, D32, |g| tests(g, (write, ALWAYS), None));
        let got = s.check(folds, |l| {
            l.clear_depth(&t[DEPTH], 0.5);
            s.draw(
                l,
                &depth,
                &[A],
                Some(&t[DEPTH]),
                Some(if write { B } else { DEPTH }),
                FIRST,
            );
        });
        assert_eq!(got[4], [if write { ZERO } else { HALF }, HALF]);
        assert_eq!(got[A][0][0], if write { GREEN[0] } else { 128 });
    }

    // A read that names the target keeps the clear in its own pass, though the draw writes it.
    let known = s.pipe(&named(), 0.0, 1, None, |_| {});
    s.check(0, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &known, &[A], None, Some(A), FIRST);
    });
    // Also when another draw of the pass comes before it.
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    s.check(0, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &paint, &[A], None, None, FIRST);
        s.draw(l, &known, &[A], None, Some(A), LAST);
    });
}

#[test]
fn a_clear_that_something_sees_first_keeps_its_own_pass() {
    let Some(mut s) = Scene::new() else { return };
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    let reads = [named(), first(), indexed()].map(|ps| s.pipe(&ps, 0.0, 1, None, |_| {}));
    let copy = Rc::new(s.copy_pipe());
    let mut guess = s.copy_pipe();
    guess.binding.as_mut().unwrap().heap_access.unbounded = true;
    guess.binding.as_mut().unwrap().unbounded_textures = true;
    let guess = Rc::new(guess);
    let t = s.tex.clone();
    let between = |work: &dyn Fn(&mut List)| {
        s.check(0, |l| {
            l.clear_render_target(&t[A], CLEAR_BLUE);
            work(l);
            s.draw(l, &paint, &[A], None, None, LAST);
        })
    };
    // Copied out of, and into.
    let got =
        between(&|l| l.copy_texture_region(&t[A], 0, 0, [0; 3], [2, 2, 1], &t[OUT], 0, 0, [0; 3]));
    assert_eq!((got[A], got[OUT]), ([BLUE, RED], [BLUE, STALE]));
    let got =
        between(&|l| l.copy_texture_region(&t[B], 0, 0, [0; 3], [2, 2, 1], &t[A], 0, 0, [0; 3]));
    assert_eq!(got[A], [GREEN, RED]);
    // Read and written as storage by a dispatch, and perhaps read by one that says no index.
    assert_eq!(between(&|l| s.copy(l, &copy, A, OUT))[OUT], [BLUE, STALE]);
    assert_eq!(between(&|l| s.copy(l, &copy, B, A))[A], [GREEN, RED]);
    assert_eq!(between(&|l| s.copy(l, &guess, B, OUT))[OUT], [GREEN, STALE]);
    // Read by a draw into another target: a table's entry, the heap's, and one nothing says.
    for pipe in &reads {
        assert_eq!(
            between(&|l| s.draw(l, pipe, &[OUT], None, Some(A), FIRST))[OUT],
            [BLUE, STALE]
        );
    }
    // Read behind work that leaves it alone.
    let got = between(&|l| {
        s.copy(l, &copy, B, WIDE);
        s.copy(l, &copy, A, OUT);
    });
    assert_eq!(got[OUT], [BLUE, STALE]);
}

/// An entry that shows the target by the number of its view alone (`BAREMETAL_SLOT_VIEWS`) names it too.
#[test]
fn a_light_entry_of_the_target_is_seen() {
    let Some(mut s) = Scene::new() else { return };
    s.t.host.make_light();
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    let known = s.pipe(&named(), 0.0, 1, None, |_| {});
    const COPIED: usize = 7;
    // An entry is light if the mirror cache knows its record: a list has read the same one before.
    let mut before = NativeList::default();
    s.draw(&mut before, &known, &[OUT], None, Some(A), FIRST);
    super::run(&s.t.host, &[&before]);
    s.slots.copy_within(8 * A..8 * (A + 1), 8 * COPIED);
    let t = s.tex.clone();
    let got = s.check(0, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &known, &[OUT], None, Some(COPIED), FIRST);
        s.draw(l, &paint, &[A], None, None, LAST);
    });
    assert_eq!((got[A], got[OUT]), ([BLUE, RED], [BLUE, STALE]));
    assert!(
        s.heap.light.borrow().shows(KEY + A),
        "the entry was to be a light one"
    );
}

#[test]
fn a_clear_of_something_else_than_the_target_keeps_its_own_pass() {
    let Some(mut s) = Scene::new() else { return };
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    let both = s.pipe(&red(), 0.0, 2, None, |_| {});
    let t = s.tex.clone();
    // A part of it.
    let got = s.check(0, |l| {
        l.clear_render_target_rects(
            &t[A],
            CLEAR_BLUE,
            &[ClearRect {
                left: 0,
                top: 0,
                right: 2,
                bottom: 2,
            }],
        );
        s.draw(l, &paint, &[A], None, None, LAST);
    });
    assert_eq!(got[A], [BLUE, RED]);
    // Another mip, another slice, one slice more; then the very same view, made again.
    let one: Part = (0, (0, 1));
    let two: Part = (0, (0, 2));
    for (clear, draw, folds) in [
        ((1, (0, 1)), one, 0),
        ((0, (1, 1)), one, 0),
        (two, one, 0),
        (one, one, 1),
        (two, two, 1),
    ] {
        let got = s.check(folds, |l| {
            l.clear_render_target(&s.part(clear), CLEAR_BLUE);
            s.draw_into(l, &paint, &[s.part(draw)], None, FIRST, |_| {});
        });
        for (n, &(t, mip, slice, _)) in LEVELS.iter().enumerate().filter(|(_, l)| l.0 == PARTS) {
            let (first, count) = clear.1;
            let cleared = mip == clear.0 && (first..first + count).contains(&slice);
            assert_eq!(
                got[n][1],
                if cleared { BLUE } else { STALE },
                "{t} {mip} {slice}"
            );
            let drawn = (mip, slice) == (0, 0);
            assert_eq!(got[n][0], if drawn { RED } else { got[n][1] });
        }
    }
    // A target larger than the pass, which takes the size of its smallest.
    let got = s.check(0, |l| {
        l.clear_render_target(&t[WIDE], CLEAR_BLUE);
        s.draw(l, &both, &[A, WIDE], None, None, FIRST);
    });
    assert_eq!(got[WIDE], [BLUE; 2]);
    // No pass draws into it.
    let got = s.check(0, |l| {
        l.clear_render_target(&t[A], CLEAR_BLUE);
        s.draw(l, &paint, &[OUT], None, None, FIRST);
    });
    assert_eq!((got[A], got[OUT]), ([BLUE; 2], [RED, STALE]));
}

/// The unordered views of a depth texture show its twin, which copies keep up with it: the clear
/// must be in the copy a dispatch starts from, and must not wipe what the dispatch wrote.
#[test]
fn a_depth_clear_its_twin_is_copied_from_keeps_its_own_pass() {
    let Some(mut s) = Scene::new() else { return };
    let paint = s.pipe(&red(), 0.0, 1, D32, |g| tests(g, (true, ALWAYS), None));
    let copy = Rc::new(s.copy_pipe());
    let t = s.tex.clone();
    let got = s.check(0, |l| {
        l.clear_depth(&t[TWIN], 0.5);
        s.copy(l, &copy, B, TWIN);
        s.draw(l, &paint, &[A], Some(&t[TWIN]), None, LAST);
    });
    assert_eq!(got[5], [(64.0f32 / 255.0).to_le_bytes(), ZERO]);
    // Nothing stored in between.
    let got = s.check(1, |l| {
        l.clear_depth(&t[TWIN], 0.5);
        s.draw(l, &paint, &[A], Some(&t[TWIN]), None, LAST);
    });
    assert_eq!(got[5], [HALF, ZERO]);
}

/// What `verify` is for: a fold that should not have been, here over a program whose analysis
/// missed its read. Folded, it finds what was there before the clear; with `verify`, a loud value.
#[test]
fn verify_shows_what_sees_a_target_too_early() {
    let Some(mut s) = Scene::new() else { return };
    let paint = s.pipe(&red(), 0.0, 1, None, |_| {});
    let mut copy = s.copy_pipe();
    copy.binding.as_mut().unwrap().heap_access = Default::default();
    let copy = Rc::new(copy);
    let t = s.tex.clone();
    let loud = [255, 0, 255, 255];
    for (mode, seen) in [
        (PrepMode::Off, BLUE),
        (PrepMode::On, STALE),
        (PrepMode::Verify, loud),
    ] {
        let (texels, _) = s.after(mode, &|l: &mut List| {
            l.clear_render_target(&t[A], CLEAR_BLUE);
            s.copy(l, &copy, A, OUT);
            s.draw(l, &paint, &[A], None, None, FIRST);
        });
        assert_eq!(texels[OUT][0], seen, "{mode:?}");
    }
}

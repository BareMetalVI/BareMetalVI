//! `BAREMETAL_EXACT_FENCES` on whole submissions: what the backend is told that each pass waits
//! for. No GPU.

use super::super::super::exact_fences::FORCED as FENCES;
use super::*;
use crate::descriptor::{View as Shown, record};

type List = NativeList<Recording>;

/// The bytes that entry `i` of the scene's heap shows.
fn at(i: usize) -> u64 {
    VA + APART * i as u64
}

/// What each pass of the submission waits for, if the host says it, and the passes.
fn submit(
    s: &Scene,
    mode: PrepMode,
    lists: &[&List],
) -> (Option<Vec<Vec<usize>>>, Vec<CapturedPass>) {
    FENCES.set(Some(mode));
    let queue = s.host.backend.create_queue().unwrap();
    s.host.execute(&queue, lists, &[], &[]).unwrap();
    FENCES.set(None);
    let backend = &s.host.backend;
    (backend.waits.take(), backend.captured_passes.take())
}

/// Whether each pass waits for these, by their places. Without the switch and with `verify` the
/// host says nothing, and the passes are always the same.
#[track_caller]
fn check(s: &Scene, lists: &[&List], want: &[&[usize]]) {
    let off = submit(s, PrepMode::Off, lists);
    assert_eq!(off.0, None);
    assert_eq!(submit(s, PrepMode::Verify, lists), off);
    let (waits, passes) = submit(s, PrepMode::On, lists);
    assert_eq!(waits.unwrap(), want);
    assert_eq!(passes, off.1);
}

/// A draw into `target` of a program that is bound so.
fn draw(l: &mut List, target: &Rc<usize>, binding: Option<Binding>) {
    l.set_render_targets(std::slice::from_ref(target), None);
    l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
    l.set_graphics_binding(binding.map(Rc::new));
    l.draw_instanced(3, 1, 0, 0).unwrap();
}

fn blind() -> Option<Binding> {
    Some(bounded(Vec::new()))
}

#[test]
fn a_pass_waits_for_those_it_shares_memory_with() {
    let s = Scene::new();
    let mut l = List::default();
    s.copy(&mut l, 0, 1);
    l.copy_buffer_region(at(2), at(3), 256);
    s.copy(&mut l, 4, 0); // reads what pass 0 wrote
    l.copy_buffer_region(at(5), at(4), 256); // what 2 wrote
    s.copy(&mut l, 6, 2); // what 1 wrote
    l.copy_buffer_region(at(1), at(3), 256); // writes what 0 read
    s.copy(&mut l, 5, 6); // writes what 3 wrote, reads what 4 wrote
    l.copy_buffer_region(at(4), at(5), 256); // all of 2, 3 and 6, which comes after both
    check(
        &s,
        &[&l],
        &[&[], &[], &[0], &[2], &[1], &[0], &[4, 3], &[6]],
    );
}

/// Behind a pass that writes entry 0's bytes and reads entry 1's.
#[test]
fn every_kind_of_work_waits_for_what_it_may_use() {
    let s = Scene::new();
    let target = Rc::new(7usize);
    let (whole, size) = ([0; 3], [4, 4, 1]);
    let known = |l: &mut List| draw(l, &target, blind());
    let reads = |elem| Some(bounded(vec![elem]));
    let fixed = |index, writes| StageHeapElem::Fixed { index, writes };
    let pixel = |access: StageHeapAccess| Binding {
        ps_heap_access: Some(access),
        ..bounded(Vec::new())
    };
    type Case<'a> = (&'a str, bool, &'a dyn Fn(&mut List));
    let cases: &[Case<'_>] = &[
        ("a copy from there", true, &|l| {
            l.copy_buffer_region(at(2), at(0) + 128, 64)
        }),
        ("a copy over what was read", true, &|l| {
            l.copy_buffer_region(at(1), at(3), 64)
        }),
        ("a copy of what was read", false, &|l| {
            l.copy_buffer_region(at(2), at(1), 64)
        }),
        ("a texture filled from there", true, &|l| {
            l.copy_buffer_to_texture(at(0), 64, 16, 64, size, &target, 0, 0, whole)
        }),
        ("a texture filled from elsewhere", false, &|l| {
            l.copy_buffer_to_texture(at(2), 64, 16, 64, size, &target, 0, 0, whole)
        }),
        ("a texture read back there", true, &|l| {
            l.copy_texture_to_buffer(&target, 0, 0, whole, size, at(0), 64, 16, 64)
        }),
        ("a fill there", true, &|l| l.fill(at(0), 64, 0)),
        ("a fill elsewhere", false, &|l| l.fill(at(2), 64, 0)),
        ("a value that says all is done", true, &|l| {
            l.write_value(at(2), 5, 4)
        }),
        ("a clear", false, &|l| {
            l.clear_render_target(&target, [0.0; 4])
        }),
        ("a structure build", true, &|l| {
            // This backend has none: what waits for it is the draw behind.
            l.cmds.push(Cmd::Structures(Rc::default()));
            known(l);
        }),
        ("a draw", false, &known),
        ("a draw nothing is known of", true, &|l| {
            draw(l, &target, None)
        }),
        ("a draw that reads there", true, &|l| {
            l.set_heaps(Some(&s.heap), None);
            draw(l, &target, reads(fixed(0, false)));
        }),
        ("a draw that reads elsewhere", false, &|l| {
            l.set_heaps(Some(&s.heap), None);
            draw(l, &target, reads(fixed(2, false)));
        }),
        ("a draw that writes what was read", true, &|l| {
            l.set_heaps(Some(&s.heap), None);
            draw(l, &target, reads(fixed(1, true)));
        }),
        ("a pixel shader that reads there", true, &|l| {
            l.set_heaps(Some(&s.heap), None);
            draw(
                l,
                &target,
                Some(pixel(bounded(vec![fixed(0, false)]).heap_access)),
            );
        }),
        ("a pixel shader nothing is known of", true, &|l| {
            draw(l, &target, Some(pixel(StageHeapAccess::default())))
        }),
        ("vertices from there", true, &|l| {
            l.set_vertex_buffer_sized(0, at(0), 64, 0);
            known(l);
        }),
        ("vertices from elsewhere", false, &|l| {
            l.set_vertex_buffer_sized(0, at(2), 64, 0);
            known(l);
        }),
        ("indices from there", true, &|l| {
            l.set_index_buffer_sized(at(0), 64, true);
            known(l);
        }),
        ("a record from there", true, &|l| {
            known(l);
            l.draw_indirect(at(0), false).unwrap();
        }),
        ("a record from elsewhere", false, &|l| {
            known(l);
            l.draw_indirect(at(2), false).unwrap();
        }),
        ("a count from there", true, &|l| {
            known(l);
            l.draw_indirect_counted(at(2), false, at(0), 0).unwrap();
        }),
    ];
    for (what, waits, add) in cases {
        let mut l = List::default();
        s.copy(&mut l, 0, 1);
        add(&mut l);
        let own: &[usize] = if *waits { &[0] } else { &[] };
        let (got, passes) = submit(&s, PrepMode::On, &[&l]);
        assert_eq!(passes.len(), 2, "{what}");
        assert_eq!(got.unwrap(), [&[], own], "{what}");
    }
}

/// A texture is one thing with all its levels and slices, and a clear of rectangles goes by way of
/// textures that all such clears share.
#[test]
fn a_texture_is_waited_for_by_whatever_view() {
    let s = Scene::new();
    let key = s.heap.start as usize;
    let [shown, other] = [7usize, 8].map(Rc::new);
    s.host.register_texture(key, &shown);
    record(s.heap.start + 32 * EMPTY as u64, Shown::Shader(key, None));
    let level = ViewDesc {
        format: Format::Rgba8Unorm,
        dim: None,
        mips: (1, 1),
        slices: (0, 1),
        swizzle: ViewDesc::IDENTITY,
    };
    let level = s.host.backend.create_texture_view(&shown, &level).unwrap();
    let rect = ClearRect {
        left: 0,
        top: 0,
        right: 1,
        bottom: 1,
    };
    let mut l = List::default();
    draw(&mut l, &shown, blind());
    s.copy(&mut l, 0, 1);
    draw(&mut l, &other, blind());
    s.copy(&mut l, 2, EMPTY); // reads what pass 0 drew
    draw(&mut l, &Rc::new(level), blind()); // draws over what 3 read
    l.clear_render_target_rects(&shown, [0.0; 4], &[rect]);
    l.clear_render_target_rects(&other, [0.0; 4], &[rect]);
    draw(&mut l, &shown, blind()); // loads what 5 cleared
    check(&s, &[&l], &[&[], &[], &[], &[0], &[3], &[4], &[5, 2], &[5]]);
    crate::descriptor::forget(key);
}

/// A depth texture that a shader writes has a twin for that, which passes of copies keep alike.
#[test]
fn copies_to_and_from_a_twin_wait_for_its_writers() {
    let s = Scene::new();
    let key = s.heap.start as usize;
    let desc = TextureDesc::d2(Format::D32Float, 8, 8);
    let depth = s.host.texture(&desc).unwrap();
    s.host.register_texture(key, &depth);
    s.host.register_depth(key, &depth, &desc);
    let written = Shown::Unordered(key, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    record(s.heap.start + 32 * EMPTY as u64, written);
    let draw = |l: &mut List| {
        l.set_render_targets(&[], Some(&depth));
        l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        l.set_graphics_binding(blind().map(Rc::new));
        l.draw_instanced(3, 1, 0, 0).unwrap();
    };
    let mut l = List::default();
    draw(&mut l);
    l.copy_buffer_region(at(2), at(3), 64);
    s.copy(&mut l, EMPTY, 1);
    l.copy_buffer_region(at(4), at(3), 64);
    draw(&mut l);
    // The dispatch, then the draw, each behind a pass that copies for it.
    let want: &[&[usize]] = &[&[], &[], &[0], &[2], &[], &[3], &[5]];
    let (waits, passes) = submit(&s, PrepMode::On, &[&l]);
    assert!(matches!(&passes[2], CapturedPass::Blit(ops) if ops == &[CapturedBlit::Other]));
    assert!(matches!(&passes[5], CapturedPass::Blit(ops) if ops == &[CapturedBlit::Other]));
    assert_eq!(waits.unwrap(), want);
    crate::descriptor::forget(key);
}

/// What stands for all before it, and holds back all behind it.
#[test]
fn walls_are_kept() {
    let s = Scene::new();
    let list = |first, second: bool| {
        let mut l = List::default();
        s.copy(&mut l, first, 1);
        if second {
            l.copy_buffer_region(at(first + 1), at(1), 64);
        }
        l
    };
    // The end of a list, between passes and inside one.
    let ends: &[&[usize]] = &[&[], &[], &[1, 0], &[1, 0]];
    check(&s, &[&list(2, true), &list(4, true)], ends);
    let mut first = List::default();
    first.copy_buffer_region(at(6), at(1), 64);
    s.copy(&mut first, 2, 1);
    check(&s, &[&first, &list(4, true)], &[&[], &[0], &[1]]);

    // A program nothing is known of, and a pass that uses more than is worth naming.
    let much = |l: &mut List| {
        for i in 0..129 {
            l.copy_buffer_region(at(6) + 8 * i, at(7) + 8 * i, 8);
        }
    };
    let unknown = |l: &mut List| {
        s.bind(l, &pso(Binding::default()), 0, 0);
        l.dispatch(1, 1, 1).unwrap();
    };
    for (what, wall) in [("much", &much as &dyn Fn(&mut List)), ("unknown", &unknown)] {
        let mut l = List::default();
        s.copy(&mut l, 0, 1);
        draw(&mut l, &Rc::new(7), blind());
        wall(&mut l);
        draw(&mut l, &Rc::new(8), blind());
        s.copy(&mut l, 2, 1);
        let (waits, _) = submit(&s, PrepMode::On, &[&l]);
        let want: &[&[usize]] = &[&[], &[], &[1, 0], &[2], &[2]];
        assert_eq!(waits.unwrap(), want, "{what}");
    }

    // As many passes as there are bits: the last of them is one.
    let mut l = List::default();
    for _ in 0..66 {
        s.copy(&mut l, 0, 1);
        l.copy_buffer_region(at(2), at(3), 64);
    }
    let (waits, _) = submit(&s, PrepMode::On, &[&l]);
    let waits = waits.unwrap();
    let chain = |n: usize| vec![n - 2];
    assert!((2..127).chain(130..132).all(|n| waits[n] == chain(n)));
    let want: &[&[usize]] = &[&[126, 125], &[127], &[127]];
    assert_eq!(waits[127..130], *want);
}

/// `verify` finds a wait that is missing, and a use the title names that nobody saw.
#[test]
fn the_titles_barriers_tell_which_pass_does_not_wait() {
    const COPIED: [u32; 2] = [0x400, 0x800];
    let s = Scene::new();
    s.host.register_buffer(0x100, at(0), 256);
    s.host.register_buffer(0x101, at(5), 256);
    let name = |resource, before, after| {
        Arc::from([Named {
            resource,
            before,
            after,
            orders: true,
        }])
    };
    let mut l = List::default();
    l.copy_buffer_region(at(0), at(3), 64);
    l.copy_buffer_region(at(2), at(3), 64);
    l.copy_buffer_region(at(4), at(0), 64);
    let cmds: Vec<_> = l.cmds.iter().collect();
    let groups = [Group::Blit(0, 1), Group::Blit(1, 2), Group::Blit(2, 3)];
    let check = |after: [u128; 3], names: &[(usize, &Arc<[Named]>)]| {
        s.host.check_fences(&cmds, &groups, &after, names, false)
    };
    let handed = name(0x100, COPIED[0], COPIED[1]);
    // The third pass reads what the first wrote: it waits for it, by way of the second or not.
    assert_eq!(check([0b1, 0b10, 0b101], &[(1, &handed)]), [0, 0]);
    assert_eq!(check([0b1, 0b11, 0b111], &[(1, &handed)]), [0, 0]);
    assert_eq!(check([0b1, 0b10, 0b110], &[(1, &handed)]), [1, 0]);
    // The title says that a copy wrote the other buffer.
    let other = [
        name(0x101, COPIED[1], COPIED[0]),
        name(0x101, COPIED[0], COPIED[1]),
    ];
    let twice = [(0, &other[0]), (3, &other[1])];
    assert_eq!(check([0b1, 0b10, 0b101], &twice), [0, 1]);
}

#[test]
fn vertex_wait_separates_early_accesses_from_pixel_reads_without_changing_passes() {
    use super::super::super::exact_fences::vertex_wait_trace::CAPTURE;
    use baremetal_metal::frame_time::Metric::*;

    let s = Scene::new();
    let target = Rc::new(7usize);
    let trace = |l: &List| {
        let off = submit(&s, PrepMode::Off, &[l]);
        CAPTURE.set(Some(Vec::new()));
        assert_eq!(submit(&s, PrepMode::Off, &[l]), off);
        CAPTURE.take().unwrap()
    };

    let mut l = List::default();
    s.copy(&mut l, 0, 1);
    l.set_heaps(Some(&s.heap), None);
    let pixel = bounded(vec![StageHeapElem::Fixed {
        index: 0,
        writes: false,
    }]);
    draw(
        &mut l,
        &target,
        Some(Binding {
            ps_heap_access: Some(pixel.heap_access),
            ..bounded(Vec::new())
        }),
    );
    assert_eq!(
        trace(&l),
        [VertexWaitFree, VertexWaitFreeDraws, VertexWaitFreeCompute]
    );
    l.draw_indirect(at(0), false).unwrap();
    assert_eq!(trace(&l), [VertexWaitNeeded]);

    let mut l = List::default();
    l.clear_depth(&target, 1.0);
    l.copy_buffer_region(at(2), at(3), 64);
    l.set_render_targets(&[], Some(&target));
    l.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
    l.set_graphics_binding(blind().map(Rc::new));
    l.draw_instanced(3, 1, 0, 0).unwrap();
    assert_eq!(trace(&l), [VertexWaitUnknown, VertexWaitNeeded]);

    let mut l = List::default();
    l.copy_buffer_region(at(2), at(3), 64);
    let mut binding = bounded(Vec::new());
    binding.heap_access.unbounded = true;
    binding.unbounded_buffers = false;
    binding.unbounded_textures = true;
    draw(&mut l, &target, Some(binding));
    assert_eq!(trace(&l), [VertexWaitBindlessTextures, VertexWaitUnknown]);
}

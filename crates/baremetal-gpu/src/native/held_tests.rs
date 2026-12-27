//! `BAREMETAL_ENCODE_DRAWS`, `BAREMETAL_ENCODE_DISPATCHES`, `BAREMETAL_ENCODE_PASSES`,
//! `BAREMETAL_ENCODE_SUBMISSION`: submissions the encode thread has not read yet.

use super::*;
use baremetal_metal::gfx::{
    hold_encode_thread, set_barrier_after, set_encode_dispatches, set_encode_draws, set_encode_passes,
    set_encode_submission, set_encode_thread,
};

struct Switched;

impl Drop for Switched {
    fn drop(&mut self) {
        set_encode_thread(None);
        set_encode_draws(None);
        set_encode_dispatches(None);
        set_encode_passes(None);
        set_encode_submission(None);
        set_barrier_after(None);
    }
}

/// The encode thread stands still while several submissions go ahead of it. Each has draws,
/// dispatches, roots and a list of its own, and its caller lets go of the list at once: every target
/// must still get its own submission's picture and every buffer its numbers, and once that is done
/// nothing may be held any more.
#[test]
fn submissions_ahead_of_the_encode_thread_keep_what_it_will_read() {
    submissions_ahead(false, false);
}

/// The same with the passes handed over whole (`BAREMETAL_ENCODE_PASSES`).
#[test]
fn whole_passes_ahead_of_the_encode_thread_keep_what_it_will_read() {
    submissions_ahead(true, false);
}

/// The same with the passes still to be made (`BAREMETAL_ENCODE_SUBMISSION`).
#[test]
fn submissions_whose_passes_are_still_to_be_made_keep_what_they_need() {
    submissions_ahead(true, true);
}

fn submissions_ahead(whole: bool, later: bool) {
    let Some(h) = host() else { return };
    let _switched = Switched;
    // Only with these two does a submission go to the encode thread with its passes still to be made.
    let h = if later {
        set_barrier_after(Some(true));
        Host::new(Metal::for_shader_test().unwrap().with_residency_sets(true))
    } else {
        h
    };
    set_encode_thread(Some(true));
    set_encode_draws(Some(!whole));
    set_encode_dispatches(Some(!whole));
    set_encode_passes(Some(whole));
    set_encode_submission(Some(later));
    const AHEAD: usize = 6;
    const TILE: usize = 4;
    const W: usize = AHEAD * TILE;

    // One triangle over the whole viewport for each submission, in a colour of its own.
    let colour = |n: usize| {
        [
            (n & 1) as f32,
            (n >> 1 & 1) as f32,
            (n >> 2 & 1) as f32,
            1.0,
        ]
    };
    let pool = Pool::new(&h, 4);
    for n in 0..AHEAD {
        let c = colour(n + 1);
        pool.write(
            n * 96,
            &[
                vertex(-1.0, -1.0, c),
                vertex(3.0, -1.0, c),
                vertex(-1.0, 3.0, c),
            ],
        );
    }
    // Two dispatches for each submission, the second indirect: 64 numbers times its own, plus its own.
    let affine = h.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();
    let (numbers, groups, results) = (16384, 16384 + 256, 32768);
    pool.write(numbers, &(0..64).collect::<Vec<u32>>());
    pool.write(groups, &[1u32; 3]);
    let result = |n: usize, k: usize| results + (2 * n + k) * 256;
    let tri = triangle_pipeline(&h);
    let white = h
        .texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1))
        .unwrap();
    h.backend.upload_texture(&white, 0, 0, &[255; 4], 4, 0);
    h.register_texture(0xA11D0, &white);
    let (views, smp) = (vec![0u32; 8 * 4], vec![0u32; 4 * 4]);
    let (vstart, sstart) = (views.as_ptr() as u64, smp.as_ptr() as u64);
    let vheap = h.heap(HeapKind::Resource, vstart, 4).unwrap();
    let sheap = h.heap(HeapKind::Sampler, sstart, 4).unwrap();
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[5]) = (28, 4, 1);
    crate::descriptor::create_srv(std::ptr::null_mut(), 0xA11D0 as _, &srv, vstart);
    let mut sw = [0u32; 27];
    (sw[1], sw[2], sw[6], sw[7], sw[8]) = (1, 1, 3, 3, 3);
    crate::descriptor::create_sampler_x(std::ptr::null_mut(), &sw, sstart);
    assert!(h.mirror(vstart).unwrap() && h.mirror(sstart).unwrap());

    let mut rt = TextureDesc::d2(Format::Rgba8Unorm, W, 1);
    rt.render_target = true;
    let (q, f) = (
        h.backend.create_queue().unwrap(),
        h.backend.create_fence(0).unwrap(),
    );
    // A signal without work behind each submission.
    let behind = h.backend.create_fence(0).unwrap();
    let release = hold_encode_thread();
    let mut ahead = Vec::new();
    for n in 0..AHEAD {
        let color = h.texture(&rt).unwrap();
        let mut l = NativeList::default();
        l.set_render_targets(std::slice::from_ref(&color), None);
        l.clear_render_target(&color, [0.0, 0.0, 0.0, 1.0]);
        l.set_graphics_pipeline(&tri, Topology::Triangles);
        l.set_heaps(Some(&vheap), Some(&sheap));
        l.set_graphics_root_table(1, &vheap, 0);
        l.set_graphics_root_table(2, &sheap, 0);
        l.set_vertex_buffer(0, pool.va(n * 96));
        // A draw for each tile; only the submission's own is at a depth inside the view.
        for tile in 0..AHEAD {
            let z = if tile == n { 0.5f32 } else { 2.0 };
            l.set_graphics_root_constants(0, &[z.to_bits(), 0, 0, 0]);
            l.set_viewport(Some(Viewport {
                x: (tile * TILE) as f32,
                y: 0.0,
                width: TILE as f32,
                height: 1.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }));
            l.draw_instanced(3, 1, 0, 0).unwrap();
        }
        l.set_compute_pipeline(&affine);
        l.set_compute_root_view(1, pool.va(numbers));
        for k in 0..2 {
            l.set_compute_root_constants(0, &[n as u32 + 2, 10 * n as u32 + k as u32]);
            l.set_compute_root_view(2, pool.va(result(n, k)));
            match k {
                0 => l.dispatch(1, 1, 1),
                _ => l.dispatch_indirect(pool.va(groups)),
            }
            .unwrap();
        }
        let l = Rc::new(l);
        h.execute_held(
            &q,
            &[&*l],
            Some(std::slice::from_ref(&l)),
            &[],
            &[(&f, n as u64 + 1)],
        )
        .unwrap();
        let signal = [(&behind, n as u64 + 1)];
        h.execute_held(&q, &[], Some(&[]), &[], &signal).unwrap();
        ahead.push((color, Rc::downgrade(&l)));
    }
    assert_eq!(h.held(), AHEAD, "the encode thread has read nothing yet");
    assert_eq!(h.away(), if later { AHEAD } else { 0 });
    assert!(ahead.iter().all(|(_, list)| list.upgrade().is_some()));
    assert!(
        !h.backend.wait(&behind, 1, 50),
        "a signal went by the work before it"
    );

    drop(release);
    assert!(
        h.backend.wait(&behind, AHEAD as u64, 10_000),
        "GPU did not finish"
    );
    assert_eq!(h.backend.completed(&f), AHEAD as u64);
    for (n, (color, _)) in ahead.iter().enumerate() {
        let mut out = vec![0u8; W * 4];
        h.backend.read_texture(color, 0, 0, &mut out, W * 4, 0);
        for x in 0..W {
            let want = if x / TILE == n {
                colour(n + 1)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            assert_eq!(
                out[x * 4..][..4],
                want.map(|c| (c * 255.0) as u8),
                "submission {n}, column {x}"
            );
        }
        for k in 0..2 {
            let got: Vec<u32> = pool.read(result(n, k), 64);
            let want = (0..64).map(|i| i * (n as u32 + 2) + 10 * n as u32 + k as u32);
            assert!(
                got.iter().copied().eq(want),
                "submission {n}, dispatch {k}: {got:?}"
            );
        }
    }
    run(&h, &[&NativeList::default()]);
    assert_eq!(h.held(), 0, "all is read");
    assert!(ahead.iter().all(|(_, list)| list.upgrade().is_none()));
    drop((views, smp));
}

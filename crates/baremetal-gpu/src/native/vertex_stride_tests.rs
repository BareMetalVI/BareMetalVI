//! `BAREMETAL_VERTEX_STRIDE` without GPU work: how the title's fade was read, when a draw takes the
//! open form, and how that comes to be made.

use super::addr_tests::title;
use super::rect_tests::described;
use super::texture_tests::{pool, stage_in_pipeline};
use crate::native::draw_corners::whole;
use crate::native::glue::{self, with_list, with_title};
use crate::native::host::NativeHost;
use crate::native::list::{Binding, Cmd, NativeList};
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::native::shaders::translate;
use crate::native::vertex_stride::{FADES, again, layout_streams, pair};
use crate::native::vertex_tests::Capture;
use crate::object::{This, slot};
use baremetal_backend::resources::*;
use baremetal_shader::native::synthetic;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// The title's fade: a strip of four corners, of which the layout names a position and a colour, 16
/// bytes. In its buffer they lie 24 bytes apart.
#[test]
fn a_fade_is_a_whole_rectangle_only_by_the_stride_bound() {
    let state = described(&[(c"POSITION", 6, 0), (c"COLOR", 28, 12)]);
    let reads = ["POSITION", "COLOR"].map(|name| (name.to_owned(), 0));
    let (attributes, closed) = state.vertex_layout(&reads).unwrap();
    let corner = |x, y| [x, y, 0.0, 1.0, 0.5, 0.5];
    let memory = [
        corner(-1.0, 1.0),
        corner(1.0, 1.0),
        corner(-1.0, -1.0),
        corner(1.0, -1.0),
    ]
    .concat();
    let read = |stride: usize| -> Vec<[f32; 3]> {
        (0..4)
            .map(|n| std::array::from_fn(|k| memory[n * stride / 4 + k]))
            .collect()
    };
    assert!(
        !whole(true, &read(closed[0].stride)),
        "by the end of the layout"
    );
    assert!(whole(true, &read(24)), "by the stride bound");

    let strides = |strip, open| {
        let mut streams = closed.clone();
        streams[0].stride *= if strip { 3 } else { 1 };
        let layout = layout_streams(&attributes, &mut streams, strip, open);
        (layout[0].stride, streams[0].stride)
    };
    assert_eq!(
        strides(false, false),
        (16, 16),
        "the first form keeps the layout's"
    );
    assert_eq!(strides(false, true), (16, STRIDE_OF_DRAW));
    assert_eq!(
        strides(true, true),
        (16, 48),
        "a rectangle strip's offsets hold the stride too"
    );
}

#[test]
fn a_draw_that_meets_another_stride_asks_for_the_open_form_and_takes_it_once_made() {
    let host = NativeHost::new(Capture::default());
    host.met_strides.borrow_mut().repair = false; // as `count` starts it, whatever the environment says
    let pool = PoolInfo {
        id: 1,
        base: 0x40000,
        len: 0x4000,
        memory_entry: None,
    };
    host.memory().mapped(0x80000, pool.len, &pool, 0);
    let (first, open) = (Rc::new(()), Rc::new(()));
    let layout = || {
        [(0, 16), (1, 8)]
            .map(|(slot, stride)| VertexStream {
                slot,
                stride,
                per_instance: false,
                constant: false,
            })
            .to_vec()
    };
    // The pipeline and the strides that a draw from two buffers of the strides `bound` is encoded with.
    let draw = |binding: Binding, bound: [u32; 2]| {
        let mut list = NativeList::default();
        list.set_graphics_pipeline(&first, Topology::TriangleStrip);
        list.set_graphics_binding(Some(Rc::new(binding)));
        list.set_render_targets(&[Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 1, 1))], None);
        for (slot, stride) in bound.into_iter().enumerate() {
            list.set_vertex_buffer_sized(slot, 0x80100, 96, stride);
        }
        list.draw_instanced(4, 1, 0, 0).unwrap();
        host.execute(&(), &[&list], &[], &[]).unwrap();
        host.backend.forms.borrow_mut().pop().expect("the draw")
    };
    let plain = |bound| {
        draw(
            Binding {
                streams: layout(),
                ..Default::default()
            },
            bound,
        )
    };
    let asked = || host.met_strides.borrow().asked.len();
    let own = (Rc::as_ptr(&first) as usize, vec![None, None]);

    assert_eq!(plain([24, 8]), own, "`count` only counts");
    host.met_strides.borrow_mut().repair = true;
    assert_eq!(
        draw(Binding::default(), [24, 8]),
        own,
        "a guessed pipeline is made for the strides bound"
    );
    assert_eq!(
        draw(
            Binding {
                streams: layout(),
                rect_strip: true,
                ..Default::default()
            },
            [24, 8]
        ),
        own
    );
    assert_eq!(plain([16, 8]), own, "the layout's strides");
    assert_eq!(plain([0, 8]), own, "a stride of 0 alone");
    assert_eq!(asked(), 0);
    for _ in 0..2 {
        assert_eq!(plain([24, 8]), own, "the open form is still to be made");
        assert_eq!(asked(), 1);
    }

    host.met_strides
        .borrow_mut()
        .forms
        .insert(own.0, (first.clone(), Some(open.clone())));
    let opened = |strides: [u32; 2]| (Rc::as_ptr(&open) as usize, strides.map(Some).to_vec());
    assert_eq!(plain([24, 8]), opened([24, 8]));
    assert_eq!(
        plain([32, 0]),
        opened([32, 8]),
        "beside it a stride of 0 stays the layout's"
    );
    assert_eq!(
        plain([16, 8]),
        own,
        "a draw of the layout's strides stays with the first form"
    );
}

/// On the title's own way, from the draw that meets another stride to the open form: every recording
/// gets the first form meanwhile, and nothing of the title's is put off.
#[test]
fn the_open_form_is_made_while_the_title_records_with_the_first() {
    let Some(pool) = pool(9207, 4) else { return };
    with_title(|t| {
        t.draw_strides = true;
        t.host.met_strides.borrow_mut().repair = true;
    });
    // R16G16B16A16_FLOAT: no other test has made this pipeline, without the strides of its layout.
    let rt = crate::resource::test_texture_at(
        pool.va(0),
        (16, 16),
        1,
        10,
        baremetal_formats::texture::Swizzle::SW_64KB_R_X.0,
        1,
    );
    let pipeline = stage_in_pipeline(10);
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipeline);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(
        list,
        1,
        &handle,
        0,
        std::ptr::null(),
    );
    glue::topology(list, 5);
    // Four corners 24 bytes apart, where the layout ends at 16.
    let view = [pool.va(0x8000), 96 | 24 << 32];
    // SAFETY: the title's own form of a view: address, size and stride.
    glue::vertex_buffers(list, 0, 1, unsafe {
        std::slice::from_raw_parts(view.as_ptr().cast(), 1)
    });

    let looked_up =
        || with_title(|t| t.console_pipes.keys().any(|k| k.0 == pipeline as usize)).unwrap();
    let mut first = None;
    let start = Instant::now();
    loop {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "the pipelines did not compile"
        );
        let before = with_list(list, |_, l| l.list.cmds.len()).unwrap();
        glue::draw(list, 4, 1, 0, 0);
        let taken = with_list(list, |t, l| {
            let cmd = l.list.cmds.last().filter(|_| l.list.cmds.len() > before);
            let Some(cmd @ Cmd::Draw { pso, .. }) = cmd else {
                assert!(first.is_none(), "a draw is dropped for the open form");
                return false;
            };
            let (first, put_off) = first.get_or_insert_with(|| (pso.clone(), t.shaders.put_off));
            assert!(Rc::ptr_eq(pso, first));
            assert_eq!(t.shaders.put_off, *put_off);
            let taken = t.host.met_strides.borrow_mut().meets(cmd);
            let met = t.host.met_strides.borrow();
            assert_eq!(met.asked.len(), usize::from(!taken));
            assert_eq!(
                std::ptr::eq(met.form(pso, taken), &**pso),
                !taken,
                "the open form is another pipeline"
            );
            taken
        });
        if taken.unwrap() {
            break;
        }
        // The present.
        if first.is_some() {
            assert!(looked_up());
            with_title(again);
            assert!(!looked_up());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    glue::pipeline_released(pipeline);
    with_title(|t| {
        t.draw_strides = false;
        *t.host.met_strides.borrow_mut() = Default::default();
    });
}

#[test]
fn a_fade_has_its_open_form_from_its_first_recording_on() {
    let Some(mut t) = title() else { return };
    t.draw_strides = true;
    let (vs, ps) = (
        translate(&synthetic::rect_vertex()).unwrap(),
        translate(&synthetic::rect_pixel()).unwrap(),
    );
    let state = described(&[(c"POSITION", 16, 0), (c"TEXCOORD", 16, 8)])
        .with_targets(vec![Format::Rgba8Unorm], None);
    let made = t.render_pipe(&vs, Some(&ps), &state, "the first form");
    let mut recorded = |repair, name: &str| {
        t.host.met_strides.borrow_mut().repair = repair;
        pair(&mut t, &vs, Some(&ps), &state, name, &made);
        let met = t.host.met_strides.borrow();
        (
            met.asked.len(),
            met.forms.values().filter(|f| f.1.is_some()).count(),
        )
    };
    let fade = &format!("vertex {} pixel 0", FADES[0]);
    assert_eq!(recorded(false, fade), (0, 0), "`count` makes none");
    assert_eq!(
        recorded(true, "vertex 0 pixel 0"),
        (0, 0),
        "another program waits for its draws to ask"
    );
    for _ in 0..2 {
        assert_eq!(recorded(true, fade), (0, 1));
    }
}

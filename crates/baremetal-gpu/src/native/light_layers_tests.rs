//! Light volumes drawn over one another into a layer each ([`crate::native::light_layers`]) reach
//! the pixels they reach without layers. Programs of our own; skipped without the Metal Shader
//! Converter.

use super::addr_tests::{Fixture, VA_A, halves, title};
use crate::native::light_layers::{MOST, STEP};
use crate::native::list::{Binding, NativeList};
use crate::native::shaders::{self, binds_alike};
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use baremetal_backend::resources::{GraphicsBackend, Topology, Viewport};
use baremetal_metal::metal::Metal;
use baremetal_shader::native::synthetic::instance_count_pair;
use std::rc::Rc;

type Drawing = (Rc<<Metal as GraphicsBackend>::RenderPipeline>, Option<Rc<Binding>>);

/// Lights over the whole grid of tiles, the pixels of each counted in the eight dwords at `at`;
/// `first`: in layers from that one on.
fn lights(t: &mut Title<Metal>, at: u32, first: Option<u32>) -> Drawing {
    let (vertex, pixel) = instance_count_pair(at);
    let (plain, ps) = (shaders::translate(&vertex).unwrap(), shaders::translate(&pixel).unwrap());
    let layered = first.map(|first| shaders::translate_layers(&vertex, STEP, first).unwrap());
    assert!(layered.as_ref().is_none_or(|l| binds_alike(&plain, l)));
    let mut state = Graphics::default().with_targets(vec![], None);
    state.layer_step = if first.is_some() { STEP } else { 0 };
    match t.render_pipe(layered.as_ref().unwrap_or(&plain), Some(&ps), &state, "counted lights") {
        Pipe::Render(pso, binding) => (pso, binding),
        _ => panic!("{:?}", t.shaders),
    }
}

/// Every light reaches the same pixels in a layer of its own as over the others. The two forms
/// count in different places here, which shows the one that ran: the one with layers only with
/// the switch on, for no more lights than there are layers, and if every draw of the pass has it.
#[test]
fn lights_in_layers_of_their_own_reach_the_same_pixels() {
    const POOL_AT_VA_A: usize = 0x2_0000;
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [point, spot, other] = [0, 32, 128].map(|at| lights(&mut t, at, None));
    for (plain, at, first) in [(&point, 64, 0), (&spot, 96, 3)] {
        let layered = lights(&mut t, at, Some(first)).0;
        t.host.light_layers.borrow_mut().add(&plain.0, layered);
    }
    let counted = |on: bool, draws: &[(&Drawing, u32)]| -> Vec<u32> {
        t.host.light_layers.borrow_mut().on = on;
        f.put(POOL_AT_VA_A, &[0u32; 40]);
        let mut list = NativeList::default();
        list.set_render_targets(&[], None);
        list.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: 27.0, height: 15.0, min_depth: 0.0, max_depth: 1.0 }));
        for ((pso, binding), instances) in draws {
            list.set_graphics_pipeline(pso, Topology::Triangles);
            list.set_graphics_binding(binding.clone());
            list.set_graphics_root_constants(0, &halves(VA_A));
            list.draw_instanced(3, *instances, 0, 0).unwrap();
        }
        super::run(&t.host, &[&list]);
        f.get(POOL_AT_VA_A, 40)
    };
    // Four times each pixel on an M5: such a program runs for every sample.
    let once = counted(false, &[(&point, 1)])[0];
    assert!(once >= 27 * 15, "{once} runs for a light over the whole grid");
    let each = |n: u32| (0..8).map(move |i| once * (n / 8 + u32::from(i < n % 8)));
    let expected = |parts: [u32; 5]| -> Vec<u32> { parts.into_iter().flat_map(each).collect() };
    assert_eq!(counted(false, &[(&point, 7), (&spot, 5)]), expected([7, 5, 0, 0, 0]), "off");
    assert_eq!(counted(true, &[(&point, 7), (&spot, 5)]), expected([0, 0, 7, 5, 0]), "in layers");
    assert_eq!(counted(true, &[(&point, 7), (&other, 5)]), expected([7, 0, 0, 0, 5]), "a draw without the form");
    assert_eq!(counted(true, &[(&point, MOST / STEP + 1)]), expected([MOST / STEP + 1, 0, 0, 0, 0]), "too many");
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

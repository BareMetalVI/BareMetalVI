//! `BAREMETAL_LIGHT_LAYERS`: a target layer for each light of the title's light passes.
//!
//! Such a pass draws the volumes of all lights over one another into a grid of screen tiles, with
//! no target: the pixel program notes in buffers which tiles and depths a light reaches. This GPU
//! runs the fragments of one pixel one after the other, whatever they write, so such a pass takes
//! 0.8 ms with the GPU nearly empty. Fragments of different layers do not wait for each other: a
//! test pass of the same shape took 0.14 ms. So each vertex program is made a second time, to put
//! every light into a layer of its own (`Options::instance_layers`); nothing else changes.

use super::ab::Switch;
use super::shaders::binds_alike;
use super::state::Graphics;
use super::title::Pipe;
use baremetal_backend::resources::{Draw, DrawCall, GraphicsBackend};
use baremetal_core::fast_hash::HashMap;
use baremetal_core::switches::{AB_SCHEDULE, LIGHT_LAYERS};
use baremetal_metal::frame_time::{self, Metric};
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use std::rc::Rc;
use std::sync::Arc;

/// The pixel programs whose writes give the same memory in any order: ors, minimums, maximums and
/// stores of one constant, and none reads what another fragment wrote.
const ANY_ORDER: [&str; 1] = ["5ad3a82b1c3cc63a"];
/// The vertex programs drawn with them: point, area, spot and capsule lights, a draw each. Its
/// place is a program's first layer, so the draws share none.
const VOLUMES: [&str; 4] = ["a67d0bcde30cead3", "2ddb7155cc11676b", "7f4b62129572a14d", "445209c4ba12b9b4"];
pub(super) const STEP: u32 = VOLUMES.len() as u32;
/// The most layers a pass can have on every GPU family.
pub(super) const MOST: u32 = 2048;

/// The second form of a pipeline, by the address of the title's, which stays here so that no other
/// pipeline gets that address.
pub(super) type Forms<P> = HashMap<usize, (Rc<P>, Rc<P>)>;

/// The pipelines made in both forms.
pub(super) struct Layers<P> {
    pub(super) on: bool,
    /// The ones with layers. Submissions whose passes are still to be made have them too (`frozen`).
    made: Rc<Forms<P>>,
}

impl<P> Default for Layers<P> {
    fn default() -> Self {
        Layers { on: LIGHT_LAYERS.on(), made: Rc::default() }
    }
}

impl<P> Layers<P> {
    /// Whether a run may use them: the switch is on, or a phase of the schedule sets it.
    fn wanted(&self) -> bool {
        self.on || AB_SCHEDULE.var().is_ok_and(|s| s.contains("LIGHT_LAYERS"))
    }

    pub(super) fn add(&mut self, title: &Rc<P>, layered: Rc<P>) {
        Rc::make_mut(&mut self.made).insert(Rc::as_ptr(title) as usize, (title.clone(), layered));
    }

    /// What a submission's passes are [`spread`] with, if at all.
    pub(super) fn forms(&self) -> Option<Rc<Forms<P>>> {
        (!self.made.is_empty() && Switch::LightLayers.enabled(self.on)).then(|| self.made.clone())
    }
}

/// Lets a pass without targets draw each light into a layer of its own, if every draw of it
/// has a pipeline for that.
pub(super) fn spread<'a, B: GraphicsBackend>(made: &'a Forms<B::RenderPipeline>, draws: &mut [Draw<'a, B>]) {
    let layered = |d: &Draw<'a, B>| made.get(&(std::ptr::from_ref(d.pipeline) as usize)).map(|(_, p)| &**p);
    let lights = draws.iter().map(|d| match d.call {
        DrawCall::Arrays { instance_count, .. } | DrawCall::Indexed { instance_count, .. }
            if d.indirect.is_none() && instance_count <= MOST / STEP && layered(d).is_some() =>
        {
            Some(u64::from(instance_count))
        }
        _ => None,
    });
    let Some(lights) = lights.sum::<Option<u64>>().filter(|&lights| lights > 1) else { return };
    for d in draws {
        d.pipeline = layered(d).unwrap_or(d.pipeline);
    }
    frame_time::count(Metric::LightLayersPasses, 1);
    frame_time::count(Metric::LightLayers, lights);
}

/// Makes the form with layers of the title's pipeline `made`, if it draws lights as above.
/// One that is put off is asked for again with the title's own.
pub(super) fn pair(
    t: &mut super::glue::MetalTitle,
    stages: &[(&'static str, Arc<crate::pipeline::Shader>)],
    vs: &HostShader,
    ps: Option<&HostShader>,
    graphics: &Graphics,
    made: &Pipe<Metal>,
) {
    let Pipe::Render(title, _) = made else { return };
    if !t.host.light_layers.borrow().wanted() || !matches!(graphics.color_formats(), Ok(c) if c.is_empty()) || !matches!(graphics.depth_format(), Ok(None)) {
        return;
    }
    let shader = |stage| stages.iter().find(|s| s.0 == stage).map(|s| &s.1);
    let (Some(volume), Some(pixel)) = (shader("vertex"), shader("pixel")) else { return };
    let Some(first) = VOLUMES.iter().position(|&h| h == volume.hash) else { return };
    if !ANY_ORDER.iter().any(|&h| h == pixel.hash) {
        return;
    }
    let name = format!("vertex {} pixel {} with layers", volume.hash, pixel.hash);
    let layered = match volume.translate_layers(STEP, first as u32) {
        Ok(layered) if binds_alike(vs, &layered) => layered,
        Ok(_) => return t.refused_translation(&name, "it binds other resources than without them".into()),
        Err(e) => return t.refused_translation(&name, e),
    };
    let mut graphics = graphics.clone();
    graphics.layer_step = STEP;
    if let Pipe::Render(layered, _) = t.render_pipe(&layered, ps, &graphics, &name) {
        tracing::info!(name, first, "a light volume pipeline that also draws in layers");
        t.host.light_layers.borrow_mut().add(title, layered);
    }
}

//! `BAREMETAL_VERTEX_STRIDE`: a draw steps through a vertex buffer by the stride the title bound.
//!
//! In D3D12 the stride belongs to the bound view. A Metal pipeline has one of its own, and the host
//! took it from the title's layout: where the last element ends. A buffer with more in it than the
//! program reads was read at the wrong places. The title's fade binds 24 bytes a corner of which the
//! layout names 16, and half the screen or all of it stayed bright.
//!
//! With the switch a pipeline that meets a buffer of another stride is made a second time, its open
//! form, which leaves the strides to its draws. A draw asks for it ([`Met::meets`]), the present after
//! it forgets the title's lookups of that pipeline ([`again`]), and the next recording that looks it up
//! starts the compile beside the picture ([`pair`]); until it is there the draws keep the first form.
//! The fade itself ([`FADES`]) has both from its first recording on.
//! All other pipelines stay as they are, on disk too.

use super::ab::Switch;
use super::glue::{MetalTitle, presents};
use super::list::{Binding, Cmd};
use super::state::Graphics;
use super::title::{Pipe, why};
use baremetal_backend::resources::{
    DrawCall, GraphicsBackend, STRIDE_OF_DRAW, VertexAttr, VertexStream,
};
use baremetal_core::fast_hash::HashMap;
use baremetal_core::switches::VERTEX_STRIDE;
use baremetal_metal::frame_time::{Metric, count};
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use std::rc::Rc;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

/// The streams `attributes` read, with the strides of the title's layout; `open`: `streams` leave
/// them to the draws from here on. A rectangle strip keeps its own: its offsets hold the stride too.
// shortcut: such strips are only listed. If the list names one, give each corner a stream of its own.
pub(super) fn layout_streams(
    attributes: &[VertexAttr],
    streams: &mut [VertexStream],
    strip: bool,
    open: bool,
) -> Vec<VertexStream> {
    streams
        .iter_mut()
        .filter(|s| attributes.iter().any(|a| a.slot == s.slot))
        .map(|s| {
            let mut layout = *s;
            if strip {
                layout.stride /= 3;
            } else if open {
                s.stride = STRIDE_OF_DRAW;
            }
            layout
        })
        .collect()
}

/// What a draw with the open form steps by in `slot`, if its program reads that: `bound`.
// shortcut: a bound stride of 0 (in D3D12 every vertex reads the same) keeps the layout's, as
// Apple does not say what it does. Pass it on if the list names one and the chip's test allows it.
pub(super) fn of_draw(b: &Binding, slot: usize, bound: u32) -> Option<u32> {
    let layout = b.streams.iter().find(|s| s.slot == slot)?;
    Some(if bound == 0 {
        layout.stride as u32
    } else {
        bound
    })
}

/// The vertex programs of the title's fade: their open form is made with the first, and waited for as
/// that is.
pub(super) const FADES: [&str; 1] = ["917d53a9b5194250"];

/// The open form of a pipeline once it is made, by the address of the first, which stays here so that
/// no other pipeline gets that address.
pub(super) type Forms<P> = HashMap<usize, (Rc<P>, Option<Rc<P>>)>;

/// What a draw is encoded with: the open form of `first` if its preparation gave it strides.
pub(super) fn form<'a, P>(forms: &'a Forms<P>, first: &'a Rc<P>, strides: bool) -> &'a P {
    let open = || forms.get(&(Rc::as_ptr(first) as usize))?.1.as_ref();
    strides.then(open).flatten().unwrap_or(first)
}

/// The pipelines that met a buffer of another stride than their layout's.
pub(super) struct Met<P> {
    /// Started with `1`: their draws take the open form, but for the phases of a schedule without it.
    pub(super) repair: bool,
    /// Submissions whose passes are still to be made have it too (`frozen`): a change makes it anew.
    pub(super) forms: Rc<Forms<P>>,
    /// Those whose open form is still to be made.
    pub(super) asked: Vec<Rc<P>>,
}

impl<P> Default for Met<P> {
    fn default() -> Self {
        Met {
            repair: VERTEX_STRIDE.value() == "1",
            forms: Rc::default(),
            asked: Vec::new(),
        }
    }
}

impl<P> Met<P> {
    /// Whether the draw takes the open form. One with a buffer of another stride than the layout's is
    /// counted and listed, and the first of its pipeline asks for that form.
    pub(super) fn meets<B: GraphicsBackend<RenderPipeline = P>>(&mut self, cmd: &Cmd<B>) -> bool {
        let Cmd::Draw {
            pso,
            binding: Some(b),
            vertex,
            records,
            ..
        } = cmd
        else {
            return false;
        };
        let (mut differs, mut open) = (false, false);
        for s in &b.streams {
            let Some(&(.., bound)) = vertex.iter().find(|v| v.0 == s.slot) else {
                continue;
            };
            if bound as usize != s.stride {
                note(cmd, s, bound);
                differs = true;
                open |= bound != 0 && !b.rect_strip;
            }
        }
        if !differs {
            return false;
        }
        count(Metric::StridesDiffer, u64::from(records.1));
        if !open || !Switch::VertexStride.enabled(self.repair) {
            return false;
        }
        if !self.ask(pso) {
            return false;
        }
        count(Metric::StridesRepaired, u64::from(records.1));
        true
    }

    /// Whether the open form of `first` is there. Asked for if nobody has.
    fn ask(&mut self, first: &Rc<P>) -> bool {
        let at = Rc::as_ptr(first) as usize;
        if let Some((_, open)) = self.forms.get(&at) {
            return open.is_some();
        }
        self.asked.push(first.clone());
        self.insert(first, None);
        false
    }

    pub(super) fn insert(&mut self, first: &Rc<P>, open: Option<Rc<P>>) {
        let at = Rc::as_ptr(first) as usize;
        Rc::make_mut(&mut self.forms).insert(at, (first.clone(), open));
    }
}

/// Forgets the title's lookups of the pipelines whose open form is still to be made, so that the next
/// recording comes to [`pair`]. Once a picture. It makes no pipeline itself: the title's object is
/// sure to be alive only while the title records with it.
pub(super) fn again(t: &mut MetalTitle) {
    /// Each of the title's objects costs a walk through the published pipelines.
    const AT_ONCE: usize = 4;
    let mut met = t.host.met_strides.borrow_mut();
    let asked: Vec<_> = met.asked.iter().take(AT_ONCE).cloned().collect();
    if asked.is_empty() {
        return;
    }
    // One that the title never draws again does not hold up the rest.
    met.asked.rotate_left(asked.len());
    let mut keys = Vec::new();
    t.console_pipes.retain(|(key, _), p| {
        let again = matches!(p, Pipe::Render(p, _) if asked.iter().any(|a| Rc::ptr_eq(a, p)));
        if again {
            keys.push(*key);
        }
        !again
    });
    for key in keys {
        super::list_local::forget_pipeline(key);
    }
}

/// Makes the open form of the title's pipeline `made` if a draw asked for it, beside the picture: one
/// that is still being compiled is asked for again. A fade's is asked for here.
pub(super) fn pair(
    t: &mut MetalTitle,
    vs: &HostShader,
    ps: Option<&HostShader>,
    graphics: &Graphics,
    name: &str,
    made: &Pipe<Metal>,
) {
    let Pipe::Render(first, _) = made else { return };
    let fade = FADES.iter().any(|vertex| name.contains(vertex));
    {
        let mut met = t.host.met_strides.borrow_mut();
        if fade && met.repair {
            met.ask(first);
        }
        if !met.asked.iter().any(|a| Rc::ptr_eq(a, first)) {
            return;
        }
    }
    let mut graphics = graphics.clone();
    graphics.open_strides = true;
    // Not counted as the title's own: one put off here would put off the title's too.
    let own = (t.shaders.clone(), t.compile_wait);
    if !fade {
        t.compile_wait = Duration::ZERO;
    }
    t.shaders.quiet = true;
    let open = t.render_pipe(vs, ps, &graphics, &format!("{name} with open strides"));
    (t.shaders, t.compile_wait) = own;
    if matches!(open, Pipe::Refused(why) if why::is_put_off(why)) {
        return;
    }
    let mut met = t.host.met_strides.borrow_mut();
    met.asked.retain(|a| !Rc::ptr_eq(a, first));
    if let Pipe::Render(open, _) = open {
        tracing::info!(name, "a pipeline that also leaves the strides to its draws");
        met.insert(first, Some(open));
    }
}

/// The draws of one pipeline from buffers of one stride that is not the layout's.
#[derive(Debug)]
struct Case {
    program: String,
    slot: usize,
    layout: usize,
    bound: u32,
    per_instance: bool,
    /// A rectangle strip: not repaired.
    strip: bool,
    colors: usize,
    depth: bool,
    draws: u64,
    /// The fewest and the most of a draw, and the most instances.
    vertices: [u32; 2],
    instances: u32,
    /// The largest viewport.
    size: [u32; 2],
    /// The first and the last picture.
    pictures: [u64; 2],
}

const MOST: usize = 256;
/// By the pipeline's address, slot and stride bound; and the draws of cases past [`MOST`]. Not in the
/// host, whose lock the end of a run does not wait for.
static CASES: LazyLock<Mutex<(HashMap<(usize, usize, u32), Case>, u64)>> = LazyLock::new(|| {
    Mutex::new((
        HashMap::with_capacity_and_hasher(MOST, Default::default()),
        0,
    ))
});

/// Lists a draw from a buffer of the stride `bound` where the layout has that of `s`.
fn note<B: GraphicsBackend>(cmd: &Cmd<B>, s: &VertexStream, bound: u32) {
    let Cmd::Draw {
        pso,
        binding: Some(b),
        targets,
        state,
        call,
        records,
        ..
    } = cmd
    else {
        return;
    };
    let (cases, more) = &mut *CASES.lock().unwrap_or_else(|e| e.into_inner());
    let key = (Rc::as_ptr(pso) as usize, s.slot, bound);
    if cases.len() == MOST && !cases.contains_key(&key) {
        *more += u64::from(records.1);
        return;
    }
    let (vertices, instances) = match *call {
        DrawCall::Arrays {
            vertex_count: n,
            instance_count: i,
            ..
        }
        | DrawCall::Indexed {
            index_count: n,
            instance_count: i,
            ..
        } => (n, i),
        _ => (0, 0),
    };
    let size = state
        .viewport
        .map_or([0; 2], |v| [v.width as u32, v.height as u32]);
    let case = cases.entry(key).or_insert_with(|| Case {
        program: b.name.to_string(),
        slot: s.slot,
        layout: s.stride,
        bound,
        per_instance: s.per_instance,
        strip: b.rect_strip,
        colors: targets.color.len(),
        depth: targets.depth.is_some(),
        draws: 0,
        vertices: [vertices; 2],
        instances,
        size,
        pictures: [presents(); 2],
    });
    case.draws += u64::from(records.1);
    case.vertices = [
        case.vertices[0].min(vertices),
        case.vertices[1].max(vertices),
    ];
    case.instances = case.instances.max(instances);
    case.size = case.size.max(size);
    case.pictures[1] = presents();
}

/// Logs the cases of the run, those with the most draws first.
pub fn log() {
    let (cases, more) = &*CASES.lock().unwrap_or_else(|e| e.into_inner());
    let mut cases: Vec<&Case> = cases.values().collect();
    cases.sort_by_key(|c| std::cmp::Reverse(c.draws));
    for case in cases {
        tracing::warn!("vertex strides: {case:?}");
    }
    if *more > 0 {
        tracing::warn!(
            draws = more,
            "vertex strides: of cases past the {MOST} listed"
        );
    }
}

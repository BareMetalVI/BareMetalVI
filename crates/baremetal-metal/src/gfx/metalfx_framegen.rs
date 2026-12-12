//! `BAREMETAL_FRAME_GENERATION=1`: after the temporal upscaler, MetalFX's frame interpolator
//! writes one in-between frame from the inputs the upscaler read, into a private RGB9E5Float
//! texture the same size as the upscaler's output. Presentation shows it after the base frame
//! (twice the displayed frames, one frame of latency); the HUD planes are composited over both.
//!
//! The ordering is the upscaler's (#745): a blit gate waits for the encoders before (`Order`)
//! and updates a fresh `MTLFence`, the interpolator waits for that fence, and a closing compute
//! encoder waits for it and updates `Order` for what follows. The backend's own `Fence` is a
//! shared event, not the `MTLFence` MetalFX takes, so the fence is made here per encode, as the
//! upscaler's is. A new interpolator or output is never made while a command buffer that used
//! the old one is still in flight (#745). The interpolator and its output are one pair: made
//! together, cleared together on any failure, so the next encode remakes both (flight permitting)
//! instead of using a stale half. If anything fails — or the pass does not carry the title's
//! jitter, reset flag and camera parameters (none are threaded on the draw-target path, and no
//! camera parameters anywhere yet, #745) — the encode refuses fail-closed, presentation degrades
//! to the base frame alone, and the reason is said once with the refusal counted.

use super::*;
use crate::metalfx_frameinterpolator::{
    FrameInterpolator, FrameInterpolatorDesc, FrameInterpolatorFrame,
};
use std::time::Instant;

type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// A private-storage 2D texture for the interpolator's output (MetalFX writes private
/// storage only), mirroring `Gfx::create_texture` with private storage.
fn create_private_texture(
    dev: &ProtocolObject<dyn MTLDevice>,
    format: Format,
    width: usize,
    height: usize,
    usage: MTLTextureUsage,
) -> Result<Texture, String> {
    let td = MTLTextureDescriptor::new();
    td.setTextureType(MTLTextureType::Type2D);
    td.setPixelFormat(super::pixel_format(format));
    // SAFETY: plain size properties of a fresh descriptor; Metal validates them at creation.
    unsafe {
        td.setWidth(width);
        td.setHeight(height);
        td.setMipmapLevelCount(1);
        td.setArrayLength(1);
    }
    td.setUsage(usage);
    td.setStorageMode(MTLStorageMode::Private);
    let tex = dev
        .newTextureWithDescriptor(&td)
        .ok_or("newTextureWithDescriptor failed")?;
    let gpu_id = super::resource_id(tex.gpuResourceID());
    let root_ptr = Retained::as_ptr(&tex) as *const u8 as usize;
    let meta = super::TextureMeta {
        ty: MTLTextureType::Type2D,
        mtl_format: super::pixel_format(format),
        width,
        height,
        slices: 1,
        mip_levels: 1,
        sample_count: 1,
        is_buffer: false,
        has_parent: false,
    };
    Ok(Texture {
        tex,
        gpu_id,
        root_ptr,
        can_write: usage.contains(MTLTextureUsage::ShaderWrite),
        format,
        meta,
        alive: crate::metal::Alive::new(),
        target_layers: 1,
        present_view: Default::default(),
        views: Default::default(),
    })
}

/// The interpolator and its private output for the sizes and formats last seen, the command
/// buffers still in flight, the descriptor MetalFX refused (so it is not tried again), and when
/// the previous frame was encoded (its delta time).
#[derive(Default)]
pub(crate) struct FrameGenState {
    interpolator: Option<(FrameInterpolatorDesc, FrameInterpolator)>,
    /// The private texture the last interpolated frame was written into.
    pub(crate) output: Option<Rc<Texture>>,
    flight: Vec<Cb>,
    refused_desc: Option<FrameInterpolatorDesc>,
    /// A refusal or failure was already warned about.
    said: bool,
    last: Option<Instant>,
    /// Interpolated frames written, for the periodic report.
    pub(crate) written: u64,
    /// Encodes refused without writing (flight full, descriptor refused, a missing fence or
    /// encoder, jitter/reset/camera not threaded, an encode error): every silent return counts.
    pub(crate) refused: u64,
    /// Presents that found no interpolated frame to show (nothing written, or cleared after a
    /// refusal): the base frame stands alone.
    pub(crate) missed: u64,
    /// Interpolated frames presented after the base frame.
    pub(crate) presented: u64,
    /// Interpolated presents given up on for want of a drawable before the deadline.
    pub(crate) short: u64,
    /// The frame's colour, depth and motion vectors at the render size, as the submissions of
    /// the frame wrote them (a frame spans several).
    scene: Option<(Rc<Texture>, Rc<Texture>, Rc<Texture>)>,
    /// Identities of the colour/depth/motion textures of the last encoded frame: an identity
    /// change is the direct mode's scene-change signal for the history reset (host-side
    /// estimate, no title constant read).
    scene_ids: Option<(usize, usize, usize)>,
    /// Encodes whose frame reset the interpolator history (fresh interpolator, threaded reset,
    /// or direct mode's first frame/scene change): every-frame resets would show up here.
    pub(crate) resets: u64,
    /// Total CPU time spent inside the interpolator encode, microseconds, accumulated only
    /// while `BAREMETAL_TRACE_FRAME_TIME` is on (zero behaviour change when off);
    /// `encode_timed` counts the encodes that were timed. Reported by the periodic
    /// written-counter line so a run's log/run-summary carries the real-path encode cost,
    /// which the synthetic GPU-timestamp test cannot show for a live run.
    pub(crate) encode_cpu_us: u64,
    pub(crate) encode_timed: u64,
    /// Direct mode's private temporal-scaler output, written by the direct upscale pass and
    /// shown as the base frame; valid only while `direct_written` (consumed at presentation).
    pub(crate) direct_output: Option<Rc<Texture>>,
    /// The direct scaler wrote `direct_output` since the last presentation consumed it.
    pub(crate) direct_written: bool,
    /// Direct scaled frames presented as the base frame.
    pub(crate) direct_presented: u64,
}

impl FrameGenState {
    /// Warns about `error` once until the next success.
    fn warn(&mut self, error: &str) {
        if !std::mem::replace(&mut self.said, true) {
            tracing::warn!(%error, "metalfx framegen: frame generation disabled");
        }
    }

    /// Accumulates one timed encode's CPU time (called only while frame-time tracing is on).
    fn note_encode_cpu(&mut self, elapsed_us: u64) {
        self.encode_cpu_us += elapsed_us;
        self.encode_timed += 1;
    }

    /// Clears the interpolator/output pair together: a stale output presented after a failure
    /// is worse than none, and a kept interpolator with no output (or vice versa) must never be
    /// used — the next encode remakes the pair as one unit.
    fn clear_pair(&mut self) {
        self.interpolator = None;
        self.output = None;
    }

    /// Counts one refused encode, warns about `error` once until the next success, and reports
    /// all counters every 64 refusals (the periodic written report alone never fires on a path
    /// that refuses throughout, e.g. fail-closed for want of camera parameters).
    fn refuse(&mut self, error: &str) {
        self.refused += 1;
        self.warn(error);
        if self.refused.is_multiple_of(64) {
            tracing::info!(
                written = self.written,
                refused = self.refused,
                missed = self.missed,
                presented = self.presented,
                short = self.short,
                "metalfx framegen: counters"
            );
        }
    }
}

impl Metal {
    /// Encodes one interpolated frame into `cb` (no encoder open on it), or leaves the
    /// presentation at the base frame. The interpolator is made per input/output size and
    /// pixel formats; the pass's reset flag (and a freshly made interpolator) drops history.
    /// A pass without threaded jitter, reset or camera parameters refuses fail-closed (counted
    /// in `refused`), as does every other early return here — none of them panics or leaves a
    /// half-pair behind.
    pub(crate) fn encode_framegen(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &crate::resources::FrameGenPass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) {
        let mut st = self.metalfx_framegen.borrow_mut();
        st.flight.retain(|cb| cb.status().0 < 4);
        let (in_w, in_h) = pass.color.dimensions();
        let title_output = pass.output.dimensions();
        // Direct mode interpolates 1:1 at the render size: with a larger output the
        // interpolator writes only the input-sized content into the output's upper-left
        // region (measured: a quarter image at render scale 0.5), and the present pass
        // then stretches that quarter over the drawable. At 1:1 it fills its output whole
        // (`one_to_one_interpolation_fills_the_whole_output`) and the present pass stretches
        // it over the drawable as it does every source. The displayed base at the title
        // output's size is the direct temporal scaler's job, not the interpolator's.
        let [out_w, out_h] = interpolator_output_size(
            baremetal_core::switches::METALFX_DIRECT.on(),
            [in_w, in_h],
            [title_output.0, title_output.1],
        );
        let desc = FrameInterpolatorDesc {
            input: [in_w, in_h],
            output: [out_w, out_h],
            color: pass.color.metal().pixelFormat(),
            depth: pass.depth.metal().pixelFormat(),
            motion: pass.motion.metal().pixelFormat(),
            // The mapping the upscaler uses (#745): FidelityFX's output in R9G9B9E5.
            output_format: MTLPixelFormat::RGB9E5Float,
            ui_format: None,
        };
        // Fail closed rather than invent values: without the title's jitter, reset flag and
        // camera parameters the interpolator ghosts across cuts (#745). The pair is cleared so
        // no stale frame is presented for this base frame. METALFX_DIRECT=1 (measuring only)
        // instead uses host estimates so the interpolator writes frames on the final targets
        // without title FFX constants; ghosting risk documented at the switch, NOT title values.
        let (jitter, reset, camera) = match (pass.jitter, pass.reset, pass.camera) {
            (Some(jitter), Some(reset), Some(camera)) => (jitter, reset, camera),
            _ if baremetal_core::switches::METALFX_DIRECT.on() => {
                let (dj, dc) = direct_defaults();
                (
                    pass.jitter.unwrap_or(dj),
                    // No threaded reset to honour: the reset decision below is direct mode's
                    // first-frame/scene-change rule, not a reset on every frame.
                    pass.reset.unwrap_or(false),
                    pass.camera.unwrap_or(dc),
                )
            }
            _ => {
                st.clear_pair();
                st.refuse(missing_input(pass));
                return;
            }
        };
        // The pair is usable only whole and for this descriptor: an interpolator whose output
        // was cleared (or the reverse) is remade together below, never indexed into.
        let paired = matches!(&st.interpolator, Some((made, _)) if *made == desc) && st.output.is_some();
        let fresh = if paired {
            false
        } else {
            // Never make an interpolator while the old one's work is in flight (#745).
            if !st.flight.is_empty() {
                st.refuse("interpolator in flight; not remaking it yet");
                return;
            }
            if st.refused_desc == Some(desc) {
                st.refuse("descriptor refused by MetalFX");
                return;
            }
            st.clear_pair();
            let made = FrameInterpolator::new(&self.dev, desc).and_then(|fg| {
                let usage = fg.usage()[3];
                create_private_texture(&self.dev, Format::Rgb9e5Float, desc.output[0], desc.output[1], usage)
                    .map(|out| (fg, Rc::new(out)))
            });
            match made {
                Ok((fg, out)) => {
                    tracing::info!(
                        input = ?desc.input,
                        output = ?desc.output,
                        title_output = ?title_output,
                        direct = baremetal_core::switches::METALFX_DIRECT.on(),
                        "metalfx framegen: interpolator made"
                    );
                    st.interpolator = Some((desc, fg));
                    st.output = Some(out);
                    true
                }
                Err(error) => {
                    st.refused_desc = Some(desc);
                    st.clear_pair();
                    st.refuse(&error);
                    return;
                }
            }
        };
        let Some(output) = st.output.clone() else {
            // Unreachable while the pair is made and cleared as one unit; degrade counted
            // instead of panicking on a half-pair.
            st.clear_pair();
            st.refuse("interpolator/output pair missing");
            return;
        };
        let Some(fence) = self.dev.newFence() else {
            st.clear_pair();
            st.refuse("no fence");
            return;
        };
        let Some(gate) = cb.blitCommandEncoder().map(Encoding::new) else {
            st.clear_pair();
            st.refuse("no blit encoder for the gate");
            return;
        };
        if let Some(order) = order {
            order.wait_blit(&gate);
        }
        gate.updateFence(&fence);
        gate.end();
        // History reset rule: a threaded reset flag honours itself, a freshly made
        // interpolator always resets, and direct mode (no threaded flag) resets only on
        // its first frame (fresh, above) or when the scene textures' identities change -
        // generous at a scene change, never on every frame. Counted in `resets`.
        let ids = (
            Rc::as_ptr(&pass.color) as usize,
            Rc::as_ptr(&pass.depth) as usize,
            Rc::as_ptr(&pass.motion) as usize,
        );
        let scene_changed = st.scene_ids.is_some_and(|old| old != ids);
        st.scene_ids = Some(ids);
        let reset = if pass.reset.is_none() && baremetal_core::switches::METALFX_DIRECT.on() {
            reset || direct_reset(fresh, scene_changed)
        } else {
            reset || fresh
        };
        if reset {
            st.resets += 1;
        }
        let now = Instant::now();
        let delta_time = st
            .last
            .replace(now)
            .map(|last| now.duration_since(last).as_secs_f32().clamp(1.0 / 240.0, 1.0))
            .unwrap_or(1.0 / 60.0);
        let frame = FrameInterpolatorFrame {
            color: pass.color.metal(),
            depth: pass.depth.metal(),
            motion: pass.motion.metal(),
            output: output.metal(),
            ui: None,
            delta_time,
            // Threaded by the pass (refused above when absent): never invented here.
            near_plane: camera.near,
            far_plane: camera.far,
            field_of_view: camera.fov_degrees,
            aspect_ratio: in_w as f32 / in_h as f32,
            jitter,
            motion_scale: [1.0, 1.0],
            // The title clears depth to 0, the far plane (#745, E1.1).
            depth_reversed: true,
            reset,
            fence: Some(&fence),
            ui_composited: false,
        };
        // CPU time inside the interpolator encode, only while frame-time tracing is asked
        // for: the gate reads the switch fresh (as presentation reads its switches), and
        // with it off nothing is timed or accumulated.
        let encode_start = encode_timing_on().then(Instant::now);
        let encoded = match st.interpolator.as_ref() {
            Some((_, fg)) => fg.encode(cb, &frame),
            // The pair check above makes this unreachable; degrade counted, not a panic.
            None => Err("interpolator missing after the pair check".into()),
        };
        if let Some(start) = encode_start {
            st.note_encode_cpu(start.elapsed().as_micros() as u64);
        }
        st.flight.push(cb.retain());
        // Whatever follows waits for the interpolator, as after the upscaler (#745).
        if let Some(e) = cb.computeCommandEncoder() {
            e.waitForFence(&fence);
            if let Some(order) = order {
                order.update_compute(&e);
                order.barrier();
            }
            e.endEncoding();
        }
        match encoded {
            Ok(()) => {
                st.said = false;
                st.written += 1;
                if st.written.is_multiple_of(64) {
                    tracing::info!(
                        written = st.written,
                        refused = st.refused,
                        missed = st.missed,
                        presented = st.presented,
                        short = st.short,
                        encode_cpu_us = st.encode_cpu_us,
                        encode_timed = st.encode_timed,
                        "metalfx framegen: interpolated frames written"
                    );
                }
            }
            Err(error) => {
                // A stale interpolated frame is worse than none: present the base alone, and
                // clear the interpolator with its output so the next encode remakes the pair
                // whole (flight permitting) instead of meeting a half-pair.
                st.clear_pair();
                st.refuse(&error);
            }
        }
    }

    /// The frame-interpolation inputs of this submission's draws
    /// ([`crate::resources::ResourceBackend::framegen_pass`]): the colour, depth and motion
    /// vectors of the render size — remembered across the submissions of a frame, since the
    /// G-buffer, the lighting and the output are written by different ones — and the output this
    /// submission writes, whose size the interpolated frame takes.
    pub(crate) fn framegen_inputs(
        &self,
        draws: &[(&[Rc<Texture>], Option<&Rc<Texture>>)],
        threaded: Option<([f32; 2], bool)>,
    ) -> Option<crate::resources::FrameGenPass<Rc<Texture>>> {
        let mut written: Vec<Written<Rc<Texture>>> = Vec::new();
        for (colour, depth) in draws {
            for tex in colour.iter() {
                note_written(&mut written, tex, false);
            }
            if let Some(tex) = depth {
                note_written(&mut written, tex, true);
            }
        }
        let mut st = self.metalfx_framegen.borrow_mut();
        note_scene(&mut st, &written);
        let (color, depth, motion) = st.scene.clone()?;
        let output = output(&written, depth.dimensions(), asked_output())?;
        Some(crate::resources::FrameGenPass {
            color,
            depth,
            motion,
            output,
            // The draw-target path knows textures only; jitter/reset are threaded from the last
            // FidelityFX compute-chain constants the host read (`threaded`). No camera source
            // exists on either path yet (see `missing_input`): `None` camera keeps the encode
            // refusing fail-closed, counted, instead of interpolating with invented values.
            jitter: threaded.map(|(j, _)| j),
            reset: threaded.map(|(_, r)| r),
            camera: None,
        })
    }

    /// The direct temporal-upscale inputs of this submission's draws
    /// ([`crate::resources::ResourceBackend::direct_upscale_pass`], picker=6, no title
    /// FidelityFX): the same remembered render-size scene as the interpolator's, the title
    /// output's size as the scaler's output size, and the backend's own private output at
    /// that size (the scaler writes it and presentation shows it as the base frame, so no
    /// format-matching copy into the title's output texture is needed). Jitter/reset are
    /// threaded where the chain read them; direct estimates are jitter 0 (never a title
    /// value) and a reset only when the scene's textures changed identity since the last
    /// remembered scene (the scaler itself also resets on its first frame, as the chain
    /// path's encode already does).
    pub(crate) fn direct_upscale_inputs(
        &self,
        draws: &[(&[Rc<Texture>], Option<&Rc<Texture>>)],
        threaded: Option<([f32; 2], bool)>,
    ) -> Option<crate::resources::UpscalePass<Rc<Texture>>> {
        let mut written: Vec<Written<Rc<Texture>>> = Vec::new();
        for (colour, depth) in draws {
            for tex in colour.iter() {
                note_written(&mut written, tex, false);
            }
            if let Some(tex) = depth {
                note_written(&mut written, tex, true);
            }
        }
        let mut st = self.metalfx_framegen.borrow_mut();
        let scene_changed = note_scene(&mut st, &written);
        let (color, depth, motion) = st.scene.clone()?;
        let title_output = output(&written, depth.dimensions(), asked_output())?;
        let out_size = title_output.dimensions();
        let direct_output = match st.direct_output.as_ref().filter(|t| t.dimensions() == out_size) {
            Some(tex) => tex.clone(),
            None => {
                let usage = objc2_metal::MTLTextureUsage::ShaderRead
                    | objc2_metal::MTLTextureUsage::ShaderWrite
                    | objc2_metal::MTLTextureUsage::RenderTarget;
                let tex = create_private_texture(&self.dev, Format::Rgb9e5Float, out_size.0, out_size.1, usage).ok()?;
                let tex = Rc::new(tex);
                st.direct_output = Some(tex.clone());
                tex
            }
        };
        Some(crate::resources::UpscalePass {
            color,
            depth,
            motion,
            output: direct_output,
            jitter: threaded.map(|(j, _)| j).unwrap_or([0.0, 0.0]),
            reset: threaded.map(|(_, r)| r).unwrap_or(scene_changed),
            replace: true,
            left_out: false,
            direct: true,
        })
    }
}

/// Remembers this submission's scene (when one is complete) and says whether its textures'
/// identities differ from the previously remembered scene: the draws of one frame span
/// submissions but write the same textures, while a scene change (or a new level's buffers)
/// presents different ones. The first remembered scene is not a change (history starts
/// empty either way, and a fresh scaler/interpolator resets on its first frame).
fn note_scene(st: &mut FrameGenState, written: &[Written<Rc<Texture>>]) -> bool {
    let Some(found) = scene(written) else { return false };
    let changed = st.scene.as_ref().is_some_and(|old| {
        !(Rc::ptr_eq(&old.0, &found.0) && Rc::ptr_eq(&old.1, &found.1) && Rc::ptr_eq(&old.2, &found.2))
    });
    st.scene = Some(found);
    changed
}

/// Which threaded input is missing, named so the refusal says the exact blocker: jitter/reset
/// come from the FidelityFX constants (CBV 3, +0x18/+0x48) when that chain has run; camera
/// near/far/fov have no identified source on either path yet (#745) — the draw path's roots are
/// descriptor tables/views, and the compute CBV's identified words are render size, motion
/// scale, jitter and reset only. `Some` only when something is missing.
fn missing_input<T>(pass: &crate::resources::FrameGenPass<T>) -> &'static str {
    if pass.jitter.is_none() || pass.reset.is_none() {
        "jitter/reset not threaded for this frame (no FidelityFX constants read yet)"
    } else if pass.camera.is_none() {
        "camera parameters not threaded for this frame (no near/far/fov source identified)"
    } else {
        "jitter, reset flag or camera parameters not threaded for this frame"
    }
}

/// The size the interpolator writes. Direct mode keeps input and output equal (see the
/// quarter-image note at the descriptor): pure interpolation at the render size, stretched
/// over the drawable at presentation. The chain path keeps the upscaler output's size.
fn interpolator_output_size(direct: bool, input: [usize; 2], title_output: [usize; 2]) -> [usize; 2] {
    if direct { input } else { title_output }
}

/// Whether interpolator encodes accumulate CPU time: the existing frame-time tracing
/// switch, read fresh as presentation reads its switches. No new switch, and with it off
/// the encode path times and accumulates nothing.
fn encode_timing_on() -> bool {
    baremetal_core::switches::TRACE_FRAME_TIME.on()
}

/// Direct mode's history-reset rule, no title constant read: reset on the interpolator's
/// first frame (`fresh`) and when the scene textures change identity; a steady scene keeps
/// its history. Resetting every frame would drop the previous frame the interpolator
/// interpolates from, so the rule is tested directly.
fn direct_reset(fresh: bool, scene_changed: bool) -> bool {
    fresh || scene_changed
}

/// Host estimates for `METALFX_DIRECT=1` (measuring only, NOT title values): jitter 0 and a
/// rough open-world camera. Ghosting risk documented at the switch; the reset is decided by
/// [`direct_reset`], never a blanket every-frame reset.
fn direct_defaults() -> ([f32; 2], crate::resources::FrameGenCamera) {
    (
        [0.0, 0.0],
        crate::resources::FrameGenCamera {
            near: 0.1,
            far: 1000.0,
            fov_degrees: 70.0,
        },
    )
}

/// What a texture is to frame interpolation, by its format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// The title's motion vectors (its velocity buffer).
    Motion,
    /// The lit colour: an HDR format.
    Hdr,
    /// Another colour format.
    Colour,
}

/// The role of `format` for frame interpolation; `None` for formats no input has (depth,
/// integer and compressed ones).
fn role(format: Format) -> Option<Role> {
    Some(match format {
        Format::Rg16Float | Format::Rg16Snorm | Format::Rg16Unorm => Role::Motion,
        Format::Rgba16Float | Format::Rgba32Float | Format::Rg11b10Float | Format::Rgb9e5Float => {
            Role::Hdr
        }
        Format::Rgba8Unorm
        | Format::Rgba8UnormSrgb
        | Format::Bgra8Unorm
        | Format::Bgra8UnormSrgb
        | Format::Rgb10a2Unorm
        | Format::Rgba16Unorm => Role::Colour,
        _ => return None,
    })
}

/// A texture a submission's draws wrote: its size, what it is to frame interpolation, whether it
/// is a depth target, and how many draws wrote it.
struct Written<T> {
    tex: T,
    size: (usize, usize),
    role: Option<Role>,
    depth: bool,
    draws: usize,
}

/// Counts `tex` as written by one more draw (by identity).
fn note_written(written: &mut Vec<Written<Rc<Texture>>>, tex: &Rc<Texture>, depth: bool) {
    match written.iter_mut().find(|w| Rc::ptr_eq(&w.tex, tex)) {
        Some(w) => w.draws += 1,
        None => written.push(Written {
            tex: tex.clone(),
            size: tex.dimensions(),
            role: if depth { None } else { role(tex.format()) },
            depth,
            draws: 1,
        }),
    }
}

/// The frame's colour, depth and motion vectors from the textures a submission's draws wrote:
/// the depth target most draws wrote (its size is the render size), the motion vectors of that
/// size most draws wrote, and the lit colour of that size most draws wrote (an HDR format where
/// the submission has one, else any colour format). `None` while any of the three is missing.
///
/// Which of the render-size colour targets is the lit one is a guess from the formats the title
/// writes (an HDR format is the lit colour, the LDR ones are the G-buffer's), marked as such
/// until a trace names them (#745).
fn scene<T: Clone>(written: &[Written<T>]) -> Option<(T, T, T)> {
    let depth = written.iter().filter(|w| w.depth).max_by_key(|w| w.draws)?;
    let at_render = |w: &&Written<T>| !w.depth && w.size == depth.size && w.role.is_some();
    let motion = written
        .iter()
        .filter(|w| at_render(w) && w.role == Some(Role::Motion))
        .max_by_key(|w| w.draws)?;
    let colour = written
        .iter()
        .filter(|w| at_render(w) && w.role == Some(Role::Hdr))
        .max_by_key(|w| w.draws)
        .or_else(|| {
            written
                .iter()
                .filter(|w| at_render(w) && w.role == Some(Role::Colour))
                .max_by_key(|w| w.draws)
        })?;
    Some((colour.tex.clone(), depth.tex.clone(), motion.tex.clone()))
}

/// The output the frame's last submission writes: the colour target of `asked` size most draws
/// wrote, or (when the output size is unknown) the largest colour target that is not the render
/// size.
fn output<T: Clone>(
    written: &[Written<T>],
    render: (usize, usize),
    asked: Option<(usize, usize)>,
) -> Option<T> {
    let colour = |w: &&Written<T>| matches!(w.role, Some(Role::Colour | Role::Hdr));
    let pick = match asked {
        Some(size) => written
            .iter()
            .filter(|w| colour(w) && w.size == size)
            .max_by_key(|w| w.draws),
        None => written
            .iter()
            .filter(|w| colour(w) && w.size != render)
            .max_by_key(|w| w.size.0 * w.size.1),
    }?;
    Some(pick.tex.clone())
}

/// The output size asked for (`BAREMETAL_OUTPUT`), which the title's back buffers take.
fn asked_output() -> Option<(usize, usize)> {
    let spec = baremetal_core::switches::OUTPUT.var().ok()?;
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A texture as a submission's draws wrote it.
    fn w(
        tex: &'static str,
        size: (usize, usize),
        format: Format,
        depth: bool,
        draws: usize,
    ) -> Written<&'static str> {
        Written {
            tex,
            size,
            role: if depth { None } else { role(format) },
            depth,
            draws,
        }
    }

    /// The G-buffer, the lighting and the output of one frame, as three submissions write them.
    fn frame() -> Vec<Written<&'static str>> {
        vec![
            w("gbuffer-colour", (640, 360), Format::Rgba8UnormSrgb, false, 1736),
            w("gbuffer-motion", (640, 360), Format::Rg16Float, false, 1586),
            w("scene-depth", (640, 360), Format::D32FloatS8, true, 2641),
            w("lit-colour", (640, 360), Format::Rgba16Float, false, 531),
            w("shadow-depth", (2048, 2048), Format::D32FloatS8, true, 12),
            w("output", (1280, 720), Format::Rgba8Unorm, false, 3),
        ]
    }

    #[test]
    fn the_scene_is_the_depth_target_most_draws_wrote_with_its_motion_and_lit_colour() {
        let written = frame();
        let (colour, depth, motion) = scene(&written).expect("colour, depth and motion");
        assert_eq!((colour, depth, motion), ("lit-colour", "scene-depth", "gbuffer-motion"));
    }

    #[test]
    fn a_frame_without_motion_vectors_or_a_lit_colour_has_no_scene() {
        let mut written = frame();
        written.retain(|w| w.tex != "gbuffer-motion");
        assert!(scene(&written).is_none());
        let mut written = frame();
        written.retain(|w| w.tex != "lit-colour" && w.tex != "gbuffer-colour");
        assert!(scene(&written).is_none());
    }

    #[test]
    fn the_output_is_the_colour_target_of_the_asked_size() {
        let written = frame();
        assert_eq!(output(&written, (640, 360), Some((1280, 720))), Some("output"));
        assert_eq!(output(&written, (640, 360), Some((2560, 1440))), None);
    }

    #[test]
    fn an_unknown_output_size_takes_the_largest_colour_target_that_is_not_the_render_size() {
        let mut written = frame();
        assert_eq!(output(&written, (640, 360), None), Some("output"));
        written.push(w("hi-res", (2560, 1440), Format::Rgba8UnormSrgb, false, 1));
        assert_eq!(output(&written, (640, 360), None), Some("hi-res"));
    }

    #[test]
    fn the_refusal_names_the_exact_missing_input() {
        let base = crate::resources::FrameGenPass {
            color: "c", depth: "d", motion: "m", output: "o",
            jitter: None, reset: None, camera: None,
        };
        assert!(super::missing_input(&base).contains("jitter/reset not threaded"));
        let threaded = crate::resources::FrameGenPass { jitter: Some([0.0, 0.0]), reset: Some(false), ..base };
        assert!(super::missing_input(&threaded).contains("camera parameters not threaded"));
    }

    #[test]
    fn direct_mode_interpolates_at_the_input_size_without_metalfx_upscale() {
        // Measured on the title: a 640x360 -> 1280x720 interpolator writes only the
        // upper-left quarter (the input-sized region); 1:1 fills the output whole and the
        // present pass stretches it over the drawable.
        assert_eq!(super::interpolator_output_size(true, [640, 360], [1280, 720]), [640, 360]);
        assert_eq!(super::interpolator_output_size(false, [640, 360], [1280, 720]), [1280, 720]);
    }

    #[test]
    fn direct_mode_resets_history_only_on_its_first_frame_or_a_scene_change() {
        // The rejected attempt reset on every frame (direct_defaults carried reset=true),
        // dropping the previous frame each encode: a steady scene must not reset.
        assert!(!super::direct_reset(false, false), "steady scene keeps its history");
        assert!(super::direct_reset(true, false), "first frame resets");
        assert!(super::direct_reset(false, true), "scene change resets");
        assert!(super::direct_reset(true, true));
    }

    #[test]
    #[test]
    fn encode_cpu_accumulates_only_what_the_gate_timed() {
        // The accumulator behind the periodic log line's encode_cpu_us/encode_timed:
        // total and count grow together, and start at zero (gate off accumulates nothing
        // because the encode path never calls this while the gate is off).
        let mut st = FrameGenState::default();
        assert_eq!((st.encode_cpu_us, st.encode_timed), (0, 0));
        st.note_encode_cpu(120);
        st.note_encode_cpu(30);
        assert_eq!((st.encode_cpu_us, st.encode_timed), (150, 2));
        st.note_encode_cpu(0);
        assert_eq!((st.encode_cpu_us, st.encode_timed), (150, 3), "a timed encode counts even at 0 us");
    }

    #[test]
    fn encode_timing_follows_trace_frame_time_without_a_new_switch() {
        // SAFETY: tests run serially (`--test-threads=1` per the task test command, as the
        // present tests assume); restored before the assertions.
        unsafe { std::env::remove_var("BAREMETAL_TRACE_FRAME_TIME") };
        assert!(!super::encode_timing_on(), "off by default: nothing timed, nothing accumulated");
        // SAFETY: as above.
        unsafe { std::env::set_var("BAREMETAL_TRACE_FRAME_TIME", "1") };
        let on = super::encode_timing_on();
        // SAFETY: as above.
        unsafe { std::env::remove_var("BAREMETAL_TRACE_FRAME_TIME") };
        assert!(on, "the existing frame-time tracing switch gates the accumulator");
    }

    #[test]
    fn direct_mode_uses_host_estimates_not_title_values() {
        let (jitter, camera) = super::direct_defaults();
        assert_eq!(jitter, [0.0, 0.0]);
        assert_eq!((camera.near, camera.far, camera.fov_degrees), (0.1, 1000.0, 70.0));
    }

    #[test]
    fn formats_that_are_no_frame_interpolation_input_have_no_role() {
        assert_eq!(role(Format::Rg16Float), Some(Role::Motion));
        assert_eq!(role(Format::Rgba16Float), Some(Role::Hdr));
        assert_eq!(role(Format::Rgba8UnormSrgb), Some(Role::Colour));
        assert_eq!(role(Format::D32FloatS8), None);
        assert_eq!(role(Format::R32Uint), None);
        assert_eq!(role(Format::Bc7), None);
    }
}

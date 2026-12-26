//! MetalFX frame interpolation at present (`BAREMETAL_PRESENT_INTERPOLATION`, an experiment,
//! #153): each real frame's picture is copied into one of two host textures, and the picture
//! halfway between it and the one before is encoded into a private output in a command buffer of
//! its own, before the present. When to encode and whether the result can be shown is
//! [`crate::present_pair`]'s; `check` encodes and counts but never shows.
//!
//! `check` and `on` take the title's presented picture (plane 0, with the map and the text the
//! title draws on it) and give the interpolator a constant depth and zero motion: it finds the
//! motion of the pictures itself (the tests of [`crate::metalfx_interpolate`]), but not that of
//! lettering or thin posts passing by, which it tears.
//!
//! `scene` takes the picture before the title draws its interface over it, with the depth and the
//! motion the title's own upscaler reads ([`crate::resources::FrameInputs`]); the interface goes
//! over the generated picture as the title drew it over the real one. A frame the title made
//! another way has none of these and gets no generated picture (`no_inputs`).
//!
//! A hard cut between the two pictures is found on the GPU ([`crate::present_cut`]): the real
//! picture is copied over the generated one in the same command buffer, and the history is dropped
//! at the next frame.
//!
//! Every 64 real frames one `present interpolation:` line is logged with the counters of that
//! window and the largest cut metric seen; the `frame time:` line has `interp_encodes`,
//! `interp_shown` and `interp_gpu`. In `on` it ends with how evenly the pairs were shown
//! ([`crate::present_defer::OnScreen`]): `lag_ms` from the title's present call until the generated
//! picture was drawn on its drawable, `gap_ms` from then until its real one was (half a frame is
//! even), and `late`, the pairs whose gap was more than half off. In a window on a lit screen the
//! `screen_` ones say the same of when the screen showed them, and `unseen` counts the pictures it
//! never did.
//!
//! `present_lag` on the `frame time:` line is the time from the title's present call until the real
//! picture was drawn on its drawable. A run started with `on` has it in both phases of
//! `BAREMETAL_AB_SCHEDULE=PRESENT_INTERPOLATION=1;...`: the difference is the delay the
//! interpolation adds.

use crate::frame_time::{Metric, count};
use crate::gfx::Texture;
use crate::present_aside::{Buffer, Side, made_ran};
use crate::metalfx_interpolate::{InterpolateDesc, InterpolateFrame, Interpolator};
use crate::present_cut::{CutDetector, LowerEdge, lower_edge};
use crate::present_defer::{OnScreen, dump_shown};
use crate::present_pair::{Counters, Mode, Picture, PresentPair, Step, is_cut};
use crate::resources::FrameInputs;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use objc2_quartz_core::CACurrentMediaTime;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub(crate) type Tex = Retained<ProtocolObject<dyn MTLTexture>>;

/// The title's picture without its interface, and its depth and motion.
pub(crate) type Scene = [Tex; 3];

/// The colour formats the interpolator was measured to take (`metalfx_interpolate_tests`). Others
/// are not offered to MetalFX, which aborts the process on some misfits.
const FORMATS: [MTLPixelFormat; 7] = [
    MTLPixelFormat::RGBA8Unorm,
    MTLPixelFormat::RGBA8Unorm_sRGB,
    MTLPixelFormat::BGRA8Unorm,
    MTLPixelFormat::BGRA8Unorm_sRGB,
    MTLPixelFormat::RGB10A2Unorm,
    MTLPixelFormat::BGR10A2Unorm,
    MTLPixelFormat::RGBA16Float,
];

/// The depth and motion formats it was measured with. The last depth is what the title reads of a
/// depth texture it also writes to.
const DEPTHS: [MTLPixelFormat; 3] = [
    MTLPixelFormat::Depth32Float,
    MTLPixelFormat::Depth32Float_Stencil8,
    MTLPixelFormat::R32Float,
];
const MOTION: MTLPixelFormat = MTLPixelFormat::RG16Float;

/// Generated pictures put on screen by every surface, for the window title; counted once a
/// surface took `on` from the switch ([`generated_shown`]).
pub(crate) static SHOWN: AtomicU64 = AtomicU64::new(0);
static SHOWING: AtomicBool = AtomicBool::new(false);

/// Generated pictures put on screen so far, or `None` when no surface is in `on` (the title
/// then says real frames only, as before). Lock-free: the window's main thread reads it.
pub fn generated_shown() -> Option<u64> {
    SHOWING.load(Relaxed).then(|| SHOWN.load(Relaxed))
}

/// Whether an A/B phase turned the interpolation off. It cannot turn it on: on is what the run was
/// started with.
static OFF: AtomicBool = AtomicBool::new(false);

pub fn set_interpolation(on: Option<bool>) {
    OFF.store(on == Some(false), Relaxed);
}

/// `BAREMETAL_PRESENT_BESIDE` in this A/B phase: its value and 1, or 0 as the run was started.
static BESIDE: AtomicU8 = AtomicU8::new(0);

pub fn set_beside(level: Option<u8>) {
    BESIDE.store(level.map_or(0, |level| 1 + level), Relaxed);
}

/// 1: the interpolator reads our copy of the title's depth, not the title's own. 2: and made pictures have a
/// queue of their own ([`crate::present_aside`]).
fn beside() -> u8 {
    static LAUNCH: OnceLock<u8> = OnceLock::new();
    match BESIDE.load(Relaxed) {
        0 => *LAUNCH.get_or_init(|| match &*baremetal_core::switches::PRESENT_BESIDE.value() {
            "1" => 1,
            "2" => 2,
            _ => 0,
        }),
        phase => phase - 1,
    }
}

/// Whether a surface took `scene` from the switch.
static SCENE: AtomicBool = AtomicBool::new(false);

/// Whether the presents ask what each frame was made from
/// ([`crate::resources::PresentBackend::frame_inputs`]).
pub fn takes_frame_inputs() -> bool {
    SCENE.load(Relaxed) && !OFF.load(Relaxed)
}

/// Real frames per log line.
const LOG_EVERY: u64 = 64;

/// The title's camera is not known; the tests found that other values change nothing.
const CAMERA: [f32; 3] = [0.1, 1000.0, 60.0];

/// The constant depth (reversed: 0 is far).
const DEPTH: f64 = 0.5;

/// What the interpolator needs for one picture size and format.
struct Gpu {
    /// What it was made for.
    of: Picture,
    it: Interpolator,
    /// The last two pictures: `pictures[cur]` is written this frame, the other is the previous.
    pictures: [Tex; 2],
    cur: usize,
    /// The constant depth, unless the title gives its own.
    depth: Option<Tex>,
    /// Our copies of the title's depth and of its interface ([`beside`]), once they were made.
    depth_copy: Option<Tex>,
    layer_copy: Option<Tex>,
    /// No motion, or the title's as MetalFX can take it.
    motion: Tex,
    output: Tex,
    cut: CutDetector,
    /// The command buffer of the last compare and its slot, until the CPU read the difference.
    compared: Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, usize)>,
}

/// GPU time of the interpolation command buffers, summed by their completion handlers.
#[derive(Default)]
struct GpuTime {
    ns: AtomicU64,
    n: AtomicU64,
}

/// Calls `f` with the GPU start and end times of `cb` (host seconds) once it has completed. Every
/// command buffer that draws a picture for the window comes through here, and one that fails is
/// logged: the window shows what nothing was drawn into, and no other line tells (#1152).
pub(crate) fn when_done(cb: &ProtocolObject<dyn MTLCommandBuffer>, f: impl Fn(f64, f64) + 'static) {
    let done = block2::RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal passes the command buffer that completed.
        let cb = unsafe { cb.as_ref() };
        if let Some(e) = cb.error() {
            tracing::warn!("present: the GPU did not draw a picture: {}", e.localizedDescription());
        }
        let (start, end) = (cb.GPUStartTime(), cb.GPUEndTime());
        if start > 0.0 && end >= start {
            f(start, end);
        }
    });
    // SAFETY: Metal retains the completion block until the callback runs.
    unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
}

/// A real picture the title asked for at `called` was drawn on its drawable at `end`.
pub(crate) fn present_lag(called: f64, end: f64) {
    count(Metric::PresentLag, ((end - called).max(0.0) * 1e9) as u64);
}

/// Frame interpolation state of one surface.
pub(crate) struct FrameInterp {
    pair: PresentPair,
    gpu: Option<Gpu>,
    time: Arc<GpuTime>,
    pub(crate) screen: Arc<OnScreen>,
    /// When the title first asked for the present under way ([`Self::asked`]).
    pub(crate) called: Option<f64>,
    /// Whether that present found every pair of textures in use.
    pub(crate) waited: bool,
    /// What the title made the frame of that present from, in `scene`.
    pub(crate) inputs: Option<FrameInputs<Rc<Texture>>>,
    /// Whether nothing but [`Self::layer`] goes over the next generated picture: only then can a queue of its
    /// own draw it.
    pub(crate) alone: bool,
    /// The title's interface for it, or our copy once [`Self::aside`] is to draw it.
    pub(crate) layer: Option<Tex>,
    side: Option<Side>,
    /// The copies for the frame under way, on the title's queue, and what our own does with them. Neither is
    /// committed: [`Self::commit`].
    pub(crate) aside: Option<[Buffer; 2]>,
    /// Where the pictures shown next are to be saved, beside those they were made from.
    pub(crate) dumped: Vec<PathBuf>,
    /// The counters at the last log line, and how long the frames since then took, without pauses.
    logged: Counters,
    lasted: Duration,
    /// The largest cut metric read in the log window.
    diff_max: f32,
}

impl FrameInterp {
    pub(crate) fn new(mode: Mode) -> Self {
        Self {
            pair: PresentPair::new(mode),
            gpu: None,
            time: Arc::default(),
            screen: Arc::default(),
            called: None,
            waited: false,
            inputs: None,
            alone: false,
            layer: None,
            side: None,
            aside: None,
            dumped: Vec::new(),
            logged: Counters::default(),
            lasted: Duration::ZERO,
            diff_max: 0.0,
        }
    }

    /// The mode `BAREMETAL_PRESENT_INTERPOLATION` asks for; a value it does not take is off.
    pub(crate) fn from_switch() -> Self {
        let raw = baremetal_core::switches::PRESENT_INTERPOLATION.var().ok();
        let mode = Mode::parse(raw.as_deref()).unwrap_or_else(|e| {
            tracing::warn!("BAREMETAL_PRESENT_INTERPOLATION ignored: {e}");
            Mode::Off
        });
        if mode != Mode::Off {
            tracing::info!(?mode, "present: MetalFX frame interpolation");
        }
        if mode.shows() {
            SHOWING.store(true, Relaxed);
        }
        if mode == Mode::Scene {
            SCENE.store(true, Relaxed);
        }
        Self::new(mode)
    }

    /// The real frame showing `src` is presented at `now`: keep it, and encode the picture between
    /// the previous one and it, in `scene` from what the title gave. Returns whether the output
    /// holds a midpoint to show, in `on` and `scene`.
    pub(crate) fn real_frame(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        scene: Option<&Scene>,
        now: Instant,
    ) -> bool {
        self.pair.counters.no_pair += u64::from(std::mem::take(&mut self.waited));
        if self.aside.take().is_some() {
            self.pair.reset(); // Never committed: a draw into it was refused, and its picture is missing.
        }
        if self.pair.mode() == Mode::Scene && scene.is_none() {
            self.lasted += self.pair.skip(now);
            self.log();
            return false;
        }
        let src = scene.map_or(src, |[picture, ..]| picture);
        let picture = Picture {
            size: size(src),
            format: src.pixelFormat().0,
            input: scene.map(|[_, d, m]| (size(d), [d, m].map(|t| t.pixelFormat().0))),
        };
        if self.pair.mode() != Mode::Off
            && let Some(diff) = self.gpu.as_mut().and_then(Gpu::last_diff)
        {
            self.diff_max = self.diff_max.max(diff);
            if is_cut(diff) {
                self.pair.cut();
            }
        }
        let step = self.pair.real_frame(now, picture);
        match step {
            Step::Off => return false,
            Step::Encode { delta, .. } => self.lasted += delta,
            Step::Keep => {}
        }
        if step == Step::Keep && self.gpu.as_ref().is_none_or(|g| g.of != picture) {
            self.gpu = Gpu::new(dev, queue, src, scene, picture)
                .inspect_err(|e| tracing::warn!("present interpolation: no interpolator: {e}"))
                .ok();
        }
        let shown = self.encode(queue, src, scene, step).unwrap_or(false);
        self.log();
        shown
    }

    /// Copies `src` into the next picture and, for an encode step, encodes the interpolation.
    fn encode(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        scene: Option<&Scene>,
        step: Step,
    ) -> Option<bool> {
        if self.gpu.is_none() {
            self.pair.failed();
            return None;
        }
        let level = scene.map_or(0, |_| beside());
        let new = level == 2 && self.side.is_none();
        let mut own = match &self.side {
            Some(side) if level == 2 && self.alone => side.buffer(),
            _ => None,
        };
        if new {
            // This frame still goes the usual way, but tells ours when it is done: what it writes is read next.
            self.side = Side::new(&queue.device());
        }
        let cb = self.buffer(queue)?;
        let g = self.gpu.as_mut()?;
        let blit = cb.blitCommandEncoder()?;
        // SAFETY: the same format, size and sample count (the picture was made from `src`).
        unsafe { blit.copyFromTexture_toTexture(src, &g.pictures[g.cur]) };
        let copied = match (scene, step) {
            (Some([_, depth, _]), Step::Encode { .. }) if level > 0 => {
                let usage = g.it.usage()[1] | MTLTextureUsage::ShaderRead;
                let copied = copy(&blit, depth, &mut g.depth_copy, usage);
                let layer = match (&own, &self.layer) {
                    (Some(_), Some(layer)) => copy(&blit, layer, &mut g.layer_copy, MTLTextureUsage::ShaderRead),
                    _ => None,
                };
                own = own.filter(|_| copied.is_some() && layer.is_some() == self.layer.is_some());
                if own.is_some() {
                    self.layer = layer;
                }
                let beside = if level == 2 { own.is_some() } else { copied.is_some() };
                if !new {
                    count(if beside { Metric::InterpBeside } else { Metric::InterpWaits }, 1);
                }
                copied
            }
            _ => None,
        };
        blit.endEncoding();
        // Where all that reads our copies alone goes.
        let work = own.as_ref().unwrap_or(&cb);
        g.cut.luma(work, &g.pictures[g.cur], g.cur)?;
        let mut shown = false;
        if let Step::Encode {
            reset,
            delta,
            ready,
        } = step
        {
            let depth = match scene {
                Some([_, depth, motion]) => {
                    g.cut.motion(&cb, motion, &g.motion)?;
                    copied.as_ref().unwrap_or(depth)
                }
                None => g.depth.as_ref()?,
            };
            let frame = InterpolateFrame {
                color: &g.pictures[g.cur],
                prev_color: &g.pictures[g.cur ^ 1],
                depth,
                motion: &g.motion,
                output: &g.output,
                // The picture has no jitter left: the title's upscaler took it out.
                jitter: [0.0; 2],
                // The title's motion is in pixels of its own size, as MetalFX wants it.
                motion_scale: [1.0; 2],
                depth_reversed: true,
                delta_seconds: delta.as_secs_f32(),
                near: CAMERA[0],
                far: CAMERA[1],
                fov_degrees: CAMERA[2],
                reset,
                fence: None,
            };
            let edge = lower_edge().filter(|_| scene.is_some()).map(|road| LowerEdge {
                older: &g.pictures[g.cur ^ 1],
                motion: &g.motion,
                slot: g.cur,
                road,
            });
            g.cut.compare(work, g.cur)?;
            let encoded = g.it.encode(work, &frame).and_then(|()| {
                g.compared = Some((work.clone(), g.cur));
                g.cut.hold(work, &g.pictures[g.cur], &g.output, edge)
            });
            match encoded {
                Ok(()) => {
                    count(Metric::InterpEncodes, 1);
                    shown = ready && self.pair.mode().shows();
                    if ready {
                        let pictures = [
                            ("interp-prev", &*g.pictures[g.cur ^ 1]),
                            ("interp", &*g.output),
                            ("interp-next", &*g.pictures[g.cur]),
                        ];
                        let next = DUMP.lock().unwrap_or_else(|e| e.into_inner()).take();
                        for stem in next.into_iter().chain(listed(self.pair.counters.real)) {
                            dump(work, &pictures, &stem);
                            if let Some([_, d, m]) = scene {
                                dump(&cb, &[("depth", &**d), ("motion", &**m)], &stem);
                            }
                            self.dumped.push(stem);
                        }
                        if let (Some([_, d, m]), Some(dir)) = (scene, dump_shown()) {
                            let stem = dir.join(self.pair.counters.real.to_string());
                            dump(&cb, &[("depth", &**d), ("motion", &**m)], &stem);
                        }
                    }
                }
                Err(e) => {
                    if self.pair.counters.failed < 4 {
                        tracing::warn!("present interpolation: frame refused: {e}");
                    }
                    self.pair.failed();
                    self.pair.reset();
                }
            }
        }
        let time = self.time.clone();
        when_done(work, move |start, end| {
            made_ran(start, end);
            let ns = ((end - start) * 1e9) as u64;
            time.ns.fetch_add(ns, Relaxed);
            time.n.fetch_add(1, Relaxed);
            count(Metric::InterpGpu, ns);
        });
        g.cur ^= 1;
        if let Some(own) = own {
            self.aside = Some([cb, own]);
        } else {
            if let Some(side) = &mut self.side {
                side.tell(&cb);
            }
            cb.commit();
        }
        Some(shown)
    }

    /// A command buffer on the title's `queue` for what we do there: it starts after the made picture on our
    /// own, if that is not done.
    pub(crate) fn buffer(&self, queue: &ProtocolObject<dyn MTLCommandQueue>) -> Option<Buffer> {
        let cb = queue.commandBuffer()?;
        if let Some(side) = &self.side {
            side.after_made(&cb);
        }
        Some(cb)
    }

    /// Commits `cb`, the last on the title's queue for this frame, with `commit`, and then what waits for it on
    /// our own. `commit` returns whether it did: at a stop neither is.
    pub(crate) fn commit(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>, commit: impl FnOnce() -> bool) -> bool {
        if let Some(side) = &mut self.side {
            side.tell(cb);
        }
        let committed = commit();
        if let (Some([_, own]), Some(side), true) = (self.aside.take(), &mut self.side, committed)
            && let Some(_running) = crate::gfx::RESIDENCY.changes()
        {
            side.commit(&own);
        }
        committed
    }

    /// Every [`LOG_EVERY`] real frames, the counters since the last line.
    fn log(&mut self) {
        let c = self.counters();
        if c.real % LOG_EVERY != 0 {
            return;
        }
        let n = self.time.n.swap(0, Relaxed);
        let ns = self.time.ns.swap(0, Relaxed);
        let gpu_ms = (n > 0).then(|| ns as f64 / n as f64 / 1e6);
        let secs = std::mem::take(&mut self.lasted).as_secs_f64();
        let window = since(&c, &std::mem::replace(&mut self.logged, c));
        tracing::info!(
            "{}{}",
            log_line(self.pair.mode(), &window, secs, gpu_ms, self.diff_max),
            self.screen.take()
        );
        self.diff_max = 0.0;
    }

    /// The texture the generated pictures are written to, once there is an interpolator.
    pub(crate) fn output(&self) -> Option<&Tex> {
        self.gpu.as_ref().map(|g| &g.output)
    }

    pub(crate) fn counters(&self) -> Counters {
        Counters {
            shown: self.screen.shown.load(Relaxed),
            skipped_pace: self.screen.left_out.load(Relaxed),
            ..self.pair.counters
        }
    }

    /// The mode the run was started with.
    pub(crate) fn mode(&self) -> Mode {
        self.pair.mode()
    }

    /// The title asks for a present: the mode it goes by now ([`set_interpolation`]). In a run
    /// started with `on` or `scene`, or with `BAREMETAL_DISPLAY_SYNC`, its first try is noted, for
    /// [`present_lag`].
    pub(crate) fn asked(&mut self) -> Mode {
        if self.mode().shows() || crate::present_sync::launched() {
            self.called.get_or_insert_with(|| CACurrentMediaTime());
        }
        if OFF.load(Relaxed) { Mode::Off } else { self.mode() }
    }
}

/// A texture's width and height.
fn size(t: &ProtocolObject<dyn MTLTexture>) -> [usize; 2] {
    [t.width(), t.height()]
}

impl Gpu {
    /// An interpolator for pictures `of` this kind, like `src`, by the depth and motion of `scene`
    /// or constant ones (cleared in a command buffer on `queue`, ahead of the first encode).
    fn new(
        dev: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        src: &ProtocolObject<dyn MTLTexture>,
        scene: Option<&Scene>,
        of: Picture,
    ) -> Result<Self, String> {
        let format = src.pixelFormat();
        if !FORMATS.contains(&format) {
            return Err(format!(
                "{format:?} is not a colour format the interpolator was measured with"
            ));
        }
        let output = size(src);
        let (input, depth, motion) = match scene {
            Some([picture, depth, motion]) => {
                let formats = [depth, motion].map(|t| t.pixelFormat());
                if !DEPTHS.contains(&formats[0]) || formats[1] != MOTION || size(depth) != size(motion) {
                    return Err(format!("the title's depth and motion are {formats:?}"));
                }
                // The copy into `pictures` moves texels as they are.
                let seen = picture.swizzle();
                let as_is = [
                    MTLTextureSwizzle::Red,
                    MTLTextureSwizzle::Green,
                    MTLTextureSwizzle::Blue,
                    MTLTextureSwizzle::Alpha,
                ];
                if [seen.red, seen.green, seen.blue, seen.alpha] != as_is {
                    return Err(format!("the title sees its picture with {seen:?}"));
                }
                (size(depth), formats[0], formats[1])
            }
            // The reference command's render scale (0.6667): depth and motion are constant anyway.
            None => (output.map(|n| (n * 2).div_ceil(3).max(1)), DEPTHS[0], MOTION),
        };
        let desc = InterpolateDesc {
            input,
            output,
            color: format,
            depth,
            motion,
            output_format: format,
        };
        let it = Interpolator::new(dev, desc)?;
        let [color, depth, motion, out] = it.usage();
        let read = MTLTextureUsage::ShaderRead;
        let target = MTLTextureUsage::RenderTarget;
        let tex = |f, size: [usize; 2], usage| -> Result<Tex, String> {
            // SAFETY: sizes Interpolator::new accepted; Metal validates them at creation.
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    f, size[0], size[1], false,
                )
            };
            td.setStorageMode(MTLStorageMode::Private);
            td.setUsage(usage);
            dev.newTextureWithDescriptor(&td)
                .ok_or_else(|| format!("no {f:?} texture"))
        };
        let g = Gpu {
            pictures: [
                tex(format, output, color | read)?,
                tex(format, output, color | read)?,
            ],
            cur: 0,
            depth: match scene {
                Some(_) => None,
                None => Some(tex(desc.depth, input, depth | target)?),
            },
            depth_copy: None,
            layer_copy: None,
            motion: tex(desc.motion, input, motion | target | MTLTextureUsage::ShaderWrite)?,
            // A render target too: the hold copies the real picture over it at a cut.
            output: tex(format, output, out | read | target)?,
            it,
            cut: CutDetector::new(dev)?,
            compared: None,
            of,
        };
        if let Some(depth) = &g.depth {
            Self::clear(queue, depth, &g.motion).ok_or("the depth and motion were not cleared")?;
        }
        Ok(g)
    }

    /// The cut metric of the last compare, once its command buffer completed (it is read once).
    fn last_diff(&mut self) -> Option<f32> {
        let (cb, _) = self.compared.as_ref()?;
        match cb.status() {
            MTLCommandBufferStatus::Completed => {}
            MTLCommandBufferStatus::Error => {
                self.compared = None;
                return None;
            }
            _ => return None,
        }
        let (_, slot) = self.compared.take()?;
        Some(self.cut.diff(slot))
    }

    /// Clears `depth` to [`DEPTH`] and `motion` to zero.
    fn clear(queue: &ProtocolObject<dyn MTLCommandQueue>, depth: &Tex, motion: &Tex) -> Option<()> {
        let cb = queue.commandBuffer()?;
        let rp = MTLRenderPassDescriptor::renderPassDescriptor();
        let d = rp.depthAttachment();
        d.setTexture(Some(depth));
        d.setLoadAction(MTLLoadAction::Clear);
        d.setStoreAction(MTLStoreAction::Store);
        d.setClearDepth(DEPTH);
        cb.renderCommandEncoderWithDescriptor(&rp)?.endEncoding();
        let rp = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: colour attachment 0 always exists.
        let c = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
        c.setTexture(Some(motion));
        c.setLoadAction(MTLLoadAction::Clear);
        c.setStoreAction(MTLStoreAction::Store);
        c.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
        cb.renderCommandEncoderWithDescriptor(&rp)?.endEncoding();
        cb.commit();
        Some(())
    }
}

/// Encodes the copy of `from`, a texture of the title's, into `to`, which is made for it with `usage`, so that
/// nothing of the title's is read for as long as a made picture takes. `None`: it is seen with a swizzle, which
/// a copy would lose.
fn copy(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    from: &Tex,
    to: &mut Option<Tex>,
    usage: MTLTextureUsage,
) -> Option<Tex> {
    use MTLTextureSwizzle as S;
    let (seen, [width, height], format) = (from.swizzle(), size(from), from.pixelFormat());
    // The shaders read the red of a depth and no other channel.
    let depth = DEPTHS.contains(&format);
    if seen.red != S::Red || !depth && [seen.green, seen.blue, seen.alpha] != [S::Green, S::Blue, S::Alpha] {
        return None;
    }
    if to.as_ref().is_none_or(|to| size(to) != [width, height] || to.pixelFormat() != format) {
        // SAFETY: the size and format of a texture there is.
        let td = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(format, width, height, false)
        };
        td.setStorageMode(MTLStorageMode::Private);
        td.setUsage(usage);
        *to = from.device().newTextureWithDescriptor(&td);
    }
    let to = to.clone()?;
    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
    // SAFETY: the first level of both, of one size and format.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            from, 0, 0, origin, MTLSize { width, height, depth: 1 }, &to, 0, 0, origin,
        )
    };
    Some(to)
}

/// Where the next midpoint is saved: the frame dump's file ([`dump_next_generated`]).
static DUMP: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Saves the next generated picture that is a midpoint (in `check` or `on`) as
/// `<stem>.interp.ppm` beside `frame_dump`, with the two real pictures it lies between as
/// `<stem>.interp-prev.ppm` and `<stem>.interp-next.ppm`. `BAREMETAL_FRAME_DUMP` asks for it when
/// it saves the last real frame; with the interpolation off nothing is saved.
pub fn dump_next_generated(frame_dump: PathBuf) {
    *DUMP.lock().unwrap_or_else(|e| e.into_inner()) = Some(frame_dump);
}

/// The folder and the real frames of [`dump_generated_before`].
static BEFORE: OnceLock<(PathBuf, BTreeSet<u64>)> = OnceLock::new();

/// Saves the picture generated before each real frame of `frames` (counted from 1, as the title
/// presents them) with its two neighbours, named as [`dump_next_generated`] names them, for
/// `<dir>/generated_<frame>`. The first call counts (`BAREMETAL_DUMP_PRESENTS` makes it). As they
/// are shown, the generated and the real picture are `.shown.ppm` and `.shown-next.ppm`; in
/// `scene` the first three are without the interface, and `.depth.bin` and `.motion.bin` are the
/// title's.
pub fn dump_generated_before(dir: PathBuf, frames: BTreeSet<u64>) {
    if !frames.is_empty() {
        let _ = std::fs::create_dir_all(&dir);
        let _ = BEFORE.set((dir, frames));
    }
}

/// Where the picture generated before real frame `n` is saved, if it was asked for.
fn listed(n: u64) -> Option<PathBuf> {
    let (dir, frames) = BEFORE.get()?;
    frames
        .contains(&n)
        .then(|| dir.join(format!("generated_{n}")))
}

/// Copies `pictures` into shared buffers in `cb`, and writes each as `<stem>.<name>.ppm` once `cb`
/// has completed; depth and motion, which are no colours, as `<stem>.<name>.bin`, their texels row
/// by row.
pub(crate) fn dump(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    pictures: &[(&str, &ProtocolObject<dyn MTLTexture>)],
    stem: &Path,
) {
    for &(name, t) in pictures {
        let ([w, h], format) = (size(t), t.pixelFormat());
        let raw = DEPTHS.contains(&format) || format == MOTION;
        if !raw && rgb8(format, &[0; 4]).is_none() {
            tracing::warn!(?format, "present interpolation: this format is not dumped");
            continue;
        }
        let bytes = w * h * 4;
        let buf = cb
            .device()
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
        let (Some(buf), Some(blit)) = (buf, cb.blitCommandEncoder()) else {
            return;
        };
        let part = match format {
            MTLPixelFormat::Depth32Float_Stencil8 => MTLBlitOption::DepthFromDepthStencil,
            _ => MTLBlitOption::empty(),
        };
        // SAFETY: the buffer holds `h` rows of `w` 4-byte texels.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
                &buf, 0, w * 4, bytes, part,
            )
        };
        blit.endEncoding();
        let mut file = stem.with_extension("").into_os_string();
        file.push(format!(".{name}.{}", if raw { "bin" } else { "ppm" }));
        let done = block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: the completed copy wrote the whole shared buffer.
            let px =
                unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), bytes) };
            let out = match rgb8(format, px) {
                Some(rgb) => [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb].concat(),
                None => px.to_vec(),
            };
            match std::fs::write(&file, out) {
                Ok(()) => tracing::warn!(w, h, path = ?file, "interpolated frame saved"),
                Err(e) => tracing::warn!(path = ?file, "interpolated frame not saved: {e}"),
            }
        });
        // SAFETY: Metal retains the completion block until the callback runs.
        unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
    }
}

/// The RGB bytes of 4-byte pixels of `format`: 8-bit RGBA or BGRA, or the top 8 bits of 10-bit
/// RGB or BGR; `None` for other formats.
fn rgb8(format: MTLPixelFormat, px: &[u8]) -> Option<Vec<u8>> {
    use MTLPixelFormat as F;
    let words = px.as_chunks::<4>().0.iter();
    Some(match format {
        F::RGBA8Unorm | F::RGBA8Unorm_sRGB => words.flat_map(|p| [p[0], p[1], p[2]]).collect(),
        F::BGRA8Unorm | F::BGRA8Unorm_sRGB => words.flat_map(|p| [p[2], p[1], p[0]]).collect(),
        F::RGB10A2Unorm | F::BGR10A2Unorm => words
            .flat_map(|p| {
                let v = u32::from_le_bytes(*p);
                let [a, b, c] = [0, 10, 20].map(|s| ((v >> s >> 2) & 0xff) as u8);
                if format == F::RGB10A2Unorm {
                    [a, b, c]
                } else {
                    [c, b, a]
                }
            })
            .collect(),
        _ => return None,
    })
}

/// `now - before`, field by field.
fn since(now: &Counters, before: &Counters) -> Counters {
    Counters {
        real: now.real - before.real,
        encodes: now.encodes - before.encodes,
        ready: now.ready - before.ready,
        shown: now.shown - before.shown,
        resets: now.resets - before.resets,
        cuts: now.cuts - before.cuts,
        stalls: now.stalls - before.stalls,
        warm_up: now.warm_up - before.warm_up,
        skipped_pace: now.skipped_pace - before.skipped_pace,
        no_pair: now.no_pair - before.no_pair,
        no_inputs: now.no_inputs - before.no_inputs,
        failed: now.failed - before.failed,
    }
}

/// One log line for a window of `secs` seconds: real frames, generated ones shown, both per
/// second, each counter, the largest cut metric, and the mean GPU time of one interpolation (with
/// its copy).
fn log_line(mode: Mode, c: &Counters, secs: f64, gpu_ms: Option<f64>, diff_max: f32) -> String {
    let per_s = |n: u64| if secs > 0.0 { n as f64 / secs } else { 0.0 };
    let presented = c.real + c.shown;
    let gpu = gpu_ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}"));
    format!(
        "present interpolation: mode={mode:?} real={} real_fps={:.1} shown={} presented={presented} \
         presented_fps={:.1} encodes={} ready={} warm_up={} resets={} stalls={} cuts={} \
         cut_diff_max={diff_max:.3} skipped_pace={} no_pair={} no_inputs={} failed={} \
         interp_gpu_ms={gpu}",
        c.real,
        per_s(c.real),
        c.shown,
        per_s(presented),
        c.encodes,
        c.ready,
        c.warm_up,
        c.resets,
        c.stalls,
        c.cuts,
        c.skipped_pace,
        c.no_pair,
        c.no_inputs,
        c.failed,
    )
}

#[cfg(test)]
#[path = "present_interp_tests.rs"]
pub(crate) mod tests;

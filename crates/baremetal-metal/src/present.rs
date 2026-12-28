//! Present: the title's back buffer into the next drawable of a `CAMetalLayer` the app owns.
//!
//! The app creates the layer (a window's view layer, or [`Metal::create_layer`] for one that is
//! shown by something else, or by nothing, in tests) and hands it over by its address
//! ([`Metal::create_surface`]); the backend draws the title's texture over the drawable with a
//! full-screen triangle, so that any size and channel order (the title's RGBA, the layer's BGRA) works,
//! and presents it after the work already submitted to the queue.

use crate::metal::{Metal, Queue};
use crate::frame_time::{Metric, Timer};
use crate::gfx::{Encoding, Texture};
use crate::resources::{FrameInputs, PresentBackend};
use crate::present_defer::{Pair, Request, Spares, instant};
use crate::present_interp::{dump, present_lag, when_done};
use crate::present_pair::{Mode, Spacing};
pub use crate::present_interp::{
    dump_generated_before, dump_next_generated, generated_shown, set_beside, set_factor, set_interpolation, set_made_size, takes_frame_inputs,
};
use crate::present_sync;
pub use crate::present_cut::{set_lower_edge, set_road_edge};
pub use crate::present_sync::{set_display_sync, set_window_screen};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::msg_send;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceITUR_2100_PQ};
use objc2_foundation::NSSize as CGSize;
use objc2_foundation::NSString;
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::cell::RefCell;
use baremetal_core::fast_hash::HashMap;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Draws a texture over the whole target. Compiled by Metal's own compiler at run time (this is
/// the one shader of the backend that is not converted DXIL).
const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; };
vertex Out present_vertex(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
fragment float4 present_fragment(Out in [[stage_in]], texture2d<float> source [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return source.sample(s, in.uv);
}
"#;

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// Whether the window showing the surfaces is minimised or wholly covered (its event loop says,
/// [`set_window_hidden`]). macOS then hands out few drawables or none, and a present that waited
/// for one held the title's presents back until the title stopped (#333). A hidden window's
/// presents count as shown with nothing drawn, as a headless run's do.
static HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const AWAITING_DRAWABLE: u8 = 1;
const DRAWABLE_PRESENTED: u8 = 2;
static FIRST_WINDOW_DRAWABLE: AtomicU8 = AtomicU8::new(0);

/// Arm the one-shot presentation flag for a windowed title before it starts.
pub fn watch_first_window_drawable() {
    FIRST_WINDOW_DRAWABLE.store(AWAITING_DRAWABLE, Ordering::Relaxed);
}

/// A drawable has reached the window. Hidden-window presents do not count.
pub fn first_window_drawable_presented() -> bool {
    FIRST_WINDOW_DRAWABLE.load(Ordering::Relaxed) == DRAWABLE_PRESENTED
}

/// A drawable of the worker's own ([`crate::present_defer`]) has reached the window.
pub(crate) fn reached_window() {
    let (from, to) = (AWAITING_DRAWABLE, DRAWABLE_PRESENTED);
    let _ = FIRST_WINDOW_DRAWABLE.compare_exchange(from, to, Ordering::Relaxed, Ordering::Relaxed);
}

/// Tells the presents whether their window can be seen (see [`HIDDEN`]).
pub fn set_window_hidden(hidden: bool) {
    if HIDDEN.swap(hidden, std::sync::atomic::Ordering::Relaxed) != hidden {
        tracing::info!(hidden, "present: the window's visibility changed");
    }
}

// CAMetalLayer supports drawable acquisition on a background rendering thread. Only the
// worker calls nextDrawable; ownership of each retained drawable crosses the channel once.
struct AcquisitionLayer(Retained<CAMetalLayer>);
// SAFETY: the retained layer is used only for thread-safe drawable acquisition on the worker.
unsafe impl Send for AcquisitionLayer {}
struct Drawable(Retained<ProtocolObject<dyn CAMetalDrawable>>);
// SAFETY: Metal drawables may cross rendering threads; the channel transfers ownership.
unsafe impl Send for Drawable {}

impl AcquisitionLayer {
    fn next(&self) -> Option<Drawable> {
        let _drawable = Timer::new(Metric::Drawable);
        self.0.nextDrawable().map(Drawable)
    }
}

/// R10G10B10A2 carries display-encoded PQ when HDR reporting is enabled.
fn hdr_source(enabled: bool, format: MTLPixelFormat) -> bool {
    enabled && format == MTLPixelFormat::RGB10A2Unorm
}

fn reporting_hdr() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_REPORT_HDR").as_deref() == Ok("1"))
}

/// Apple's direct PQ presentation path: preserve encoded values in a 10-bit
/// drawable and let Core Animation interpret their BT.2020 primaries and PQ transfer.
fn enable_hdr(layer: &CAMetalLayer) -> Result<(), String> {
    // SAFETY: Core Graphics' immutable system color-space name (macOS 10.15+).
    let colorspace = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceITUR_2100_PQ }))
        .ok_or("PQ/BT.2020 color space unavailable")?;
    layer.setPixelFormat(MTLPixelFormat::BGR10A2Unorm);
    layer.setColorspace(Some(&colorspace));
    layer.setWantsExtendedDynamicRangeContent(true);
    Ok(())
}

/// A `CAMetalLayer` presented to.
pub struct Surface {
    acquisition: std::sync::mpsc::Sender<Request>,
    drawables: std::sync::mpsc::Receiver<Result<(bool, Option<Drawable>), String>>,
    /// Drawables asked of the worker and not yet taken.
    pending: std::cell::Cell<u8>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The copy pipeline for each drawable format seen, and what it blends the source's colour by.
    pipelines: RefCell<HashMap<(usize, Option<MTLBlendFactor>), Pipeline>>,
    /// The texture of the last drawable presented, readable when the layer is not frame-buffer
    /// only (the tests read their pixels from it).
    last: RefCell<Option<Retained<ProtocolObject<dyn MTLTexture>>>>,
    /// Frames presented.
    frames: std::cell::Cell<u64>,
    /// `BAREMETAL_COUNT_GREEN` state: pixel probes of frames the GPU has not finished, and pacing.
    green: RefCell<GreenCount>,
    /// `BAREMETAL_PRESENT_INTERPOLATION` state.
    pub(crate) interp: RefCell<crate::present_interp::FrameInterp>,
    /// What the pictures of `on` are drawn into ([`crate::present_defer`]).
    spares: RefCell<Spares>,
    /// For the size of the drawables, and their format when it is not HDR's.
    layer: Retained<CAMetalLayer>,
    sdr_format: MTLPixelFormat,
}

/// `BAREMETAL_COUNT_GREEN=1`: each presented frame has nine pixels (a 3 by 3 grid at a quarter, a
/// half and three quarters of its size) copied out after it is drawn, and is counted green when
/// most are pure green (what a YCbCr-to-RGB pass makes of zero planes: a movie frame sampled
/// blank). Once a second stderr gets a `present pacing` line: presents, the longest gap between
/// two, and the green frames in that second and so far. Frames whose nine pixels are all black are
/// logged with their numbers once one that is not follows, so that a flash is found without a
/// picture of every frame (#1152). Costs one small blit per frame.
fn counting_green() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_COUNT_GREEN").is_some())
}

type Probe = (Retained<ProtocolObject<dyn MTLCommandBuffer>>, Retained<ProtocolObject<dyn MTLBuffer>>, bool, u64);

#[derive(Default)]
struct GreenCount {
    probes: std::collections::VecDeque<Probe>,
    start: Option<std::time::Instant>,
    second: u64,
    last: Option<std::time::Instant>,
    presents: u32,
    longest: std::time::Duration,
    green: u32,
    partly: u32,
    total: u64,
    /// The first of the black frames that no other has followed yet.
    black: Option<u64>,
}

/// Whether nine probed pixels (`r, g, b, a` or `b, g, r, a`) are a green frame (five or more far
/// greener than red and blue: zero colour planes, with any brightness), and how many of them are.
pub(crate) fn green_pixels(px: &[u8], bgra: bool) -> (bool, usize) {
    let n = px
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| {
            let (r, g, b) = if bgra { (p[2], p[1], p[0]) } else { (p[0], p[1], p[2]) };
            g.saturating_sub(r.max(b)) >= 80
        })
        .count();
    (n >= 5, n)
}

impl GreenCount {
    /// A frame was presented: pacing, and the probes the GPU finished.
    fn presented(&mut self) {
        let now = std::time::Instant::now();
        let start = *self.start.get_or_insert(now);
        if let Some(last) = self.last.replace(now) {
            self.longest = self.longest.max(now - last);
        }
        self.presents += 1;
        while let Some((cb, ..)) = self.probes.front() {
            let status = cb.status();
            if status != MTLCommandBufferStatus::Completed && status != MTLCommandBufferStatus::Error {
                break;
            }
            let Some((_, buf, bgra, frame)) = self.probes.pop_front() else { break };
            if status == MTLCommandBufferStatus::Completed {
                // SAFETY: the buffer holds the 36 bytes the finished blit wrote.
                let px = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), 36) };
                match green_pixels(px, bgra) {
                    (true, _) => self.green += 1,
                    (false, n) if n > 0 => self.partly += 1,
                    _ => {}
                }
                if let Some((from, to)) = self.black_until(frame, px) {
                    tracing::warn!("present: the pictures {from} to {to} were black");
                }
            }
        }
        let second = (now - start).as_secs();
        if second != self.second {
            self.total += u64::from(self.green);
            eprintln!(
                "present pacing t={} presents={} longest_ms={:.1} green={} partly_green={} green_total={}",
                self.second, self.presents, self.longest.as_secs_f64() * 1e3, self.green, self.partly, self.total
            );
            *self = GreenCount { probes: std::mem::take(&mut self.probes), start: self.start, second, last: self.last, total: self.total, black: self.black, ..Default::default() };
        }
    }

    /// The first and the last of the black frames that `frame` ends, which is not black itself.
    fn black_until(&mut self, frame: u64, px: &[u8]) -> Option<(u64, u64)> {
        if px.as_chunks::<4>().0.iter().all(|p| p[..3] == [0; 3]) {
            self.black.get_or_insert(frame);
            return None;
        }
        self.black.take().map(|from| (from, frame - 1))
    }
}

impl Surface {
    pub fn frames(&self) -> u64 {
        self.frames.get()
    }

    /// The pixels of the last presented drawable (width, height, BGRA rows), read back from its
    /// texture: complete once the GPU has drawn the frame (a fence signalled after the present).
    /// HDR drawables return None; this diagnostic has no HDR-to-SDR tone mapper.
    pub fn read_last(&self) -> Option<(usize, usize, Vec<u8>)> {
        let t = self.last.borrow().clone()?;
        // This diagnostic promises SDR BGRA8. HDR needs a tone-mapped readback,
        // not packed 10-bit words misreported as 8-bit pixels.
        if t.pixelFormat() != MTLPixelFormat::BGRA8Unorm {
            return None;
        }
        let (w, h) = (t.width(), t.height());
        let mut out = vec![0u8; w * h * 4];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // SAFETY: `out` holds `h` rows of `w * 4` bytes, the region's size.
        unsafe {
            t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                std::ptr::NonNull::new(out.as_mut_ptr().cast())?,
                w * 4,
                region,
                0,
            )
        };
        Some((w, h, out))
    }
}

/// A layer made by [`Metal::create_layer`]: its address is what [`Metal::create_surface`] takes,
/// and what an app puts into a view (`NSView.layer`).
pub struct Layer(pub Retained<CAMetalLayer>);

impl Layer {
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        Retained::as_ptr(&self.0).cast_mut().cast()
    }
}

impl Metal {
    /// A layer drawing to this device: `width` by `height` drawables in BGRA, readable (not
    /// frame-buffer only), vsync off ([`present_sync`] has it on or off once it is presented to).
    pub fn create_layer(&self, width: usize, height: usize) -> Layer {
        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&self.dev));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(false);
        layer.setDrawableSize(CGSize {
            width: width as f64,
            height: height as f64,
        });
        // SAFETY: a plain BOOL property of CAMetalLayer.
        let _: () = unsafe { msg_send![&*layer, setDisplaySyncEnabled: false] };
        Layer(layer)
    }
}

fn pipeline(
    m: &Metal,
    surface: &Surface,
    format: MTLPixelFormat,
    blend: Option<MTLBlendFactor>,
) -> Result<Pipeline, String> {
    if let Some(p) = surface.pipelines.borrow().get(&(format.0, blend)) {
        return Ok(p.clone());
    }
    let d = MTLRenderPipelineDescriptor::new();
    let name = |s: &str| NSString::from_str(s);
    d.setVertexFunction(surface.library.newFunctionWithName(&name("present_vertex")).as_deref());
    d.setFragmentFunction(
        surface
            .library
            .newFunctionWithName(&name("present_fragment"))
            .as_deref(),
    );
    // SAFETY: colour attachment 0 always exists.
    let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
    a.setPixelFormat(format);
    if let Some(source) = blend {
        // An overlay plane over the planes under it.
        a.setBlendingEnabled(true);
        a.setSourceRGBBlendFactor(source);
        a.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        a.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        a.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }
    let p = m
        .dev
        .newRenderPipelineStateWithDescriptor_error(&d)
        .map_err(|e| e.localizedDescription().to_string())?;
    surface.pipelines.borrow_mut().insert((format.0, blend), p.clone());
    Ok(p)
}

impl PresentBackend for Metal {
    type Surface = Surface;

    fn create_surface(&self, layer: *mut std::ffi::c_void) -> Result<Surface, String> {
        // SAFETY: the caller passes a live CAMetalLayer (retained here).
        let layer = unsafe { Retained::retain(layer.cast::<CAMetalLayer>()) }
            .ok_or("a null CAMetalLayer")?;
        if layer.device().is_none() {
            layer.setDevice(Some(&self.dev));
        }
        // Drawn into, so the layer cannot be frame-buffer only for reading back; presenting
        // works either way.
        let library = self
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let interp = crate::present_interp::FrameInterp::from_switch();
        if interp.mode().shows() {
            // Three, the most a layer takes (also its default): `on` shows two pictures a frame.
            layer.setMaximumDrawableCount(3);
            tracing::info!(drawables = layer.maximumDrawableCount(), "present interpolation: layer");
        }
        let (acquisition, requests) = std::sync::mpsc::channel::<Request>();
        let (results, drawables) = std::sync::mpsc::sync_channel(1);
        let sdr_format = layer.pixelFormat();
        let shared = layer.clone();
        let layer = AcquisitionLayer(layer);
        std::thread::Builder::new().name("baremetal drawables".into()).spawn(move || {
            use std::sync::mpsc::RecvTimeoutError::{Disconnected, Timeout};
            let sdr_colorspace = layer.0.colorspace();
            let sdr_extended = layer.0.wantsExtendedDynamicRangeContent();
            let mut hdr = false;
            // As the layer was made.
            let mut waits = false;
            let mut acquire = |wanted| {
                objc2::rc::autoreleasepool(|_| {
                    // Serialized with nextDrawable: no drawable is acquired with
                    // a half-updated format/color space, including SDR/HDR transitions.
                    if wanted != hdr {
                        if wanted {
                            enable_hdr(&layer.0)?;
                        } else {
                            layer.0.setPixelFormat(sdr_format);
                            layer.0.setColorspace(sdr_colorspace.as_deref());
                            layer.0.setWantsExtendedDynamicRangeContent(sdr_extended);
                        }
                        hdr = wanted;
                        tracing::info!(hdr, "Metal presentation color mode changed");
                    }
                    if present_sync::wanted() != waits {
                        waits = !waits;
                        present_sync::set(&layer.0, waits);
                    }
                    Ok(layer.next())
                })
            };
            let mut spacing = Spacing::<std::sync::Arc<Pair>>::default();
            let mut wakes_in_time = false;
            loop {
                let request = match spacing.due() {
                    None => requests.recv().map_err(|_| Disconnected),
                    Some(at) => requests.recv_timeout(at.saturating_duration_since(std::time::Instant::now())),
                };
                // The pictures that go on screen now, in this order: a generated one of a pair,
                // its place among them and how long it is to stand, or the real one.
                let mut shown = Vec::new();
                match request {
                    Ok(Request::Acquire(wanted)) => {
                        if results.send(acquire(wanted).map(|d| (wanted, d))).is_err() {
                            break;
                        }
                    }
                    Ok(Request::Show(pair, done)) => {
                        // The wait for a real picture's time must end on time.
                        if !std::mem::replace(&mut wakes_in_time, true) {
                            baremetal_platform::thread::set_real_time();
                        }
                        let now = std::time::Instant::now();
                        let (before, stands) = spacing.finished(pair.clone(), instant(done), now, pair.made);
                        shown.extend(before.map(|pair| (pair, None)));
                        let screen = pair.screen.clone();
                        shown.extend(stands.map(|stands| (pair, Some((0, stands)))));
                        screen.left_out.fetch_add(std::mem::take(&mut spacing.left_out), Ordering::Relaxed);
                    }
                    Err(Timeout) => shown.extend(spacing.next(std::time::Instant::now())),
                    Err(Disconnected) => break,
                }
                for (pair, made) in shown {
                    // A hidden window shows nothing, and macOS may keep its drawables back.
                    if !HIDDEN.load(Ordering::Relaxed) {
                        let drawable = acquire(pair.hdr).ok().flatten();
                        pair.show(drawable.as_ref().map(|d| &*d.0), made);
                    }
                }
            }
        }).map_err(|e| e.to_string())?;
        Ok(Surface {
            acquisition,
            drawables,
            pending: std::cell::Cell::new(0),
            library,
            pipelines: RefCell::default(),
            last: RefCell::default(),
            frames: Default::default(),
            green: Default::default(),
            interp: RefCell::new(interp),
            spares: RefCell::default(),
            layer: shared,
            sdr_format,
        })
    }

    fn present(
        &self,
        queue: &Queue,
        surface: &Surface,
        sources: &[&Texture],
    ) -> Result<(), String> {
        // Standalone backend callers may block, but an unavailable drawable must not keep
        // them here forever. The title pump uses try_present instead and never sleeps.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            if self.try_present(queue, surface, sources)? {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err("timed out waiting for a drawable".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn frame_inputs(&self, surface: &Surface, inputs: Option<FrameInputs<Rc<Texture>>>) {
        surface.interp.borrow_mut().inputs = inputs;
    }

    fn try_present(&self, queue: &Queue, surface: &Surface, sources: &[&Texture]) -> Result<bool, String> {
        const MAX_ORDERED_PRESENT_BACKLOG: u64 = 64;
        const MAX_GLOBAL_PRESENT_FLIGHTS: u64 = 48;
        let Some(first) = sources.first() else { return Err("nothing to present".into()) };
        if queue.is_ordered() {
            let (done, committed) = queue.order_state();
            if committed.saturating_sub(done) >= MAX_ORDERED_PRESENT_BACKLOG
                || crate::gfx::global_flights_in_flight() >= MAX_GLOBAL_PRESENT_FLIGHTS
            {
                return Ok(false);
            }
        }
        // A hidden window shows nothing; a drawable asked for already is still taken below.
        if HIDDEN.load(std::sync::atomic::Ordering::Relaxed) && surface.pending.get() == 0 {
            surface.frames.set(surface.frames.get() + 1);
            if counting_green() {
                surface.green.borrow_mut().presented();
            }
            return Ok(true);
        }
        if crate::gfx::RESIDENCY.changes().is_none() {
            return Ok(false);
        }
        let hdr = hdr_source(reporting_hdr(), first.view_without_srgb(self).pixelFormat());
        let mode = surface.interp.borrow_mut().asked();
        if mode.shows() {
            return objc2::rc::autoreleasepool(|_| self.present_pair(queue, surface, hdr, first, &sources[1..]));
        }
        let Some(drawable) = next_drawable(surface, hdr)? else { return Ok(false) };
        let _cpu = crate::frame_time::CpuScope::new();
        objc2::rc::autoreleasepool(|_| {
            // An sRGB source is shown as the bytes it holds when the layer is not sRGB (the title's
            // swap chain holds display values).
            let src = first.view_without_srgb(self);
            if mode == Mode::Check {
                surface.interp.borrow_mut().real_frame(&self.dev, &queue.0, &src, None, std::time::Instant::now());
            }
            let target = drawable.texture();
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            self.draw_planes(surface, &cb, &target, &src, &self.overlays(&sources[1..]))?;
            let probe = if counting_green() { probe_pixels(self, &cb, &target) } else { None };
            let presentable = ProtocolObject::<dyn MTLDrawable>::from_ref(&*drawable);
            let called = surface.interp.borrow_mut().called.take();
            if FIRST_WINDOW_DRAWABLE.load(Ordering::Relaxed) == AWAITING_DRAWABLE || present_sync::launched() {
                let presented = block2::RcBlock::new(move |shown: NonNull<ProtocolObject<dyn MTLDrawable>>| {
                    // SAFETY: Metal gives the callback the drawable it just presented.
                    let at = unsafe { shown.as_ref() }.presentedTime();
                    if at > 0.0 {
                        reached_window();
                    }
                    present_sync::seen(at, called);
                });
                // SAFETY: Metal copies the block before returning.
                unsafe { presentable.addPresentedHandler(&*presented as *const _ as *mut _) };
            }
            cb.presentDrawable(presentable);
            when_done(&cb, move |_, end| {
                if let Some(called) = called {
                    present_lag(called, end);
                }
            });
            Ok(commit_present(surface, &cb, probe, target))
        })
    }
}

/// Commits the command buffer that draws a real frame, whose picture ends up in `target`, and
/// counts the frame. `false`: the GPU takes no more work.
fn commit_present(
    surface: &Surface,
    cb: &Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    probe: Option<(Retained<ProtocolObject<dyn MTLBuffer>>, bool)>,
    target: Retained<ProtocolObject<dyn MTLTexture>>,
) -> bool {
    if let Some(started) = crate::frame_time::start() {
        let timing = crate::frame_time::GpuSubmission::begin_present(started);
        let completed = block2::RcBlock::new(move |done: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes the command buffer that completed.
            let done = unsafe { done.as_ref() };
            timing.execution(done.GPUStartTime(), done.GPUEndTime());
        });
        // SAFETY: Metal retains the completion block until the callback runs.
        unsafe { cb.addCompletedHandler(&*completed as *const _ as *mut _) };
    }
    let Some(commit_gate) = crate::gfx::RESIDENCY.changes() else {
        return false;
    };
    cb.commit();
    drop(commit_gate);
    if counting_green() {
        let mut g = surface.green.borrow_mut();
        if let Some((buf, bgra)) = probe {
            g.probes.push_back((cb.clone(), buf, bgra, surface.frames.get() + 1));
        }
        g.presented();
    }
    *surface.last.borrow_mut() = Some(target);
    surface.frames.set(surface.frames.get() + 1);
    true
}

type MetalDrawable = Retained<ProtocolObject<dyn CAMetalDrawable>>;

/// A drawable of the colour mode `hdr` if the worker has one ready; asks for one if none is
/// asked for. A drawable of the other mode (the source changed while it was asked for) is dropped.
fn next_drawable(surface: &Surface, hdr: bool) -> Result<Option<MetalDrawable>, String> {
    if surface.pending.get() == 0 {
        surface.acquisition.send(Request::Acquire(hdr)).map_err(|_| "drawable worker stopped")?;
        surface.pending.set(1);
    }
    match surface.drawables.try_recv() {
        Ok(result) => {
            surface.pending.set(surface.pending.get() - 1);
            let (acquired_hdr, drawable) = result?;
            // A stale one is dropped; the next poll asks for the current mode.
            if acquired_hdr != hdr {
                return Ok(None);
            }
            Ok(Some(drawable.ok_or("no drawable")?.0))
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => Ok(None),
        Err(_) => Err("drawable worker stopped".into()),
    }
}

/// A picture that goes over another by its alpha, and what its colour is multiplied by.
type Overlay = (Retained<ProtocolObject<dyn MTLTexture>>, MTLBlendFactor);

impl Metal {
    /// The title's overlay planes (#15): straight alpha, or with `BAREMETAL_INTERFACE_PLANE` colours
    /// that are multiplied by it already. The title's own pass blends that layer so; that a console's
    /// display does the same is a guess.
    fn overlays(&self, planes: &[&Texture]) -> Vec<Overlay> {
        crate::frame_time::count(Metric::PlanesOver, planes.len() as u64);
        let premultiplied = baremetal_core::switches::INTERFACE_PLANE.on();
        let by = if premultiplied { MTLBlendFactor::One } else { MTLBlendFactor::SourceAlpha };
        planes.iter().map(|t| (t.view_without_srgb(self), by)).collect()
    }

    /// Draws `first` and then each of `rest` over `target`, in `cb`.
    fn draw_planes(
        &self,
        surface: &Surface,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &ProtocolObject<dyn MTLTexture>,
        first: &ProtocolObject<dyn MTLTexture>,
        rest: &[Overlay],
    ) -> Result<(), String> {
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(target));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        // The pipelines are made before the encoder: one that fails returns with no encoder
        // open (#477). The guard ends the encoder on any other way out.
        let states = std::iter::once((first, None))
            .chain(rest.iter().map(|(t, by)| (&**t, Some(*by))))
            .map(|(t, by)| Ok((t, pipeline(self, surface, target.pixelFormat(), by)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let e = Encoding::new(cb.renderCommandEncoderWithDescriptor(&pass).ok_or("no render encoder")?);
        for (source, state) in &states {
            e.setRenderPipelineState(state);
            // SAFETY: slot 0 of the fragment stage takes the source texture.
            unsafe { e.setFragmentTexture_atIndex(Some(source), 0) };
            // SAFETY: three vertices, no buffers.
            unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        }
        e.end();
        Ok(())
    }

    /// `BAREMETAL_PRESENT_INTERPOLATION=on` and `scene`: draws the picture generated between the last
    /// real frame and this one, if there is one, and this one, each with the planes over it, into
    /// textures of our own. The drawable worker shows them once the GPU has finished them
    /// ([`crate::present_defer`]). `false`: no textures are free, nothing was done.
    fn present_pair(
        &self,
        queue: &Queue,
        surface: &Surface,
        hdr: bool,
        first: &Texture,
        rest: &[&Texture],
    ) -> Result<bool, String> {
        // One a present without the interpolation had asked for: back to the layer, which has three.
        if surface.pending.get() > 0 && surface.drawables.try_recv().is_ok() {
            surface.pending.set(surface.pending.get() - 1);
        }
        let mut interp = surface.interp.borrow_mut();
        let size = surface.layer.drawableSize();
        let size = [size.width as usize, size.height as usize];
        let format = if hdr { MTLPixelFormat::BGR10A2Unorm } else { surface.sdr_format };
        let Some(spare) = surface.spares.borrow_mut().take(&self.dev, size, format, interp.factor()) else {
            interp.waited = true;
            return Ok(false);
        };
        let _cpu = crate::frame_time::CpuScope::new();
        let copies = surface.spares.borrow_mut().queue(&self.dev).ok_or("no command queue")?;
        let src = first.view_without_srgb(self);
        let mut over = self.overlays(rest);
        // Only what this very picture was made from: the title may present another one.
        let inputs = interp.inputs.take().filter(|i| {
            let layer = i.interface.as_ref().map(|(layer, _)| layer);
            i.drawn_on.same_texture(first)
                && std::iter::once(&i.scene).chain(layer).all(|t| t.dimensions() == first.dimensions())
        });
        let scene = inputs
            .as_ref()
            .map(|i| [&i.scene, &i.depth, &i.motion].map(|t| t.view_without_srgb(self)))
            .filter(|s| s.iter().all(|t| t.textureType() == MTLTextureType::Type2D));
        // The title's interface is on the real picture already, on a scene's generated one not.
        let layer = inputs.as_ref().and_then(|i| i.interface.as_ref());
        interp.alone = rest.is_empty();
        interp.layer = layer.map(|(layer, _)| layer.view_without_srgb(self));
        let ready = interp.real_frame(&self.dev, &queue.0, &src, scene.as_ref(), std::time::Instant::now());
        // The generated picture's draws go where it is made ([`crate::present_aside`]).
        let aside = interp.aside.clone();
        let cb = match &aside {
            Some([copies, _]) => copies.clone(),
            None => interp.buffer(&queue.0).ok_or("no command buffer")?,
        };
        let made = aside.as_ref().map_or(&cb, |[_, own]| own);
        let target = spare.pictures.last().ok_or("no textures")?.clone();
        self.draw_planes(surface, &cb, &target, &src, &over)?;
        let generated = if ready { std::mem::take(&mut interp.made) } else { Vec::new() };
        if !generated.is_empty() {
            if let (Some((_, premultiplied)), Some(layer)) = (layer, interp.layer.take()) {
                let by = if *premultiplied { MTLBlendFactor::One } else { MTLBlendFactor::SourceAlpha };
                over.insert(0, (layer, by));
            }
            for (generated, to) in generated.iter().zip(&spare.pictures) {
                self.draw_planes(surface, made, to, generated, &over)?;
            }
            for stem in interp.dumped.drain(..) {
                dump(made, &[("shown", &*spare.pictures[0]), ("shown-next", &*target)], &stem);
            }
        }
        let probe = if counting_green() { probe_pixels(self, &cb, &target) } else { None };
        let pair = std::sync::Arc::new(Pair {
            spare,
            frame: interp.counters().real,
            made: generated.len(),
            hdr,
            pipeline: pipeline(self, surface, format, None)?,
            queue: copies,
            called: interp.called.take().unwrap_or_else(|| objc2_quartz_core::CACurrentMediaTime()),
            screen: interp.screen.clone(),
        });
        let (worker, pair) = (surface.acquisition.clone(), std::cell::Cell::new(Some(pair)));
        let copies = aside.as_ref().map(|[copies, _]| copies.clone());
        when_done(made, move |_, end| {
            // Without its copies there is nothing to show.
            if let Some(pair) = pair.take()
                && copies.as_ref().is_none_or(|copies| copies.error().is_none())
            {
                let _ = worker.send(Request::Show(pair, end));
            }
        });
        Ok(interp.commit(&cb, || commit_present(surface, &cb, probe, target)))
    }
}

/// Copies the nine probe pixels of `src` (8-bit RGBA or BGRA) into a new shared buffer, in `cb`. `src` is
/// the finished picture: a movie can be on the interface's plane, over a first plane that is black.
fn probe_pixels(
    m: &Metal,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLTexture>,
) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, bool)> {
    if src.isFramebufferOnly() {
        return None;
    }
    let bgra = match src.pixelFormat() {
        MTLPixelFormat::RGBA8Unorm | MTLPixelFormat::RGBA8Unorm_sRGB => false,
        MTLPixelFormat::BGRA8Unorm | MTLPixelFormat::BGRA8Unorm_sRGB => true,
        _ => return None,
    };
    let buf = m.dev.newBufferWithLength_options(36, MTLResourceOptions::StorageModeShared)?;
    let blit = cb.blitCommandEncoder()?;
    let (w, h) = (src.width(), src.height());
    for (i, (fy, fx)) in [1, 2, 3].iter().flat_map(|y| [1, 2, 3].map(|x| (*y, x))).enumerate() {
        // SAFETY: a 1 by 1 region inside the texture into 4 bytes inside the 36-byte buffer.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                src, 0, 0,
                MTLOrigin { x: w * fx / 4, y: h * fy / 4, z: 0 },
                MTLSize { width: 1, height: 1, depth: 1 },
                &buf, i * 4, 4, 4,
            )
        };
    }
    blit.endEncoding();
    Some((buf, bgra))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{Format, ResourceBackend, TextureDesc};

    #[test]
    fn hdr_requires_opt_in_and_a_ten_bit_source() {
        assert!(hdr_source(true, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(false, MTLPixelFormat::RGB10A2Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::BGRA8Unorm));
        assert!(!hdr_source(true, MTLPixelFormat::RGBA16Float));
        let layer = CAMetalLayer::new();
        enable_hdr(&layer).unwrap();
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGR10A2Unorm);
        assert!(layer.wantsExtendedDynamicRangeContent());
        let colorspace = layer.colorspace().unwrap();
        // SAFETY: Core Graphics' immutable system color-space name.
        let expected = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceITUR_2100_PQ })).unwrap();
        assert_eq!(
            CGColorSpace::name(Some(&colorspace)),
            CGColorSpace::name(Some(&expected))
        );
    }

    #[test]
    fn zero_planes_through_ycbcr_count_as_green() {
        let green = [10u8, 135, 0, 255];
        let grey = [90u8, 90, 90, 255];
        let frame = |n: usize| -> Vec<u8> { (0..9).flat_map(|i| if i < n { green } else { grey }).collect() };
        assert_eq!(green_pixels(&frame(9), false), (true, 9));
        assert_eq!(green_pixels(&frame(4), false), (false, 4));
        assert_eq!(green_pixels(&frame(0), false), (false, 0));
        // Measured (27 December): no plane, a bright one without colours, a scene without them, and that scene right.
        let nine = |c: [u8; 3]| [c[0], c[1], c[2], 255].repeat(9);
        for c in [[0, 135, 0], [0, 132, 0], [0, 255, 0], [0, 247, 4], [54, 159, 40], [46, 141, 15], [79, 192, 76]] {
            assert_eq!(green_pixels(&nine(c), false), (true, 9), "{c:?}");
        }
        for c in [[112, 118, 140], [56, 46, 36], [60, 130, 60], [0, 0, 0]] {
            assert_eq!(green_pixels(&nine(c), false), (false, 0), "{c:?}");
        }
        // BGRA order.
        let bgra: Vec<u8> = (0..9).flat_map(|_| [0u8, 135, 10, 255]).collect();
        assert_eq!(green_pixels(&bgra, true), (true, 9));
    }

    #[test]
    fn black_frames_are_named_once_another_follows() {
        let (black, mut night) = ([0u8, 0, 0, 255].repeat(9), [0u8, 0, 0, 255].repeat(9));
        night[18] = 1;
        let mut count = GreenCount::default();
        let seen = [(7, &night), (8, &black), (9, &night), (10, &black), (11, &black), (12, &night), (13, &night)].map(|(n, px)| count.black_until(n, px));
        assert_eq!(seen, [None, None, Some((8, 8)), None, None, Some((10, 11)), None]);
    }

    /// Two planes: the first (a smaller picture) scaled to the drawable, the second blended over
    /// it by its alpha: clear where alpha is 0, its own colour where alpha is 1.
    #[test]
    fn a_second_plane_is_blended_over_the_first_by_its_alpha() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        metal.upload_texture(&picture, 0, 0, &[255, 0, 0, 255].repeat(4), 8, 16);
        // The overlay: transparent on the left half, opaque blue on the right half.
        let overlay = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let row: Vec<u8> = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 255, 255], [0, 0, 255, 255]].concat();
        metal.upload_texture(&overlay, 0, 0, &row.repeat(4), 16, 64);
        metal.present(&queue, &surface, &[&picture, &overlay]).unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, 1)] }).unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        let (w, h, bgra) = surface.read_last().unwrap();
        assert_eq!((w, h), (4, 4));
        for y in 0..4 {
            let px = |x: usize| &bgra[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
            assert_eq!(px(0), [0, 0, 255, 255], "red picture at x 0, row {y}");
            assert_eq!(px(3), [255, 0, 0, 255], "blue overlay at x 3, row {y}");
        }
    }

    /// A present whose copy pipeline cannot be made returns the error and leaves no open encoder
    /// behind: Metal aborts the process when it releases an encoder that was never ended (#477).
    #[test]
    fn a_present_whose_pipeline_fails_returns_the_error() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        // A fragment function that reads an input the vertex function never writes: the
        // pipeline fails to link, as one for a drawable format Metal cannot render to would.
        let broken = SHADER
            .replace(
                "fragment float4 present_fragment(Out in [[stage_in]]",
                "struct In { float4 position [[position]]; float2 uv; float4 missing [[user(missing)]]; };\n\
                 fragment float4 present_fragment(In in [[stage_in]]",
            )
            .replace("source.sample(s, in.uv);", "source.sample(s, in.uv) + in.missing;");
        assert!(broken.contains("fragment float4 present_fragment(In in [[stage_in]]"));
        assert!(broken.contains("source.sample(s, in.uv) + in.missing;"));
        let library = std::mem::replace(
            &mut surface.library,
            metal
                .dev
                .newLibraryWithSource_options_error(&NSString::from_str(&broken), None)
                .unwrap(),
        );
        // Before the fix the process aborted here, as the present's autorelease pool drained:
        // "Command encoder released without endEncoding".
        let err = metal.present(&queue, &surface, &[&source]).unwrap_err();
        // Metal's link error names the input the vertex function never writes.
        assert!(err.contains("user(missing)"), "{err}");
        assert_eq!(surface.frames(), 0);
        // The failure left the queue and the surface usable: the next present shows a frame.
        surface.library = library;
        metal.present(&queue, &surface, &[&source]).unwrap();
        assert_eq!(surface.frames(), 1);
    }

    /// `check` encodes the interpolation at each present but shows exactly what `off` shows.
    #[test]
    fn check_mode_presents_the_same_picture_as_off() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layers = [metal.create_layer(w, h), metal.create_layer(w, h)];
        let off = metal.create_surface(layers[0].as_ptr()).unwrap();
        let check = metal.create_surface(layers[1].as_ptr()).unwrap();
        *check.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::Check);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        for n in 0..5u64 {
            // A white square moving 16 pixels right per frame.
            let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
            let x0 = 16 + 16 * n as usize;
            let px: Vec<u8> = (0..w * h)
                .flat_map(|i| if (x0..x0 + 16).contains(&(i % w)) { [255u8; 4] } else { [0, 0, 0, 255] })
                .collect();
            metal.upload_texture(&picture, 0, 0, &px, w * 4, w * h * 4);
            let shown: Vec<_> = [(&off, 2 * n + 1), (&check, 2 * n + 2)]
                .map(|(s, value)| {
                    metal.present(&queue, s, &[&picture]).unwrap();
                    metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
                    assert!(metal.wait(&fence, value, 5000));
                    s.read_last().unwrap()
                })
                .into();
            assert!(shown[0] == shown[1], "frame {n}: check shows another picture than off");
        }
        let c = check.interp.borrow().counters();
        assert_eq!((c.real, c.encodes, c.failed), (5, 4, 0));
        assert_eq!(off.interp.borrow().counters().real, 0);
    }

    /// `on` with no window (as a headless run): from the third encode each real present is
    /// preceded by the generated picture on a drawable of its own; the real one still lands last
    /// and is what `read_last` (the frame dump) reads. A phase of an A/B run that turns it off
    /// presents as without it.
    #[test]
    fn on_shows_a_generated_picture_before_each_real_one_without_a_window() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        use crate::present_pair::Mode;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::On);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let bar = |n: usize| 16 + 4 * n; // 4 pixels a frame: 8 is a cut on this small picture (see present_cut)
        for n in 0..8 {
            let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
            let px: Vec<u8> = (0..w * h)
                .flat_map(|i| if (bar(n)..bar(n) + 16).contains(&(i % w)) { [255u8; 4] } else { [0, 0, 0, 255] })
                .collect();
            metal.upload_texture(&picture, 0, 0, &px, w * 4, w * h * 4);
            metal.present(&queue, &surface, &[&picture]).unwrap();
            let value = n as u64 + 1;
            metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
            assert!(metal.wait(&fence, value, 5000));
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // The worker shows the last real picture half a frame after its generated one.
        std::thread::sleep(std::time::Duration::from_millis(100));
        let c = surface.interp.borrow().counters();
        eprintln!("{c:?}{}", surface.interp.borrow().screen.take());
        assert_eq!((c.real, c.ready, c.failed), (8, 5, 0), "{c:?}");
        assert_eq!(c.shown + c.skipped_pace, c.ready, "{c:?}");
        assert!(c.shown >= 3, "generated pictures shown: {c:?}");
        assert_eq!(surface.frames(), 8, "real presents");
        let (_, _, bgra) = surface.read_last().unwrap();
        let at = |x: usize| bgra[(45 * w + x) * 4];
        assert_eq!((at(bar(7) + 8), at(bar(3) + 8)), (255, 0), "the last picture is the real frame");

        set_interpolation(Some(false));
        let picture = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        let shown = metal.present(&queue, &surface, &[&picture]);
        set_interpolation(None);
        assert_eq!(shown, Ok(()));
        let interp = surface.interp.borrow();
        assert_eq!((interp.counters().real, surface.frames()), (8, 9), "not fed in, but presented");
        assert_eq!(interp.called, None, "each present took the time of its first try");
    }

    /// `scene`: the picture without the interface is interpolated, by the title's motion in pixels
    /// of its own size, and the interface is once on both pictures, each as the title blends it. A
    /// frame presented from another texture, or with nothing known of it, gets no generated picture.
    #[test]
    fn scene_puts_the_interface_over_both_pictures() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Submission;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let (w, h) = (160, 90);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::Scene);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let picture = |px: &dyn Fn(usize, usize) -> [u8; 4]| {
            let t = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
            let px: Vec<u8> = (0..w * h).flat_map(|i| px(i % w, i / w)).collect();
            metal.upload_texture(&t, 0, 0, &px, w * 4, w * h * 4);
            Rc::new(t)
        };
        // A bright bar moving 4 pixels a frame; over it a red square and a half transparent stripe,
        // their colours multiplied by their alpha.
        let bar = |n: usize| 16 + 4 * n;
        let scene = |x, n| if (bar(n)..bar(n) + 16).contains(&x) { 235u8 } else { 40 };
        let interface = |x, y| match (x, y) {
            (100..120, 10..30) => [255, 0, 0, 255],
            (_, 60..80) => [128; 4],
            _ => [0u8; 4],
        };
        let shown = |x, y, n| {
            let (s, i) = (u32::from(scene(x, n)), interface(x, y));
            let over = |c: u8| (u32::from(c) + s * (255 - u32::from(i[3])) / 255) as u8;
            [over(i[0]), over(i[1]), over(i[2]), 255]
        };
        let motion = metal.create_texture(&TextureDesc::d2(Format::Rg16Float, w / 2, h / 2)).unwrap();
        // -2 pixels of the motion's own size, as half floats.
        metal.upload_texture(&motion, 0, 0, &[0x00, 0xc0, 0, 0].repeat(w * h / 4), w * 2, w * h);
        // The format the host gives the title's depth in.
        let depth = metal.create_texture(&TextureDesc::d2(Format::R32Float, w / 2, h / 2)).unwrap();
        let (motion, depth) = (Rc::new(motion), Rc::new(depth));
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| std::fs::read(dir.path().join(format!("frame.{name}.ppm"))).unwrap();
        let present = |n: usize, known: bool, elsewhere: bool| {
            let drawn_on = picture(&|x, y| shown(x, y, n));
            let inputs = known.then(|| FrameInputs {
                scene: picture(&|x, _| {
                    let c = scene(x, n);
                    [c, c, c, 255]
                }),
                interface: Some((picture(&interface), true)),
                drawn_on: drawn_on.clone(),
                depth: depth.clone(),
                motion: motion.clone(),
            });
            metal.frame_inputs(&surface, inputs);
            let presented = if elsewhere { picture(&|x, y| shown(x, y, n)) } else { drawn_on };
            metal.present(&queue, &surface, &[&presented]).unwrap();
            let value = surface.frames();
            metal.submit(&queue, &Submission { waits: &[], dispatches: &[], signals: &[(&fence, value)] }).unwrap();
            assert!(metal.wait(&fence, value, 5000));
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        (0..7).for_each(|n| present(n, true, false));
        surface.interp.borrow_mut().dumped.push(dir.path().join("frame"));
        present(7, true, false);
        let c = surface.interp.borrow().counters();
        assert_eq!((c.real, c.ready, c.no_inputs, c.failed), (8, 5, 0, 0), "{c:?}");
        for (name, middle) in [("shown", bar(7) + 6), ("shown-next", bar(7) + 8)] {
            let (_, _, rgb) = crate::present_interp::tests::ppm_file(&dir.path().join(format!("frame.{name}.ppm")));
            let at = |x: usize, y: usize| <[u8; 3]>::try_from(&rgb[(y * w + x) * 3..][..3]).unwrap();
            let light = |x| f64::from(at(x, 45)[0]) - 40.0;
            let centre = (0..w).map(|x| light(x) * (x as f64 + 0.5)).sum::<f64>() / (0..w).map(light).sum::<f64>();
            assert!((centre - middle as f64).abs() < 0.6, "{name}: the bar is at {centre}, not {middle}");
            assert_eq!(at(110, 20), [255, 0, 0], "{name}: the square");
            assert!(at(150, 70)[0].abs_diff(shown(150, 70, 7)[0]) <= 1, "{name}: the stripe: {:?}", at(150, 70));
        }
        present(8, true, true);
        present(9, false, false);
        let c = surface.interp.borrow().counters();
        assert_eq!((c.real, c.ready, c.no_inputs, c.failed), (10, 5, 2, 0), "{c:?}");
        // The same pictures from a queue of their own, also right after frames without inputs.
        let usual = ["shown", "shown-next"].map(file);
        set_beside(Some(2));
        *surface.interp.borrow_mut() = crate::present_interp::FrameInterp::new(Mode::Scene);
        (0..7).for_each(|n| present(n, true, false));
        surface.interp.borrow_mut().dumped.push(dir.path().join("frame"));
        present(7, true, false);
        std::thread::sleep(std::time::Duration::from_millis(100));
        let own = ["shown", "shown-next"].map(file);
        present(8, true, true);
        present(9, false, false);
        set_beside(None);
        let c = surface.interp.borrow().counters();
        assert_eq!((c.real, c.ready, c.no_inputs, c.failed), (10, 5, 2, 0), "{c:?}");
        assert!(usual == own, "a queue of their own gives other pictures");
    }

    /// [`HIDDEN`] is the process's: the tests that present take turns.
    static PRESENTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_hidden_window_presents_without_a_drawable() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        // A worker that never hands out a drawable, as macOS does for a minimised window.
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (_results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        set_window_hidden(true);
        let shown = (0..3).map(|_| metal.try_present(&queue, &surface, &[&source])).collect::<Vec<_>>();
        set_window_hidden(false);
        assert_eq!(shown, vec![Ok(true), Ok(true), Ok(true)]);
        assert_eq!(surface.frames(), 3);
        // Seen again: the present waits for a drawable as before.
        assert_eq!(metal.try_present(&queue, &surface, &[&source]), Ok(false));
        assert_eq!(surface.frames(), 3);
    }

    #[test]
    fn blocking_present_times_out_when_acquisition_never_returns() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        // A recovery of every flight would signal this test's fence before its present ran.
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        // A connected acquisition worker that never produces a drawable. Disconnect after
        // four seconds as a test watchdog, so removing the deadline fails rather than hangs.
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(4));
            drop(results);
        });
        let started = std::time::Instant::now();
        assert_eq!(metal.present(&queue, &surface, &[&source]).unwrap_err(), "timed out waiting for a drawable");
        assert!(started.elapsed() >= std::time::Duration::from_secs(2));
        assert_eq!(surface.frames(), 0);
    }

    #[test]
    fn ordered_present_paces_only_when_queue_backlog_reaches_cap() {
        let _turn = PRESENTING.lock().unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else { return };
        let metal = metal.with_heap_sets();
        let layer = metal.create_layer(4, 4);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        assert!(queue.is_ordered());
        let src = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();

        set_window_hidden(true);
        // Normal multi-frame backlog below the cap (63 < 64) proceeds without stalling.
        queue.3.set(63);
        assert_eq!(metal.try_present(&queue, &surface, &[&src]), Ok(true));
        // Backlog at the cap (64 - 0 >= 64) holds until GPU progress frees room.
        queue.3.set(64);
        assert_eq!(metal.try_present(&queue, &surface, &[&src]), Ok(false));
        queue.2.setSignaledValue(1);
        assert_eq!(metal.try_present(&queue, &surface, &[&src]), Ok(true));
        set_window_hidden(false);
        assert_eq!(surface.frames(), 2);
    }
}

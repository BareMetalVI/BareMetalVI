//! MetalFX frame interpolation: Apple's `MTLFXFrameInterpolator` made once for one
//! render size, output size and set of pixel formats, then encoded every frame with that
//! frame's colour, depth, motion and output textures, its jitter, motion-vector scale and reset
//! flag, and an optional UI texture.
//!
//! The interpolator generates an in-between frame from two consecutive rendered frames.
//! It requires:
//! - Color texture (current frame)
//! - Depth texture (current frame)
//! - Motion vectors (current frame, in render pixels, scale [1.0, 1.0])
//! - Output texture (private storage)
//! - Optional UI texture (for HUD overlay)
//! - Delta time, near/far plane, FOV, aspect ratio for camera parameters

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice, MTLFence, MTLPixelFormat, MTLResource,
    MTLStorageMode, MTLTexture, MTLTextureUsage,
};
use objc2_metal_fx::{MTLFXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor};

/// What an interpolator is made for. MetalFX fixes all of it at creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInterpolatorDesc {
    /// The render size: colour, depth and motion are this size (width, height).
    pub input: [usize; 2],
    /// The output size (width, height).
    pub output: [usize; 2],
    pub color: MTLPixelFormat,
    pub depth: MTLPixelFormat,
    pub motion: MTLPixelFormat,
    pub output_format: MTLPixelFormat,
    /// Optional UI texture format (for HUD overlay).
    pub ui_format: Option<MTLPixelFormat>,
}

/// One frame's inputs to [`FrameInterpolator::encode`].
pub struct FrameInterpolatorFrame<'a> {
    pub color: &'a ProtocolObject<dyn MTLTexture>,
    pub depth: &'a ProtocolObject<dyn MTLTexture>,
    pub motion: &'a ProtocolObject<dyn MTLTexture>,
    /// Written by MetalFX; it must be private storage.
    pub output: &'a ProtocolObject<dyn MTLTexture>,
    /// Optional UI texture (HUD overlay).
    pub ui: Option<&'a ProtocolObject<dyn MTLTexture>>,
    /// Delta time between frames in seconds.
    pub delta_time: f32,
    /// Near plane distance.
    pub near_plane: f32,
    /// Far plane distance.
    pub far_plane: f32,
    /// Vertical field of view in degrees.
    pub field_of_view: f32,
    /// Aspect ratio (width/height).
    pub aspect_ratio: f32,
    /// MetalFX's jitter, in render pixels.
    pub jitter: [f32; 2],
    /// Multiplies the motion texture's values into render pixels.
    pub motion_scale: [f32; 2],
    /// Depth 0 is the far plane.
    pub depth_reversed: bool,
    /// Drop the history: the first frame, a camera cut.
    pub reset: bool,
    /// A fence for resources Metal does not track.
    pub fence: Option<&'a ProtocolObject<dyn MTLFence>>,
    /// Whether color texture already includes UI (pre-composited).
    pub ui_composited: bool,
}

/// A MetalFX frame interpolator and what it was made for.
pub struct FrameInterpolator {
    interpolator: Retained<ProtocolObject<dyn MTLFXFrameInterpolator>>,
    desc: FrameInterpolatorDesc,
}

impl FrameInterpolator {
    /// Makes an interpolator for `desc` on `dev`. Fails with the reason when the GPU has no MetalFX
    /// frame interpolation, a size is 0 or over 16384, or MetalFX would not make one for these formats.
    pub fn new(dev: &ProtocolObject<dyn MTLDevice>, desc: FrameInterpolatorDesc) -> Result<Self, String> {
        // SAFETY: class methods taking the device.
        let supported = unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(dev) };
        if !supported {
            return Err(format!(
                "MetalFX frame interpolation does not support {}",
                dev.name()
            ));
        }
        // MetalFX makes textures of these sizes and aborts the process (no nil) on a size
        // Metal refuses, so they are checked first.
        sizes(&desc)?;
        // SAFETY: the descriptor's own setters, on a fresh descriptor, with sizes Metal can make
        // textures of; MetalFX returns nil for formats it rejects.
        let interpolator = unsafe {
            let d = MTLFXFrameInterpolatorDescriptor::new();
            d.setColorTextureFormat(desc.color);
            d.setDepthTextureFormat(desc.depth);
            d.setMotionTextureFormat(desc.motion);
            d.setOutputTextureFormat(desc.output_format);
            d.setInputWidth(desc.input[0]);
            d.setInputHeight(desc.input[1]);
            d.setOutputWidth(desc.output[0]);
            d.setOutputHeight(desc.output[1]);
            if let Some(ui) = desc.ui_format {
                d.setUITextureFormat(ui);
            }
            d.newFrameInterpolatorWithDevice(dev)
        };
        let interpolator =
            interpolator.ok_or_else(|| format!("MetalFX made no frame interpolator for {desc:?}"))?;
        Ok(Self { interpolator, desc })
    }

    pub fn desc(&self) -> &FrameInterpolatorDesc {
        &self.desc
    }

    /// The least usage MetalFX needs of the colour, depth, motion, output and UI textures.
    pub fn usage(&self) -> [MTLTextureUsage; 5] {
        let s = &self.interpolator;
        // SAFETY: plain properties of a live interpolator.
        unsafe {
            [
                s.colorTextureUsage(),
                s.depthTextureUsage(),
                s.motionTextureUsage(),
                s.outputTextureUsage(),
                s.uiTextureUsage(),
            ]
        }
    }

    /// Encodes one frame's interpolation into `cb`, or says why `frame` or `cb` does not fit.
    /// A committed `cb` is refused. The caller must have ended every encoder on `cb` first.
    pub fn encode(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &FrameInterpolatorFrame<'_>,
    ) -> Result<(), String> {
        let status = cb.status();
        if status != MTLCommandBufferStatus::NotEnqueued
            && status != MTLCommandBufferStatus::Enqueued
        {
            return Err(format!(
                "the command buffer is already committed ({status:?})"
            ));
        }
        self.check(frame)?;
        let s = &self.interpolator;
        // SAFETY: `cb` is not committed (checked above) and has no open encoder (the caller's
        // precondition). Every texture matches the format, size, usage and storage the interpolator
        // asks for (checked above), and all of them outlive the encode: `frame` borrows them,
        // and the command buffer retains what the encoded work uses.
        unsafe {
            s.setColorTexture(Some(frame.color));
            s.setDepthTexture(Some(frame.depth));
            s.setMotionTexture(Some(frame.motion));
            s.setOutputTexture(Some(frame.output));
            s.setUITexture(frame.ui);
            s.setDeltaTime(frame.delta_time);
            s.setNearPlane(frame.near_plane);
            s.setFarPlane(frame.far_plane);
            s.setFieldOfView(frame.field_of_view);
            s.setAspectRatio(frame.aspect_ratio);
            s.setJitterOffsetX(frame.jitter[0]);
            s.setJitterOffsetY(frame.jitter[1]);
            s.setMotionVectorScaleX(frame.motion_scale[0]);
            s.setMotionVectorScaleY(frame.motion_scale[1]);
            s.setDepthReversed(frame.depth_reversed);
            s.setShouldResetHistory(frame.reset);
            s.setIsUITextureComposited(frame.ui_composited);
            s.setFence(frame.fence);
            s.encodeToCommandBuffer(cb);
            // The texture properties retain what they are set to: let the title's textures go
            // (the command buffer retains what the encoded work uses).
            s.setColorTexture(None);
            s.setDepthTexture(None);
            s.setMotionTexture(None);
            s.setOutputTexture(None);
            s.setUITexture(None);
            s.setFence(None);
        }
        Ok(())
    }

    /// Whether every texture of `frame` is one this interpolator takes.
    fn check(&self, frame: &FrameInterpolatorFrame<'_>) -> Result<(), String> {
        let d = &self.desc;
        let [color, depth, motion, output, ui] = self.usage();
        fits("colour", d.color, d.input, color, frame.color)?;
        fits("depth", d.depth, d.input, depth, frame.depth)?;
        fits("motion", d.motion, d.input, motion, frame.motion)?;
        fits("output", d.output_format, d.output, output, frame.output)?;
        if frame.output.storageMode() != MTLStorageMode::Private {
            return Err(format!(
                "the output is {:?} storage; MetalFX writes private only",
                frame.output.storageMode()
            ));
        }
        if let Some(ui_tex) = frame.ui {
            let ui_fmt = d.ui_format.ok_or("UI texture provided but interpolator not made with UI format")?;
            fits("UI", ui_fmt, d.input, ui, ui_tex)?;
        }
        Ok(())
    }
}

/// The largest 2D texture side Metal makes on Apple silicon.
const MAX_SIDE: usize = 16384;

/// Whether `desc`'s sizes are ones Metal makes textures of.
fn sizes(desc: &FrameInterpolatorDesc) -> Result<(), String> {
    for (what, [w, h]) in [("input", desc.input), ("output", desc.output)] {
        if !(1..=MAX_SIDE).contains(&w) || !(1..=MAX_SIDE).contains(&h) {
            return Err(format!(
                "the {what} size {w}x{h} is not 1 to {MAX_SIDE} on each side"
            ));
        }
    }
    Ok(())
}

/// Whether texture `t`, the interpolator's `role` input or output, has `format`, `size` and at least
/// `usage`.
fn fits(
    role: &str,
    format: MTLPixelFormat,
    size: [usize; 2],
    usage: MTLTextureUsage,
    t: &ProtocolObject<dyn MTLTexture>,
) -> Result<(), String> {
    mismatch(
        role,
        (format, size, usage),
        (t.pixelFormat(), [t.width(), t.height()], t.usage()),
    )
}

type Shape = (MTLPixelFormat, [usize; 2], MTLTextureUsage);

/// `got` against what the interpolator wants of its `role` texture: the first difference, if any.
fn mismatch(role: &str, want: Shape, got: Shape) -> Result<(), String> {
    if got.0 != want.0 {
        return Err(format!(
            "the {role} texture is {:?}; the interpolator was made for {:?}",
            got.0, want.0
        ));
    }
    if got.1 != want.1 {
        return Err(format!(
            "the {role} texture is {:?}; the interpolator was made for {:?}",
            got.1, want.1
        ));
    }
    if !got.2.contains(want.2) {
        return Err(format!(
            "the {role} texture's usage {:?} lacks {:?}",
            got.2,
            want.2 - got.2
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "metalfx_frameinterpolator_tests.rs"]
mod tests;
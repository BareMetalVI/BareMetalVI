//! MetalFX spatial upscaling of the presented picture (`BAREMETAL_UPSCALER=8`): Apple's
//! `MTLFXSpatialScaler` (the MetalFX framework, macOS 14+) writes the present layer from the
//! picture the title presents (its output size, `BAREMETAL_OUTPUT`; the title itself runs its
//! own upscaler, as with 6), replacing the present pass's own full-screen draw of it (issue
//! #283, stage 1). It scales only up: a picture as large as the layer is drawn as before. The
//! planes after the picture still blend over what it writes.
//!
//! The framework is looked up at run time: a Mac without it logs one warning and every frame
//! falls back to the present pass's own draw, never refused. The scaler is made once per input
//! and output pair seen (the descriptor fixes their formats and dimensions) and only re-encoded
//! per present: MetalFX does not require the same texture instances across batches of work,
//! only ones that match the descriptor.

use crate::metal::Metal;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_metal::{MTLCommandBuffer, MTLPixelFormat, MTLTexture};
use objc2_metal_fx::{
    MTLFXSpatialScaler, MTLFXSpatialScalerBase, MTLFXSpatialScalerColorProcessingMode,
    MTLFXSpatialScalerDescriptor,
};
use std::cell::RefCell;
use std::collections::HashMap;

/// Whether the present path upscales its picture with MetalFX: `BAREMETAL_UPSCALER=8`, the
/// same switch `crates/baremetal-loader/src/resolution.rs` patches the title's upscaler
/// picker with (for 8 the title runs its own, as with 6; 6 and 7 are unchanged).
pub(crate) fn spatial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        baremetal_core::switches::UPSCALER
            .var()
            .is_ok_and(|spec| is_spatial(&spec))
    })
}

/// `BAREMETAL_UPSCALER` asks for MetalFX spatial upscaling: kind 8.
fn is_spatial(spec: &str) -> bool {
    spec.trim().parse::<u32>() == Ok(8)
}

/// The MetalFX color processing mode for the picture's format: perceptual for the
/// display-encoded 8-bit formats the title's swap chain holds (the present pass shows their
/// bytes as they are), linear for float ones; `None` for a format this does not ask MetalFX
/// to scale (the present pass's own draw shows the picture).
fn color_processing_mode(format: MTLPixelFormat) -> Option<MTLFXSpatialScalerColorProcessingMode> {
    match format {
        MTLPixelFormat::RGBA8Unorm
        | MTLPixelFormat::RGBA8Unorm_sRGB
        | MTLPixelFormat::BGRA8Unorm
        | MTLPixelFormat::BGRA8Unorm_sRGB => {
            Some(MTLFXSpatialScalerColorProcessingMode::Perceptual)
        }
        MTLPixelFormat::RGBA16Float => Some(MTLFXSpatialScalerColorProcessingMode::Linear),
        _ => None,
    }
}

/// Whether the MetalFX framework is on this Mac (macOS 14+): its spatial scaler's descriptor
/// class resolves. Said once when it does not; every frame then falls back to the present
/// pass's own draw.
fn framework() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if AnyClass::get(c"MTLFXSpatialScalerDescriptor").is_some() {
            true
        } else {
            tracing::warn!(
                "present: the MetalFX framework is not on this Mac (its \
                 MTLFXSpatialScalerDescriptor class cannot be resolved; it needs macOS 14); \
                 BAREMETAL_UPSCALER=8 falls back to the present pass's own draw, as \
                 BAREMETAL_UPSCALER=6"
            );
            false
        }
    })
}

/// A spatial scaler by what it was made for: the picture's and the present layer's formats
/// and dimensions (the textures themselves are set per present).
type Key = (MTLPixelFormat, usize, usize, MTLPixelFormat, usize, usize);
type Scaler = Retained<ProtocolObject<dyn MTLFXSpatialScaler>>;

/// The spatial scaler for each input and output pair seen, and the picture formats this Mac's
/// MetalFX was not asked to scale, each said once.
#[derive(Default)]
pub(crate) struct Spatial {
    scalers: RefCell<HashMap<Key, Result<Scaler, ()>>>,
    refused: RefCell<Vec<MTLPixelFormat>>,
    /// Said once: a picture as large as the layer, which MetalFX does not scale.
    not_smaller: std::cell::Cell<bool>,
}

impl Spatial {
    /// Upscales `input` into `output` on `cb` with Apple's MetalFX spatial scaler; `false`:
    /// this Mac, picture or layer is not one it scales, and the present pass draws the picture
    /// as with `BAREMETAL_UPSCALER=6`.
    pub(crate) fn upscale(
        &self,
        m: &Metal,
        input: &ProtocolObject<dyn MTLTexture>,
        output: &ProtocolObject<dyn MTLTexture>,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> bool {
        let Some(mode) = color_processing_mode(input.pixelFormat()) else {
            self.refuse(input.pixelFormat());
            return false;
        };
        // Spatial upscaling: a picture the size of the layer needs none, a larger one no
        // scaler (MetalFX scales up, the present pass's own draw scales any way).
        if input.width() >= output.width() || input.height() >= output.height() {
            if !self.not_smaller.replace(true) {
                tracing::info!(
                    picture = ?(input.width(), input.height()),
                    layer = ?(output.width(), output.height()),
                    "present: BAREMETAL_UPSCALER=8: the picture is not smaller than the present \
                     layer, so MetalFX has nothing to scale up; the present pass draws it (a \
                     smaller BAREMETAL_OUTPUT gives MetalFX the upscale)"
                );
            }
            return false;
        }
        if !framework() {
            return false;
        }
        let key = (
            input.pixelFormat(),
            input.width(),
            input.height(),
            output.pixelFormat(),
            output.width(),
            output.height(),
        );
        // The cache's borrow ends before a new scaler is put in it (a `match` on the borrow
        // would hold it through the insert).
        let cached = self.scalers.borrow().get(&key).cloned();
        let scaler = match cached {
            Some(made) => made,
            None => {
                let made = make(m, key, mode).and_then(|scaler| {
                    // SAFETY: plain properties of the scaler and the textures.
                    let (needs_in, needs_out) =
                        unsafe { (scaler.colorTextureUsage(), scaler.outputTextureUsage()) };
                    if input.usage().contains(needs_in) && output.usage().contains(needs_out) {
                        Ok(scaler)
                    } else {
                        tracing::warn!(
                            ?key,
                            input = ?input.usage(),
                            output = ?output.usage(),
                            ?needs_in,
                            ?needs_out,
                            "present: the picture or the present layer lacks a texture usage \
                             MetalFX needs; drawing it as BAREMETAL_UPSCALER=6 does"
                        );
                        Err(())
                    }
                });
                match &made {
                    Ok(_) => tracing::info!(
                        ?key,
                        "present: MetalFX spatial upscaling active: picture {}x{} to layer {}x{}",
                        key.1,
                        key.2,
                        key.4,
                        key.5
                    ),
                    Err(()) => tracing::warn!(
                        ?key,
                        "present: MetalFX would not make a spatial scaler for the picture and \
                         the present layer; drawing it as BAREMETAL_UPSCALER=6 does"
                    ),
                }
                self.scalers.borrow_mut().insert(key, made.clone());
                made
            }
        };
        let Ok(scaler) = scaler else { return false };
        // SAFETY: the textures match the formats and dimensions the scaler was made for,
        // and the drawable's texture is private storage, as its output has to be.
        unsafe {
            scaler.setColorTexture(Some(input));
            scaler.setInputContentWidth(input.width());
            scaler.setInputContentHeight(input.height());
            scaler.setOutputTexture(Some(output));
            scaler.encodeToCommandBuffer(cb);
        }
        true
    }

    /// Says once that `format` is not one this asks MetalFX to scale.
    fn refuse(&self, format: MTLPixelFormat) {
        if !self.refused.borrow().contains(&format) {
            self.refused.borrow_mut().push(format);
            tracing::warn!(
                ?format,
                "present: the picture's Metal pixel format is not one MetalFX spatial upscaling \
                 is asked to handle; drawing it as BAREMETAL_UPSCALER=6 does"
            );
        }
    }
}

/// Makes the spatial scaler for `key`'s input and output pair, colored as `mode`.
fn make(m: &Metal, key: Key, mode: MTLFXSpatialScalerColorProcessingMode) -> Result<Scaler, ()> {
    let (in_format, in_w, in_h, out_format, out_w, out_h) = key;
    // SAFETY: the descriptor's own setters, on a fresh descriptor.
    let d = unsafe {
        let d = MTLFXSpatialScalerDescriptor::new();
        d.setColorTextureFormat(in_format);
        d.setOutputTextureFormat(out_format);
        d.setInputWidth(in_w);
        d.setInputHeight(in_h);
        d.setOutputWidth(out_w);
        d.setOutputHeight(out_h);
        d.setColorProcessingMode(mode);
        d
    };
    // SAFETY: the device is the one the picture and the present layer's drawable are on.
    unsafe { d.newSpatialScalerWithDevice(&m.dev) }.ok_or(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upscaler_8_is_the_spatial_one() {
        assert!(is_spatial("8"));
        assert!(is_spatial(" 8 "));
        assert!(!is_spatial("6"));
        assert!(!is_spatial("7"));
        assert!(!is_spatial("9"));
        assert!(!is_spatial("spatial"));
        assert!(!is_spatial(""));
    }

    /// A texture of `format`, `width` by `height`, private, with `usage`.
    fn texture(
        m: &Metal,
        format: MTLPixelFormat,
        width: usize,
        height: usize,
        usage: objc2_metal::MTLTextureUsage,
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        use objc2_metal::{MTLDevice, MTLStorageMode, MTLTextureDescriptor};
        // SAFETY: plain sizes; Metal validates them at creation.
        let td = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, width, height, false,
            )
        };
        td.setStorageMode(MTLStorageMode::Private);
        td.setUsage(usage);
        m.dev.newTextureWithDescriptor(&td).unwrap()
    }

    /// The second picture of a size is scaled by the scaler made for the first; before, making
    /// the first one put it in the cache while the cache was still borrowed (a `RefCell` panic
    /// at the first present with `BAREMETAL_UPSCALER=8`).
    #[test]
    fn a_scaler_is_made_once_and_reused() {
        use objc2_metal::{MTLCommandQueue, MTLDevice, MTLTextureUsage};
        let Some(m) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if !framework() {
            return;
        }
        // SAFETY: a class method with the device.
        if !unsafe { MTLFXSpatialScalerDescriptor::supportsDevice(&m.dev) } {
            return;
        }
        let queue = m.dev.newCommandQueue().unwrap();
        let read = MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView;
        let input = texture(&m, MTLPixelFormat::BGRA8Unorm, 64, 36, read);
        let output = texture(
            &m,
            MTLPixelFormat::BGRA8Unorm,
            96,
            54,
            MTLTextureUsage::RenderTarget
                | MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite,
        );
        let spatial = Spatial::default();
        for _ in 0..2 {
            let cb = queue.commandBuffer().unwrap();
            assert!(spatial.upscale(&m, &input, &output, &cb));
            cb.commit();
            cb.waitUntilCompleted();
        }
        assert_eq!(spatial.scalers.borrow().len(), 1);
        // A picture as large as the layer is the present pass's to draw.
        let cb = queue.commandBuffer().unwrap();
        assert!(!spatial.upscale(&m, &output, &output, &cb));
    }

    #[test]
    fn display_value_formats_scale_perceptually_float_ones_linearly() {
        let perceptual = Some(MTLFXSpatialScalerColorProcessingMode::Perceptual);
        let linear = Some(MTLFXSpatialScalerColorProcessingMode::Linear);
        // The title's swap chain: display values, RGBA or BGRA, plain or sRGB-tagged.
        assert_eq!(
            color_processing_mode(MTLPixelFormat::RGBA8Unorm),
            perceptual
        );
        assert_eq!(
            color_processing_mode(MTLPixelFormat::BGRA8Unorm),
            perceptual
        );
        assert_eq!(
            color_processing_mode(MTLPixelFormat::RGBA8Unorm_sRGB),
            perceptual
        );
        assert_eq!(
            color_processing_mode(MTLPixelFormat::BGRA8Unorm_sRGB),
            perceptual
        );
        assert_eq!(color_processing_mode(MTLPixelFormat::RGBA16Float), linear);
        // The 10-bit formats of the HDR paths are not one this asks MetalFX to scale.
        assert_eq!(color_processing_mode(MTLPixelFormat::RGB10A2Unorm), None);
        assert_eq!(color_processing_mode(MTLPixelFormat::BGR10A2Unorm), None);
        assert_eq!(color_processing_mode(MTLPixelFormat::Depth32Float), None);
    }
}

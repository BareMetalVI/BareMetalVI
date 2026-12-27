//! `BAREMETAL_LOSSLESS_TARGETS=1`: colour targets that no program may write are made without
//! `PixelFormatView`. That flag alone keeps an Apple GPU from compressing them without loss, so every
//! pass loads and stores them whole, which costs most at large output sizes.
//!
//! Without the flag only the same component layout may be viewed: another one reads wrong texels. Such
//! a view is refused and counted (`target_views_refused`, must be 0); a copy into another layout goes
//! through a buffer. Targets that programs write keep the flag: masked writes into a compressed one are slower.

use baremetal_backend::resources::{Format, TextureDesc};
use baremetal_core::switches::LOSSLESS_TARGETS;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLPixelFormat, MTLTexture, MTLTextureUsage};

/// Whether the target `d` is made for lossless compression. Depth targets are compressed as they
/// are, and `R32Uint` ones are read as `RGB9E5`.
pub(super) fn takes(d: &TextureDesc) -> bool {
    d.render_target
        && !d.unordered_access
        && !d.format.is_depth()
        && d.format != Format::R32Uint
        && on()
}

fn on() -> bool {
    #[cfg(test)]
    if tests::FORCED.get() {
        return true;
    }
    LOSSLESS_TARGETS.on()
}

/// Whether a view of `t` in `format` would read wrong texels: another layout, and `t` was made without the flag.
pub(super) fn misread_as(t: &ProtocolObject<dyn MTLTexture>, format: MTLPixelFormat) -> bool {
    let plain = |f| match f {
        MTLPixelFormat::RGBA8Unorm_sRGB => MTLPixelFormat::RGBA8Unorm,
        MTLPixelFormat::BGRA8Unorm_sRGB => MTLPixelFormat::BGRA8Unorm,
        f => f,
    };
    let usage = t.usage();
    plain(t.pixelFormat()) != plain(format)
        && usage.contains(MTLTextureUsage::RenderTarget)
        && !usage.contains(MTLTextureUsage::PixelFormatView)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::Metal;
    use baremetal_backend::resources::{ResourceBackend, ViewDesc};

    thread_local! {
        pub(super) static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn view(format: Format) -> ViewDesc {
        ViewDesc {
            format,
            dim: None,
            mips: (0, 1),
            slices: (0, 1),
            swizzle: ViewDesc::IDENTITY,
        }
    }

    #[test]
    fn only_colour_targets_no_program_writes_lose_the_flag_and_their_views_stay_right() {
        let metal = Metal::new().expect("Metal device");
        let target = TextureDesc {
            render_target: true,
            ..TextureDesc::d2(Format::Rgba8Unorm, 64, 64)
        };
        let flagged = |d: &TextureDesc| {
            metal
                .create_texture(d)
                .unwrap()
                .tex
                .usage()
                .contains(MTLTextureUsage::PixelFormatView)
        };
        assert!(flagged(&target), "off: as before");
        FORCED.set(true);
        assert!(!flagged(&target));
        for keeps in [
            TextureDesc {
                render_target: false,
                ..target
            },
            TextureDesc {
                unordered_access: true,
                ..target
            },
            TextureDesc {
                format: Format::R32Uint,
                ..target
            },
            TextureDesc {
                format: Format::D32Float,
                ..target
            },
        ] {
            assert!(flagged(&keeps), "{keeps:?}");
        }

        let texture = metal.create_texture(&target).unwrap();
        let texels: Vec<u8> = (0..64 * 64 * 4).map(|i| (i * 7 % 251) as u8).collect();
        metal.upload_texture(&texture, 0, 0, &texels, 64 * 4, 0);
        let twin = metal
            .create_texture_view(&texture, &view(Format::Rgba8UnormSrgb))
            .expect("the sRGB twin");
        let mut read = vec![0; texels.len()];
        metal.read_texture(&twin, 0, 0, &mut read, 64 * 4, 0);
        assert!(read == texels);
        assert!(
            metal
                .create_texture_view(&texture, &view(Format::R32Uint))
                .is_err()
        );
        FORCED.set(false);
    }
}

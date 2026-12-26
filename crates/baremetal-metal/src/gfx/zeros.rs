//! Whether textures hold only zeros (`BAREMETAL_TARGETS_LET_GO`), read by a thread of its own: a target of a 4K picture
//! takes milliseconds.

use super::*;
use std::sync::mpsc::{Receiver, channel};

/// About how many bytes are copied out at once.
const PIECE: usize = 1 << 20;

/// Whether each of `textures` holds only zeros. No work may write one until the answer is there.
pub fn look_for_zeros<'a>(textures: impl Iterator<Item = &'a Texture>) -> Receiver<Vec<bool>> {
    let (answer, answered) = channel();
    let textures: Vec<_> = textures.map(upload_target).collect();
    let look = move || {
        let mut piece = Vec::new();
        let _ = answer.send(
            textures
                .iter()
                .map(|t| holds_zeros(t, &mut piece))
                .collect(),
        );
    };
    // Without a thread there is no answer.
    let _ = std::thread::Builder::new()
        .name("look-for-zeros".into())
        .spawn(look);
    answered
}

/// `false` also for depth, which the processor is not to read.
fn holds_zeros(UploadTarget { tex, format }: &UploadTarget, piece: &mut Vec<u8>) -> bool {
    let (1, texel, false) = (format.block().0, format.block().1, format.is_depth()) else {
        return false;
    };
    let layers = tex.arrayLength();
    (0..tex.mipmapLevelCount()).all(|mip| {
        let [w, h, d] = [tex.width(), tex.height(), tex.depth()].map(|n| (n >> mip).max(1));
        let row = w * texel;
        let rows = (PIECE / row).clamp(1, h);
        piece.resize(row * rows, 0);
        (0..layers * d).all(|at| {
            (0..h).step_by(rows).all(|y| {
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y, z: at % d },
                    size: size([w, rows.min(h - y), 1]),
                };
                let to = NonNull::from(piece.as_mut_slice()).cast();
                // SAFETY: `piece` has room for `rows` rows.
                unsafe {
                    tex.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                        to,
                        row,
                        row * rows,
                        region,
                        mip,
                        at / d,
                    )
                };
                piece[..row * rows.min(h - y)]
                    .iter()
                    .fold(0, |any, byte| any | byte)
                    == 0
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `byte` to all of `t`, and `last` to the last one.
    fn fill(t: &Texture, layers: usize, byte: u8, last: u8) {
        let (w, h, d) = (t.tex.width(), t.tex.height(), t.tex.depth());
        for mip in 0..t.tex.mipmapLevelCount() {
            let [w, h, d] = [w, h, d].map(|n| (n >> mip).max(1));
            let row = t.format.row_bytes(w);
            let mut bytes = vec![byte; row * h * d];
            for layer in 0..layers {
                if (mip + 1, layer + 1) == (t.tex.mipmapLevelCount(), layers) {
                    *bytes.last_mut().unwrap() = last;
                }
                upload_target(t).upload_texture(mip, layer, &bytes, row, row * h);
            }
        }
    }

    /// Nothing runs on the GPU. What the driver hands out again was full before.
    #[test]
    fn a_target_made_again_holds_zeros_and_one_byte_is_found() {
        let metal = Metal::new().expect("Metal device");
        let zeros = |t: &Texture| look_for_zeros(std::iter::once(t)).recv().unwrap() == [true];
        let target = |format, w, h| TextureDesc {
            render_target: true,
            unordered_access: true,
            ..TextureDesc::d2(format, w, h)
        };
        for desc in [
            target(Format::R8Unorm, 333, 77),
            target(Format::Rgba8Unorm, 64, 64),
            target(Format::Rg11b10Float, 2304, 1440),
            target(Format::Rgba16Float, 1920, 1080),
            TextureDesc {
                mips: 5,
                ..target(Format::Rgba16Float, 512, 256)
            },
            TextureDesc {
                dim: TexDim::D2Array,
                depth_or_layers: 3,
                mips: 2,
                ..target(Format::R32Float, 100, 60)
            },
            TextureDesc {
                dim: TexDim::D3,
                depth_or_layers: 24,
                ..target(Format::Rgba16Float, 160, 90)
            },
        ] {
            let layers = if desc.dim == TexDim::D2Array {
                desc.depth_or_layers
            } else {
                1
            };
            for _ in 0..4 {
                let t = metal.create_texture(&desc).unwrap();
                assert!(zeros(&t), "made anew: {desc:?}");
                fill(&t, layers, 0, 1);
                assert!(!zeros(&t), "its last byte is not zero: {desc:?}");
                fill(&t, layers, 0xff, 0xff);
            }
        }
        let depth = metal
            .create_texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::D32Float, 64, 64)
            })
            .unwrap();
        assert!(!zeros(&depth), "nobody looks");
    }
}

//! What drawn targets hold, packed while nothing names them (`BAREMETAL_TARGETS_PACK`): by a thread of its own at a low
//! priority, from textures that no work under way names, and at most [`A_SECOND`] bytes a second.

use super::*;
use baremetal_backend::resources::Packed;
use baremetal_platform::thread;
use std::ffi::c_void;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

/// About how many bytes are packed together.
const PIECE: usize = 1 << 20;
const A_SECOND: usize = 64 << 20;
/// `COMPRESSION_LZ4`: a third as small as LZFSE on the title's targets, but it comes back several times as fast.
const LZ4: i32 = 0x100;

#[link(name = "compression")]
unsafe extern "C" {
    fn compression_encode_buffer(
        to: *mut u8,
        room: usize,
        from: *const u8,
        len: usize,
        scratch: *mut c_void,
        algorithm: i32,
    ) -> usize;
    fn compression_decode_buffer(
        to: *mut u8,
        room: usize,
        from: *const u8,
        len: usize,
        scratch: *mut c_void,
        algorithm: i32,
    ) -> usize;
}

/// Some rows of one level and layer.
struct Piece {
    mip: usize,
    layer: usize,
    region: MTLRegion,
    row: usize,
    bytes: usize,
}

/// All of a texture, always in the same order. `None`: the processor cannot read it texel by texel.
fn pieces(UploadTarget { tex, format }: &UploadTarget) -> Option<Vec<Piece>> {
    let (1, texel, false) = (format.block().0, format.block().1, format.is_depth()) else {
        return None;
    };
    if tex.sampleCount() != 1 {
        return None;
    }
    let mut all = Vec::new();
    for mip in 0..tex.mipmapLevelCount() {
        let [w, h, d] = [tex.width(), tex.height(), tex.depth()].map(|n| (n >> mip).max(1));
        let row = w * texel;
        let rows = (PIECE / row).clamp(1, h);
        for at in 0..mtl_texture_slices(tex) * d {
            for y in (0..h).step_by(rows) {
                let rows = rows.min(h - y);
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y, z: at % d },
                    size: size([w, rows, 1]),
                };
                all.push(Piece {
                    mip,
                    layer: at / d,
                    region,
                    row,
                    bytes: row * rows,
                });
            }
        }
    }
    Some(all)
}

/// Reads `piece` of `tex` into `to`, which it makes as large.
fn read(tex: &ProtocolObject<dyn MTLTexture>, piece: &Piece, to: &mut Vec<u8>) {
    to.resize(piece.bytes, 0);
    let to = NonNull::from(to.as_mut_slice()).cast();
    // SAFETY: `to` has room for the rows of the piece.
    unsafe {
        tex.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
            to,
            piece.row,
            piece.bytes,
            piece.region,
            piece.mip,
            piece.layer,
        )
    };
}

/// The bytes of a piece, from `packed`. As long as the piece it is the bytes themselves.
fn unpacked<'a>(packed: &'a [u8], bytes: usize, room: &'a mut Vec<u8>) -> Option<&'a [u8]> {
    if packed.len() == bytes {
        return Some(packed);
    }
    room.resize(bytes, 0);
    // SAFETY: both lengths are those of the buffers.
    let len = unsafe {
        compression_decode_buffer(
            room.as_mut_ptr(),
            bytes,
            packed.as_ptr(),
            packed.len(),
            std::ptr::null_mut(),
            LZ4,
        )
    };
    (len == bytes).then_some(room)
}

/// Packs each of `textures`. `None` for one that would keep more than half of its size, and for one that cannot be read. No work
/// may write one until the answer is there.
pub fn pack_textures<'a>(
    textures: impl Iterator<Item = &'a Texture>,
) -> Receiver<Vec<Option<Packed>>> {
    let (answer, answered) = channel();
    let textures: Vec<_> = textures.map(upload_target).collect();
    let work = move || {
        thread::background();
        let _ = answer.send(textures.iter().map(|t| pack(t, A_SECOND)).collect());
    };
    // Without a thread there is no answer.
    let _ = std::thread::Builder::new()
        .name("pack-targets".into())
        .spawn(work);
    answered
}

fn pack(texture: &UploadTarget, a_second: usize) -> Option<Packed> {
    let pieces = pieces(texture)?;
    let most = pieces.iter().map(|p| p.bytes).sum::<usize>() / 2;
    let (mut held, mut plain, mut room) = (0, Vec::new(), Vec::new());
    let mut packed = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        read(&texture.tex, piece, &mut plain);
        room.resize(piece.bytes, 0);
        // One byte less than the piece, so that no packed piece is as long as the piece.
        // SAFETY: both lengths are those of the buffers.
        let len = unsafe {
            compression_encode_buffer(
                room.as_mut_ptr(),
                piece.bytes - 1,
                plain.as_ptr(),
                piece.bytes,
                std::ptr::null_mut(),
                LZ4,
            )
        };
        packed.push(Box::from(if len == 0 { &plain[..] } else { &room[..len] }));
        held += if len == 0 { piece.bytes } else { len };
        crate::frame_time::count(
            crate::frame_time::Metric::TargetsPackReadKb,
            piece.bytes as u64 >> 10,
        );
        if held > most {
            return None;
        }
        std::thread::sleep(Duration::from_secs_f64(
            piece.bytes as f64 / a_second as f64,
        ));
    }
    Some(Packed {
        pieces: packed,
        bytes: held,
    })
}

/// Puts `packed` into `texture`, which no work names yet. Whether it fits; if not, the texture holds nothing of use.
pub fn unpack_texture(packed: &Packed, texture: &Texture) -> bool {
    let to = upload_target(texture);
    let Some(pieces) = pieces(&to).filter(|p| p.len() == packed.pieces.len()) else {
        return false;
    };
    let both: Vec<_> = pieces
        .iter()
        .zip(packed.pieces.iter().map(|p| &**p))
        .collect();
    let to = &to;
    let put = |(piece, packed): &(&Piece, &[u8])| {
        let UploadTarget { tex, .. } = to;
        let mut room = Vec::new();
        let Some(plain) = unpacked(packed, piece.bytes, &mut room) else {
            return false;
        };
        let from = NonNull::from(plain).cast();
        // SAFETY: `plain` holds the rows of the piece; no two pieces share a texel.
        unsafe {
            tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                piece.region,
                piece.mip,
                piece.layer,
                from,
                piece.row,
                piece.bytes,
            )
        };
        true
    };
    let ok = if both.len() < 4 {
        both.iter().all(put)
    } else {
        thread::on_all_cores(&both, put)
            .into_iter()
            .all(|fits| fits)
    };
    if ok { texture_layout::uploaded(&to.tex, to.format); }
    ok
}

/// Whether `texture`, which no work writes now, still holds what was packed.
pub fn holds_packed(packed: &Packed, texture: &Texture) -> bool {
    let from = upload_target(texture);
    let (mut now, mut room) = (Vec::new(), Vec::new());
    pieces(&from)
        .filter(|p| p.len() == packed.pieces.len())
        .is_some_and(|pieces| {
            pieces.iter().zip(&packed.pieces).all(|(piece, packed)| {
                read(&from.tex, piece, &mut now);
                unpacked(packed, piece.bytes, &mut room) == Some(&now[..])
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(metal: &Metal, desc: TextureDesc) -> Texture {
        metal
            .create_texture(&TextureDesc {
                render_target: true,
                unordered_access: true,
                ..desc
            })
            .unwrap()
    }

    /// Fills every piece of `t` with `byte(piece, place)`.
    fn fill(t: &Texture, byte: impl Fn(usize, usize) -> u8) {
        let to = upload_target(t);
        let pieces = pieces(&to).unwrap();
        let bytes = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (0..p.bytes).map(|at| byte(i, at)).collect())
            .collect();
        assert!(unpack_texture(
            &Packed {
                pieces: bytes,
                bytes: 0
            },
            t
        ));
    }

    /// Nothing runs on the GPU.
    #[test]
    fn what_a_target_holds_comes_back_and_another_byte_is_found() {
        let metal = Metal::new().expect("Metal device");
        // Rows of a few colours, with a piece of noise that stays as it is.
        let picture = |i: usize, at: usize| {
            if i == 1 {
                (at.wrapping_mul(0x9e37_79b9) >> 13) as u8
            } else {
                (at / 4096 + i) as u8
            }
        };
        for desc in [
            TextureDesc::d2(Format::Rgba8Unorm, 3840, 2160),
            TextureDesc::d2(Format::Rgba16Float, 1280, 720),
            TextureDesc {
                mips: 5,
                ..TextureDesc::d2(Format::Rg11b10Float, 1024, 1024)
            },
            TextureDesc {
                dim: TexDim::D2Array,
                depth_or_layers: 6,
                ..TextureDesc::d2(Format::R32Float, 300, 260)
            },
            TextureDesc {
                dim: TexDim::D3,
                depth_or_layers: 24,
                ..TextureDesc::d2(Format::Rgba16Float, 160, 90)
            },
        ] {
            let (before, after) = (target(&metal, desc), target(&metal, desc));
            fill(&before, picture);
            let packed = pack(&upload_target(&before), usize::MAX).expect("it packs well");
            assert_eq!(
                packed.bytes,
                packed.pieces.iter().map(|p| p.len()).sum::<usize>()
            );
            assert!(holds_packed(&packed, &before) && !holds_packed(&packed, &after));
            let start = std::time::Instant::now();
            assert!(unpack_texture(&packed, &after));
            println!(
                "{:?} {}x{}: {} KiB packed, back in {:?}",
                desc.format,
                desc.width,
                desc.height,
                packed.bytes >> 10,
                start.elapsed()
            );
            assert!(holds_packed(&packed, &after), "{desc:?}");
            let last = packed.pieces.len() - 1;
            fill(&after, |i, at| {
                picture(i, at) ^ u8::from((i, at) == (last, 7))
            });
            assert!(!holds_packed(&packed, &after), "one byte: {desc:?}");
            let other = target(&metal, TextureDesc::d2(Format::Rgba8Unorm, 16, 16));
            assert!(
                !unpack_texture(&packed, &other) || last == 0,
                "another shape"
            );
        }
        let noise = target(&metal, TextureDesc::d2(Format::Rgba8Unorm, 1024, 1024));
        fill(&noise, |i, at| {
            (at.wrapping_mul(0x9e37_79b9) >> 13) as u8 ^ (at >> 7) as u8 ^ i as u8
        });
        let depth = target(
            &metal,
            TextureDesc {
                unordered_access: false,
                ..TextureDesc::d2(Format::D32Float, 64, 64)
            },
        );
        let answer = pack_textures([&noise, &depth].into_iter()).recv().unwrap();
        assert!(answer.iter().all(Option::is_none), "neither goes");
    }
}

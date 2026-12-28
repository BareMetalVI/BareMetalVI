//! Copying a photo the GPU drew back into title memory, where the title's CPU encodes it (the same
//! fault as WinMac #533). It differs from the other textures copied back in two ways: it is drawn
//! or copied into, not written by a dispatch, so `NativeHost::take_written` never names it, and its
//! memory is made of single pages, scattered in the pool.

use super::super::memory::PoolTable;
use super::*;

/// The 960x536 RGBA8 picture the title's CPU encodes as a photo.
pub(super) fn is_photo(info: &TextureInfo) -> bool {
    info.dimension == Dimension::Tex2d
        && (info.width, info.height, info.depth_or_layers, info.format) == (960, 536, 1, 28)
}

/// About four frames of submissions.
const SUBMISSIONS: u8 = 16;

/// Photos noted as written, and how many more submissions copy each back: a write is noted when it
/// is recorded, and other work can go to the GPU before it does.
#[derive(Default)]
pub(super) struct Written(Vec<(usize, u8)>);

impl Written {
    pub(super) fn note(&mut self, key: usize) {
        self.0.retain(|&(k, _)| k != key);
        self.0.push((key, SUBMISSIONS));
    }

    /// Work went to the GPU: adds the photos it may have written to `written`.
    pub(super) fn submitted(&mut self, written: &mut Vec<usize>) {
        self.0.retain_mut(|(key, left)| {
            written.push(*key);
            *left -= 1;
            *left > 0
        });
    }
}

/// The version of the mappings that show the whole photo; `None` if some of it is not mapped.
pub(super) fn mapped_at(pools: &PoolTable, info: &TextureInfo) -> Option<u64> {
    pools.with_pieces(info.memory as u64, info.size as u64, |_, version| version)
}

/// Writes `tiled` over the photo's memory if its mappings are still those of `mapped_at`.
pub(super) fn write(
    pools: &PoolTable,
    info: &TextureInfo,
    mapped_at: u64,
    tiled: &[u8],
) -> Option<bool> {
    assert_eq!(tiled.len(), info.size);
    pools.with_pieces(info.memory as u64, info.size as u64, |pieces, version| {
        if version != mapped_at {
            return false;
        }
        let mut rest = tiled;
        for &(at, len) in pieces {
            let (piece, after) = rest.split_at(len);
            // SAFETY: the pool table holds the piece's mapping stable for this copy, and `piece`
            // is as long as it.
            unsafe { std::ptr::copy_nonoverlapping(piece.as_ptr(), at.cast_mut(), len) };
            rest = after;
        }
        true
    })
}

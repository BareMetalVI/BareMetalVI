//! Render targets made over their own title memory (`BAREMETAL_TARGETS_IN_TITLE`, #500, #8).
//!
//! On the console a render target lives in the pages the title gave it, and the title reuses those
//! pages for other targets within a frame. Here each target got a host texture of its own besides
//! (about 1.5 GB on a 16 GB Mac, where Metal then ran out of GPU memory as the world loaded). A
//! colour target the backend can show as a linear texture over the title's pool buffer is made
//! there instead: the GPU draws into the title's pages and the host keeps no copy. Its texels are
//! linear there, not in the console's tiled layout; nothing on the host reads that layout back
//! from a target's memory (targets start empty and are the GPU's, `textures.rs`), so the scanner
//! does not watch it, and a remap of its memory makes it again over the new pages.

use super::super::title::Title;
use super::{RENDER_TARGET, TextureInfo};
use crate::native::host::DescriptorBackend;
use baremetal_backend::resources::{PresentBackend, TexDim, TextureDesc};
use std::rc::Rc;

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// A render target made over its own title memory (`BAREMETAL_TARGETS_IN_TITLE`, #500): a
    /// single-level 2D colour target of one sample in an uncompressed format, all of whose memory
    /// lies in one pool at an address and with a row pitch the backend can show as a linear texture,
    /// the linear rows fitting the title's size. Its row pitch with it; `None` makes a copy.
    pub(super) fn over_title_memory(
        &self,
        info: &TextureInfo,
        desc: &TextureDesc,
        dropped: usize,
    ) -> Option<(Rc<B::Texture>, usize)> {
        let (block, bytes) = desc.format.block();
        if dropped != 0
            || info.flags & RENDER_TARGET == 0
            || desc.format.is_depth()
            || desc.dim != TexDim::D2
            || desc.mips != 1
            || desc.depth_or_layers != 1
            || info.layout.desc.samples > 1
            || block != 1
        {
            return None;
        }
        let pools = self.host.memory();
        let (pool, at) = pools.resolve(info.memory as u64, info.size as u64)?;
        let align = self.host.backend.linear_alignment(desc.format).max(1);
        let pitch = (desc.width * bytes).next_multiple_of(align);
        if !(at as usize - pool.base).is_multiple_of(align) || pitch * desc.height > info.size {
            return None;
        }
        let buffer = self.host.pool_buffer(pool.id, pool.base, pool.len).ok()?;
        match self
            .host
            .backend
            .create_texture_over_memory(&buffer, at, desc, pitch)
        {
            Ok(t) => Some((Rc::new(t), pitch)),
            Err(e) => {
                tracing::debug!(error = %e, ?desc, "a render target could not be made over its title memory; copied");
                None
            }
        }
    }

    /// Whether `key`'s host texture is its own title memory (`BAREMETAL_TARGETS_IN_TITLE`).
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn in_title(&self, key: usize) -> bool {
        self.textures
            .get(&key)
            .is_some_and(|t| t.in_title.is_some())
    }

    /// The row pitch of `key`'s texture over its title memory.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn title_pitch(&self, key: usize) -> Option<usize> {
        self.textures.get(&key).and_then(|t| t.in_title)
    }

    /// Bytes of host texture copies the budget counts.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn copy_bytes(&self) -> u64 {
        self.budget.live
    }
}

use super::{Prepared, Title, UNORDERED_ACCESS, upload_levels};
use baremetal_metal::{
    metal::Metal,
    texture_upload::{TextureReaders, TextureUpload},
};

impl Prepared {
    /// Readers can finish while the title lock is released. Admission checks again under it.
    pub(in crate::native) fn has_dirty_rows(&self) -> bool {
        self.ready
            .iter()
            .any(|item| item.row_base.is_some() && item.levels.is_some())
    }
}

impl Title<Metal> {
    pub(in crate::native) fn texture_upload_readers(&self) -> Option<TextureReaders> {
        self.host.backend.texture_upload_readers()
    }

    pub(in crate::native) fn sync_apply_ring(&mut self, prepared: Prepared) {
        if !self.host.backend.texture_upload_ring_enabled() {
            self.sync_apply(prepared);
            return;
        }
        self.sync_apply_with(prepared, |metal, t, levels| {
            let fresh = t.last.is_none() && t.uploads == 0;
            let dirty = levels.first().is_some_and(|level| level.rows.is_some());
            if (fresh || dirty)
                && !t.gpu_written
                && !t.info.render_target()
                && t.info.flags & UNORDERED_ACCESS == 0
            {
                let uploads: Vec<_> = levels
                    .iter()
                    .map(|level| TextureUpload {
                        mip: level.mip,
                        slice: level.slice,
                        rows: level.rows.clone(),
                        bytes: &level.texels,
                        row_pitch: level.row,
                        slice_pitch: level.slice_pitch,
                    })
                    .collect();
                if metal.stage_texture_upload(&t.texture, &uploads) {
                    return;
                }
            }
            upload_levels(metal, &t.texture, levels);
        });
        self.host.backend.commit_texture_uploads();
    }
}

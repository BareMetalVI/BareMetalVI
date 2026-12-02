use super::{Prepared, Title, UNORDERED_ACCESS, upload_levels};
use baremetal_metal::{metal::Metal, texture_upload::TextureUpload};

impl Title<Metal> {
    pub(in crate::native) fn sync_apply_ring(&mut self, prepared: Prepared) {
        if !self.host.backend.texture_upload_ring_enabled() {
            self.sync_apply(prepared);
            return;
        }
        self.sync_apply_with(prepared, |metal, t, levels| {
            if t.last.is_none()
                && t.uploads == 0
                && !t.gpu_written
                && !t.info.render_target()
                && t.info.flags & UNORDERED_ACCESS == 0
                && levels.iter().all(|level| level.rows.is_none())
            {
                let uploads: Vec<_> = levels
                    .iter()
                    .map(|level| TextureUpload {
                        mip: level.mip,
                        slice: level.slice,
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

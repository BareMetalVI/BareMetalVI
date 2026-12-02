use super::{Prepared, Title, UNORDERED_ACCESS, upload_levels};
use baremetal_metal::{metal::Metal, texture_upload::TextureUpload};

impl Title<Metal> {
    pub(in crate::native) fn sync_apply_ring(&mut self, prepared: Prepared) {
        if !self.host.backend.texture_upload_ring_enabled() {
            self.sync_apply(prepared);
            return;
        }
        let min_bytes = self.host.backend.texture_upload_ring_min_bytes();
        self.sync_apply_with(prepared, |metal, t, levels| {
            if t.gpu_written || t.info.render_target() || t.info.flags & UNORDERED_ACCESS != 0 {
                upload_levels(metal, &t.texture, levels);
                return;
            }

            // Prepared levels name disjoint mips, slices, or dirty row ranges. Put the small
            // updates on the texture before staging so they cannot flush this batch's blits.
            let mut uploads = Vec::new();
            for level in levels {
                if level.texels.len() < min_bytes {
                    upload_levels(metal, &t.texture, std::slice::from_ref(level));
                    continue;
                }
                uploads.push(TextureUpload {
                    mip: level.mip,
                    slice: level.slice,
                    rows: level.rows.clone(),
                    bytes: &level.texels,
                    row_pitch: level.row,
                    slice_pitch: level.slice_pitch,
                });
            }
            if !uploads.is_empty() && !metal.stage_texture_upload(&t.texture, &uploads) {
                for level in levels
                    .iter()
                    .filter(|level| level.texels.len() >= min_bytes)
                {
                    upload_levels(metal, &t.texture, std::slice::from_ref(level));
                }
            }
        });
        self.host.backend.commit_texture_uploads();
    }
}

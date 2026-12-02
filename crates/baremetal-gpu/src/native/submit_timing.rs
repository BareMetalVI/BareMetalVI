//! Frame timing for the locked apply phase of the split texture sync.

use super::{glue::MetalTitle, textures::Prepared};
use baremetal_metal::frame_time::{Metric, Timer};

pub(super) fn sync_apply(title: &mut MetalTitle, prepared: Prepared) {
    let _timer = Timer::new(Metric::HoldSyncApply);
    title.sync_apply_ring(prepared);
}

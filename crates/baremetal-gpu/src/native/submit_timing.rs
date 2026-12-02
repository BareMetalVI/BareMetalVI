//! Frame timing for the locked apply phase of the split texture sync.

use super::{glue::MetalTitle, textures::Prepared};
use baremetal_metal::frame_time::{self, Metric, Timer};
use std::cell::Cell;

thread_local! {
    static READ_BUCKET: Cell<Option<Metric>> = const { Cell::new(None) };
}

#[inline]
fn sync_read_trace() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TRACE_SYNC_READS) && frame_time::enabled()
}

pub(super) struct SyncReadScope {
    previous: Option<Metric>,
    _timer: Option<Timer>,
}

impl SyncReadScope {
    pub(super) fn enter(reads: Metric, time: Option<Metric>) -> Option<Self> {
        sync_read_trace().then(|| Self {
            previous: READ_BUCKET.replace(Some(reads)),
            _timer: time.map(Timer::new),
        })
    }
}

impl Drop for SyncReadScope {
    fn drop(&mut self) {
        READ_BUCKET.set(self.previous);
    }
}

#[inline]
pub(super) fn kernel_read() {
    if sync_read_trace()
        && let Some(metric) = READ_BUCKET.get()
    {
        frame_time::count(metric, 1);
    }
}

pub(super) fn sync_apply(title: &mut MetalTitle, prepared: Prepared) {
    let _reads = SyncReadScope::enter(Metric::SyncUploadApplyReads, None);
    let _timer = Timer::new(Metric::HoldSyncApply);
    title.sync_apply_ring(prepared);
}

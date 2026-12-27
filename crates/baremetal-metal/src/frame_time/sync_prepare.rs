//! Split the two off-lock SyncPrepare scopes without summing concurrent worker time.
use super::{Counters, Metric::*, TOTAL, nanos};
use std::cell::Cell;
use std::time::Instant;

#[derive(Clone, Copy, Default)]
struct Batch {
    own: (usize, usize),
    total: (usize, usize),
    joining: Option<Instant>,
    wait: u64,
    upload: bool,
}

// Only the submitting thread has a SyncPrepare timer. Helpers run the same reader loop.
thread_local! {
    static ACTIVE: Cell<Option<Batch>> = const { Cell::new(None) };
}

pub(super) fn begin() {
    ACTIVE.set(Some(Batch::default()));
}

pub struct Reader(Option<Batch>);

pub fn reader() -> Reader {
    Reader(ACTIVE.get())
}

impl Reader {
    #[inline]
    pub fn read(&mut self, bytes: usize) {
        if let Some(b) = &mut self.0 {
            b.own.0 += 1;
            b.own.1 += bytes;
        }
    }

    pub fn joining(self) {
        if let Some(mut b) = self.0 {
            b.joining = Some(Instant::now());
            ACTIVE.set(Some(b));
        }
    }
}

pub fn joined(textures: usize, bytes: impl FnOnce() -> usize) {
    if let Some(mut b) = ACTIVE.get() {
        b.wait = b.joining.map_or(0, |start| nanos(start.elapsed()));
        b.total = (textures, bytes());
        ACTIVE.set(Some(b));
    }
}

pub fn uploading(textures: usize, bytes: usize) {
    if let Some(mut b) = ACTIVE.get() {
        b.upload = true;
        b.total = (textures, bytes);
        ACTIVE.set(Some(b));
    }
}

pub(super) fn finish(ns: u64) {
    if let Some(batch) = ACTIVE.take() {
        batch.record(&TOTAL, ns);
    }
}

impl Batch {
    fn record(self, counters: &Counters, ns: u64) {
        let (textures, bytes) = self.total;
        if self.upload {
            counters.add(SyncPrepareUpload, ns);
            counters.add(SyncPrepareUploadTextures, textures as u64);
            counters.add(SyncPrepareUploadBytes, bytes as u64);
            return;
        }
        let (own, size) = self.own;
        counters.add(SyncPrepareRead, ns.saturating_sub(self.wait));
        counters.add(SyncPrepareReadTextures, own as u64);
        counters.add(SyncPrepareReadBytes, size as u64);
        counters.add(SyncPrepareWait, self.wait);
        counters.add(SyncPrepareWaitTextures, textures.saturating_sub(own) as u64);
        counters.add(SyncPrepareWaitBytes, bytes.saturating_sub(size) as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_timed_caller_counts_its_own_jobs() {
        joined(1, || panic!("untimed batch scanned"));
        begin();
        let mut caller = reader();
        caller.read(12);
        caller.joining();
        joined(1, || 12);
        let batch = ACTIVE.take().unwrap();
        assert_eq!(batch.own, (1, 12));
        assert_eq!(batch.total, batch.own);
        assert!(batch.joining.is_some());
        begin();
        uploading(1, 8);
        let upload = ACTIVE.take().unwrap();
        assert!(upload.upload);
        assert_eq!(upload.total, (1, 8));
    }

    #[test]
    fn overlapping_reads_count_once_and_only_the_join_is_wait() {
        let counters = Counters::new();
        Batch {
            own: (1, 20),
            total: (3, 90),
            wait: 7,
            ..Batch::default()
        }
        .record(&counters, 30);
        Batch {
            upload: true,
            total: (2, 45),
            ..Batch::default()
        }
        .record(&counters, 11);
        let v = counters.snapshot().values;
        assert_eq!(v[SyncPrepareRead as usize], 23);
        assert_eq!(v[SyncPrepareWait as usize], 7);
        assert_eq!(v[SyncPrepareUpload as usize], 11);
        assert_eq!(v[SyncPrepareReadTextures as usize], 1);
        assert_eq!(v[SyncPrepareReadBytes as usize], 20);
        assert_eq!(v[SyncPrepareWaitTextures as usize], 2);
        assert_eq!(v[SyncPrepareWaitBytes as usize], 70);
        assert_eq!(v[SyncPrepareUploadTextures as usize], 2);
        assert_eq!(v[SyncPrepareUploadBytes as usize], 45);
    }
}

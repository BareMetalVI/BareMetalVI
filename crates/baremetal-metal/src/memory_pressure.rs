//! `mem_*` on the `frame time:` line: what the whole Mac's memory did during the frame (#1238).
//!
//! On a 16 GB Mac a slow frame may be the system moving pages, not the host's own work: the
//! compressor packing pages to make room, a thread waiting for one to be unpacked or read back
//! from the swap file. The host's own traces count its memory by owner; these are the kernel's
//! counters for all processes (`host_statistics64`, one call a frame, only while the frame line
//! is written): pages compressed, decompressed, swapped in and out and read from files since the
//! last frame, and the wired, compressed and free memory at its end.
// shortcut: macOS brings these counters up to date in steps, and one was seen to stand still
// for up to a second, so a frame's own numbers may belong to its neighbours: read them over a
// run of frames. They are the Mac's, not this process's: close other programs to compare runs.

use crate::frame_time::{self, Metric};
use std::sync::Mutex;

/// The kernel's running counts, in pages.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Counts {
    compressed: u64,
    decompressed: u64,
    swapped_in: u64,
    swapped_out: u64,
    paged_in: u64,
    /// Now, not running counts.
    wired: u64,
    in_compressor: u64,
    free: u64,
}

impl Counts {
    fn now() -> Option<Counts> {
        // SAFETY: plain data the call fills, as many words as `count` says.
        let mut v: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `v` holds `count` words; the host port is this task's own.
        #[allow(deprecated)]
        let ok = unsafe {
            libc::host_statistics64(
                libc::mach_host_self(),
                libc::HOST_VM_INFO64,
                (&raw mut v).cast(),
                &mut count,
            )
        };
        (ok == libc::KERN_SUCCESS).then(|| Counts {
            compressed: v.compressions,
            decompressed: v.decompressions,
            swapped_in: v.swapins,
            swapped_out: v.swapouts,
            paged_in: v.pageins,
            wired: u64::from(v.wire_count),
            in_compressor: u64::from(v.compressor_page_count),
            free: u64::from(v.free_count),
        })
    }

    /// What a frame that began at `before` adds to the line: pages moved since, and megabytes
    /// held now, for pages of `page` bytes.
    pub(crate) fn since(self, before: Counts, page: u64) -> [(Metric, u64); 8] {
        let mb = |pages: u64| pages * page >> 20;
        [
            (
                Metric::MemCompressed,
                self.compressed.saturating_sub(before.compressed),
            ),
            (
                Metric::MemDecompressed,
                self.decompressed.saturating_sub(before.decompressed),
            ),
            (
                Metric::MemSwappedIn,
                self.swapped_in.saturating_sub(before.swapped_in),
            ),
            (
                Metric::MemSwappedOut,
                self.swapped_out.saturating_sub(before.swapped_out),
            ),
            (
                Metric::MemPagedIn,
                self.paged_in.saturating_sub(before.paged_in),
            ),
            (Metric::MemWiredMb, mb(self.wired)),
            (Metric::MemCompressorMb, mb(self.in_compressor)),
            (Metric::MemFreeMb, mb(self.free)),
        ]
    }
}

/// Adds the frame's numbers to the line that is about to be written.
pub(crate) fn frame() {
    static BEFORE: Mutex<Option<Counts>> = Mutex::new(None);
    let Some(now) = Counts::now() else { return };
    let before = BEFORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(now);
    // The first frame has nothing to count from.
    for (metric, n) in now.since(before.unwrap_or(now), crate::mem::page_size() as u64) {
        frame_time::maximum(metric, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_counts_the_pages_moved_since_the_last_and_the_memory_held_now() {
        let before = Counts {
            compressed: 100,
            decompressed: 50,
            swapped_in: 7,
            swapped_out: 9,
            paged_in: 3,
            wired: 1,
            in_compressor: 1,
            free: 1,
        };
        let now = Counts {
            compressed: 164,
            decompressed: 50,
            swapped_in: 8,
            swapped_out: 19,
            paged_in: 3,
            wired: 256,
            in_compressor: 128,
            free: 64,
        };
        let got = now.since(before, 16384).map(|(_, n)| n);
        assert_eq!(got, [64, 0, 1, 10, 0, 4, 2, 1]);
        // The first frame, counted from itself, and a counter that went back: nothing moved.
        assert_eq!(now.since(now, 16384).map(|(_, n)| n)[..5], [0; 5]);
        assert_eq!(before.since(now, 16384).map(|(_, n)| n)[..5], [0; 5]);
    }

    #[test]
    fn the_kernel_gives_its_counts() {
        let now = Counts::now().expect("host_statistics64");
        assert!(now.wired > 0 && now.free > 0, "{now:?}");
        let later = Counts::now().unwrap();
        assert!(later.compressed >= now.compressed && later.paged_in >= now.paged_in);
    }
}

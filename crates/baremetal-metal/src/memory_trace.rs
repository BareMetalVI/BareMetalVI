//! Metal shader activity sampled alongside the host's memory trace.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy)]
pub(crate) enum Activity {
    Library,
    Compute,
    Render,
    Mesh,
}

static ACTIVITY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn record(activity: Activity) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| baremetal_core::switches::TRACE_MEMORY.var().is_ok()) {
        ACTIVITY[activity as usize].fetch_add(1, Relaxed);
    }
}

/// Emits process-wide counts since the previous memory sample. Counts are object activity,
/// including archive hits, and cannot be used as byte sizes or as a live-object census.
pub fn report() {
    let [libraries, compute, render, mesh] = take_activity(&ACTIVITY);
    tracing::info!(
        libraries,
        compute,
        render,
        mesh,
        system_wired_mib = ?wired_mib(),
        "memory by kind: shader activity"
    );
}

fn take_activity(counters: &[AtomicU64; 4]) -> [u64; 4] {
    counters.each_ref().map(|counter| counter.swap(0, Relaxed))
}

fn host_pages() -> Option<(libc::mach_port_t, u64)> {
    unsafe extern "C" {
        fn host_page_size(host: libc::mach_port_t, size: *mut libc::vm_size_t) -> libc::kern_return_t;
    }
    // Keep one send right for the process. Mach VM counters use the host page size,
    // which is 16 KiB on Apple Silicon even when a Rosetta process sees 4 KiB.
    static PAGES: OnceLock<Option<(libc::mach_port_t, u64)>> = OnceLock::new();
    *PAGES.get_or_init(|| {
        // SAFETY: mach_host_self takes no arguments and returns the caller's host port.
        #[allow(deprecated, reason = "use the system Mach host port without adding a dependency")]
        let host = unsafe { libc::mach_host_self() };
        let mut bytes: libc::vm_size_t = 0;
        // SAFETY: host is the port returned above and bytes is a writable Mach VM size.
        let result = unsafe { host_page_size(host, &mut bytes) };
        (result == libc::KERN_SUCCESS && bytes != 0).then_some((host, bytes as u64))
    })
}

fn wired_mib() -> Option<u64> {
    let (host, page_bytes) = host_pages()?;
    let mut info = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: info has space for count Mach integers and count is writable.
    let result = unsafe { libc::host_statistics64(host, libc::HOST_VM_INFO64, info.as_mut_ptr().cast(), &mut count) };
    if result != libc::KERN_SUCCESS || count < libc::HOST_VM_INFO64_COUNT {
        return None;
    }
    // SAFETY: a successful full-sized read filled the structure.
    let info = unsafe { info.assume_init() };
    Some((u64::from(info.wire_count) * page_bytes) >> 20)
}

#[test]
fn shader_activity_samples_only_the_new_counts_per_kind() {
    let counters = [const { AtomicU64::new(0) }; 4];
    for kind in [Activity::Library, Activity::Library, Activity::Mesh, Activity::Compute] {
        counters[kind as usize].fetch_add(1, Relaxed);
    }
    assert_eq!(take_activity(&counters), [2, 1, 0, 1]);
    counters[Activity::Render as usize].fetch_add(1, Relaxed);
    assert_eq!(take_activity(&counters), [0, 0, 1, 0]);
}

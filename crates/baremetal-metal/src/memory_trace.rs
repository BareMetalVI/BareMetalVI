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
    if *ON.get_or_init(|| std::env::var("BAREMETAL_TRACE_MEMORY").is_ok()) {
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
    let (pages, bytes) = crate::dense::pages_live();
    tracing::info!("memory by kind: dense pages {pages} ({} MiB)", bytes >> 20);
    if let Some(task) = task_memory() {
        tracing::info!("memory by kind: process: {task}");
    }
}

/// How long one sample walks the address space for VM tags. The walk runs under the host's lock,
/// and a title that reserves tens of gigabytes in many regions made one unbounded walk hold that
/// lock until the run ended (#683).
const WALK_BUDGET: std::time::Duration = std::time::Duration::from_millis(20);

/// tag -> (resident, swapped out, dirtied) pages
type Tags = std::collections::HashMap<u32, (u64, u64, u64)>;

/// A walk of the address space for VM tags that goes on where the last sample stopped.
#[derive(Default)]
struct Walk {
    address: u64,
    depth: u32,
    tags: Tags,
    samples: u32,
    /// The last whole walk and the samples it took.
    done: Option<(Tags, u32)>,
}

/// One region of the walk: `(size, user tag, resident, swapped out, dirtied, is a submap)`.
type Region = (u64, u32, u64, u64, u64, bool);

impl Walk {
    /// Walks on from where the last sample stopped until `region` has no more regions or `stop`
    /// says the sample's time is up. A walk that reaches the end becomes [`Walk::done`] and the
    /// next one starts again at address 0.
    fn step(&mut self, mut region: impl FnMut(&mut u64, &mut u32) -> Option<Region>, mut stop: impl FnMut() -> bool) {
        self.samples += 1;
        loop {
            if stop() {
                return;
            }
            let Some((size, tag, resident, swapped, dirty, submap)) = region(&mut self.address, &mut self.depth) else {
                let samples = std::mem::take(&mut self.samples);
                self.done = Some((std::mem::take(&mut self.tags), samples));
                (self.address, self.depth) = (0, 0);
                return;
            };
            if submap {
                self.depth += 1;
                continue;
            }
            let e = self.tags.entry(tag).or_default();
            (e.0, e.1, e.2) = (e.0 + resident, e.1 + swapped, e.2 + dirty);
            self.address += size;
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct Mstats {
    bytes_total: usize,
    chunks_used: usize,
    bytes_used: usize,
    chunks_free: usize,
    bytes_free: usize,
}

unsafe extern "C" {
    fn mstats() -> Mstats;
}

/// malloc's own counters of every zone.
fn malloc_stats() -> Mstats {
    // SAFETY: reads malloc's own counters of every zone.
    unsafe { mstats() }
}

/// What malloc holds of every zone, in bytes in use and the blocks holding them, for
/// `BAREMETAL_MEMWATCH`'s samples (#196). One call to malloc's own counters: no lock of the
/// caller's is held. The process's first memory-protocol run grew this from 420 MiB to 11,756 MiB
/// in 4.75M blocks over 25 minutes standing in the world (#196), so it is the line's leak signal.
pub fn malloc_in_use() -> (u64, u64) {
    let malloc = malloc_stats();
    (malloc.bytes_used as u64, malloc.chunks_used as u64)
}

/// The process's memory as the kernel counts it (`TASK_VM_INFO`: its footprint, what the
/// compressor or swap holds of it, the GPU's share) and by VM tag (`mach_vm_region_recurse`):
/// the 8 tags with the most bytes in memory or swapped out, each `tag resident/swapped/dirty MiB`.
/// Tags are `<mach/vm_statistics.h>`'s `VM_MEMORY_*`: 1-11 malloc, 21 IOKit (Metal's
/// allocations), 0 untagged (the title's own memory and pools). The tags are those of the last
/// whole walk: a sample walks for at most [`WALK_BUDGET`], and a walk that needs more goes on at
/// the next sample.
fn task_memory() -> Option<String> {
    const TASK_VM_INFO: u32 = 22;
    const VM_REGION_SUBMAP_INFO_COUNT_64: u32 = 19;
    unsafe extern "C" {
        fn mach_vm_region_recurse(
            task: libc::mach_port_t,
            address: *mut u64,
            size: *mut u64,
            depth: *mut u32,
            info: *mut i32,
            count: *mut u32,
        ) -> libc::kern_return_t;
    }
    static WALK: std::sync::Mutex<Option<Walk>> = std::sync::Mutex::new(None);
    // SAFETY: returns the caller's own task port.
    #[allow(deprecated, reason = "the process's own task port without adding a dependency")]
    let task = unsafe { libc::mach_task_self() };
    let mut info = [0u64; 64];
    let mut count = 128u32;
    // SAFETY: a local buffer of `count` 32-bit words for `TASK_VM_INFO`.
    let kr = unsafe { libc::task_info(task, TASK_VM_INFO, info.as_mut_ptr().cast(), &mut count) };
    if kr != libc::KERN_SUCCESS || count < 38 {
        return None;
    }
    let page = u64::from((info[1] >> 32) as u32).max(4096);
    let mib = |b: u64| b >> 20;
    let started = std::time::Instant::now();
    let mut walk = WALK.lock().unwrap_or_else(|e| e.into_inner());
    let walk = walk.get_or_insert_default();
    walk.step(
        |address, depth| {
            let (mut size, mut region) = (0u64, [0i32; VM_REGION_SUBMAP_INFO_COUNT_64 as usize]);
            let mut n = VM_REGION_SUBMAP_INFO_COUNT_64;
            // SAFETY: region has room for `n` words of `vm_region_submap_info_64`.
            let kr = unsafe { mach_vm_region_recurse(task, address, &mut size, depth, region.as_mut_ptr(), &mut n) };
            // `vm_region_submap_info_64`, packed to 4: user_tag at word 5, pages resident 6,
            // swapped out 8, dirtied 9; is_submap at word 13.
            let pages = |w: usize| u64::from(region[w] as u32);
            (kr == libc::KERN_SUCCESS).then(|| (size, region[5] as u32, pages(6), pages(8), pages(9), region[13] != 0))
        },
        || started.elapsed() > WALK_BUDGET,
    );
    let (tags, samples) = match &walk.done {
        Some((tags, samples)) => (tags.iter().map(|(&t, &v)| (t, v)).collect(), *samples),
        None => (Vec::new(), 0),
    };
    let mut tags: Vec<(u32, (u64, u64, u64))> = tags;
    let walked = match samples {
        0 => ", the first walk is not done yet",
        1 => "",
        _ => ", a walk over several samples",
    };
    tags.sort_by_key(|&(_, (r, s, _))| std::cmp::Reverse(r + s));
    let tags: Vec<String> = tags
        .iter()
        .take(8)
        .map(|&(tag, (r, s, d))| format!("{tag} {}/{}/{}", mib(r * page), mib(s * page), mib(d * page)))
        .collect();
    let malloc = malloc_stats();
    let crt = &baremetal_core::trace_counters::TITLE_CRT_HEAP;
    Some(format!(
        "footprint {} MiB, compressed or swapped {} MiB, internal {} MiB, external {} MiB, device {} MiB, page {page}; malloc in use {} MiB in {} blocks (the title's C runtime heap {} MiB in {} blocks), held {} MiB; by VM tag (resident/swapped/dirty MiB{walked}): {}",
        mib(info[18]),
        mib(info[15]),
        mib(info[6]),
        mib(info[8]),
        mib(info[4]),
        mib(malloc.bytes_used as u64),
        malloc.chunks_used,
        crt[1].load(Relaxed) >> 20,
        crt[0].load(Relaxed),
        mib(malloc.bytes_total as u64),
        tags.join(", "),
    ))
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

/// The system's wired memory in MiB, for `BAREMETAL_MEMWATCH`'s samples (#196): what the GPU
/// driver and the kernel have pinned, the figure the 16 GB wall (#196, #302) and the exit strand
/// (#530) are made of. `None` where the kernel statistics cannot be read.
pub fn wired_mib() -> Option<u64> {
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

#[test]
fn a_walk_stopped_by_its_budget_goes_on_at_the_next_sample() {
    // Regions of 0x1000 bytes: tag 1, then a submap walked one level down: tag 2, tag 1.
    let region = |address: &mut u64, depth: &mut u32| -> Option<Region> {
        match (*address, *depth) {
            (0x0000, 0) => Some((0x1000, 1, 1, 0, 1, false)),
            (0x1000, 0) => Some((0, 0, 0, 0, 0, true)),
            (0x1000, 1) => Some((0x1000, 2, 5, 2, 0, false)),
            (0x2000, 1) => Some((0x1000, 1, 3, 0, 0, false)),
            _ => None,
        }
    };
    let one_region_per_sample = || {
        let mut left = 1;
        move || {
            left -= 1;
            left < 0
        }
    };
    let mut walk = Walk::default();
    for _ in 0..4 {
        walk.step(region, one_region_per_sample());
        assert!(walk.done.is_none(), "the walk is not done before its last region");
    }
    walk.step(region, one_region_per_sample());
    let (tags, samples) = walk.done.as_ref().expect("a whole walk");
    assert_eq!(*samples, 5);
    assert_eq!(tags[&1], (4, 0, 1));
    assert_eq!(tags[&2], (5, 2, 0));
    assert_eq!((walk.address, walk.depth), (0, 0), "the next walk starts again");

    let mut whole = Walk::default();
    whole.step(region, || false);
    assert_eq!(whole.done.as_ref().map(|(t, n)| (t.clone(), *n)), Some((tags.clone(), 1)));
}

#[test]
fn the_process_memory_line_counts_this_process() {
    let line = task_memory().expect("TASK_VM_INFO of the own task");
    assert!(!line.starts_with("footprint 0 MiB"), "{line}");
    assert!(line.contains("by VM tag"), "{line}");
}

/// The memwatch line's malloc figure counts this process's zones (#196).
#[test]
fn malloc_in_use_counts_this_process() {
    let (bytes, blocks) = malloc_in_use();
    assert!(bytes > 0, "this test binary holds some malloc");
    assert!(blocks > 0, "in some blocks");
}

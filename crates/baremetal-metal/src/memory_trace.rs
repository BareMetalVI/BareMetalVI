//! Metal shader activity sampled alongside the host's memory trace.

use baremetal_core::trace_counters::PerMinute;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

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

/// Runs `work`, the sums and lines of a report, after the works before it on a thread of the trace's own: the
/// title only waits while what they need is taken down under its lock.
pub fn later(work: impl FnOnce() + Send + 'static) {
    type Work = Box<dyn FnOnce() + Send>;
    static WORKS: OnceLock<mpsc::Sender<Work>> = OnceLock::new();
    let works = WORKS.get_or_init(|| {
        let (works, next) = mpsc::channel::<Work>();
        let run = move || {
            baremetal_platform::thread::background();
            next.into_iter().for_each(|work| work());
        };
        // Without the thread nobody takes the works, and they run below.
        let _ = std::thread::Builder::new().name("memory trace".into()).spawn(run);
        works
    });
    if let Err(mpsc::SendError(work)) = works.send(Box::new(work)) {
        work();
    }
}

/// Emits process-wide counts since the previous memory sample. Counts are object activity,
/// including archive hits, and cannot be used as byte sizes or as a live-object census.
pub fn report() {
    later(report_now);
}

fn report_now() {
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
    let (sets, largest, sum) = residency_sets();
    let footprint = task_memory().map(|(task, footprint)| {
        tracing::info!("memory by kind: process: {task}");
        footprint
    });
    owners(footprint.unwrap_or(0));
    // #53: the pools that can grow for the run, with their change per minute.
    static GROWTH: PerMinute = PerMinute::new();
    let [dense, largest, sum, footprint] = [bytes as u64, largest, sum, footprint.unwrap_or(0)].map(|b| b >> 20);
    let rate = GROWTH.sample(&[dense, largest, sum, footprint]);
    let [dense_rate, largest_rate, sum_rate, footprint_rate] = &rate[..] else { return };
    tracing::info!("memory by kind: dense pages {pages} ({dense} MiB, {dense_rate} MiB/min)");
    tracing::info!("memory by kind: residency sets: {sets} live, largest {largest} MiB ({largest_rate} MiB/min), all {sum} MiB ({sum_rate} MiB/min; an allocation in several sets counts in each)");
    tracing::info!("memory by kind: footprint {footprint} MiB ({footprint_rate} MiB/min)");
}

/// What the title needs of the Mac, and who holds it (`memory_owners`).
fn owners(footprint: u64) {
    use crate::memory_owners::{of_malloc, of_metal, say};
    let Some([need, metal]) = used() else { return };
    let [metal_mb, plain_mb, need_mb, footprint_mb] = [metal, need - metal, need, footprint].map(|b| b >> 20);
    tracing::info!(metal_mb, plain_mb, need_mb, footprint_mb, "memory owners: the whole");
    tracing::info!("memory owners: Metal {}", say(&of_metal(), 40));
    let (malloc, lost, huge) = of_malloc();
    tracing::info!("memory owners: malloc {}; of no known owner {} MiB", say(&malloc, 150), lost >> 20);
    // Beside VM tag 3 of the process line: what that has more than this is freed, or written by whoever had it before.
    tracing::info!("memory owners: malloc's blocks over 2 MiB: {} MiB in use in {}", huge[0] >> 20, huge[1]);
}

/// The live residency sets (each descriptor heap's and the pool's): how many, the bytes of the
/// largest, and their sum, as Metal counts them at each set's last commit.
fn residency_sets() -> (usize, u64, u64) {
    use objc2_metal::MTLResidencySet;
    let sets = crate::gfx::SETS.lock().unwrap_or_else(|e| e.into_inner());
    let (mut count, mut largest, mut sum) = (0, 0u64, 0u64);
    for set in sets.0.iter().filter_map(|w| w.load()) {
        let bytes = set.allocatedSize();
        count += 1;
        largest = largest.max(bytes);
        sum += bytes;
    }
    (count, largest, sum)
}

/// The process's memory as the kernel counts it (`TASK_VM_INFO`: its footprint, what the
/// compressor or swap holds of it, the GPU's share) and by VM tag (`mach_vm_region_recurse`):
/// the 8 tags with the most bytes in memory or swapped out, each `tag resident/swapped/dirty MiB`.
/// Tags are `<mach/vm_statistics.h>`'s `VM_MEMORY_*`: 1-11 malloc (of them 4 our guest stacks and 5 the audio heap with
/// `BAREMETAL_FRESH_PAGES`), 21 IOKit (Metal's
/// allocations), 0 untagged (the title's own memory and pools). Of the untagged memory what no other mapping or entry
/// shares, so without the pools: neither malloc's nor Metal's count has it; with the largest regions, held of size.
fn task_memory() -> Option<(String, u64)> {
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
    // tag -> (resident, swapped out, dirtied) pages
    let mut tags: std::collections::HashMap<u32, (u64, u64, u64)> = std::collections::HashMap::new();
    let mut private: Vec<(u64, u64, u64)> = Vec::new();
    let (mut address, mut depth) = (0u64, 0u32);
    loop {
        let (mut size, mut region) = (0u64, [0i32; VM_REGION_SUBMAP_INFO_COUNT_64 as usize]);
        let mut n = VM_REGION_SUBMAP_INFO_COUNT_64;
        // SAFETY: region has room for `n` words of `vm_region_submap_info_64`.
        let kr = unsafe { mach_vm_region_recurse(task, &mut address, &mut size, &mut depth, region.as_mut_ptr(), &mut n) };
        if kr != libc::KERN_SUCCESS {
            break;
        }
        // `vm_region_submap_info_64`, packed to 4: user_tag at word 5, pages resident 6,
        // swapped out 8, dirtied 9; is_submap at word 13.
        if region[13] != 0 {
            depth += 1;
            continue;
        }
        let e = tags.entry(region[5] as u32).or_default();
        e.0 += u64::from(region[6] as u32);
        e.1 += u64::from(region[8] as u32);
        e.2 += u64::from(region[9] as u32);
        // `share_mode`, the last byte of word 11: SM_COW or SM_PRIVATE.
        if region[5] == 0 && matches!(region[11] as u32 >> 24, 1 | 2) {
            private.push(((u64::from(region[8] as u32) + u64::from(region[9] as u32)) * page, address, size));
        }
        address += size;
    }
    // Tags 1 to 11 are malloc's. Dirty, not resident: what malloc has freed may stay resident until macOS needs the room.
    PLAIN.store(tags.iter().filter(|t| (1..12).contains(t.0)).map(|(_, (_, s, d))| (d + s) * page).sum(), Relaxed);
    let mut tags: Vec<(u32, (u64, u64, u64))> = tags.into_iter().collect();
    tags.sort_by_key(|&(_, (r, s, _))| std::cmp::Reverse(r + s));
    let tags: Vec<String> = tags
        .iter()
        .take(8)
        .map(|&(tag, (r, s, d))| format!("{tag} {}/{}/{}", mib(r * page), mib(s * page), mib(d * page)))
        .collect();
    private.sort_unstable_by_key(|r| std::cmp::Reverse(r.0));
    let private_bytes: u64 = private.iter().map(|r| r.0).sum();
    let private: Vec<String> = private.iter().take(8).map(|&(held, at, size)| format!("{at:#x} {} of {}", mib(held), mib(size))).collect();
    // SAFETY: reads malloc's own counters of every zone.
    let malloc = unsafe { mstats() };
    let crt = &baremetal_core::trace_counters::TITLE_CRT_HEAP;
    Some((format!(
        "footprint {} MiB, compressed or swapped {} MiB, internal {} MiB, external {} MiB, device {} MiB, page {page}; malloc in use {} MiB in {} blocks (the title's C runtime heap {} MiB in {} blocks), held {} MiB; untagged and private {} MiB ({}); by VM tag (resident/swapped/dirty MiB): {}",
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
        mib(private_bytes),
        private.join(", "),
        tags.join(", "),
    ), info[18]))
}

#[repr(C)]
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

/// malloc's memory, dirty or in the compressor, as the trace's last walk found it; 0 without one.
static PLAIN: AtomicU64 = AtomicU64::new(0);

/// malloc's memory: the trace's figure, else what malloc says it holds. That is 3 % more in the title and
/// takes 0.1 ms, so it is asked for once a second.
fn plain() -> u64 {
    static HELD: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let walked = PLAIN.load(Relaxed);
    if walked != 0 {
        return walked;
    }
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    match *held {
        Some((at, bytes)) if at.elapsed() < Duration::from_secs(1) => bytes,
        _ => {
            // SAFETY: reads malloc's own counters of every zone.
            let bytes = unsafe { mstats() }.bytes_total as u64;
            held.insert((Instant::now(), bytes)).1
        }
    }
}

/// The bytes a Mac must hold for this process, Metal's own count and malloc's memory, and Metal's alone. macOS's
/// footprint is no measure of it: it has a page of title memory once, and only from when the page is first in
/// memory, while Metal counts the whole of every buffer over title memory.
pub(crate) fn used() -> Option<[u64; 2]> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    static DEVICE: OnceLock<Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLDevice>>>> = OnceLock::new();
    let metal = DEVICE.get_or_init(|| MTLCreateSystemDefaultDevice()).as_ref()?.currentAllocatedSize() as u64;
    Some([metal + plain(), metal])
}

/// With `BAREMETAL_PRETEND_MEMORY_GB`, once a picture: by how much [`used`] is over what a Mac of that size
/// has, on the `frame time:` line, and in words.
pub(crate) fn over_limits() {
    use crate::frame_time::{Metric, maximum};
    use baremetal_core::pretend;
    let Some(memory) = pretend::memory() else { return };
    let Some(used) = used() else { return };
    let limits = [pretend::for_the_title(memory), pretend::working_set(memory)];
    static OVER: Mutex<Over> = Mutex::new(Over { pictures: 0, over: [0; 2], most: [0; 2], said: [0; 2], at: None });
    let mut over = OVER.lock().unwrap_or_else(|e| e.into_inner());
    let (by, say) = over.picture(used, limits, Instant::now());
    let mb = |v: [u64; 2]| v.map(|b| b >> 20);
    let ([by, by_metal], [used, metal], [limit, limit_metal], [most, most_metal]) = (mb(by), mb(used), mb(limits), mb(over.most));
    maximum(Metric::OverNeedMb, by);
    maximum(Metric::OverMetalMb, by_metal);
    if say {
        let fits = if over.over == [0; 2] { "holds this so far" } else { "would have refused" };
        tracing::warn!(
            "a Mac with {} GB {fits}: Metal and plain memory {used} of {limit} MB, over in {} pictures by up to {most}; Metal {metal} of {limit_metal} MB, over in {} by up to {most_metal}; of {} pictures",
            memory >> 30, over.over[0], over.over[1], over.pictures
        );
    }
}

/// How often and by how much Metal and plain memory together, and Metal alone, went over their limits.
struct Over {
    pictures: u64,
    over: [u64; 2],
    most: [u64; 2],
    said: [u64; 2],
    at: Option<Instant>,
}

impl Over {
    /// Counts a picture: how far each is over, and whether to say so: at the first, every 256 MB more and once
    /// a minute, so that a log ends with the verdict.
    fn picture(&mut self, used: [u64; 2], limits: [u64; 2], now: Instant) -> ([u64; 2], bool) {
        const STEP: u64 = 256 << 20;
        self.pictures += 1;
        let by = [0, 1].map(|i| used[i].saturating_sub(limits[i]));
        let mut say = self.at.is_none_or(|at| now.duration_since(at) >= Duration::from_secs(60));
        for (i, by) in by.into_iter().enumerate().filter(|b| b.1 > 0) {
            say |= self.over[i] == 0 || by >= self.said[i] + STEP;
            self.over[i] += 1;
            self.most[i] = self.most[i].max(by);
        }
        if say {
            (self.said, self.at) = (self.most, Some(now));
        }
        (by, say)
    }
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

#[test]
fn the_process_memory_line_counts_this_process() {
    let (line, footprint) = task_memory().expect("TASK_VM_INFO of the own task");
    assert!(footprint > 0);
    assert!(!line.starts_with("footprint 0 MiB"), "{line}");
    assert!(line.contains("by VM tag"), "{line}");
}

#[test]
fn private_memory_outside_malloc_is_counted_and_a_pool_is_not() {
    use baremetal_platform::mem::{PagePool, Protect, alloc, release};
    const SIZE: usize = 64 << 20;
    let counted = || {
        let line = task_memory().expect("TASK_VM_INFO of the own task").0;
        let count = line.split("untagged and private ").nth(1).and_then(|l| l.split(' ').next());
        count.expect(&line).parse::<i64>().expect(&line)
    };
    let before = counted();
    // SAFETY: fresh memory, of which the first half is written; released below.
    let own = unsafe { alloc(None, SIZE, Protect::READ_WRITE) }.unwrap();
    unsafe { own.write_bytes(1, SIZE / 2) };
    let with_own = counted();
    assert!((with_own - before - 32).abs() < 8, "{before} {with_own}");
    let pool = PagePool::new(SIZE).unwrap();
    // SAFETY: the pool's own mapping, as long as the pool.
    unsafe { pool.base().unwrap().write_bytes(1, SIZE) };
    let with_pool = counted();
    assert!((with_pool - with_own).abs() < 8, "{with_own} {with_pool}");
    // SAFETY: made above, used no more.
    unsafe { release(own, SIZE) }.unwrap();
}

#[test]
fn a_pretended_mac_counts_the_pictures_over_its_limits_and_by_how_much() {
    const MB: u64 = 1 << 20;
    let limits = [11_264 * MB, 12_124 * MB];
    let start = Instant::now();
    let mut over = Over { pictures: 0, over: [0; 2], most: [0; 2], said: [0; 2], at: Some(start) };
    let mut picture = |used, second| over.picture(used, limits, start + Duration::from_secs(second));
    assert_eq!(picture(limits, 1), ([0, 0], false), "at the limit is not over it");
    assert_eq!(picture([11_265 * MB, 1], 2), ([MB, 0], true));
    assert_eq!(picture([11_500 * MB, 1], 3), ([236 * MB, 0], false), "less than 256 MB more");
    assert_eq!(picture([11_521 * MB, 12_125 * MB], 4), ([257 * MB, MB], true));
    assert_eq!(picture([0, 12_130 * MB], 63), ([0, 6 * MB], false));
    assert_eq!(picture([0, 0], 64), ([0, 0], true), "a minute after the last word");
    assert_eq!((over.pictures, over.over, over.most), (6, [3, 2], [257 * MB, 6 * MB]));
}

#[test]
fn later_runs_the_works_in_their_order_on_another_thread() {
    let (done, works) = mpsc::channel();
    for n in 0..3 {
        let done = done.clone();
        later(move || done.send((n, std::thread::current().id())).unwrap());
    }
    let ran: Vec<_> = works.iter().take(3).collect();
    assert_eq!(ran.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(ran.iter().all(|r| r.1 != std::thread::current().id()));
}

/// The walk's figure takes the place of malloc's own, and both are of this process.
#[test]
fn what_a_mac_must_hold_is_metal_and_malloc() {
    let block = std::hint::black_box(vec![1u8; 64 << 20]);
    task_memory().expect("the walk");
    let walked = PLAIN.load(Relaxed);
    assert!(walked >= block.len() as u64, "{walked}");
    assert_eq!(plain(), walked);
    if let Some([need, metal]) = used() {
        assert!(need >= metal + (64 << 20));
    }
}

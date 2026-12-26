//! `BAREMETAL_TRACE_MEMORY` lines beside the texture and buffer breakdowns (#670): how much of
//! the title's pools the title shows the host and how much of them is in memory, the texture
//! copies whose last upload was blank, and the descriptor view table. The switch page says what
//! each line means. Called from `Title::trace_memory`.

use super::super::host::DescriptorBackend;
use super::super::memory::PoolInfo;
use super::super::title::Title;
use crate::descriptor::View;
use baremetal_backend::resources::PresentBackend;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

fn mib(b: u64) -> u64 {
    b >> 20
}

pub(super) fn report<B: PresentBackend + DescriptorBackend>(title: &Title<B>) {
    let mappings = title.host.memory().mappings().1;
    baremetal_metal::memory_trace::later(move || tracing::info!("memory by kind: pools: {}", pools(&mappings)));
    let (spans, bytes) = super::super::host::span_pruning::retired_totals();
    tracing::info!(spans, bytes, "memory by kind: idle spans queued for retirement");
    tracing::info!("memory by kind: blank textures: {}; {}", blank(title), title.blank_share.report());
    tracing::info!(
        "memory by kind: views: {}",
        crate::descriptor::with_views(census)
    );
    growth(title);
    super::copy_census::report(title);
    let [gc, gb, cc, cb] = crate::pipeline::held_by_kind();
    let back = crate::pipeline::read_backs();
    let mapped = baremetal_metal::mem::FILES_MAPPED.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
    tracing::info!(
        "memory by kind: shader containers held: graphics {gc} ({} MiB), compute {cc} ({} MiB); read back from disk {}, title memory {}, failed {}; translated programs in their mapped cache files {} ({} MiB)",
        mib(gb as u64),
        mib(cb as u64),
        back[0],
        back[1],
        back[2],
        mapped[0],
        mib(mapped[1] as u64),
    );
}

/// The view table (and its sweeps) and the texture budget, with their changes per minute (#53).
fn growth<B: PresentBackend + DescriptorBackend>(title: &Title<B>) {
    use baremetal_core::trace_counters::PerMinute;
    static TABLE: PerMinute = PerMinute::new();
    static BUDGET: PerMinute = PerMinute::new();
    let (entries, free, bytes, [never, old, old_last, old_recent], used) = crate::descriptor::reclaim::table();
    let (on, [sweeps, freed, given_up, last_us, longest_us, outside, hold_us, stopped, last_hold_us, copy_us]) =
        crate::descriptor::reclaim::stats();
    let rate = TABLE.sample(&[entries as u64, mib(bytes), freed]);
    let [entries_rate, mib_rate, freed_rate] = &rate[..] else { return };
    let mb = mib(bytes);
    let (on, last_ms, longest_ms, copy_ms) = (if on { "on" } else { "off" }, last_us / 1000, longest_us / 1000, copy_us / 1000);
    let stopped = if stopped != 0 { ", worker stopped" } else { "" };
    tracing::info!("memory by kind: view table: {entries} entries ({entries_rate}/min), {free} free, about {mb} MiB ({mib_rate} MiB/min); reclaim {on}{stopped}: {sweeps} sweeps, {freed} freed ({freed_rate}/min), {given_up} given up, worker wall time per sweep (copy, pass and rests) last {last_ms} ms, longest {longest_ms} ms, last heap copy {copy_ms} ms, longest lock hold {last_hold_us} us last pass, {hold_us} us run, {outside} written outside view heaps, stale reads: {never} never issued, {old} of a freed generation ({old_last} of the last one, {old_recent} within 2 sweeps of its free), {used} dead views used");
    let (limit, live) = (mib(title.budget.limit), mib(title.budget.live));
    let rate = &BUDGET.sample(&[live])[0];
    tracing::info!("memory by kind: texture budget: limit {limit} MiB (0: none), copies {live} MiB ({rate} MiB/min)");
    // What is kept by a texture's key. Each has to follow the textures there are, not all there ever were.
    let levels: usize = title.pending.values().map(|i| i.layout.mips.capacity() * size_of::<baremetal_formats::texture::Mip>()).sum();
    let notes = title.pending.capacity() * size_of::<(usize, super::TextureInfo)>() + levels;
    let [shown, gone] = title.host.image_lists();
    tracing::info!(
        "memory by kind: kept by texture: notes {} ({} KiB), placed at {} addresses with {} sizes, levels shown {}, covered {} and {} exempt pairs, entry lists {shown} of textures shown and {gone} of those given up",
        title.pending.len(),
        notes >> 10,
        title.placed.len(),
        title.placed_sizes.len(),
        title.shown_levels.len(),
        title.covered.len(),
        title.covered_history.exemptions(),
    );
    let [cached, noted, reasons] = title.host.mirror_cache_sizes();
    tracing::info!("memory by kind: mirror cache: {cached} entries, its index {noted} notes on them; only in a traced run: why {reasons} records were not in it");
}

/// The title's pools: their bytes, the bytes the title shows the host now (each once), and their
/// pages in memory now.
fn pools(mappings: &[(usize, usize, PoolInfo, usize)]) -> String {
    let mut shown: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut bases: HashMap<usize, (usize, usize)> = HashMap::new();
    for (_, len, p, offset) in mappings {
        shown.entry(p.id).or_default().push((*offset, offset + len));
        // A range with a pool of its own shows pages of these pools once more.
        if !crate::native::memory::own_range::is_own(p.id) {
            bases.insert(p.id, (p.base, p.len));
        }
    }
    let pool_bytes: u64 = bases.values().map(|&(_, len)| len as u64).sum();
    let shown_bytes: u64 = shown.into_values().map(|r| union_bytes(r) as u64).sum();
    let held = bases.values().map(|&(base, len)| held_bytes(base, len));
    let (resident, swapped) = held.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    format!(
        "{} mapped ({} MiB), {} MiB shown by the title, {} MiB in memory, {} MiB compressed or swapped",
        bases.len(),
        mib(pool_bytes),
        mib(shown_bytes),
        mib(resident),
        mib(swapped),
    )
}

/// The texture copies (each once) whose last upload was blank.
fn blank<B: PresentBackend + DescriptorBackend>(title: &Title<B>) -> String {
    let mut seen = HashSet::new();
    let (mut count, mut host, mut bytes) = (0u64, 0u64, 0u64);
    for t in title.textures.values() {
        if t.blank && t.last.is_some() && seen.insert(Rc::as_ptr(&t.texture)) {
            count += 1;
            host += title.host.backend.texture_bytes(&t.texture);
            bytes += t.info.size as u64;
        }
    }
    format!(
        "blank at their last upload {count} ({} MiB host, {} MiB title)",
        mib(host),
        mib(bytes)
    )
}

/// The view table's entries by kind, the free ones, and of the views of memory (`Placed`, kept
/// for the run) how many distinct addresses and descriptions without the address they hold, and
/// per word of the resource and view descriptions how many distinct values (what makes them
/// distinct). The table is locked meanwhile and may have a million entries, so it looks at about
/// 8,000 of them, evenly spread; the kinds are scaled up, the distinct ones are of those looked at.
fn census(list: &[(View, u32)], free: usize) -> String {
    let step = list.len().div_ceil(8192).max(1);
    let mut kinds = [0usize; 6];
    let (mut addresses, mut shapes) = (HashSet::new(), HashSet::new());
    let mut words: Vec<HashSet<u32>> = vec![HashSet::new(); 30];
    for (view, _) in list.iter().step_by(step) {
        let k = match view {
            View::DirectBuffer(..) => continue,
            View::Constant(..) => 0,
            View::Shader(..) => 1,
            View::Unordered(..) => 2,
            View::Sampler(_) => 3,
            View::ConsoleSampler(_) => 4,
            View::Placed(uav, res, d) => {
                addresses.insert((d[10], d[11]));
                let mut shape = *d;
                (shape[10], shape[11]) = (0, 0);
                shapes.insert((*uav, *res, shape));
                for (n, w) in res.iter().chain(d.iter()).enumerate() {
                    words[n].insert(*w);
                }
                5
            }
        };
        kinds[k] += step;
    }
    let spread: Vec<String> = words
        .iter()
        .enumerate()
        .filter(|(_, w)| w.len() > 1)
        .map(|(n, w)| {
            format!(
                "{}{}={}",
                if n < 14 { "r" } else { "v" },
                if n < 14 { n } else { n - 14 },
                w.len()
            )
        })
        .collect();
    format!(
        "entries {} (constant {}, shader {}, unordered {}, sampler {}, console sampler {}, placed {}), free {free}; of one in {step}: placed: {} addresses, {} without the address; distinct values per word: {}",
        list.len(),
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        kinds[5],
        addresses.len(),
        shapes.len(),
        spread.join(" "),
    )
}

/// Bytes covered by ranges `[start, end)`, each byte once.
fn union_bytes(mut ranges: Vec<(usize, usize)>) -> usize {
    ranges.sort_unstable();
    let (mut total, mut reached) = (0, 0);
    for (start, end) in ranges {
        let start = start.max(reached);
        if end > start {
            total += end - start;
            reached = end;
        }
    }
    total
}

/// Bytes of `[base, base + len)` in memory now, and those the compressor or swap holds (`mincore`, one answer a page
/// of this process: 4 KiB under Rosetta, 16 natively); 0 where it cannot tell.
fn held_bytes(base: usize, len: usize) -> (u64, u64) {
    unsafe extern "C" {
        fn mincore(addr: *const std::ffi::c_void, len: usize, vec: *mut std::ffi::c_char) -> i32;
    }
    if base == 0 || len == 0 {
        return (0, 0);
    }
    let page = baremetal_platform::mem::page_size();
    let mut vec = vec![0 as std::ffi::c_char; len.div_ceil(page)];
    // SAFETY: the pool's own mapping, which stays while the host holds the pool; vec has one byte
    // per page.
    if unsafe { mincore(base as *const _, len, vec.as_mut_ptr()) } != 0 {
        return (0, 0);
    }
    // `MINCORE_INCORE` and `MINCORE_PAGED_OUT`.
    let count = |state| vec.iter().filter(|&&v| v & 0x21 == state).count() as u64 * page as u64;
    (count(1) + count(0x21), count(0x20))
}

#[cfg(test)]
#[test]
fn union_bytes_counts_overlapping_and_repeated_ranges_once() {
    assert_eq!(
        union_bytes(vec![(0, 10), (5, 15), (20, 30), (20, 30), (22, 25)]),
        25
    );
    assert_eq!(union_bytes(Vec::new()), 0);
}

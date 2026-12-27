//! `BAREMETAL_TRACE_MEMORY` lines on what the host's textures are kept for: when work last named each
//! copy of title memory, the levels it holds that no entry shows, what coarser copies would hold, and
//! the targets with their last use and the title memory they share. Called from `memory_trace::report`.
//!
//! A name is what a bound table or a word of a shader's constants says (`bake.rs`). What a shader looks
//! up itself, a ray's hit for one, is not among them: such a copy counts as named long ago or never.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use baremetal_backend::resources::{HeapKind, PresentBackend, TextureDesc};
use baremetal_core::fast_hash::HashMap as FastMap;
use baremetal_metal::memory_trace::later;

use super::super::host::DescriptorBackend;
use super::super::title::Title;
use super::target_share::{Pages, pack};
use super::{host_texture_bytes, memory_period};
use crate::descriptor::{View, view_records};

/// The frame in which work last named or wrote each texture.
static NAMED: Mutex<Option<FastMap<usize, u64>>> = Mutex::new(None);

/// Reports so far, and the first of the two frames after one in which the title's barriers are noted.
static MARKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(u64::MAX - 2)];

/// Whether the title's barriers recorded now go to the log, as in the pass trace: they say when each
/// target's life begins and ends. In two frames after each of the first reports and every tenth.
pub(crate) fn notes_barriers() -> bool {
    let from = MARKS[1].load(Relaxed);
    (from..from + 2).contains(&crate::frame::current())
}

pub(super) fn on() -> bool {
    memory_period().is_some()
}

pub(super) fn named(keys: impl IntoIterator<Item = usize>) {
    let frame = crate::frame::current();
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    named
        .get_or_insert_default()
        .extend(keys.into_iter().map(|k| (k, frame)));
}

/// Frames since the last name, the upper end of each class; then older ones, and those never named.
const AGES: [u64; 4] = [1, 60, 600, 3600];
const SIDES: [u64; 6] = [64, 128, 256, 512, 1024, 2048];
/// What Metal gives a texture at least, and in steps of.
const PAGE: u64 = 16 << 10;

#[derive(Clone, Copy, Default)]
struct Sum(u64, u64);

impl Sum {
    fn add(&mut self, bytes: u64) {
        self.0 += 1;
        self.1 += bytes;
    }
}

impl std::fmt::Display for Sum {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} ({} MiB)", self.0, self.1 >> 20)
    }
}

fn class(ends: &[u64], value: Option<u64>) -> usize {
    value.map_or(ends.len() + 1, |v| {
        ends.iter().position(|&end| v <= end).unwrap_or(ends.len())
    })
}

fn listed(names: impl Iterator<Item = String>, sums: &[Sum]) -> String {
    names
        .zip(sums)
        .map(|(n, s)| format!("{n}: {s}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn ages(sums: &[Sum]) -> String {
    listed(
        AGES.iter()
            .map(|a| format!("<={a}"))
            .chain(["older".into(), "never".into()]),
        sums,
    )
}

/// What a copy holds without the levels whose larger side is above `side`.
fn capped(desc: &TextureDesc, side: usize) -> u64 {
    let mut desc = *desc;
    while desc.mips > 1 && desc.width.max(desc.height) > side {
        (desc.width, desc.height, desc.mips) = (
            (desc.width / 2).max(1),
            (desc.height / 2).max(1),
            desc.mips - 1,
        );
    }
    host_texture_bytes(&desc).next_multiple_of(PAGE)
}

/// By texture, the finest level that a view in an entry starts at.
fn shown_from<B: PresentBackend + DescriptorBackend>(title: &Title<B>) -> HashMap<usize, u32> {
    let mut shown = Vec::new();
    for heap in title
        .host
        .heaps
        .borrow()
        .iter()
        .filter(|h| h.kind == HeapKind::Resource)
    {
        let entries = heap.shown_entries(title.host.settle(heap, 0..heap.count));
        shown.extend(
            entries
                .into_iter()
                .map(|(index, key)| (title.owner_of(key), title.host.entry_record(heap, index))),
        );
    }
    let mut from: HashMap<usize, u32> = HashMap::new();
    let views = view_records();
    for (owner, record) in shown {
        let words = match views.get(record) {
            Ok(View::Shader(_, Some(d))) => &d[..],
            Ok(View::Placed(false, _, d)) => &d[..],
            _ => &[],
        };
        // `MostDetailedMip` of a 2D view; others count as showing every level (`view_realize`).
        let first = if matches!(words.get(1), Some(4 | 5)) {
            words[4]
        } else {
            0
        };
        from.entry(owner)
            .and_modify(|f| *f = first.min(*f))
            .or_insert(first);
    }
    from
}

/// A copy that only repeats title memory.
struct Copied {
    host: u64,
    /// Its class in [`AGES`].
    age: usize,
    desc: TextureDesc,
    /// Without the levels that no entry shows, where it has such.
    rest: Option<TextureDesc>,
    in_entry: bool,
}

/// A render target, or another texture the GPU writes: its bytes, the frames since its last use, the
/// title memory under it, and its line in the log.
struct Target(u64, Option<u64>, Pages, String);

/// Under the title's lock: only takes down what there is, the sums come [`later`].
pub(super) fn report<B: PresentBackend + DescriptorBackend>(title: &Title<B>) {
    let now = crate::frame::current();
    let named = NAMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default();
    let mut last: HashMap<usize, u64> = HashMap::new();
    for (&key, &frame) in &named {
        let owner = title.owner_of(key);
        let owner = title.sharing_object(owner).unwrap_or(owner);
        last.entry(owner)
            .and_modify(|f| *f = frame.max(*f))
            .or_insert(frame);
    }
    let from = shown_from(title);
    let (mut copies, mut targets) = (Vec::new(), Vec::new());
    for (&key, t) in &title.textures {
        let common = title.blank_share.shares(key);
        let (info, host) = (
            &t.info,
            if common {
                0
            } else {
                title.host.backend.texture_bytes(&t.texture)
            },
        );
        let age = last.get(&key).map(|&f| now.saturating_sub(f));
        if !title.holds_only_memory(key, t) {
            targets.push((host, age, key));
        } else if let Some(desc) = info.host_desc_without(t.dropped) {
            let first = (from.get(&key).copied().unwrap_or(0) as usize)
                .min(info.layout.first_tail_mip as usize);
            let rest = info.host_desc_without(first).filter(|_| first > t.dropped);
            copies.push(Copied {
                host,
                age: class(&AGES, age),
                desc,
                rest,
                in_entry: title.host.texture_in_use(key),
            });
        }
    }
    targets.sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
    let pools = title.host.memory();
    let targets: Vec<_> = targets.into_iter().map(|(host, age, key)| {
        let t = &title.textures[&key];
        let i = &t.info;
        let pages = pools.pool_ranges(i.memory as u64, i.size as u64);
        let line = format!(
            "{key:#x} at {:#x}+{:#x}, {} KiB, dxgi {} {}x{}x{}, levels {}, flags {:#x}, written {}, used {age:?} frames ago, held by {}",
            i.memory as usize, i.size, host >> 10, i.format, i.width, i.height, i.depth_or_layers, i.layout.mips.len(), i.flags, t.gpu_written,
            Rc::strong_count(&t.texture)
        );
        Target(host, age, pages, line)
    }).collect();
    let growing = title.grown.len();
    let reports = MARKS[0].fetch_add(1, Relaxed);
    if reports < 3 || reports % 10 == 0 {
        MARKS[1].store(now + 1, Relaxed);
    }
    later(move || {
        of_copies(&copies, growing);
        of_targets(&targets);
    });
}

fn of_copies(copies: &[Copied], growing: usize) {
    let (mut by_age, mut unshown) = ([Sum::default(); 6], [Sum::default(); 6]);
    let (mut sides, mut old_sides) = ([Sum::default(); 7], [Sum::default(); 7]);
    let (mut idle_levels, mut rounding) = (Sum::default(), Sum::default());
    // By the age from which on copies would be capped and the side they would be capped to.
    const CAPS: [usize; 3] = [128, 256, 512];
    let mut left = [[0u64; CAPS.len()]; AGES.len()];
    for &Copied {
        host,
        age,
        ref desc,
        ref rest,
        in_entry,
    } in copies
    {
        by_age[age].add(host);
        let side = class(&SIDES, Some(desc.width.max(desc.height) as u64));
        sides[side].add(host);
        if age > 1 {
            old_sides[side].add(host);
        }
        if !in_entry {
            unshown[age].add(host);
        }
        if let Some(rest) = rest {
            idle_levels.add(host.saturating_sub(host_texture_bytes(rest).next_multiple_of(PAGE)));
        }
        rounding.add(host.saturating_sub(host_texture_bytes(desc)));
        let caps = CAPS.map(|cap| capped(desc, cap).min(host));
        for (n, row) in left.iter_mut().enumerate() {
            for (sum, cap) in row.iter_mut().zip(caps) {
                *sum += if age > n { cap } else { host };
            }
        }
    }
    let sizes = |sums: &[Sum]| {
        listed(
            SIDES
                .iter()
                .map(|s| format!("<={s}"))
                .chain(["larger".into()]),
            sums,
        )
    };
    tracing::info!(
        "memory by kind: copies by frames since named: {}; of them in no entry: {}",
        ages(&by_age),
        ages(&unshown)
    );
    tracing::info!(
        "memory by kind: copies by side: {}; not named for 60 frames: {}",
        sizes(&sides),
        sizes(&old_sides)
    );
    let left = AGES.iter().zip(left).map(|(age, l)| {
        format!(
            "unnamed for {age} frames: {}",
            CAPS.iter()
                .zip(l)
                .map(|(c, b)| format!("{c}: {} MiB", b >> 20))
                .collect::<Vec<_>>()
                .join(", ")
        )
    });
    tracing::info!(
        "memory by kind: copies of {} MiB would hold, capped to a side of {}",
        copies.iter().map(|c| c.host).sum::<u64>() >> 20,
        left.collect::<Vec<_>>().join("; ")
    );
    tracing::info!(
        "memory by kind: copies hold levels no entry shows: {idle_levels}; page rounding of {rounding}; made finer and not shown yet: {growing}"
    );
}

fn of_targets(targets: &[Target]) {
    let mut by_age = [Sum::default(); 6];
    for t in targets {
        by_age[class(&AGES, t.1)].add(t.0);
    }
    let sizes: Vec<_> = targets.iter().map(|t| (t.0, PAGE)).collect();
    let pages: Vec<_> = targets.iter().map(|t| &t.2).collect();
    let under: HashSet<_> = pages
        .iter()
        .copied()
        .flatten()
        .flat_map(|&(pool, at, len)| {
            (at >> 16..(at + len).div_ceil(1 << 16)).map(move |p| (pool, p))
        })
        .collect();
    tracing::info!(
        "memory by kind: targets and what the GPU writes: {} ({} MiB) over {} MiB of title memory; {} MiB if they shared places as there, {} if only one inside another; by frames since used: {}",
        targets.len(),
        sizes.iter().map(|s| s.0).sum::<u64>() >> 20,
        under.len() >> 4,
        pack(&sizes, &pages, false).1 >> 20,
        pack(&sizes, &pages, true).1 >> 20,
        ages(&by_age)
    );
    for Target(_, _, pages, line) in targets {
        // Pages of 64 KiB, `pool:first+count` for each run of them.
        let runs: Vec<_> = pages
            .iter()
            .map(|&(pool, at, len)| {
                format!(
                    "{pool}:{:x}+{:x}",
                    at >> 16,
                    (at + len).div_ceil(1 << 16) - (at >> 16)
                )
            })
            .collect();
        tracing::info!("memory by kind: target: {line}, pages {}", runs.join(" "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::CoveredCopies;

    #[test]
    fn copies_are_counted_by_their_age_and_what_smaller_ones_would_hold() {
        assert_eq!(
            [Some(0), Some(1), Some(2), Some(3601), None].map(|age| class(&AGES, age)),
            [0, 0, 1, 4, 5]
        );
        let mut f = CoveredCopies::new();
        let key = f.place_from(0, 64, 4, 1);
        f.title.sync_dirty();
        f.show_from(key, 1, 3);
        assert_eq!(shown_from(&f.title), HashMap::from([(key, 1)]));
        let desc = TextureDesc {
            width: 1024,
            height: 256,
            mips: 11,
            ..f.title.textures[&key].info.desc().unwrap()
        };
        assert_eq!(
            capped(&desc, 1024),
            host_texture_bytes(&desc).next_multiple_of(PAGE)
        );
        assert_eq!(
            capped(&desc, 128),
            2 * PAGE,
            "128x32 is 16 KiB, its smaller levels 5 more"
        );
        // Under the title's lock it must not wait for the view table twice. The frames after it note barriers.
        let frame = crate::frame::current();
        MARKS[0].store(0, Relaxed);
        report(&f.title);
        assert!(MARKS[1].load(Relaxed) > frame && MARKS[1].load(Relaxed) < u64::MAX - 2);
    }
}

//! `BAREMETAL_TRACE_POOL_PAGES=<seconds>`: what every pool of the title holds in memory, and how much of that was
//! never written. Metal wires a pool whole, so a page that nobody ever wrote costs as much as any other; it still
//! reads zero. A page that something filled with zeros counts as never written too: the figure is a most.
//!
//! The pages are read through a mapping of the census's own, taken away again, so that the title's mappings and the
//! footprint of the process stay as they were; pages that are not in memory are left alone.

use super::{PAGE, Physical, Pool, physical};
use baremetal_core::switches::TRACE_POOL_PAGES;
use baremetal_platform::mem::{self, Protect};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How much of a pool is mapped at once: a multiple of each of [`STEPS`].
const WINDOW: usize = 64 << 20;
/// The steps in which zeros are counted: a page of the Mac's, one of the title's, a small and a large window.
const STEPS: [usize; 4] = [16 << 10, PAGE, 4 << 20, WINDOW];

/// Bytes of a pool: in memory, all zero in each of [`STEPS`], and after the last byte written.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Held {
    resident: usize,
    zero: [usize; STEPS.len()],
    tail: usize,
}

/// Counts every so many seconds from now on, if the switch asks for it.
pub fn start() {
    let Ok(value) = TRACE_POOL_PAGES.var() else {
        return;
    };
    let period = Duration::from_secs(value.trim().parse().ok().filter(|&s| s > 0).unwrap_or(60));
    let counting = move || {
        loop {
            std::thread::sleep(period);
            report();
        }
    };
    if let Err(error) = std::thread::Builder::new()
        .name("pool census".into())
        .spawn(counting)
    {
        tracing::warn!(%error, "pool census: no thread");
    }
}

/// Every pool that has page numbers or is shown, by its id, with the first title address that shows it.
fn pools(physical: &Physical) -> BTreeMap<usize, (Arc<Pool>, usize)> {
    let numbered = physical
        .pages
        .values()
        .map(|slice| (&slice.pool, usize::MAX));
    let shown = physical
        .views
        .iter()
        .map(|(&at, (_, slice))| (&slice.pool, at));
    let mut pools = BTreeMap::new();
    for (pool, at) in numbered.chain(shown) {
        let first: &mut (Arc<Pool>, usize) = pools
            .entry(pool.info.id)
            .or_insert_with(|| (pool.clone(), at));
        first.1 = first.1.min(at);
    }
    pools
}

fn report() {
    let started = Instant::now();
    let pools = pools(&physical());
    let mib = |bytes: usize| bytes >> 20;
    let (mut size, mut all) = (0, Held::default());
    for (id, (pool, at)) in &pools {
        let Some(held) = count(pool) else {
            tracing::warn!(id, "pool census: a pool could not be read");
            continue;
        };
        size += pool.info.len;
        all.resident += held.resident;
        all.tail += held.tail;
        for (all, zero) in all.zero.iter_mut().zip(held.zero) {
            *all += zero;
        }
        if pool.info.len >= 16 << 20 {
            tracing::info!(
                "pool census: pool {id} at {at:#x}, {} MiB: {} in memory, never written {} (64 KiB {}, 4 MiB {}, 64 MiB {}), after the last byte {}",
                mib(pool.info.len),
                mib(held.resident),
                mib(held.zero[0]),
                mib(held.zero[1]),
                mib(held.zero[2]),
                mib(held.zero[3]),
                mib(held.tail)
            );
        }
    }
    tracing::info!(
        "pool census: {} pools, {} MiB: {} in memory, never written {} (64 KiB {}, 4 MiB {}, 64 MiB {}), after the last byte {}; took {} ms",
        pools.len(),
        mib(size),
        mib(all.resident),
        mib(all.zero[0]),
        mib(all.zero[1]),
        mib(all.zero[2]),
        mib(all.zero[3]),
        mib(all.tail),
        started.elapsed().as_millis()
    );
    if let Some(([budget, used, peak], kinds)) = super::stream_pool::in_use() {
        let kinds: Vec<_> = kinds
            .iter()
            .map(|[budget, used]| format!("{used}/{budget}"))
            .collect();
        tracing::info!(
            "pool census: the streaming pool may hand out {budget} MiB: {used} in use, at most {peak}; by kind, of its budget: {}",
            kinds.join(" ")
        );
    }
}

/// What `pool` holds now; `None` if the system does not let it be read.
fn count(pool: &Pool) -> Option<Held> {
    unsafe extern "C" {
        fn mincore(at: *const c_void, len: usize, pages: *mut c_char) -> i32;
    }
    /// `MINCORE_INCORE` and `MINCORE_PAGED_OUT`.
    const IN: c_char = 1;
    const OUT: c_char = 0x20;
    let page = mem::page_size();
    let mut held = Held::default();
    // The bytes since the last one written, and since the last boundary of each step.
    let mut run = 0;
    for offset in (0..pool.info.len).step_by(WINDOW) {
        let len = WINDOW.min(pool.info.len - offset);
        let mut there = vec![0; len.div_ceil(page)];
        // SAFETY: the pool's own mapping, which stays while the pool lives; a byte for each page.
        if unsafe {
            mincore(
                (pool.info.base + offset) as *const c_void,
                len,
                there.as_mut_ptr(),
            )
        } != 0
        {
            return None;
        }
        // SAFETY: a new mapping anywhere, unmapped below.
        let window = unsafe { pool.pool.map(offset, len, None, Protect::READ) }.ok()?;
        for (i, flags) in there.into_iter().enumerate() {
            let at = window.wrapping_add(i * page).cast::<c_void>();
            held.resident += if flags & IN != 0 { page } else { 0 };
            let zero = if flags & IN != 0 {
                // SAFETY: a whole page of the mapping above; equal to itself eight bytes on, it is all like its start.
                unsafe {
                    at.cast::<u64>().read_volatile() == 0
                        && libc::memcmp(at, at.byte_add(8), page - 8) == 0
                }
            } else {
                flags & OUT == 0
            };
            run = if zero { run + page } else { 0 };
            let end = offset + (i + 1) * page;
            for (zero, step) in held.zero.iter_mut().zip(STEPS) {
                if end % step == 0 && run >= step {
                    *zero += step;
                }
            }
        }
        // SAFETY: the mapping made above.
        unsafe { mem::unmap(window, len) }.ok()?;
    }
    held.tail = run;
    Some(held)
}

#[cfg(test)]
#[test]
fn written_pages_are_told_from_untouched_and_zeroed_ones() {
    let (page, len) = (mem::page_size(), 131 * PAGE);
    let pool = Pool::new(len).unwrap();
    let bytes = pool.info.base as *mut u8;
    // SAFETY: within the pool just made.
    unsafe {
        bytes.add(5 * PAGE + 17).write(1);
        bytes.add(9 * PAGE).write(0);
    }
    let held = Held {
        resident: 2 * page,
        zero: [len - page, len - PAGE, 4 << 20, 0],
        tail: len - 5 * PAGE - page,
    };
    assert_eq!(count(&pool), Some(held));
}

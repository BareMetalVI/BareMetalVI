//! `BAREMETAL_TRACE_POOL_PAGES=<seconds>`: what every pool of the title holds in memory, and how much of that was
//! never written. Metal wires a pool whole, so a page that nobody ever wrote costs as much as any other; it still
//! reads zero. A page that something filled with zeros counts as never written too: the figure is a most.
//!
//! The pages are read through a mapping of the census's own, taken away again, so that the title's mappings and the
//! footprint of the process stay as they were; pages that are not in memory are left alone.
//!
//! With `BAREMETAL_POOL_CHUNKS` it also says what the pieces that Metal holds are made of ([`Split`]), and what smaller
//! pieces would hold; and, with `BAREMETAL_TRACE_MEMORY`, which of it a heap entry shows (at that report).

use super::{PAGE, Physical, Pool, physical};
use baremetal_core::switches::TRACE_POOL_PAGES;
#[cfg(target_os = "macos")]
use baremetal_gpu::native::pool_marks::{self, ENTRY, NAMED, ROOT, SPAN, TEXTURE, VIEW};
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

/// Pages of 64 KiB in a piece (`BAREMETAL_POOL_CHUNKS=3`), and in the smaller ones that are reckoned.
#[cfg(target_os = "macos")]
const PIECES: [usize; 6] = [128, 64, 32, 16, 4, 1];
/// Pictures after which a page counts as idle.
#[cfg(target_os = "macos")]
const IDLE: u32 = 600;

/// A title page: whether the title still has it (a page number, or an address that shows it), whether it was never
/// written, who named it for the chip and how many pictures ago.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct Page {
    owned: bool,
    zero: bool,
    kinds: u32,
    ago: u32,
}

/// Pages in the pieces that Metal holds, each counted at the first that fits; and in pieces of each of [`PIECES`].
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Split {
    /// The title gave it back.
    given_back: usize,
    /// Never written: named by nobody, only to unpack a texture, only as the rest of a root address's buffer, by a view.
    zero: [usize; 4],
    /// Written, and not named for [`IDLE`] pictures: no heap entry shows it, or one does; the last, of the first: named by
    /// nobody ever, so a smaller piece would leave it out, and a program that reads it by a stray address gets zeros.
    idle: [usize; 3],
    used: usize,
    /// Of given back and never written: also in a buffer over scattered pages, which holds it all the same.
    spanned: usize,
    /// In whole pieces of which nothing was named for [`IDLE`] pictures and no entry shows anything.
    idle_pieces: usize,
    /// What pieces of each size would hold, and how much of it nobody wrote or the title gave back; then the same
    /// if pieces went again of which nothing was named for [`IDLE`] pictures and no entry shows anything.
    held: [[usize; 4]; PIECES.len()],
}

#[cfg(target_os = "macos")]
impl Split {
    fn add(&mut self, pages: &[Page]) {
        let named = |p: &Page| p.kinds & NAMED != 0;
        let needed = |p: &Page| p.ago < IDLE || p.kinds & (ENTRY | SPAN) != 0;
        for (held, size) in self.held.iter_mut().zip(PIECES) {
            for piece in pages.chunks(size) {
                let whole = piece.iter().any(named);
                let now = whole && piece.iter().any(needed);
                for page in piece {
                    for (at, whole) in [(0, whole), (2, now)] {
                        if whole || page.kinds & SPAN != 0 {
                            held[at] += 1;
                            held[at + 1] += usize::from(page.zero || !page.owned);
                        }
                    }
                }
            }
        }
        for piece in pages.chunks(PIECES[0]).filter(|p| p.iter().any(named)) {
            if !piece.iter().any(needed) {
                self.idle_pieces += piece.len();
            }
            for page in piece {
                self.spanned += usize::from((!page.owned || page.zero) && page.kinds & SPAN != 0);
                self.idle[2] += usize::from(page.owned && !page.zero && page.kinds == 0);
                *match page {
                    Page { owned: false, .. } => &mut self.given_back,
                    Page {
                        zero: true, kinds, ..
                    } => {
                        &mut self.zero[match kinds & NAMED {
                            0 => 0,
                            TEXTURE => 1,
                            k if k & VIEW == 0 => 2,
                            _ => 3,
                        }]
                    }
                    Page {
                        ago: IDLE.., kinds, ..
                    } => &mut self.idle[usize::from(kinds & ENTRY != 0)],
                    _ => &mut self.used,
                } += 1;
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl std::fmt::Display for Split {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |pages: usize| pages * PAGE >> 20;
        write!(
            f,
            "pieces hold {} MiB: given back {}, never written {} (named by nobody {}, for a texture {}, behind a root address {}, by a view {}), idle {} (in an entry {}, named by nobody ever {}), used {}; of the first two in span buffers too {}; whole pieces idle {}; by size of piece, MiB (of it given back or never written), and without idle pieces",
            mib(self.held[0][0]),
            mib(self.given_back),
            mib(self.zero.iter().sum()),
            mib(self.zero[0]),
            mib(self.zero[1]),
            mib(self.zero[2]),
            mib(self.zero[3]),
            mib(self.idle[0] + self.idle[1]),
            mib(self.idle[1]),
            mib(self.idle[2]),
            mib(self.used),
            mib(self.spanned),
            mib(self.idle_pieces),
        )?;
        for (size, held) in PIECES.iter().zip(self.held) {
            let [all, empty, now, now_empty] = held.map(mib);
            write!(
                f,
                ", {} KiB: {all} ({empty}) {now} ({now_empty})",
                size * 64
            )?;
        }
        Ok(())
    }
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
    #[cfg(target_os = "macos")]
    pool_marks::begin_report();
    let started = Instant::now();
    let (pools, owned) = {
        let physical = physical();
        // The pages with a page number or an address of the title's.
        let mut owned = std::collections::HashSet::new();
        owned.extend(physical.pages.values().map(|slice| slice.key(0)));
        owned.extend(physical.shown.keys());
        (pools(&physical), owned)
    };
    #[cfg(target_os = "macos")]
    let mut pieces = Split::default();
    let mib = |bytes: usize| bytes >> 20;
    let (mut size, mut all) = (0, Held::default());
    for (id, (pool, at)) in &pools {
        let mut zero = vec![true; pool.info.len.div_ceil(PAGE)];
        let Some(held) = count(pool, &mut zero) else {
            tracing::warn!(id, "pool census: a pool could not be read");
            continue;
        };
        size += pool.info.len;
        #[cfg(target_os = "macos")]
        {
            let marks = pool_marks::of_pool(*id, zero.len());
            let of = Arc::as_ptr(pool) as usize;
            let page = |(i, (&zero, (kinds, ago)))| Page {
                owned: owned.contains(&(of, i)),
                zero,
                kinds,
                ago,
            };
            let pages: Vec<_> = zero.iter().zip(marks).enumerate().map(page).collect();
            let mut own = Split::default();
            own.add(&pages);
            pieces.add(&pages);
            if own.held[0][0] >= (16 << 20) / PAGE {
                tracing::info!("pool census: pool {id}: {own}");
            }
        }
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
    #[cfg(target_os = "macos")]
    if pieces.held[0][0] > 0 {
        tracing::info!("pool census: all pools: {pieces}");
    }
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

/// What `pool` holds now; `None` if the system does not let it be read. Clears those of `zeros` that were written.
fn count(pool: &Pool, zeros: &mut [bool]) -> Option<Held> {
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
            zeros[(offset + i * page) / PAGE] &= zero;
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
    let mut zeros = [true; 131];
    assert_eq!(count(&pool, &mut zeros), Some(held));
    assert!(zeros.iter().enumerate().all(|(i, &zero)| zero == (i != 5)));
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn what_the_pieces_hold_is_split_by_page() {
    let page = Page {
        owned: true,
        zero: false,
        kinds: 0,
        ago: u32::MAX,
    };
    let mut pages = vec![page; 5 * 128];
    // The first piece: one page in use, one a view names that nobody wrote, one given back, one shown by an entry, one a root
    // address may reach.
    pages[..6].copy_from_slice(&[
        Page {
            kinds: VIEW,
            ago: 0,
            ..page
        },
        Page {
            kinds: VIEW,
            ago: 0,
            zero: true,
            ..page
        },
        Page {
            owned: false,
            zero: true,
            kinds: SPAN,
            ..page
        },
        Page {
            kinds: VIEW | ENTRY,
            ago: 900,
            ..page
        },
        Page { zero: true, ..page },
        Page {
            kinds: ROOT | TEXTURE,
            ago: 0,
            zero: true,
            ..page
        },
    ]);
    // The third: a texture read it long ago. Of the fourth a span holds one page, of the fifth nobody anything.
    pages[2 * 128 + 70] = Page {
        kinds: TEXTURE,
        ago: IDLE,
        ..page
    };
    pages[3 * 128] = Page {
        kinds: SPAN,
        ..page
    };
    let mut split = Split::default();
    split.add(&pages);
    let held = [
        [257, 4, 129, 4],
        [129, 4, 65, 4],
        [65, 4, 33, 4],
        [33, 4, 17, 4],
        [13, 4, 9, 4],
        [7, 3, 6, 3],
    ];
    let is = Split {
        given_back: 1,
        zero: [1, 0, 1, 1],
        idle: [250, 1, 249],
        used: 1,
        spanned: 1,
        idle_pieces: 128,
        held,
    };
    assert_eq!(split, is);
}

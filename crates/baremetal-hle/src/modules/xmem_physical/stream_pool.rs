//! `BAREMETAL_STREAM_POOL_MB`: the title's streaming pool with fewer pages.
//!
//! The title hands its free pages out in turn, the one given back longest ago first, so in time it writes every one,
//! however low its budget; and Metal wires all of a pool that an encoder names. Only a smaller pool takes less:
//!
//! 1. The title gets as many page numbers as it asks for, but memory only for the first of them ([`pages`]).
//! 2. It makes its list of free pages. When it maps the first ones, those without memory leave the list and the
//!    budgets go down in the same ratio, under the title's own lock ([`lower`]). From there on its streamer keeps to
//!    them by itself, with coarser levels.
//! 3. If a page without memory is reached all the same, they all get theirs then, counted ([`give_memory`]).
//!
//! With two sizes the pool has memory for the larger one and hands out the smaller. While the title loads and drops
//! things in circles, as what it needs now does not fit, it gets more, bit by bit ([`Growth`]). A page that was never
//! handed out has no memory yet, but Metal wires it with its pool: `BAREMETAL_POOL_CHUNKS` keeps it out of that.
//!
//! A title that waits for something too large does not load in circles, it stands still: the map never came up in a
//! full pool, as nothing makes room while the world is not drawn. A thread of ours looks for that ([`Watch`]) and
//! hands out more, a little beyond the larger size too (`BAREMETAL_STREAM_POOL_STARVED`).
//!
//! And a title that stands still until things have come, in a full pool with nothing left to throw out, gives up: it
//! ends the program by an `int3`. Just before, it gets a step of the same reserve and waits on ([`go_on`],
//! `BAREMETAL_STREAM_POOL_GO_ON`). With the reserve used up it gets more, up to the size it asked for: too much memory
//! for a while is better than a picture that stands for ever. No step is taken back: its pages are then in use.
//!
//! From the first refusal to the next pass without one the title also takes all texture levels away that it can, new ones
//! included. In a pool that stays full that is minutes of flat roads, so they may keep a part of it ([`before_pass`],
//! `BAREMETAL_STREAM_SQUEEZE_FLOOR_MB`): which levels, the title still chooses by what matters most. Down to that part they
//! go at once, though, and come back when a pass goes without a refusal, which fills the pool again: the wall in front of
//! a player who stands still lost and got its detail every few seconds. With `BAREMETAL_STREAM_SQUEEZE_STEP_MB` they give
//! way bit by bit ([`keep`]), so that only the least important go and the others stay; not while the title holds its world
//! until things have come: those need the room at once, or [`go_on`] would make the pool larger for them.

use super::{FRAMES, PAGE, Physical, Pool, Slice, map, physical};
use baremetal_core::switches::STREAM_POOL_STARVED;
use baremetal_core::switches::STREAM_SQUEEZE_FLOOR_MB;
use baremetal_core::switches::STREAM_SQUEEZE_STEP_MB;
use baremetal_gpu::frame_time::{Metric, count, maximum};
use baremetal_loader::stream_pool::{Books, CATEGORIES, Squeeze, Stop};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The pages asked for, at first and at most, and the title's books.
static ASKED: OnceLock<([usize; 2], Books)> = OnceLock::new();
/// What it hands out, once the title's books are shortened.
static GROWTH: Mutex<Option<Growth>> = Mutex::new(None);
/// The pool is made smaller and the title's books do not know yet.
static DUE: AtomicBool = AtomicBool::new(false);
/// The title's calls that map streamed pages.
static CALLS: AtomicU64 = AtomicU64::new(0);

/// Page numbers the title has and no memory stands behind.
pub(super) struct Rest {
    numbers: Range<usize>,
    /// The pages of the same allocation before them, which have memory.
    first: usize,
    /// Where the title showed the whole pool to itself, once it has.
    view: Option<usize>,
}

impl Rest {
    fn len(&self) -> usize {
        self.numbers.len() / FRAMES
    }
}

/// Makes the title's streaming pool `mb` MB large, from its allocation on: the first of the two, up to the second.
///
/// # Safety
/// `books` are those of the title, which writes and runs them for as long as the process lives.
pub unsafe fn hold(mb: [usize; 2], books: Books) {
    let first = ASKED
        .set((mb.map(|mb| mb * (1 << 20) / PAGE), books))
        .is_ok();
    if first && STREAM_POOL_STARVED.on() {
        let watching = std::thread::Builder::new()
            .name("stream pool".into())
            .spawn(watch);
        if let Err(error) = watching {
            tracing::warn!(%error, "stream pool: nobody looks whether the title starves");
        }
    }
}

/// # Safety
/// `at` is a `T` of the title's, aligned and mapped.
unsafe fn read<T>(at: usize) -> T {
    // SAFETY: the caller's promise.
    unsafe { (at as *const T).read_volatile() }
}

/// How many of `n` pages asked for at once get memory: less than all only for the streaming pool, known by the budget
/// that the title has set just before.
pub(super) fn pages(n: usize) -> usize {
    let Some(([_, most], books)) = ASKED.get() else {
        return n;
    };
    // SAFETY: `hold`'s promise.
    if unsafe { read::<u64>(books.budget) } != (n * PAGE) as u64 {
        return n;
    }
    if *most >= n {
        tracing::warn!(
            "stream pool: {} MB asked for, not below the title's {}, which stays",
            most >> 4,
            n >> 4
        );
    }
    n.min(*most)
}

/// Numbers for `n` more pages, without memory, after the `first` of the same allocation.
pub(super) fn number(
    physical: &mut Physical,
    first: usize,
    n: usize,
) -> impl Iterator<Item = usize> + use<> {
    let numbers = physical.next_page..physical.next_page + n * FRAMES;
    physical.next_page = numbers.end;
    physical.rest = Some(Rest {
        numbers: numbers.clone(),
        first,
        view: None,
    });
    DUE.store(true, Release);
    numbers.step_by(FRAMES)
}

/// How many of `pages` to map, at `base` if anywhere, as the title or a queue is about to reach them: all, except that
/// the title shows itself its whole new pool once, where the pages without memory stay out.
pub(super) fn reach(physical: &mut Physical, base: Option<usize>, pages: &[usize]) -> usize {
    let Some(rest) = &mut physical.rest else {
        return pages.len();
    };
    if !pages.iter().any(|page| rest.numbers.contains(page)) {
        return pages.len();
    }
    if base.is_some()
        && rest.view.is_none()
        && pages.len() == rest.first + rest.len()
        && pages[rest.first] == rest.numbers.start
    {
        rest.view = base;
        return rest.first;
    }
    give_memory(physical);
    pages.len()
}

/// As [`reach`], for what the title's view of the whole pool shows at `[at, at + len)`.
pub(super) fn reach_view(physical: &mut Physical, at: usize, len: usize) {
    let Some(rest) = &physical.rest else { return };
    let Some(view) = rest.view else { return };
    let without = view + rest.first * PAGE;
    if at < without + rest.len() * PAGE && at + len > without {
        give_memory(physical);
    }
}

/// Memory after all for the pages without: the title's books could not be shortened, or one was reached.
fn give_memory(physical: &mut Physical) {
    let Some(n) = physical.rest.as_ref().map(Rest::len) else {
        return;
    };
    tracing::warn!(
        "stream pool: a page without memory is needed; {} MiB made for all of them",
        n >> 4
    );
    count(Metric::StreamPoolUnforeseen, n as u64);
    give(physical, n);
    physical.rest = None;
}

/// Memory for the first `n` of the pages without; whether they have it.
fn give(physical: &mut Physical, n: usize) -> bool {
    let Some(mut rest) = physical.rest.take() else {
        return true;
    };
    let pool = match Pool::new(n * PAGE) {
        Ok(pool) => Arc::new(pool),
        Err(error) => {
            tracing::error!(n, %error, "stream pool: no memory for the pages without");
            physical.rest = Some(rest);
            return false;
        }
    };
    for (index, number) in rest.numbers.clone().step_by(FRAMES).take(n).enumerate() {
        physical.pages.insert(
            number,
            Slice {
                pool: pool.clone(),
                index,
            },
        );
    }
    let at = rest.view.map(|view| view + rest.first * PAGE);
    rest.numbers.start += n * FRAMES;
    rest.first += n;
    physical.rest = (rest.len() > 0).then_some(rest);
    at.is_none_or(|at| map(physical, at, n * PAGE, Slice { pool, index: 0 }))
}

/// As the title maps streamed pages, on its own thread and with no lock of ours held: shortens its books, once.
pub(super) fn lower() {
    let Some(([first, most], books)) = ASKED.get() else {
        return;
    };
    CALLS.fetch_add(1, Relaxed);
    // SAFETY: `hold`'s promise. The title sets this once its list of free pages is whole.
    if DUE.load(Acquire) && unsafe { read::<usize>(books.ready) } != 0 && DUE.swap(false, AcqRel) {
        let Some(all) = physical().rest.as_ref().map(|rest| rest.first + rest.len()) else {
            return;
        };
        // SAFETY: `hold`'s promise. The lock is the title's own, which counts how often a thread takes it.
        let lowered = unsafe {
            crate::title::call(books.lock, &[books.guard as u64]);
            let lowered = shorten_books(books, *first, all);
            crate::title::call(books.unlock, &[books.guard as u64]);
            lowered
        };
        match lowered {
            Ok([own, new]) => {
                let mb = |budgets: &[u64]| {
                    budgets
                        .iter()
                        .map(|b| (b >> 20).to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                tracing::info!(
                    "stream pool: {} MiB of the title's {} taken out, {} left; the budgets in it were {} MiB, now {}",
                    (own[0] - new[0]) >> 20,
                    own[0] >> 20,
                    new[0] >> 20,
                    mb(&own[1..]),
                    mb(&new[1..])
                );
                if let Ok(mut growth) = GROWTH.lock() {
                    *growth = Some(Growth {
                        own,
                        all,
                        pages: *first,
                        most: *most,
                        limit: all.min(*most + Growth::EXTRA * Growth::STEP),
                        fed: None,
                        since: Instant::now(),
                        vain: 0,
                    });
                }
            }
            Err(why) => {
                tracing::warn!("stream pool: {why}; the title keeps the size it asked for");
                give_memory(&mut physical());
            }
        }
    }
    if physical().rest.is_none() {
        return;
    }
    // Not waited for: another thread may hold it and wait for the title's lock, which this one may have.
    let Ok(mut growth) = GROWTH.try_lock() else {
        return;
    };
    let Some(growth) = &mut *growth else { return };
    maximum(
        Metric::StreamPoolOut,
        ((growth.all - growth.pages) >> 4) as u64,
    );
    // SAFETY: `hold`'s promise.
    if unsafe { read::<u8>(books.refused) } != 0 {
        count(Metric::StreamPoolFull, 1);
        if let Some(to) = growth.due(Instant::now()) {
            // SAFETY: as above.
            unsafe {
                crate::title::call(books.lock, &[books.guard as u64]);
                growth.lengthen_books(books, to);
                crate::title::call(books.unlock, &[books.guard as u64]);
            }
            tracing::info!(
                "stream pool: the title loads in circles; it may have {} MiB now",
                to >> 4
            );
        }
    }
}

/// Whether the title starves, from one look to the next.
struct Watch {
    /// All was as in a title that starves since then.
    since: Instant,
    /// At the last look: its mapping calls, pictures and draws so far.
    seen: [u64; 3],
}

impl Watch {
    const LOOK: Duration = Duration::from_millis(500);
    const LONG: Duration = Duration::from_secs(2);
    /// Draws a picture while a map or menu is up and no world: 173 with the map stuck, 220 to 420 with it open. The
    /// world takes 3,500 to 11,000, the title's start and a black loading screen less than 40.
    const NO_WORLD: Range<u64> = 50..2000;
    /// Pages free in a pool in which a request does not fit because the pool is full: fewer than 128 MiB. With more,
    /// what was refused is no longer asked for: the title takes the mark back only as it updates the world.
    const FULL: usize = 2 * Growth::STEP;

    /// A look at `seen`, while a request is `refused` in a full pool or not: whether the title has starved for long
    /// enough. It maps nothing then and does not draw the world; a player who stands still in it needs nothing.
    fn starved(&mut self, now: Instant, seen: [u64; 3], refused: bool) -> bool {
        let [calls, pictures, draws] = std::array::from_fn(|i| seen[i] - self.seen[i]);
        self.seen = seen;
        let waits = refused && calls == 0 && Self::NO_WORLD.contains(&(draws / pictures.max(1)));
        let starved = waits && now.duration_since(self.since) >= Self::LONG;
        if starved || !waits {
            self.since = now;
        }
        starved
    }
}

/// Our own thread: more pages for a title that starves, until it has all it may have.
fn watch() {
    let Some((_, books)) = ASKED.get() else {
        return;
    };
    let mut watch = Watch {
        since: Instant::now(),
        seen: [0; 3],
    };
    loop {
        std::thread::sleep(Watch::LOOK);
        let Ok(mut growth) = GROWTH.lock() else {
            return;
        };
        let Some(growth) = &mut *growth else { continue };
        // SAFETY: `hold`'s promise.
        let (refused, used) = unsafe { (read::<u8>(books.refused) != 0, read::<u64>(books.used)) };
        let free = growth.pages.saturating_sub(used as usize / PAGE);
        let [pictures, draws] = baremetal_gpu::queue::drawn();
        let seen = [CALLS.load(Relaxed), pictures, draws];
        if !watch.starved(Instant::now(), seen, refused && free < Watch::FULL) {
            continue;
        }
        let why = "a request does not fit, nothing was loaded for 2 s and the world is not drawn";
        // SAFETY: as above; this thread does not have the title's lock.
        let Some(to) = (unsafe { growth.feed(books) }) else {
            tracing::warn!(
                "stream pool: the title starves ({why}), but it has all it may have: {} MiB",
                growth.pages >> 4
            );
            return;
        };
        tracing::warn!(
            "stream pool: the title starves ({why}); it may have {} MiB now",
            to >> 4
        );
    }
}

/// Whether the title holds its world until things have come, by [`Stop::held`] and [`Stop::forced`].
///
/// # Safety
/// `hold`'s promise, for both.
unsafe fn waits(held: usize, forced: usize) -> bool {
    // SAFETY: the caller's promise.
    unsafe { read::<u8>(held) >= 2 || read::<u8>(forced) != 0 }
}

/// The regulator whose next pass may end the program, which the calling thread is about to run. The title's other
/// conditions are not looked at, as they are known in the pass only: how many things are missing, and whether one loads.
///
/// # Safety
/// `hold`'s promise, for `stop` too.
unsafe fn stopping(books: &Books, stop: &Stop) -> Option<usize> {
    // SAFETY: the caller's promise; the title makes the regulator before it sets the pointer.
    unsafe {
        let waits = waits(stop.held, stop.forced);
        let regulator = read::<usize>(stop.regulator);
        (waits
            && read::<u8>(books.refused) != 0
            && regulator != 0
            && read::<u32>(regulator + Stop::VAIN) >= Stop::PASSES)
            .then_some(regulator)
    }
}

/// Whether the title may stop itself in the pass of its regulator that the calling thread is about to run.
pub fn about_to_stop(stop: &Stop) -> bool {
    // SAFETY: `hold`'s promise.
    ASKED
        .get()
        .is_some_and(|(_, books)| unsafe { stopping(books, stop) }.is_some())
}

/// Lets the title wait on instead, for as long as it takes, and gives it more pages, in the end all it asked for. Before
/// the pass, on the thread that runs it, with no lock of ours held.
pub fn go_on(stop: &Stop) {
    static SAID: AtomicBool = AtomicBool::new(false);
    let Some((_, books)) = ASKED.get() else {
        return;
    };
    // SAFETY: `hold`'s promise.
    let Some(regulator) = (unsafe { stopping(books, stop) }) else {
        return;
    };
    count(Metric::StreamPoolStops, 1);
    // Not waited for, as in `lower`.
    let more = GROWTH.try_lock().ok().and_then(|mut growth| {
        let growth = growth.as_mut()?;
        let beyond = growth.relief(Instant::now())?;
        // SAFETY: as above. The title's lock counts how often a thread takes it.
        if unsafe { growth.feed(books) }.is_none() {
            // No memory: the next try after the longer wait.
            growth.limit = growth.pages;
            return None;
        }
        count(Metric::StreamPoolBeyond, beyond.into());
        Some(beyond)
    });
    // SAFETY: as above.
    let [budget, used, held] = unsafe {
        [
            read::<u64>(books.budget) >> 20,
            read::<u64>(books.used) >> 20,
            read::<u8>(stop.held).into(),
        ]
    };
    if more == Some(true) {
        tracing::warn!(
            "stream pool: the title still stands and the reserve is used up: {budget} MiB now, for the rest of the run"
        );
    } else if more.is_some() || !SAID.swap(true, Relaxed) {
        tracing::warn!(
            "stream pool: the title was about to stop itself: it stands still ({held}) until things have come that do not fit, \
             and nothing is left to throw out of {used} MiB in use. It waits on, with {budget} MiB now: the picture stands \
             until they are there"
        );
    }
    // The passes in vain count from the start again.
    // SAFETY: as above; only the regulator's passes use this, on this thread.
    unsafe { ((regulator + Stop::VAIN) as *mut u32).write_volatile(0) };
}

/// What the last pass of the title's regulator found.
struct Pass {
    at: Instant,
    /// Since when the title takes texture levels away, if it does, and how many bytes of them there were.
    squeezed: Option<(Instant, u64)>,
    /// Bytes of texture levels and of everything else in the pool.
    held: [u64; 2],
}

/// Counts what a full pool does to the texture levels, and leaves them their floor. Before each pass of the title's
/// regulator, on the thread that runs it.
pub fn before_pass(squeeze: &Squeeze) {
    static LAST: Mutex<Option<Pass>> = Mutex::new(None);
    static VALUES: OnceLock<[Option<u64>; 2]> = OnceLock::new();
    let (Some((_, books)), Ok(mut last)) = (ASKED.get(), LAST.try_lock()) else {
        return;
    };
    // SAFETY: `hold`'s promise.
    let (used, budget, levels, on, refused) = unsafe {
        (
            read::<u64>(books.used),
            read::<u64>(books.budget),
            read::<[u64; CATEGORIES]>(books.held).iter().sum::<u64>(),
            read::<u8>(squeeze.on) != 0,
            read::<u8>(books.refused) != 0,
        )
    };
    let now = Instant::now();
    let held = [levels, used.saturating_sub(levels)];
    let mut squeezed = on.then_some((now, levels));
    if let Some(last) = &*last {
        if let (true, Some((since, began))) = (on, last.squeezed) {
            squeezed = Some((since, began));
            count(Metric::StreamSqueezeMs, (now - last.at).as_millis() as u64);
            maximum(
                Metric::StreamSqueezeLongest,
                (now - since).as_millis() as u64,
            );
        }
        for (i, metric) in [Metric::StreamLevelsOut, Metric::StreamOthersOut]
            .into_iter()
            .enumerate()
        {
            count(metric, last.held[i].saturating_sub(held[i]) >> 10);
        }
    }
    count(Metric::StreamRefusedPasses, refused.into());
    *last = Some(Pass {
        at: now,
        squeezed,
        held,
    });
    let [floor, step] = *VALUES.get_or_init(|| {
        let bytes = |mb: Option<String>| Some(u64::from(mb?.trim().parse::<u32>().ok()?) << 20);
        // A step of 0 would keep all levels for ever.
        [
            bytes(STREAM_SQUEEZE_FLOOR_MB.var().ok()),
            bytes(STREAM_SQUEEZE_STEP_MB.var().ok()).filter(|&step| step != 0),
        ]
    });
    let floor = floor.unwrap_or(0);
    let ours = floor != 0 || step.is_some();
    // SAFETY: `hold`'s promise.
    let step = step.filter(|_| !unsafe { waits(squeeze.held, squeeze.forced) });
    let (since, began) = squeezed.unwrap_or((now, levels));
    let keep = keep(began, floor, step, now - since);
    if on {
        maximum(Metric::StreamLevelsSparedMb, (keep - floor) >> 20);
    }
    if ours {
        // SAFETY: as above; the title only reads it.
        unsafe { (squeeze.room as *mut u64).write_volatile(room(budget, used, levels, keep)) };
    }
}

/// How many bytes of texture levels may stay `passed` after the title began to take them away, when there were `began`:
/// `floor` at once, or `step` fewer each second down to it.
fn keep(began: u64, floor: u64, step: Option<u64>, passed: Duration) -> u64 {
    step.map_or(floor, |step| {
        let gone = (u128::from(step) * passed.as_millis() / 1000) as u64;
        began.saturating_sub(gone).max(floor)
    })
}

/// [`Squeeze::room`] with which `levels` bytes of texture levels shrink to `floor` and no further. Never more than the pool
/// has, so that they cannot grow in a full one.
fn room(budget: u64, used: u64, levels: u64, floor: u64) -> u64 {
    (used + floor).saturating_sub(levels).min(budget)
}

/// What the pool hands out while the title needs more than that.
struct Growth {
    /// The title's own budgets, for `all` pages.
    own: Budgets,
    all: usize,
    /// How many pages it may have now, and at most.
    pages: usize,
    most: usize,
    /// The same for a title that starves.
    limit: usize,
    /// When it was last fed as it was about to stop itself.
    fed: Option<Instant>,
    /// The mapping calls while a request was refused, since then.
    since: Instant,
    vain: u32,
}

impl Growth {
    /// So many a second mean that it loads in circles: with a full pool there were 10 to 90 while the least important
    /// things made room for others, and 1,000 to 3,500 when all of them were needed.
    const CIRCLES: f64 = 200.0;
    /// What the pool gets in each such second: 64 MiB.
    const STEP: usize = 1024;
    /// So many steps beyond the most, in a whole run, for a title that starves.
    const EXTRA: usize = 4;

    /// A mapping call came while a request was refused: how many pages the title is to have, if more than now.
    fn due(&mut self, now: Instant) -> Option<usize> {
        self.vain += 1;
        let passed = now.duration_since(self.since);
        if passed < Duration::from_secs(1) {
            return None;
        }
        let circles = f64::from(self.vain) >= Self::CIRCLES * passed.as_secs_f64();
        (self.since, self.vain) = (now, 0);
        (circles && self.pages < self.most).then(|| self.most.min(self.pages + Self::STEP))
    }

    /// Whether a title about to stop itself gets a step at `now`, and if so whether it is one beyond the reserve. What the
    /// last one let in needs time to load.
    fn relief(&mut self, now: Instant) -> Option<bool> {
        let beyond = self.pages >= self.limit;
        let wait = if beyond { Watch::LONG } else { Watch::LOOK };
        if self.pages >= self.all || self.fed.is_some_and(|at| now.duration_since(at) < wait) {
            return None;
        }
        self.fed = Some(now);
        if beyond {
            self.limit = self.all.min(self.pages + Self::STEP);
        }
        Some(beyond)
    }

    /// One step for a title that starves: how many pages it has then, `None` if it may have no more. Those beyond the
    /// most get their memory before the title hears of them.
    ///
    /// # Safety
    /// `hold`'s promise, and the calling thread does not have the title's lock.
    unsafe fn feed(&mut self, books: &Books) -> Option<usize> {
        let end = if self.pages < self.most {
            self.most
        } else {
            self.limit
        };
        let to = end.min(self.pages + Self::STEP);
        if to == self.pages || to > self.most && !give(&mut physical(), to - self.most) {
            return None;
        }
        self.most = self.most.max(to);
        // SAFETY: the caller's promise.
        unsafe {
            crate::title::call(books.lock, &[books.guard as u64]);
            self.lengthen_books(books, to);
            crate::title::call(books.unlock, &[books.guard as u64]);
        }
        count(Metric::StreamPoolStarved, 1);
        Some(to)
    }

    /// Puts the pages up to `to` on the title's list of free ones, and raises its budgets.
    ///
    /// # Safety
    /// `hold`'s promise, and the calling thread has the title's lock.
    unsafe fn lengthen_books(&mut self, books: &Books, to: usize) {
        let free = books.free.map(|at| at as *mut u32);
        // SAFETY: the caller's promise; `shorten_books` found the list to be as expected.
        unsafe {
            let links =
                std::slice::from_raw_parts_mut(read::<*mut u64>(books.links), self.all.div_ceil(3));
            let list = lengthen(
                links,
                free.map(|at| at.read_volatile()),
                self.pages as u32..to as u32,
            );
            for (at, value) in free.into_iter().zip(list) {
                at.write_volatile(value);
            }
            for (at, value) in budgets(books)
                .into_iter()
                .zip(budgets_for(&self.own, to, self.all))
            {
                at.write_volatile(value);
            }
        }
        self.pages = to;
    }
}

/// What the title streams now, in MiB: its budget, in use, the most there was; then each category's budget and use.
pub(super) fn in_use() -> Option<([u64; 3], [[u64; 2]; CATEGORIES])> {
    let (_, books) = ASKED.get()?;
    // SAFETY: `hold`'s promise.
    let mib = |at: usize| unsafe { read::<u64>(at) } >> 20;
    Some((
        [books.budget, books.used, books.peak].map(mib),
        std::array::from_fn(|i| [books.categories, books.held].map(|at| mib(at + 8 * i))),
    ))
}

/// The pool's, then each category's.
type Budgets = [u64; 1 + CATEGORIES];

/// Where the title keeps them.
fn budgets(books: &Books) -> [*mut u64; 1 + CATEGORIES] {
    std::array::from_fn(|i| if i == 0 { books.budget } else { books.categories + 8 * (i - 1) } as *mut u64)
}

/// What they are in a pool of `keep` pages, where they were `own` in one of `all`.
fn budgets_for(own: &Budgets, keep: usize, all: usize) -> Budgets {
    std::array::from_fn(|i| {
        if i == 0 {
            (keep * PAGE) as u64
        } else {
            lowered(own[i], keep, all)
        }
    })
}

/// Takes the pages from `keep` on of `all` out of the title's list, and lowers its budgets; what they were and are.
/// Changes nothing if anything is not as expected.
///
/// # Safety
/// `hold`'s promise, and the calling thread has the title's lock.
unsafe fn shorten_books(
    books: &Books,
    keep: usize,
    all: usize,
) -> Result<[Budgets; 2], &'static str> {
    let bytes = |pages: usize| (pages * PAGE) as u64;
    let budgets = budgets(books);
    let free = books.free.map(|at| at as *mut u32);
    // SAFETY: the caller's promise.
    unsafe {
        let own = budgets.map(|at| at.read_volatile());
        if own[0] != bytes(all) {
            return Err("its budget is not its size");
        }
        if read::<u64>(books.used) > bytes(keep) {
            return Err("more of it is in use already");
        }
        let links = std::slice::from_raw_parts_mut(read::<*mut u64>(books.links), all.div_ceil(3));
        let list = shorten(
            links,
            free.map(|at| at.read_volatile()),
            keep as u32,
            all as u32,
        )
        .ok_or("its list of free pages is not as expected")?;
        for (at, value) in free.into_iter().zip(list) {
            at.write_volatile(value);
        }
        let new = budgets_for(&own, keep, all);
        for (at, value) in budgets.into_iter().zip(new) {
            at.write_volatile(value);
        }
        Ok([own, new])
    }
}

/// A category's budget in a pool of `keep` pages, not `all`: in the same ratio, in whole pages. Those of a few MiB
/// stay, or a single thing of that kind might never fit.
fn lowered(own: u64, keep: usize, all: usize) -> u64 {
    const LEAST: u64 = 16 << 20;
    ((own * keep as u64 / all as u64) & !(PAGE as u64 - 1)).max(own.min(LEAST))
}

/// The end of the title's list of free pages, and the bits of a link.
const END: u32 = 0x1f_ffff;

/// Makes `next` follow `page` in a list of free pages, whose links stand three to a word.
fn link(links: &mut [u64], page: u32, next: u32) {
    let (word, shift) = (&mut links[page as usize / 3], page % 3 * 21);
    *word = *word & !(u64::from(END) << shift) | u64::from(next) << shift;
}

/// Puts `pages` at the end of a list of free pages: its first page, its last and its length then. An empty one has
/// [`END`] for both.
fn lengthen(
    links: &mut [u64],
    [mut first, mut last, length]: [u32; 3],
    pages: Range<u32>,
) -> [u32; 3] {
    let length = length + pages.len() as u32;
    for page in pages {
        if last == END {
            first = page;
        } else {
            link(links, last, page);
        }
        link(links, page, END);
        last = page;
    }
    [first, last, length]
}

/// Takes the pages from `keep` on of `all` out of a list of free pages, whose links stand three to a word: its first
/// page, its last and its length then. `None`, and nothing changed, if the list is broken or one of them is not on it.
fn shorten(
    links: &mut [u64],
    [first, last, length]: [u32; 3],
    keep: u32,
    all: u32,
) -> Option<[u32; 3]> {
    let (mut kept, mut at, mut before, mut seen) = (Vec::new(), first, END, 0);
    while at != END {
        if at >= all || seen == length {
            return None;
        }
        if at < keep {
            kept.push(at);
        }
        (before, at, seen) = (
            at,
            (links[at as usize / 3] >> (at % 3 * 21)) as u32 & END,
            seen + 1,
        );
    }
    let sound = before == last && seen == length && seen - kept.len() as u32 == all - keep;
    let (Some(&first), Some(&last), true) = (kept.first(), kept.last(), sound) else {
        return None;
    };
    for (i, &page) in kept.iter().enumerate() {
        link(links, page, *kept.get(i + 1).unwrap_or(&END));
    }
    Some([first, last, kept.len() as u32])
}

#[cfg(test)]
mod tests {
    use super::super::tests::{allocate, at, mapped, reserve};
    use super::super::{XMemMapPhysicalPages, XMemMapPhysicalPagesScatter, map_alias};
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::AtomicUsize;

    /// The title's list with `pages` free of `all`: its links, and its first page, last and length.
    fn list(pages: &[u32], all: usize) -> (Vec<u64>, [u32; 3]) {
        let mut links = vec![0; all.div_ceil(3)];
        for (i, &page) in pages.iter().enumerate() {
            links[page as usize / 3] |=
                u64::from(*pages.get(i + 1).unwrap_or(&END)) << (page % 3 * 21);
        }
        (
            links,
            [pages[0], pages[pages.len() - 1], pages.len() as u32],
        )
    }

    fn walk(links: &[u64], first: u32) -> Vec<u32> {
        let link = |page: u32| (links[page as usize / 3] >> (page % 3 * 21)) as u32 & END;
        std::iter::successors(Some(first), |&page| {
            Some(link(page)).filter(|&next| next != END)
        })
        .collect()
    }

    #[test]
    fn pages_without_memory_leave_the_list_and_the_others_keep_their_order() {
        // Pages 0 and 3 of ten are in use.
        let (mut links, ends) = list(&[4, 9, 6, 2, 7, 8, 1, 5], 10);
        assert_eq!(shorten(&mut links, ends, 6, 10), Some([4, 5, 4]));
        assert_eq!(walk(&links, 4), [4, 2, 1, 5]);
    }

    #[test]
    fn texture_levels_shrink_to_their_floor_and_grow_into_free_room_only() {
        // The title lets them grow by the room minus the bytes in use.
        let change = |used, levels, floor| room(2000, used, levels, floor) as i64 - used as i64;
        assert_eq!(change(2000, 300, 256), -44);
        assert_eq!(change(2000, 170, 256), 0);
        assert_eq!(change(1980, 170, 256), 20);
        assert_eq!(change(1800, 170, 256), 86);
        assert_eq!(change(100, 170, 1), -100);
    }

    #[test]
    fn texture_levels_give_way_at_once_or_bit_by_bit() {
        let keep = |step, ms| keep(500 << 20, 256 << 20, step, Duration::from_millis(ms)) >> 20;
        assert_eq!([0, 100, 60_000].map(|ms| keep(None, ms)), [256; 3]);
        assert_eq!(
            [0, 500, 2000, 4000, 60_000].map(|ms| keep(Some(64 << 20), ms)),
            [500, 468, 372, 256, 256]
        );
    }

    #[test]
    fn a_pool_gets_more_pages_while_the_title_loads_in_circles() {
        // An empty list, and one that has some.
        let mut links = vec![u64::MAX; 4];
        assert_eq!(lengthen(&mut links, [END, END, 0], 6..8), [6, 7, 2]);
        assert_eq!(lengthen(&mut links, [6, 7, 2], 8..11), [6, 10, 5]);
        assert_eq!(walk(&links, 6), [6, 7, 8, 9, 10]);
        assert_eq!(lengthen(&mut links, [6, 10, 5], 11..11), [6, 10, 5]);

        let start = Instant::now();
        let mut growth = Growth {
            own: [0; 11],
            all: 9000,
            pages: 5000,
            most: 6500,
            limit: 9000,
            fed: None,
            since: start,
            vain: 0,
        };
        // What came from one time to another, in ms: how many pages at its end.
        let mut calls = |from: u64, to: u64, n: u64| {
            let mut last = None;
            for i in 1..=n {
                let due = growth.due(start + Duration::from_millis(from + (to - from) * i / n));
                growth.pages = due.unwrap_or(growth.pages);
                last = due.or(last);
            }
            last
        };
        assert_eq!(calls(0, 1000, 90), None);
        assert_eq!(calls(1000, 60_000, 59 * 90), None);
        assert_eq!(calls(60_000, 60_900, 1000), None);
        assert_eq!(calls(60_900, 61_100, 1), Some(6024));
        assert_eq!(calls(61_100, 63_500, 4000), Some(6500));
        assert_eq!(calls(63_500, 66_000, 4000), None);
    }

    /// Whether a look finds a starving title, in `seconds` of which each has so many mapping calls, pictures and draws.
    fn starved(seconds: u64, each: [u64; 3], refused: bool) -> bool {
        let start = Instant::now();
        let mut watch = Watch {
            since: start,
            seen: [0; 3],
        };
        (1..=seconds * 2).any(|look| {
            let now = start + Watch::LOOK * look as u32;
            watch.starved(now, each.map(|n| n * look / 2), refused)
        })
    }

    #[test]
    fn only_a_title_that_waits_without_a_world_starves() {
        // The map stuck in its fade, as measured: 30 pictures a second of 173 draws.
        assert!(starved(3, [0, 30, 30 * 173], true));
        assert!(!starved(1, [0, 30, 30 * 173], true));
        // A player who stands still for a minute, with something refused, and one long picture of the world.
        assert!(!starved(60, [0, 12, 12 * 6000], true));
        assert!(!starved(60, [0, 0, 6000], true));
        // A map that loads, and a menu in which nothing is refused or the pool has room.
        assert!(!starved(60, [20, 30, 30 * 248], true));
        assert!(!starved(60, [0, 30, 30 * 173], false));
        // The title's start, a black loading screen, and a program that was stopped.
        assert!(!starved(60, [0, 30, 30 * 8], true));
        assert!(!starved(60, [0, 0, 0], true));

        // The world and then black, blended in one look: that alone is not long enough.
        let start = Instant::now();
        let mut watch = Watch {
            since: start,
            seen: [0; 3],
        };
        let draws = [
            6000, 1000, 8, 8, 8, 173, 173, 173, 173, 173, 173, 173, 173, 173,
        ];
        let mut seen = [0; 3];
        let looks: Vec<usize> = (0..draws.len())
            .filter(|&i| {
                seen = [0, seen[1] + 15, seen[2] + 15 * draws[i]];
                watch.starved(start + Watch::LOOK * (i as u32 + 1), seen, true)
            })
            .collect();
        // Two seconds after the last black picture, and again two seconds later.
        assert_eq!(looks, [8, 12]);
    }

    #[test]
    fn a_list_that_is_not_as_expected_stays_as_it_is() {
        let whole = [4, 9, 6, 2, 7, 8, 1, 5];
        let refused = |pages: &[u32], change: fn(&mut Vec<u64>, &mut [u32; 3])| {
            let (mut links, mut ends) = list(pages, 10);
            change(&mut links, &mut ends);
            let before = links.clone();
            assert_eq!(shorten(&mut links, ends, 6, 10), None);
            assert_eq!(links, before);
        };
        refused(&[4, 9, 6, 2, 8, 1, 5], |_, _| ()); // Page 7 is in use.
        refused(&[9, 6, 7, 8], |_, _| ()); // None would be left.
        refused(&whole, |_, ends| ends[1] = 1);
        refused(&whole, |_, ends| ends[2] = 7);
        refused(&whole, |_, ends| ends[2] = 9);
        refused(&whole, |links, _| links[1] &= !(u64::from(END) << 42)); // 5 leads to 0, then on to 0.
        refused(&whole, |links, _| {
            links[1] = links[1] & !(u64::from(END) << 42) | 12 << 42
        }); // To no page.
    }

    #[test]
    fn the_budgets_of_the_kinds_follow_the_pool() {
        // Series S, 3,977 MiB to 2,000: 1,029 MiB of textures to 517, and a kind of 8 MiB stays.
        assert_eq!(lowered(1029 << 20, 2000 << 4, 3977 << 4) >> 20, 517);
        assert_eq!(lowered(1029 << 20, 2000 << 4, 3977 << 4) % PAGE as u64, 0);
        assert_eq!(lowered(8 << 20, 2000 << 4, 3977 << 4), 8 << 20);
        assert_eq!(lowered(0, 2000 << 4, 3977 << 4), 0);
    }

    /// What the title keeps, as far as [`Books`] names it.
    struct Title {
        budgets: Budgets,
        used: u64,
        refused: u8,
        held: Budgets,
        links: *mut u64,
        free: [u32; 3],
        ready: usize,
        locked: AtomicUsize,
    }

    extern "system" fn lock(locked: &AtomicUsize) {
        assert_eq!(locked.fetch_add(1, AcqRel) % 2, 0);
    }

    extern "system" fn unlock(locked: &AtomicUsize) {
        assert_eq!(locked.fetch_add(1, AcqRel) % 2, 1);
    }

    #[test]
    fn a_title_about_to_stop_gets_the_reserve_and_then_all_it_asked_for() {
        let start = Instant::now();
        let mut growth = Growth {
            own: [0; 11],
            all: 9000,
            pages: 4500,
            most: 4500,
            limit: 6000,
            fed: None,
            since: start,
            vain: 0,
        };
        // It asks every 100 ms: when it got a step, whether beyond the reserve, and how many pages it had then.
        let mut steps = Vec::new();
        for ms in (0..20_000).step_by(100) {
            if let Some(beyond) = growth.relief(start + Duration::from_millis(ms)) {
                growth.pages = growth.limit.min(growth.pages + Growth::STEP);
                steps.push((ms, beyond, growth.pages));
            }
        }
        assert_eq!(
            steps,
            [
                (0, false, 5524),
                (500, false, 6000),
                (2500, true, 7024),
                (4500, true, 8048),
                (6500, true, 9000),
            ]
        );
    }

    /// The part of the title's regulator that counts and stops, as far as [`Stop`] names it.
    #[repr(C)]
    struct Regulator {
        before: [u8; Stop::VAIN],
        vain: u32,
        other: u32,
        missing: u32,
    }

    impl Regulator {
        /// A pass in which a request did not fit, nothing can be thrown out and `missing` things neither come nor load:
        /// whether the title stops itself, as its code does it.
        fn pass(&mut self, missing: u32, held: u8) -> bool {
            if self.vain >= Stop::PASSES {
                let before = std::mem::replace(&mut self.missing, missing);
                if (before != 0 || missing == 0) && missing >= before && held >= 2 {
                    return true;
                }
            }
            self.vain += 1;
            false
        }
    }

    /// The title's start: `ALL` pages, shown to itself, all free but those in `used`.
    fn start(title: *mut Title, used: u32) -> (Vec<usize>, *mut c_void) {
        let free: Vec<u32> = (used..ALL as u32).collect();
        let (links, ends) = list(&free, ALL);
        // SAFETY: the test's own, for good.
        unsafe {
            (*title).budgets = std::array::from_fn(|i| {
                if i == 0 {
                    (ALL * PAGE) as u64
                } else {
                    40 << 20
                }
            });
            (*title).links = links.leak().as_mut_ptr();
            (*title).free = ends;
        }
        let (pages, view) = (allocate(ALL), reserve(ALL));
        assert_eq!(XMemMapPhysicalPages(view, ALL, pages.as_ptr()), view);
        assert!(mapped(at(view, MOST - 1)) && !mapped(at(view, MOST)));
        (pages, view)
    }

    /// 53 pages, which no other test allocates at once, to 1 MB, or 2 where that is too little.
    const ALL: usize = 53;
    const KEPT: usize = 16;
    const MOST: usize = 32;
    const LIMIT: usize = 40;
    /// One step before it.
    const FED: usize = 36;

    #[test]
    fn the_title_gets_every_number_and_lives_with_fewer_pages() {
        let title = Box::leak(Box::new(Title {
            budgets: [0; 11],
            used: 0,
            refused: 0,
            held: [5 << 20; 11],
            links: std::ptr::null_mut(),
            free: [0; 3],
            ready: 0,
            locked: AtomicUsize::new(0),
        })) as *mut Title;
        // SAFETY: the box, for good; the functions take what `guard` is.
        let books = unsafe {
            Books {
                budget: &raw mut (*title).budgets as usize,
                used: &raw mut (*title).used as usize,
                peak: &raw mut (*title).used as usize,
                refused: &raw mut (*title).refused as usize,
                categories: &raw mut (*title).budgets as usize + 8,
                held: &raw mut (*title).held as usize + 8,
                links: &raw mut (*title).links as usize,
                free: [0, 4, 8].map(|k| &raw mut (*title).free as usize + k),
                ready: &raw mut (*title).ready as usize,
                guard: &raw mut (*title).locked as usize,
                lock: lock as *const () as usize,
                unlock: unlock as *const () as usize,
            }
        };
        // SAFETY: as above.
        unsafe { hold([1, 2], books) };
        let without = || physical().rest.as_ref().map(Rest::len);
        let scatter = |to: *mut c_void, page: usize| XMemMapPhysicalPagesScatter(&to, 1, &page);

        let (pages, view) = start(title, 2);
        let own = reserve(4);
        // The title is not done yet: nothing changes.
        assert_eq!(scatter(own, pages[0]), 1);
        // SAFETY: the test's own.
        unsafe {
            assert_eq!((*title).budgets[0], (ALL * PAGE) as u64);
            (*title).ready = 1;
        }
        assert_eq!(scatter(at(own, 1), pages[1]), 1);
        // SAFETY: as above.
        unsafe {
            assert_eq!((*title).budgets[0], (KEPT * PAGE) as u64);
            assert_eq!((*title).budgets[1], lowered(40 << 20, KEPT, ALL));
            assert_eq!((*title).free, [2, 15, 14]);
            assert_eq!((*title).locked.load(Acquire), 2);
        }
        assert!(map_alias(
            at(own, 2) as u64,
            at(view, 7) as u64,
            PAGE as u64
        ));
        assert_eq!(without(), Some(ALL - MOST));

        // Requests are refused more often than a second's worth: there are more pages, with memory.
        // SAFETY: as above.
        unsafe { (*title).refused = 1 };
        {
            let mut growth = GROWTH.lock().unwrap();
            let growth = growth.as_mut().unwrap();
            (growth.since, growth.vain) = (growth.since - Duration::from_secs(1), 1_000_000);
        }
        assert_eq!(scatter(at(own, 2), pages[KEPT]), 1);
        // SAFETY: as above.
        unsafe {
            assert_eq!((*title).budgets[0], (MOST * PAGE) as u64);
            assert_eq!((*title).budgets[1], lowered(40 << 20, MOST, ALL));
            assert_eq!((*title).free, [2, 31, 30]);
            assert_eq!((*title).locked.load(Acquire), 4);
            (*title).refused = 0;
        }
        assert_eq!(without(), Some(ALL - MOST));
        assert_eq!(in_use().unwrap().1, [[24, 5]; 10]);

        // It starves: one step beyond the most, with memory in the title's view too, and none beyond the limit.
        {
            let mut growth = GROWTH.lock().unwrap();
            let growth = growth.as_mut().unwrap();
            assert_eq!(growth.limit, ALL);
            growth.limit = FED;
            // SAFETY: as above.
            unsafe {
                assert_eq!(growth.feed(&books), Some(FED));
                assert_eq!((*title).budgets[0], (FED * PAGE) as u64);
                assert_eq!((*title).free, [2, 35, 34]);
                assert_eq!((*title).locked.load(Acquire), 6);
                assert_eq!(growth.feed(&books), None);
                assert_eq!((*title).locked.load(Acquire), 6);
            }
            growth.limit = LIMIT;
        }

        // It holds its world for 7 things that do not fit: by itself it stops in the fifth pass.
        let regulator = Box::leak(Box::new(Regulator {
            before: [0; Stop::VAIN],
            vain: 0,
            other: 0,
            missing: 0,
        })) as *mut Regulator;
        let [pointer, held] =
            [regulator as usize, 2].map(|value| Box::leak(Box::new(value)) as *mut usize);
        let stop = Stop {
            regulator: pointer as usize,
            held: held as usize,
            forced: held as usize + 1,
        };
        // SAFETY: the test's own, for good.
        unsafe {
            (*title).refused = 1;
            assert_eq!((1..=9).find(|_| (*regulator).pass(7, 2)), Some(5));
            ((*regulator).vain, (*regulator).missing) = (0, 0);
            assert_eq!(
                (1..=9).find(|_| (*regulator).pass(0, 2)),
                Some(4),
                "nothing counted as missing"
            );
            ((*regulator).vain, (*regulator).missing) = (0, 0);
            // With us it waits for ever, gets the last step at once, and the next only after 2 s.
            let mut stops = 0;
            for _ in 0..1000 {
                if about_to_stop(&stop) {
                    go_on(&stop);
                    stops += 1;
                    assert_eq!((*title).budgets[0], (LIMIT * PAGE) as u64);
                }
                assert!(!(*regulator).pass(7, 2));
            }
            assert_eq!(stops, 333);
            assert_eq!((*title).free, [2, 39, 38]);
            assert_eq!((*title).locked.load(Acquire), 8);
            // Left alone: a world that is not held, no request that did not fit, no regulator, and fewer passes in vain.
            (*regulator).vain = Stop::PASSES;
            assert!(about_to_stop(&stop));
            held.write(1);
            assert!(!about_to_stop(&stop));
            held.write(1 << 8);
            assert!(about_to_stop(&stop), "it waits on the spot");
            pointer.write(0);
            assert!(!about_to_stop(&stop));
            pointer.write(regulator as usize);
            (*title).refused = 0;
            assert!(!about_to_stop(&stop));
            (*title).refused = 1;
            (*regulator).vain = Stop::PASSES - 1;
            assert!(!about_to_stop(&stop));
            (*title).refused = 0;
        }
        assert!(mapped(at(view, LIMIT - 1)) && !mapped(at(view, LIMIT)));
        assert_eq!(scatter(at(own, 3), pages[LIMIT - 1]), 1);
        assert_eq!(without(), Some(ALL - LIMIT));
        // SAFETY: both just mapped.
        unsafe {
            at(own, 3).cast::<u32>().write(76);
            assert_eq!(at(view, LIMIT - 1).cast::<u32>().read(), 76);
        }

        // A page without memory after all: they all get some, the same through every view.
        assert_eq!(scatter(at(own, 3), pages[LIMIT + 4]), 1);
        assert_eq!(without(), None);
        // SAFETY: both just mapped.
        unsafe {
            at(own, 3).cast::<u32>().write(77);
            assert_eq!(at(view, LIMIT + 4).cast::<u32>().read(), 77);
        }

        // The same if the title's list has a page of them in use already, and through its own view.
        let (_, view) = start(title, KEPT as u32 + 1);
        assert_eq!(scatter(own, pages[0]), 1);
        assert_eq!(without(), None);
        assert!(mapped(at(view, ALL - 1)));
        // SAFETY: the test's own.
        assert_eq!(unsafe { (*title).budgets[0] }, (ALL * PAGE) as u64);
        let (_, view) = start(title, 0);
        assert!(map_alias(
            at(own, 2) as u64,
            at(view, ALL - 1) as u64,
            PAGE as u64
        ));
        assert_eq!(without(), None);
        // SAFETY: as above; no other test's allocation is this large, but none shall be taken for it either.
        unsafe { (*title).budgets[0] = 0 };
    }
}

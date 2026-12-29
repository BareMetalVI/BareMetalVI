//! `BAREMETAL_TEXTURE_AT_USE`: small linear textures that the title's CPU writes again are compared with
//! title memory whole at each `ExecuteCommandLists`, on the thread that calls it.
//!
//! A host texture is a copy. That the CPU has written one again is found by samples, once a frame, and
//! only while the texture is hot; a cold one waits for the scanner, whose round takes many seconds in the
//! world. What its CPU draws every frame the title keeps in three copies, one for each frame the GPU may be
//! at. The occluders' depth picture is one (128x72 and its levels; the culling's depth pyramid takes it in):
//! in a still view it stops changing and goes cold, so after a cut each copy showed the last view's
//! occluders until the scanner got there, and what stands far away was culled in one or two of three frames.
//!
//! What a submission reads the title has written before it calls `ExecuteCommandLists`, and it writes that
//! copy again only once the GPU is past the work. So a comparison inside the call sees the finished picture,
//! whichever way the work names the texture (a table, a heap index), and costs the submit thread only the
//! upload: a changed texture gets the mark the scanner gives, which the submission takes before its work.
//! The first time a texture is written again is still found the old way.
//!
//! What was not written for a while and never often, each frame's first call looks at alone. So all of them can
//! stay listed, thousands on a road, and the picture of a car that has just come near is not lost for them.
//!
//! With `BAREMETAL_TEXTURE_AT_USE_FAST` a look reads the same textures at the same moment, for less. Without it each one is
//! looked up in four maps and twice in the title's mappings, and then waits for memory alone. `1`: the list itself holds
//! what a look needs to know, and the textures are looked up and fetched from memory in pieces of 64. `2`: a few threads
//! share the pieces as well, and the call goes on when all are read. `3`: also what does not lie in one mapping is read with
//! its piece, in a town 8,000 looks a picture, most of them at textures whose memory the title has taken back. `verify`: `3`,
//! and then a look as without it, which must find nothing that one with it cannot find.
//!
//! With `BAREMETAL_TEXTURE_AT_REST` what no heap entry shows is not looked at: 99 of 100 in a town, whose list grows to 50,000.
//! Only a placed texture rests, that no work holds and that shares its copy with none ([`Title::evictable`]), as only an entry
//! can bring it to a shader then. When one shows it again it is read whole before the work of that submission.
//!
//! `verify` leaves the copies as they are without the switch and logs those a submission names, by a table or
//! by a heap index of its constants, that are not what memory holds, and those whose memory changed between
//! their submission and the next frame. `check` does both: it must log no listed texture for a program that
//! reads it. (Both go by the range a table declares, and a program may read less of it.)

use std::cell::RefCell;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use baremetal_backend::resources::{PresentBackend, ResourceBackend};
use baremetal_core::fast_hash::HashMap;
use baremetal_formats::texture::Swizzle;
use baremetal_metal::frame_time::{Metric, Timer, count};
use baremetal_metal::metal::Metal;
use baremetal_platform::mem::{Protect, next_region};

use super::super::content_hash::{self, Hash};
use super::super::glue::{Lists, presents};
use super::super::memory::PoolTable;
use super::{FastMap, Title, Tracked, UNORDERED_ACCESS, WATCH, Watch, Watched, is_placed_key, probe_hash, visit_plain_l1, watch, watch_in};

/// Guess: what a CPU draws every frame is linear and small. (All the title's linear textures are.)
const SMALL: usize = 64 << 10;
/// Guess: uploads from which on every call looks at a texture, also while it rests: the occluders have hundreds.
const OFTEN: u64 = 64;
/// Guess: the frames after its last upload in which every call looks at a texture.
const LATELY: u64 = 64;
/// Bytes listed at most, which a frame reads once: some 6 ms for a road's 14,000 textures of 17 MiB.
/// shortcut: what a full list loses is left to the scanner again, to be raised when `texture_at_use_out` counts.
const MOST: usize = 64 << 20;
/// Textures whose entries are looked up at once: the submit thread wants the same lock while it syncs.
const PIECE: usize = 64;
/// How many threads of our own look at a long list, and from how many textures each on one more helps.
const THREADS: usize = 4;
const SHARE: usize = 1000;
/// To verify: how often both ways look by turns before a change counts as missed. What flips back and forth meanwhile
/// passes one turn at most every fourth time.
const TURNS: usize = 16;

/// Whether the textures are compared and renewed, and whether old copies read are logged.
fn mode() -> (bool, bool) {
    static MODE: OnceLock<(bool, bool)> = OnceLock::new();
    *MODE.get_or_init(|| match &*baremetal_core::switches::TEXTURE_AT_USE.value() {
        "1" => (true, false),
        "verify" => (false, true),
        "check" => (true, true),
        _ => (false, false),
    })
}

/// The level of `BAREMETAL_TEXTURE_AT_USE_FAST`, and whether it is to be verified.
fn fast() -> (u8, bool) {
    use super::super::ab::Switch::{TextureAtUseFast, TextureAtUseRest, TextureAtUseShared};
    static LAUNCH: OnceLock<(u8, bool)> = OnceLock::new();
    match *LAUNCH.get_or_init(|| match &*baremetal_core::switches::TEXTURE_AT_USE_FAST.value() {
        "1" => (1, false),
        "2" => (2, false),
        "3" => (3, false),
        "verify" => (3, true),
        _ => (0, false),
    }) {
        (level, false) => {
            let levels = (1..).zip([TextureAtUseFast, TextureAtUseShared, TextureAtUseRest]);
            (levels.take_while(|&(n, switch)| switch.enabled(level >= n)).count() as u8, false)
        }
        verify => verify,
    }
}

/// As in [`Watch::entries`].
type Entry = (usize, usize, bool, u64);

/// A texture the looks go over.
#[derive(Clone, Copy)]
pub(super) struct Listed {
    entry: Entry,
    /// The address of the table in [`Watch::pools`].
    pools: usize,
    /// At all times what [`Watch::seen`] has ([`saw`]).
    seen: Option<Hash>,
    uploads: u64,
    /// The frame of the last one.
    written: u64,
}

fn small_linear<B: ResourceBackend>(t: &Tracked<B>) -> bool {
    let info = &t.info;
    info.layout.desc.swizzle == Swizzle::LINEAR && info.size <= SMALL
        && !info.render_target() && info.flags & UNORDERED_ACCESS == 0 && !t.kept_from_memory()
}

/// The copy `t` was filled from memory.
pub(super) fn uploaded<B: ResourceBackend>(key: usize, t: &Tracked<B>) {
    if mode() != (false, false) {
        watch(|w| list(w, presents(), key, t));
    }
}

/// Lists `t` if its memory was written again since its first upload.
fn list<B: ResourceBackend>(w: &mut Watch, now: u64, key: usize, t: &Tracked<B>) {
    if t.uploads >= 2 && small_linear(t) && !w.resting.contains_key(&key) {
        enter(w, key, (t.info.memory as usize, t.info.size, false, t.serial), t.uploads, now);
    }
}

fn enter(w: &mut Watch, key: usize, entry: Entry, uploads: u64, written: u64) {
    // The table's own, if it has one: a look marks nothing under another. A sync that is half done when a texture goes puts its
    // entry back, and the same texture placed again later has another number.
    let entry = w.entries.get(&key).copied().unwrap_or(entry);
    w.rewritten.insert(key, Listed { entry, pools: table_of(&w.pools, key), seen: w.seen.get(&key).copied(), uploads, written });
}

/// The address of the table that shows `key`'s memory, 0 before it is known.
fn table_of(pools: &FastMap<usize, Arc<PoolTable>>, key: usize) -> usize {
    pools.get(&key).map_or(0, |pools| Arc::as_ptr(pools) as usize)
}

/// `key`'s memory was read whole and holds `hash`.
pub(super) fn saw(w: &mut Watch, key: usize, hash: Hash) {
    if let Some(listed) = w.rewritten.get_mut(&key) {
        (listed.pools, listed.seen) = (table_of(&w.pools, key), Some(hash));
    }
}

/// A full list loses what was written longest ago.
fn trim(listed: &mut FastMap<usize, Listed>) {
    let mut bytes: usize = listed.values().map(|l| l.entry.1).sum();
    count(Metric::TextureAtUseListed, bytes as u64 >> 10);
    if bytes <= MOST {
        return;
    }
    let mut oldest: Vec<_> = listed.iter().map(|(&key, l)| (l.written, key, l.entry.1)).collect();
    oldest.sort_unstable();
    for (_, key, size) in oldest {
        if bytes <= MOST {
            break;
        }
        listed.remove(&key);
        bytes -= size;
        count(Metric::TextureAtUseOut, 1);
    }
}

/// The title is about to submit work.
pub(in crate::native) fn submitting() {
    if mode() == (false, false) {
        return;
    }
    let now = presents();
    let (level, verify) = fast();
    let keys = verify.then(|| keys_due(&WATCH, now));
    look(now, level);
    if let Some(keys) = keys {
        let [raced, missed] = raced_and_missed(&WATCH, &keys, || ());
        count(Metric::TextureAtUseRaced, raced);
        count(Metric::TextureAtUseMissed, missed);
    }
}

fn look(now: u64, level: u8) {
    let _time = Timer::new(Metric::TextureAtUseTime);
    let threads = if level >= 2 { THREADS } else { 1 };
    let level = if super::super::plain_reads() { level } else { 0 };
    let [compared, bytes, renewed, together, shared, gone] = compare(&WATCH, now, mode().0, threads, level);
    count(Metric::TextureAtUse, compared);
    count(Metric::TextureAtUseKib, bytes >> 10);
    count(Metric::TextureRenewed, renewed);
    count(Metric::TextureAtUseTogether, together);
    count(Metric::TextureAtUseShared, shared);
    count(Metric::TextureAtUseGone, gone);
}

/// The textures to look at in frame `now`.
fn due(w: &Watch, now: u64) -> impl Iterator<Item = (usize, Listed)> {
    let due = move |l: &Listed| w.looked != now || l.uploads >= OFTEN || l.written + LATELY >= now;
    w.rewritten.iter().filter(move |(_, l)| due(l)).map(|(&key, &l)| (key, l))
}

fn keys_due(watched: &Watched, now: u64) -> Vec<usize> {
    watch_in(watched, |w| due(w, now).map(|(key, _)| key).collect())
}

/// Gives `found` what memory holds of each of `keys`, beside its entry and what was last read of it.
fn read(watched: &Watched, keys: &[usize], mut found: impl FnMut(usize, Entry, Option<Hash>, Hash)) {
    thread_local!(static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) });
    let listed: Vec<_> = watch_in(watched, |w| keys.iter().filter_map(|&key| {
        Some((key, *w.entries.get(&key)?, w.pools.get(&key).cloned(), w.partial.contains(&key), w.seen.get(&key).copied()))
    }).collect());
    BUF.with_borrow_mut(|buf| for (key, entry, pool, partial, seen) in listed {
        found(key, entry, seen, probe_hash(pool.as_deref(), entry.0, entry.1, None, true, partial, buf));
    });
}

/// What one call of a look has learned of textures without memory.
#[derive(Default)]
struct Gone {
    /// Whether the kernel lets nobody read a page of 64 KiB, the title's unit of mapping.
    pages: FastMap<usize, bool>,
    looks: u64,
}

/// What `size` bytes at `at` that do not lie in one mapping hold, as [`read`] finds it: what the mappings they touch show, or
/// zeros where the title has no memory any more. Thousands of textures of a town have none, but they lie in few pages, and
/// the kernel is asked once for each. `None` if there is something else that only the kernel can read.
fn read_rest(pools: &PoolTable, (at, size): (usize, usize), gone: &mut Gone, buf: &mut Vec<u8>) -> Option<Hash> {
    const PAGE: usize = 64 << 10;
    static ZEROS: [u8; SMALL] = [0; SMALL];
    let mut hasher = content_hash::Hasher::new();
    if visit_plain_l1(pools, at, size, buf, |bytes| {
        hasher.update(bytes);
        ControlFlow::Continue(())
    }) {
        return Some(hasher.finalize());
    }
    let zeros = ZEROS.get(..size)?;
    let mut pages = at / PAGE..=(at + size - 1) / PAGE;
    if !pages.all(|page| *gone.pages.entry(page).or_insert_with(|| unreadable(page * PAGE, PAGE))) {
        return None;
    }
    gone.looks += 1;
    Some(content_hash::hash(zeros))
}

/// Whether none of the `len` bytes at `at` can be read.
fn unreadable(at: usize, len: usize) -> bool {
    let mut next = at;
    while let Some(region) = next_region(next).filter(|region| region.base < at + len) {
        if region.protect.0 & Protect::READ.0 != 0 {
            return false;
        }
        next = region.base + region.len;
    }
    true
}

/// As [`read`], by what the list knows and all at once, if `pools` shows the memory of the whole `piece`. The keys of
/// those that are left to [`read`]: without `gone` all that do not lie in one mapping, with it hardly any.
fn read_together(
    pools: Option<&PoolTable>, piece: &[(usize, Listed)], gone: Option<&mut Gone>,
    mut found: impl FnMut(usize, Entry, Option<Hash>, Hash),
) -> Vec<usize> {
    thread_local!(static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) });
    let mut held = [None; PIECE];
    if let Some(pools) = pools.filter(|&pools| piece.iter().all(|(_, l)| l.pools == std::ptr::from_ref(pools) as usize)) {
        let ranges = piece.iter().map(|(_, l)| (l.entry.0, l.entry.1));
        BUF.with_borrow_mut(|buf| {
            pools.read_each(ranges.clone(), buf, |i, bytes| held[i] = Some(content_hash::hash(bytes)));
            if let Some(gone) = gone {
                for (held, range) in held.iter_mut().zip(ranges).filter(|(held, _)| held.is_none()) {
                    *held = read_rest(pools, range, gone, buf);
                }
            }
        });
    }
    let mut left = Vec::new();
    for (&(key, l), held) in piece.iter().zip(held) {
        match held {
            Some(hash) => found(key, l.entry, l.seen, hash),
            None => left.push(key),
        }
    }
    left
}

/// To verify: the textures `keys` that a look has just gone over, looked at once more as today. How many have changed since,
/// and how many have changed that a look the new way would not mark: none.
///
/// What the title writes in between is no miss, and to look a second time the new way does not tell the two apart: a picture
/// that is cleared and drawn again as it was is caught half drawn by the old look, and is what it was for the new one after
/// it. So both look by turns (`between` before each new one), and missed is what the old look finds changed each time and the
/// new one never.
fn raced_and_missed(watched: &Watched, keys: &[usize], mut between: impl FnMut()) -> [u64; 2] {
    let [mut raced, mut missed] = [0; 2];
    for keys in keys.chunks(PIECE) {
        let mut left = changed(watched, keys);
        raced += left.len() as u64;
        for _ in 0..TURNS {
            if left.is_empty() {
                break;
            }
            between();
            left = changed(watched, &unmarked(watched, &left));
        }
        raced -= left.len() as u64;
        missed += left.len() as u64;
        for key in left {
            let (at, bytes, ..) = watch_in(watched, |w| w.entries.get(&key).copied()).unwrap_or_default();
            tracing::warn!("a look at the textures the CPU draws missed {key:#x}: {bytes} bytes at {at:#x}");
        }
    }
    [raced, missed]
}

/// Those of `keys` that a look as today finds changed.
fn changed(watched: &Watched, keys: &[usize]) -> Vec<usize> {
    let mut changed = Vec::new();
    read(watched, keys, |key, _, seen, hash| if seen != Some(hash) { changed.push(key) });
    changed
}

/// Those of `keys`, a piece at most, that a look the new way would not mark.
fn unmarked(watched: &Watched, keys: &[usize]) -> Vec<usize> {
    let (piece, pools) = watch_in(watched, |w| {
        let piece: Vec<_> = keys.iter().filter_map(|&key| Some((key, *w.rewritten.get(&key)?))).collect();
        let pools = piece.first().and_then(|(key, _)| w.pools.get(key).cloned());
        (piece, pools)
    });
    let mut unmarked = Vec::new();
    read_together(pools.as_deref(), &piece, Some(&mut Gone::default()), |key, entry, seen, hash| {
        if seen == Some(hash) || watch_in(watched, |w| w.entries.get(&key) != Some(&entry)) {
            unmarked.push(key);
        }
    });
    unmarked
}

/// Reads the listed textures, in the first call of frame `now` all of them and then those written lately or often.
/// To `renew` them, marks those that are not what was last read of them. How many were read, their bytes, how many were
/// marked, how many were read together ([`fast`]'s `level`), how many by other threads: up to `threads` share a long list,
/// and how many have no memory.
///
/// Unlike the scanner it does not ask whether a submission has read one meanwhile: that may have been before
/// the title was done writing, and what is read here is what the work about to be submitted has to see.
fn compare(watched: &Watched, now: u64, renew: bool, threads: usize, level: u8) -> [u64; 6] {
    let (listed, pools) = watch_in(watched, |w| {
        if w.looked != now {
            trim(&mut w.rewritten);
        }
        let listed: Vec<_> = due(w, now).collect();
        w.looked = now;
        // There is one title memory. (Tests have more.)
        let pools = if level > 0 { listed.iter().find_map(|(key, _)| w.pools.get(key).cloned()) } else { None };
        (listed, pools)
    });
    let (next, done) = (AtomicUsize::new(0), [const { AtomicU64::new(0) }; 6]);
    let look = |aside: bool| {
        let (mut mine, mut gone) = ([0; 6], Gone::default());
        while let Some(piece) = listed.chunks(PIECE).nth(next.fetch_add(1, Relaxed)) {
            let mut found = |key, entry: Entry, seen, hash| {
                mine[0] += 1;
                mine[1] += entry.1 as u64;
                mine[2] += u64::from(renew && seen != Some(hash) && watch_in(watched, |w| {
                    w.entries.get(&key) == Some(&entry) && w.saw(key, hash) != Some(hash) && w.dirty.insert(key)
                }));
            };
            let left = read_together(pools.as_deref(), piece, (level >= 3).then_some(&mut gone), &mut found);
            if !left.is_empty() {
                read(watched, &left, found);
            }
            mine[3] += (piece.len() - left.len()) as u64;
        }
        mine[4] = if aside { mine[0] } else { 0 };
        mine[5] = gone.looks;
        done.iter().zip(mine).for_each(|(sum, n)| { sum.fetch_add(n, Relaxed); });
    };
    std::thread::scope(|s| {
        for _ in 1..threads.min(listed.len() / SHARE) {
            // Without the thread, the others (this one at least) look at its share.
            let _ = std::thread::Builder::new().name("baremetal at use".into()).spawn_scoped(s, || look(true));
        }
        look(false);
    });
    done.map(AtomicU64::into_inner)
}

/// To verify.
#[derive(Default)]
struct Look {
    present: u64,
    /// What memory held of each texture that this present's submissions read.
    read: HashMap<usize, Hash>,
    /// The uploads of each texture when last looked at, and since which present they are that many.
    copied: HashMap<usize, (u64, u64)>,
}

thread_local! {
    /// To verify: the textures that the submission this thread puts together names by a heap index.
    static BY_INDEX: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// To verify and to trace: takes in textures a submission names by a heap index, where that is asked for.
pub(super) fn by_index() -> Option<impl Fn(usize)> {
    let (verify, trace, census) = (mode().1, super::empty_trace::on(), super::copy_census::on());
    (verify || trace || census).then_some(move |key| {
        if census {
            super::copy_census::named([key]);
        }
        if verify {
            BY_INDEX.with_borrow_mut(|keys| keys.push(key));
        }
        if trace {
            super::empty_trace::named(key);
        }
    })
}

#[cfg(test)]
thread_local! { static TEST_REST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// `BAREMETAL_TEXTURE_AT_REST`.
pub(super) fn rests() -> bool {
    #[cfg(test)]
    if TEST_REST.get() { return true; }
    static ON: OnceLock<bool> = OnceLock::new();
    mode().0 && super::super::ab::Switch::TextureAtRest.enabled(*ON.get_or_init(|| baremetal_core::switches::TEXTURE_AT_REST.on()))
}

impl<B: PresentBackend + super::super::host::DescriptorBackend> Title<B> {
    /// Lets the listed textures rest that no heap entry shows, an eighth of the list at each call. Those to be read now:
    /// an entry shows them again, or nothing is to rest (`on`).
    pub(super) fn let_rest(&mut self, on: bool) -> Vec<usize> {
        self.rest_active = on;
        let mut woken = self.wake_shown();
        if !on {
            woken.extend(watch(|w| {
                w.retiring.clear();
                wake(w, w.resting.keys().copied().collect())
            }));
            return woken;
        }
        let part = self.sync_serial as usize % 8;
        let mut keys: Vec<usize> = watch(|w| w.rewritten.keys().copied().filter(|key| key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 61 == part).collect());
        keys.retain(|&key| {
            is_placed_key(key) && !self.unloaded.contains(&key) && !self.is_named(key)
                && !self.grown.contains(&key) && !self.blank_share.shares(key)
                && self.textures.get(&key).is_some_and(|t| t.last.is_some() && self.evictable(key, t))
        });
        keys.iter().for_each(|&key| self.host.shown_by_none(key));
        // An entry can disappear while submitted work still reads the copy. Keep comparing
        // until that work retires. Any intervening show cancels the mark in wake().
        if !keys.is_empty() && let Some(mark) = self.host.backend.work_mark() {
            let idle = self.host.backend.work_done(mark);
            watch(|w| {
                // Many keys share a mark. Bound completion queries by distinct marks.
                let (mut through, mut busy) = (0, mark);
                keys.retain(|key| {
                    let before = w.retiring.get(key).copied().unwrap_or(mark);
                    if idle || before <= through || before < busy && self.host.backend.work_done(before) {
                        through = through.max(before);
                        w.retiring.remove(key);
                        true
                    } else {
                        busy = busy.min(before);
                        w.retiring.insert(*key, before);
                        false
                    }
                });
            });
        }
        count(Metric::TextureRested, keys.len() as u64);
        watch(|w| for key in keys {
            if let Some(listed) = w.rewritten.remove(&key) { w.resting.insert(key, listed); }
        });
        woken
    }

    /// The textures at rest that an entry shows by now, listed again: their copies may be old.
    fn wake_shown(&mut self) -> Vec<usize> {
        Self::shown_keys(&self.host, &self.copies_of, &self.shared_by_view)
    }

    fn shown_keys(
        host: &super::NativeHost<B>, copies: &FastMap<usize, (usize, super::TextureInfo)>,
        shared: &FastMap<usize, usize>,
    ) -> Vec<usize> {
        let mut keys = host.take_fresh();
        if keys.is_empty() || watch(|w| w.resting.is_empty() && w.retiring.is_empty()) {
            return Vec::new();
        }
        for i in 0..keys.len() {
            let owner = copies.get(&keys[i]).map_or(keys[i], |v| v.0);
            if owner != keys[i] { keys.push(owner); }
            if let Some(&object) = shared.get(&owner) { keys.push(object); }
        }
        watch(|w| wake(w, keys))
    }

    /// The very same mirrors the piece consumes, including a release scan or a timer pump.
    /// No new table walk, no second comparison of frequently written textures.
    pub(in crate::native) fn prepared_wakes(
        host: &super::NativeHost<B>, textures: &super::Textures<B>, budget: &super::Budget,
        copies: &FastMap<usize, (usize, super::TextureInfo)>, shared: &FastMap<usize, usize>,
    ) -> Vec<super::Job> {
        let mut keys = Self::shown_keys(host, copies, shared);
        if keys.is_empty() { return Vec::new(); }
        Self::exclude_writers(host, copies, shared, &mut keys);
        // Only loaded, private copies rest. Growth replaces the serial and releases the
        // watch. Use the normal CPU read and apply path with the already prepared views.
        Self::jobs_for(host, textures, budget, keys)
    }

    fn exclude_writers(
        host: &super::NativeHost<B>, copies: &FastMap<usize, (usize, super::TextureInfo)>,
        shared: &FastMap<usize, usize>, keys: &mut Vec<usize>,
    ) {
        for key in host.gpu_written_now() {
            let owner = copies.get(&key).map_or(key, |v| v.0);
            let owner = shared.get(&owner).copied().unwrap_or(owner);
            keys.retain(|&k| k != owner);
        }
    }

    /// An object sharing this copy could use it directly, without a heap entry.
    pub(super) fn wake_for_share(&mut self, owner: usize) {
        if !self.rest_active { return; }
        let mut keys = watch(|w| {
            w.retiring.remove(&owner);
            if w.resting.contains_key(&owner) { wake(w, vec![owner]) } else { Vec::new() }
        });
        if !keys.is_empty() {
            Self::exclude_writers(&self.host, &self.copies_of, &self.shared_by_view, &mut keys);
            if !keys.is_empty() { self.load_now(keys); }
        }
    }

    /// Reads those before the work of a submission whose sync is done, and with them what is written often and is not what
    /// the copy holds: the title draws its occluders on other threads and is not always done when it submits.
    pub(in crate::native) fn load_woken(&mut self) {
        let mut keys = self.wake_shown();
        if rests() {
            let often: Vec<usize> = watch(|w| w.rewritten.iter().filter(|(_, l)| l.uploads >= OFTEN).map(|(&key, _)| key).collect());
            keys.extend(self.not_as_memory(often));
        }
        if !keys.is_empty() {
            self.load_now(keys);
        }
    }

    /// Those of `keys` whose copy is not what memory holds.
    fn not_as_memory(&self, mut keys: Vec<usize>) -> Vec<usize> {
        let (pools, mut buf) = (self.host.memory(), Vec::new());
        keys.retain(|key| self.textures.get(key).is_some_and(|t| {
            t.last.is_some() && t.last != Some(probe_hash(Some(&pools), t.info.memory as usize, t.info.size, None, true, t.partial, &mut buf))
        }));
        keys
    }

    /// Keep the original post-submit drain only when rest is off. With rest on the pump
    /// drains before encoding. Leave any later shows queued for the next piece, even on a timer.
    pub(in crate::native) fn woken_late(&mut self) {
        if self.rest_active { return; }
        let keys = self.wake_shown();
        let old = self.not_as_memory(keys);
        count(Metric::TextureWokenLate, old.len() as u64);
        watch(|w| w.dirty.extend(old));
    }
}

/// Lists those of `keys` again that are at rest.
fn wake(w: &mut Watch, mut keys: Vec<usize>) -> Vec<usize> {
    keys.retain(|key| {
        if !w.retiring.is_empty() { w.retiring.remove(key); }
        w.resting.remove(key).map(|l| enter(w, *key, l.entry, l.uploads, l.written)).is_some()
    });
    count(Metric::TextureWoken, keys.len() as u64);
    keys
}

impl Title<Metal> {
    /// To verify: the submission of `lists` has its textures and is about to get its work.
    pub(in crate::native) fn log_old_copies(&self, lists: &Lists) {
        static LOOK: Mutex<Option<Look>> = Mutex::new(None);
        if !mode().1 {
            return;
        }
        let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
        let look = look.get_or_insert_default();
        let (pools, present, mut buf) = (self.host.memory(), presents(), Vec::new());
        let mut now = |t: &Tracked<Metal>| probe_hash(Some(&pools), t.info.memory as usize, t.info.size, None, true, t.partial, &mut buf);
        let name = |key: usize, t: &Tracked<Metal>| {
            let (i, listed) = (&t.info, watch(|w| w.rewritten.contains_key(&key)));
            let levels = i.layout.mips.len();
            format!("{:#x} f{} {}x{}, levels {levels}, bytes {}, listed {listed}", i.memory as usize, i.format, i.width, i.height, i.size)
        };
        if std::mem::replace(&mut look.present, present) != present {
            for (key, hash) in look.read.drain() {
                if let Some(t) = self.textures.get(&key).filter(|t| now(t) != hash) {
                    count(Metric::TextureWrittenLate, 1);
                    tracing::info!(present, "texture written after the submission that reads it: {}", name(key, t));
                }
            }
        }
        let mut readers = super::super::list_local::placed_readers(self, lists);
        for key in BY_INDEX.take() {
            readers.entry(key).or_default().insert("a heap index".into());
        }
        let mut named = 0;
        for (key, programs) in readers {
            let key = self.owner_of(key);
            let Some(t) = self.textures.get(&key).filter(|t| t.last.is_some() && small_linear(t)) else { continue };
            let copied = look.copied.entry(key).or_insert((t.uploads, present));
            if copied.0 != t.uploads {
                *copied = (t.uploads, present);
            }
            let hash = now(t);
            named += t.info.size as u64;
            let first = look.read.insert(key, hash).is_none();
            if t.last != Some(hash) {
                count(Metric::TextureOldRead, 1);
                if first {
                    let (age, hot) = (present - copied.1, t.hot_until != 0);
                    // Whether the look at the submission found the copy current: then the title has written since.
                    let looked = watch(|w| w.seen.get(&key).copied()) == t.last;
                    tracing::info!(present, age, hot, looked, uploads = t.uploads, ?programs, "old texture copy read: {}", name(key, t));
                }
            }
        }
        count(Metric::TextureAtUseNamed, named >> 10);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::memory::{PoolInfo, PoolObserver};
    use super::super::{TextureInfo, placed_key, scan_round};
    use super::*;
    use crate::native::host::mirror_tests::CoveredCopies;
    use baremetal_formats::texture::{Desc, Dimension, Layout};

    impl CoveredCopies {
        /// A hidden placed texture with two uploads, then a third picture drawn while it rests.
        pub(in crate::native) fn resting_picture(&mut self) -> (usize, [u32; 8]) {
            TEST_REST.set(true);
            let key = self.place(0, 32);
            self.title.sync_dirty();
            self.memory[5] = 1;
            watch(|w| w.dirty.insert(key));
            self.title.sync_dirty();
            assert_eq!(self.title.uploads_of(key), 2);
            self.title.textures.get_mut(&key).unwrap().hot_until = 0;
            watch(|w| list(w, 0, key, &self.title.textures[&key]));
            for _ in 0..8 {
                self.title.sync_serial += 1;
                self.title.let_rest(true);
            }
            assert!(watch(|w| w.resting.contains_key(&key)));
            // The linear rows have a padded pitch.
            self.memory[..self.title.textures[&key].info.size / 4].fill(0);
            let address = self.memory.as_ptr() as u64;
            let mut words = [0; 16];
            (words[0], words[1], words[5]) = (28, 4, 1);
            (words[10], words[11]) = (address as u32, (address >> 32) as u32);
            let mut record = [0u32; 8];
            crate::descriptor::record(record.as_mut_ptr() as u64, crate::descriptor::View::Placed(false, [32; 14], words));
            self.title.host.backend.uploads.borrow_mut().clear();
            (key, record)
        }

        pub(in crate::native) fn check_picture(&self, key: usize) {
            let backend = &self.title.host.backend;
            assert_eq!(backend.uploads_at_submit.get(), 1, "upload before submission");
            assert!(backend.uploads.borrow()[0].3, "the new picture is all zero");
            assert_eq!(self.title.uploads_of(key), 3);
            TEST_REST.set(false);
        }
    }

    #[test]
    fn a_bounded_table_first_shows_a_resting_picture_during_execution() {
        use crate::native::list::{Binding, ComputePso, NativeList};
        use std::rc::Rc;
        for (locked, slots) in [(false, true), (true, false), (true, true), (false, false)] {
            let mut f = CoveredCopies::new();
            f.slot_runs(slots);
            let (key, record) = f.resting_picture();
            let mut slot = [0u32; 8];
            let t = &mut f.title;
            let heap = t.host.heap(baremetal_backend::resources::HeapKind::Resource, slot.as_mut_ptr() as u64, 1).unwrap();
            let binding = Binding { table_entries: vec![(0, 1)], ..Binding::default() };
            let mut list = NativeList::default();
            list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(binding) }));
            list.set_compute_root_table(0, &heap, 0);
            list.dispatch(1, 1, 1).unwrap();
            slot.copy_from_slice(&record);
            if !locked {
                t.keep_heap_draw_sources(std::iter::once(&list));
                t.sync_dirty();
            }
            t.load_woken();
            assert!(!heap.shows_texture(key));
            assert!(watch(|w| w.resting.contains_key(&key)));
            if locked {
                t.submit(1, vec![(list, vec![])]);
            } else {
                t.submit_synced(1, vec![(list, vec![])]);
            }
            t.woken_late();
            assert!(heap.shows_texture(key));
            assert_eq!(f.used_slot_runs(), slots);
            f.check_picture(key);
        }
    }

    #[test]
    fn a_hidden_copy_only_rests_after_its_last_possible_reader() {
        let mut f = CoveredCopies::new();
        let (key, _) = f.resting_picture();
        let other = f.place(0x4000, 32);
        f.title.let_rest(false);
        let turn = |f: &mut CoveredCopies, mark, done| {
            f.title.host.backend.work.set(Some((mark, done)));
            for _ in 0..8 {
                f.title.sync_serial += 1;
                f.title.let_rest(true);
            }
            watch(|w| w.resting.contains_key(&key))
        };
        assert!(!turn(&mut f, 10, 4));
        f.show(key);
        f.show(other);
        assert!(!turn(&mut f, 12, 10), "a new reader invalidates the first mark");
        assert!(turn(&mut f, 15, 12), "later unrelated work need not finish");
        TEST_REST.set(false);
    }

    #[test]
    fn a_new_resource_can_read_a_resting_owner_without_a_table() {
        let mut f = CoveredCopies::new();
        let (key, _) = f.resting_picture();
        let object = 0x1000;
        f.title.texture_created(object, f.title.textures[&key].info.clone());
        assert!(f.title.realize(object));
        assert_eq!(f.title.owner_of(object), key);
        assert!(f.title.host.backend.uploads.borrow()[0].3);
        assert_eq!(f.title.uploads_of(object), 3);
        assert!(!watch(|w| w.resting.contains_key(&key)));
        f.title.texture_released(object);
        TEST_REST.set(false);
    }

    #[test]
    fn a_gpu_write_before_the_wake_keeps_its_copy() {
        let mut f = CoveredCopies::new();
        let (key, _) = f.resting_picture();
        f.title.load_woken();
        f.title.host.note_written_key_for_test(key);
        let heap = f.show(key);
        f.title.submit_synced(1, vec![(CoveredCopies::list(&heap), vec![])]);
        assert!(f.title.host.backend.uploads.borrow().is_empty());
        assert_eq!(f.title.uploads_of(key), 2);
        TEST_REST.set(false);
    }

    /// The title's CPU draws its occluders into three pictures in turns. In a still view they go cold. After a cut
    /// the work of the next frames reads the last view's without the comparison, and its own with it.
    #[test]
    fn three_pictures_drawn_in_turns_are_new_after_a_cut() {
        [0, 3].into_iter().for_each(three_pictures);
    }

    fn three_pictures(level: u8) {
        let compare = |now, renew, threads| super::compare(&WATCH, now, renew, threads, level);
        const WORDS: usize = SMALL / 4;
        let mut memory = vec![7u32; 3 * WORDS];
        let mut f = CoveredCopies::new();
        watch(|w| w.rewritten.clear()); // other tests fill it when the switch is on
        let pool = PoolInfo { id: 2, base: memory.as_ptr() as usize, len: 3 * SMALL, memory_entry: None };
        f.title.host.memory.mapped(pool.base, pool.len, &pool, 0);
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 128, height: 72, depth: 1, mips: 7,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        let size = layout.size as usize;
        assert!(size <= SMALL);
        let keys = [0, 1, 2].map(|i| {
            let at = (pool.base + i * SMALL) as u64;
            let key = placed_key(at, &[128; 14]);
            let info = TextureInfo {
                dimension: Dimension::Tex2d, format: 41, width: 128, height: 72, depth_or_layers: 1, flags: 0,
                layout: layout.clone(), memory: at as *const u8, size,
            };
            f.title.placed_view(at, key, 2, info, 0, true);
            key
        });
        // One word, between the samples by which a hot texture is probed.
        let mut draw = |i: usize, depth: u32| {
            memory[i * WORDS + 128 * 50] = depth;
            content_hash::hash(&memory[i * WORDS..][..size / 4].iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>())
        };
        let listed = |key| watch(|w| w.rewritten.contains_key(&key));

        f.title.sync_dirty();
        for n in 0..9 {
            let i = n % 3;
            watch(|w| list(w, 0, keys[i], &f.title.textures[&keys[i]]));
            assert_eq!(listed(keys[i]), n >= 3, "from the first time it was written again");
            let drawn = draw(i, n as u32);
            watch(|w| w.dirty.insert(keys[i]));
            f.title.sync_dirty();
            assert_eq!(f.title.textures[&keys[i]].last, Some(drawn));
        }

        f.title.hot_keys.clear();
        for key in keys {
            f.title.textures.get_mut(&key).unwrap().hot_until = 0;
        }
        // The scanner does not get to them: in the world it takes seconds.
        let entries = watch(|w| {
            w.dirty.clear();
            keys.map(|k| w.entries.remove(&k).unwrap())
        });
        for i in 0..3 {
            let drawn = draw(i, 100);
            f.title.sync_dirty();
            assert_ne!(f.title.textures[&keys[i]].last, Some(drawn), "frame {i} reads the last view's");
        }
        for i in 0..3 {
            let drawn = draw(i, 200);
            watch(|w| w.entries.insert(keys[i], entries[i]));
            // By its list a look reads also what has lost its entry here, unless the scanner of the process has begun
            // a round since and dropped the tables of those.
            let [looked, bytes, marked, ..] = compare(1, false, 1);
            assert!(looked == i as u64 + 1 || level > 0 && looked == 3, "{looked} in frame {i}");
            assert_eq!([bytes, marked], [looked * size as u64, 0], "to look only");
            compare(1, true, 1);
            f.title.sync_dirty();
            assert_eq!(f.title.textures[&keys[i]].last, Some(drawn), "frame {i} reads its own");
        }

        // Two submissions of one frame, the picture drawn again in between.
        for depth in [400, 401] {
            let drawn = draw(0, depth);
            compare(1, true, THREADS);
            f.title.sync_dirty();
            assert_eq!(f.title.textures[&keys[0]].last, Some(drawn), "each reads its own");
        }

        // At rest a frame's first call looks at them, and every call at one written again.
        for key in keys {
            watch(|w| list(w, 0, key, &f.title.textures[&key])); // with the switch on, an upload listed it at a frame of its own
        }
        let rest = LATELY + 1;
        let looks = |now| [(); 2].map(|()| compare(now, false, 1)[0]);
        assert_eq!([looks(rest - 1), looks(rest)], [[3, 3], [3, 0]]);
        watch(|w| list(w, rest, keys[0], &f.title.textures[&keys[0]]));
        assert_eq!(looks(rest + 1), [3, 1]);

        // On a road the list is full of what was written far more often. The second write of what has just come near is seen
        // all the same, and what was written longest ago makes room.
        let other = |n: usize| usize::MAX - n;
        watch(|w| {
            w.rewritten.clear();
            (0..MOST / SMALL).for_each(|n| enter(w, other(n), (0, SMALL, false, 0), u64::MAX, n as u64));
        });
        let now = (MOST / SMALL) as u64;
        f.title.textures.get_mut(&keys[1]).unwrap().uploads = 2;
        watch(|w| list(w, now, keys[1], &f.title.textures[&keys[1]]));
        let drawn = draw(1, 300);
        // The scanner of the process may have seen it first.
        assert_eq!(compare(now + 1, true, 1)[..2], [1, size as u64]);
        f.title.sync_dirty();
        assert_eq!(f.title.textures[&keys[1]].last, Some(drawn));
        assert_eq!([other(0), other(1), keys[1]].map(listed), [false, true, true]);

        watch(|w| w.released(keys[1]));
        assert!(!listed(keys[1]));
        watch(|w| w.rewritten.clear());
    }

    /// A texture that no entry shows any more is not looked at, whatever the title writes there. Once an entry shows it again,
    /// it is what memory holds before the work of that submission.
    #[test]
    fn what_no_entry_shows_rests_until_one_does() {
        let mut f = CoveredCopies::new();
        let [a, b] = [0, 0x4000].map(|at| f.place(at, 32));
        f.title.sync_dirty();
        let write = |f: &mut CoveredCopies, word| {
            f.memory[5] = word;
            content_hash::hash(&f.memory[..f.title.textures[&a].info.size / 4].iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>())
        };
        let rest = |f: &mut CoveredCopies| {
            for _ in 0..8 {
                f.title.sync_serial += 1;
                assert_eq!(f.title.let_rest(true), []);
            }
            watch(|w| [w.rewritten.contains_key(&a), w.resting.contains_key(&a)])
        };
        let last = |f: &CoveredCopies| f.title.textures[&a].last;
        f.show(a);
        let first = write(&mut f, 1);
        watch(|w| w.dirty.insert(a));
        f.title.sync_dirty();
        assert_eq!(last(&f), Some(first));
        watch(|w| list(w, 0, a, &f.title.textures[&a]));
        assert_eq!(rest(&mut f), [true, false], "an entry shows it");

        f.show(b);
        assert_eq!(rest(&mut f), [false, true], "the entry shows another");
        let second = write(&mut f, 2);
        watch(|w| list(w, 0, a, &f.title.textures[&a]));
        f.title.load_woken();
        assert_eq!((last(&f), rest(&mut f)), (Some(first), [false, true]));
        assert_eq!(f.title.not_as_memory(vec![a, b]), [a]);

        f.show(a);
        f.title.load_woken();
        assert_eq!((last(&f), rest(&mut f)), (Some(second), [true, false]));
        assert_eq!(f.title.not_as_memory(vec![a, b]), []);

        f.show(b);
        assert_eq!(rest(&mut f), [false, true]);
        assert_eq!(f.title.let_rest(false), [a], "without the switch none rests");
        assert_eq!(rest(&mut f), [false, true]);
        watch(|w| w.released(a));
        assert!(watch(|w| !w.resting.contains_key(&a)));
    }

    /// Textures whose memory the title has taken back stay listed, thousands in a town, and some lie over the border of two
    /// mappings. The third level reads those with the others, and finds what the old way does.
    #[test]
    fn what_has_no_memory_or_lies_over_a_border_goes_along() {
        use baremetal_platform::mem;
        const PAGE: usize = 1 << 16;
        const SIZE: usize = 256;
        // SAFETY: nobody else has this memory, and nobody may read it.
        let held = unsafe { mem::reserve(None, 5 * PAGE) }.unwrap();
        let va = (held as usize).next_multiple_of(PAGE);
        let mut backing: Vec<u8> = (0..3 * PAGE).map(|i| (i * 31 ^ i >> 8) as u8).collect();
        let own = vec![5u8; SIZE];
        let pool = PoolInfo { id: 2, base: backing.as_ptr() as usize, len: backing.len(), memory_entry: None };
        let border = |page: usize| va + page * PAGE - 100;
        // In one mapping, over two, into the hole behind them, in it, from one of its pages into the next, and not in a pool.
        let places = [va + 8, border(1), border(2), va + 2 * PAGE, border(3), own.as_ptr() as usize];
        for (level, together, gone) in [(0, 0, 0), (2, 1, 0), (3, 5, 2)] {
            let table = Arc::new(PoolTable::default());
            table.pool_created(&pool);
            table.mapped(va, PAGE, &pool, 2 * PAGE);
            table.mapped(va + PAGE, PAGE, &pool, 0);
            let watched = Watched::new(None);
            watch_in(&watched, |w| for (key, at) in places.into_iter().enumerate() {
                w.entries.insert(key, (at, SIZE, false, 1));
                w.pools.insert(key, table.clone());
                enter(w, key, (at, SIZE, false, 1), OFTEN, 0);
            });
            let look = || {
                let [looked, .., with_others, _, without] = compare(&watched, 1, true, 1, level);
                assert_eq!([looked, with_others, without], [6, together, gone], "level {level}");
                let mut marked: Vec<_> = watch_in(&watched, |w| w.dirty.drain().collect());
                marked.sort_unstable();
                marked
            };
            assert_eq!(look(), [0, 1, 2, 3, 4, 5]);
            let part = |from: usize, len| &backing[from..from + len];
            let holds = [
                part(2 * PAGE + 8, SIZE).to_vec(), [part(3 * PAGE - 100, 100), part(0, SIZE - 100)].concat(),
                [part(PAGE - 100, 100), &[0; SIZE - 100]].concat(), vec![0; SIZE], vec![0; SIZE], own.clone(),
            ];
            assert_eq!((0..6).map(|key| watch_in(&watched, |w| w.seen[&key])).collect::<Vec<_>>(), holds.map(|bytes| content_hash::hash(&bytes)));
            assert_eq!(look(), []);
            backing[10] ^= 1;
            assert_eq!(look(), [1]);
        }
        // SAFETY: as reserved above.
        unsafe { mem::release(held, 5 * PAGE) }.unwrap();
    }

    /// Threads that share a long list read each texture once and mark what was written again, one at a time or in pieces.
    #[test]
    fn a_long_list_is_shared() {
        [0, 3].into_iter().for_each(long_list);
    }

    fn long_list(level: u8) {
        const COUNT: usize = 3 * SHARE + 7;
        const WORDS: usize = 16;
        let mut memory = vec![7u32; COUNT * WORDS];
        let size = WORDS * 4;
        let pool = PoolInfo { id: 2, base: memory.as_ptr() as usize, len: COUNT * size, memory_entry: None };
        let table = Arc::new(PoolTable::default());
        table.pool_created(&pool);
        table.mapped(pool.base, pool.len, &pool, 0);
        let watched = Watched::new(None);
        watch_in(&watched, |w| for i in 0..COUNT {
            let entry = (pool.base + i * size, size, false, 1);
            w.entries.insert(i, entry);
            w.pools.insert(i, table.clone());
            w.seen.insert(i, content_hash::hash(&[7, 0, 0, 0].repeat(WORDS)));
            // Every other one was placed again after a sync, half done when the one before it went, had put that one's entry back.
            enter(w, i, (entry.0, size, false, 1 + i as u64 % 2), 2, 0);
        });
        let marked = || {
            let mut marked: Vec<_> = watch_in(&watched, |w| w.dirty.drain().collect());
            marked.sort_unstable();
            marked
        };
        let written: Vec<_> = (0..COUNT).step_by(101).collect();
        written.iter().for_each(|i| memory[i * WORDS] = 8);
        let all = [COUNT, COUNT * size].map(|n| n as u64);
        let read = compare(&watched, 1, true, THREADS, level);
        assert_eq!(read[..4], [all[0], all[1], written.len() as u64, if level > 0 { all[0] } else { 0 }]);
        assert!(read[4] < all[0], "this thread works along");
        assert_eq!(marked(), written);
        assert_eq!(compare(&watched, 2, true, THREADS, level)[..3], [all[0], all[1], 0]);

        // The scanner reads what was written next, and then the title writes back what the last look read.
        memory[0] = 9;
        scan_round(&watched, &mut [0; 256], false);
        assert_eq!(marked(), [0]);
        memory[0] = 8;
        let keys = keys_due(&watched, 3);
        assert_eq!(compare(&watched, 3, true, 1, level)[2], 1);
        assert_eq!((marked(), raced_and_missed(&watched, &keys, || ())), (vec![0], [0, 0]));

        // Written after the look: the next one finds it.
        memory[0] = 9;
        assert_eq!(raced_and_missed(&watched, &keys, || ()), [1, 0]);
        // Cleared after the look, and drawn again as it was before the new way looks once more: no miss either.
        assert_eq!(raced_and_missed(&watched, &keys, || memory[0] = 8), [1, 0]);
        // A look marks nothing that the table has under another entry, and by a list that did not follow it finds nothing.
        memory[0] = 9;
        let serial = |n| watch_in(&watched, |w| w.entries.get_mut(&0).unwrap().3 = n);
        serial(3);
        assert_eq!(raced_and_missed(&watched, &keys, || ()), [0, 1]);
        serial(1);
        assert_eq!(raced_and_missed(&watched, &keys, || ()), [1, 0]);
        watch_in(&watched, |w| w.rewritten.get_mut(&0).unwrap().seen = Some(content_hash::hash(&memory[..WORDS].iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>())));
        assert_eq!(raced_and_missed(&watched, &keys, || ()), [0, 1]);
    }

    /// What the looks of one picture cost in a town by car: the first at 26,000 textures of 1.3 KiB on average among 130,000
    /// watched ones, in 1 GiB of memory that scattered 64 KiB mappings show, seven more at 3,500 of them, and nothing of it in the caches.
    /// One in 20 lies over two mappings, and 5,600 that only the first looks at are in 250 pages without memory.
    #[test]
    #[ignore = "a timing, run by hand"]
    fn times_the_looks_of_a_picture() {
        const PAGE: usize = 1 << 16;
        const PAGES: usize = 1 << 14;
        const VA: usize = 0x70_0000_0000;
        let backing = vec![1u8; PAGE * PAGES];
        let mut random = 1u64;
        let mut next = |n: usize| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            (random % n as u64) as usize
        };
        let pool = PoolInfo { id: 2, base: backing.as_ptr() as usize, len: backing.len(), memory_entry: None };
        let table = Arc::new(PoolTable::default());
        table.pool_created(&pool);
        // 7,919 is odd: each page has a place of its own.
        (0..PAGES).for_each(|i| table.mapped(VA + i * PAGE, PAGE, &pool, i * 7919 % PAGES * PAGE));
        let watched = Watched::new(None);
        watch_in(&watched, |w| for i in 0..130_000 {
            let size = [256, 512, 512, 1024, 1024, 2048, 4096][next(7)];
            let (page, within) = (next(PAGES), next((PAGE - size) / 256) * 256);
            let (at, holds) = match i % 20 {
                0 => (VA + page.max(1) * PAGE - size / 2, 1),
                1..=5 if i >= 3_500 => (VA + (PAGES + page % 250) * PAGE + within, 0),
                _ => (VA + page * PAGE + within, 1),
            };
            let (key, entry) = (placed_key(at as u64, &[i; 14]), (at, size, false, 1));
            w.entries.insert(key, entry);
            w.pools.insert(key, table.clone());
            w.seen.insert(key, content_hash::hash(&vec![holds; size]));
            if i < 26_000 {
                enter(w, key, entry, if i < 3_500 { OFTEN } else { 2 }, 0);
            }
        });
        let mut cold = vec![0u64; 16 << 20];
        let (mut now, mut took, mut left) = (LATELY, [const { Vec::new() }; 4], [0; 4]);
        for _ in 0..15 {
            for (level, took) in took.iter_mut().enumerate() {
                now += 1;
                took.push([(); 8].map(|()| {
                    cold.iter_mut().for_each(|w| *w += 1);
                    let start = std::time::Instant::now();
                    let looked = compare(&watched, now, true, if level >= 2 { THREADS } else { 1 }, level as u8);
                    let took = start.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(looked[2], 0);
                    left[level] += looked[0] - looked[3];
                    took
                }));
            }
        }
        for (level, took) in took.iter_mut().enumerate() {
            took.sort_by(|a, b| a.iter().sum::<f64>().total_cmp(&b.iter().sum()));
            let picture = took[took.len() / 2];
            println!(
                "level {level}: {:.2} ms a picture, {:.2} of them the first look; {} looks one by one",
                picture.iter().sum::<f64>(), picture[0], left[level] / 15,
            );
        }
    }
}

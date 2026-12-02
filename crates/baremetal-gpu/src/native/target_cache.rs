//! `BAREMETAL_TARGETS_UNLOCKED` (#745): `OMSetRenderTargets` binds a target set resolved before
//! without the title lock.
//!
//! The locked path resolves a call's RTV/DSV records to host textures and formats under `TITLE`.
//! It stores the result here, keyed by the records' bytes, with a stamp of each named resource.
//! A later call with the same records whose resources have not changed since takes the set from
//! here under the list's own lock only; the list's own target state follows at its next `TITLE`
//! take ([`super::list_local::apply_pending_targets`]). `=verify` resolves every call under the
//! lock as before and warns when the cached set would have differed.
//!
//! Resources are stamped through a fixed table of counters indexed by a hash of the resource key,
//! bumped by every [`super::host::NativeHost`] resource change. Two keys sharing a counter only
//! cost a miss, never a stale hit.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use baremetal_metal::frame_time::{self, Metric};
use baremetal_metal::metal::Metal;

use super::glue::{MetalList, MetalTitle};
use super::list::Targets;
use super::list_local::TitleOwned;
use super::title::TargetFormats;
use crate::descriptor::RtvRecord;

/// How `OMSetRenderTargets` uses the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    /// `1`: a valid cached set is bound without `TITLE`.
    On,
    /// `verify`: every call takes the locked path, which checks the cached set against its own.
    Verify,
}

impl Mode {
    fn parse(value: Option<&str>) -> Self {
        match value {
            Some("1") => Mode::On,
            Some("verify") => Mode::Verify,
            _ => Mode::Off,
        }
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| Mode::parse(baremetal_core::switches::TARGETS_UNLOCKED.var().ok().as_deref()))
}

const STAMPS: usize = 4096;

static STAMP: [AtomicU64; STAMPS] = [const { AtomicU64::new(0) }; STAMPS];

fn stamp_slot(key: usize) -> &'static AtomicU64 {
    // Fibonacci hashing: resource keys are object addresses, aligned and clustered.
    let h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - STAMPS.trailing_zeros());
    &STAMP[h as usize]
}

/// Resource `key` changed (made, replaced, released): sets cached over it are stale.
pub(crate) fn resource_changed(key: usize) {
    stamp_slot(key).fetch_add(1, Ordering::Release);
}

fn stamp(key: usize) -> u64 {
    stamp_slot(key).load(Ordering::Acquire)
}

/// A target set resolved under `TITLE`.
pub(super) struct Entry {
    pub(super) formats: TargetFormats,
    /// The title resources the views name (colour, then depth), as the list's `target_keys`.
    pub(super) keys: Vec<usize>,
    stamps: Vec<u64>,
    pub(super) targets: Arc<TitleOwned<Targets<Metal>>>,
}

static CACHE: LazyLock<RwLock<HashMap<Vec<u8>, Arc<Entry>>>> = LazyLock::new(Default::default);

/// Entries kept before the cache starts over (title render-target sets number in the hundreds).
const MAX_ENTRIES: usize = 4096;

const RECORD: usize = size_of::<RtvRecord>();
// `RtvRecord` is `repr(C)` without padding (u32, u32, pointer, [u32; 6]), so its bytes are all
// initialised.
const _: () = assert!(RECORD == 40);

fn record_bytes(r: &RtvRecord) -> &[u8] {
    // SAFETY: a `repr(C)` `Copy` record of initialised fields without padding (checked above).
    unsafe { std::slice::from_raw_parts((r as *const RtvRecord).cast::<u8>(), RECORD) }
}

/// The cache key of an `OMSetRenderTargets` call: its records' bytes and the depth rule in force.
pub(super) fn key(color: &[Option<RtvRecord>], depth: Option<RtvRecord>, subresources: bool) -> Vec<u8> {
    let mut k = Vec::with_capacity(2 + (RECORD + 1) * (color.len() + 1));
    k.push(u8::from(subresources));
    k.push(color.len().min(255) as u8);
    for r in color.iter().chain([&depth]) {
        k.push(u8::from(r.is_some()));
        if let Some(r) = r {
            k.extend_from_slice(record_bytes(r));
        }
    }
    k
}

/// The cached set for `key`, if every resource it names is unchanged since it was resolved.
/// Counts a hit or a miss.
pub(super) fn lookup(key: &[u8]) -> Option<Arc<Entry>> {
    let found = CACHE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .cloned()
        .filter(|e| e.keys.iter().zip(&e.stamps).all(|(&k, &s)| stamp(k) == s));
    frame_time::count(if found.is_some() { Metric::TargetsCached } else { Metric::TargetsLocked }, 1);
    found
}

/// Under `TITLE`, after the locked path resolved list `l`'s targets for the call `key`: keeps them
/// for the next call with the same records. In `=verify` mode, first compares them with the set
/// the cache holds (counted as a hit or miss, as `=1` would have; warns on a difference).
pub(super) fn store(t: &MetalTitle, l: &MetalList, key: Vec<u8>, stamps: Vec<u64>) {
    if mode() == Mode::Verify
        && let Some(old) = lookup(&key)
    {
        let cur = l.list.current_targets();
        if !same(t, &old, &l.targets, &l.target_keys, cur) {
            frame_time::count(Metric::TargetsVerifyDiffs, 1);
            super::glue::warn_once("BAREMETAL_TARGETS_UNLOCKED=verify: a cached render-target set differs from the locked path's");
        }
    }
    let entry = Entry {
        formats: l.targets.clone(),
        keys: l.target_keys.clone(),
        stamps,
        targets: TitleOwned::new(t, Rc::new(l.list.clone_targets()), super::list_local::retire_targets),
    };
    let mut g = CACHE.write().unwrap_or_else(|e| e.into_inner());
    if g.len() >= MAX_ENTRIES {
        g.clear();
    }
    g.insert(key, Arc::new(entry));
}

/// The stamps of `keys` now, taken before the locked path resolves them (so a change while it
/// runs leaves the stored set stale, not wrongly current).
pub(super) fn stamps(keys: &[usize]) -> Vec<u64> {
    keys.iter().map(|&k| stamp(k)).collect()
}

fn same(t: &MetalTitle, e: &Entry, formats: &TargetFormats, keys: &[usize], cur: &Targets<Metal>) -> bool {
    e.formats == *formats && e.keys == keys && e.targets.get(t).same(cur)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_takes_one_and_verify_only() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("")), Mode::Off);
        assert_eq!(Mode::parse(Some("yes")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("verify")), Mode::Verify);
    }

    #[test]
    fn a_resource_change_moves_its_stamp() {
        let key = 0x7f00_1234_5000;
        let before = stamps(&[key]);
        assert_eq!(stamps(&[key]), before, "nothing changed");
        resource_changed(key);
        assert_ne!(stamps(&[key]), before, "the change is seen");
    }

    #[test]
    fn keys_differ_by_record_count_and_depth() {
        let none: Vec<Option<RtvRecord>> = vec![None];
        let two: Vec<Option<RtvRecord>> = vec![None, None];
        assert_ne!(key(&none, None, false), key(&two, None, false));
        assert_ne!(key(&none, None, false), key(&none, None, true), "the depth rule is part of the key");
        assert_eq!(key(&none, None, false), key(&none, None, false));
    }

    #[test]
    fn stamp_slots_stay_in_the_table() {
        for key in [0usize, 1, 0x1000, usize::MAX, 0xdead_beef_0000] {
            let slot = stamp_slot(key) as *const AtomicU64 as usize;
            let base = STAMP.as_ptr() as usize;
            assert!(slot >= base && slot < base + STAMPS * size_of::<AtomicU64>());
        }
    }
}

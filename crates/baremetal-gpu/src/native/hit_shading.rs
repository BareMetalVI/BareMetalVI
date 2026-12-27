//! `BAREMETAL_HIT_SKIP`: the dispatches that shade what the title's rays hit are left out while no
//! ray can hit anything. The idea and the programs' name are ported from WinMac (sahib453/WinMac,
//! GPL-3.0-or-later), `crates/winmac-gpu/src/ray_skip.rs`; when it may run, the look at the record
//! and `verify` are this host's.
//!
//! The title sorts the hits of its rays into one indirect record a program and dispatches every
//! program, 786 of them in a frame outdoors. With the ray structure builder off
//! (`BAREMETAL_BVH_BUILDER`) every ray misses (`Options::bvh_no_hit`), so each record asks for no
//! groups, and each was still prepared, checked and encoded. They are left out as the title records
//! them, before anything of theirs is in the list: barriers, state and value writes around them stay.
//!
//! `1` leaves them out. `verify` runs them, has the GPU copy each record right before its dispatch
//! ([`super::rec_trace`]) and counts the records that asked for groups. A program that asked once is
//! never left out again.
//!
//! `all` is only for measuring, with `BAREMETAL_AB_SCHEDULE=HIT_SKIP=1;10s`: it leaves them out with
//! rays on as well, so the picture lacks the light of every hit. The GPU time between its phases is
//! what the shading costs; pass timing by program makes each dispatch wait for the one before.

use super::command_verify::PrepMode;
use super::{ab, glue, rec_trace};
use crate::object::This;
use crate::pipeline::Shader;
use baremetal_metal::frame_time::{Metric, count};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// A name the title gave its programs: its length and the start of its BLAKE3, as none of the title's strings may
/// stand here (docs/asset-policy.md).
pub(super) type Name<'a> = (usize, &'a str);

/// The entry point these programs share.
pub(super) const ENTRY: Name = (20, "c0bdda9d3953ed26");

/// Set once a ray structure was built: a ray may hit something from then on.
static BUILT: AtomicBool = AtomicBool::new(false);

/// The programs that asked for groups once, by hash.
static ASKED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Whether compute container `bytes` holds one of these programs. One without a name is not taken
/// for one, and runs.
pub(crate) fn shades_hits(bytes: &[u8]) -> bool {
    use baremetal_shader::{Container, FourCC};
    let Ok(container) = Container::parse(bytes) else { return false };
    container.part(FourCC::PSV0).is_some_and(|part| named(part.data, ENTRY))
}

/// Whether `bytes`, a container or a part of one, hold a program of this name or one that begins with it: a 0 byte
/// stands before each. A test has none of the title's names, so there the hash itself counts as one.
pub(super) fn named(bytes: &[u8], (len, hash): Name) -> bool {
    bytes.split(|b| *b == 0).any(|text| {
        text.get(..len).is_some_and(|name| blake3::hash(name).to_hex()[..16] == *hash)
            || cfg!(test) && text.ends_with(hash.as_bytes())
    })
}

fn mode() -> PrepMode {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    static MODE: OnceLock<PrepMode> = OnceLock::new();
    *MODE.get_or_init(|| PrepMode::read(&baremetal_core::switches::HIT_SKIP))
}

/// `all`, set at launch: whatever the records hold.
fn all() -> bool {
    #[cfg(test)]
    if TEST_ALL.get() {
        return true;
    }
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| baremetal_core::switches::HIT_SKIP.value() == "all")
}

/// `verify`, set at launch.
pub(super) fn verifying() -> bool {
    mode() == PrepMode::Verify
}

/// The title builds a ray structure: nothing is left out from now on. Any other way to build one
/// (Metal's own structures) has to say so here too.
pub(super) fn structure_built() {
    BUILT.store(true, Relaxed);
}

/// The hit-shading program bound on list `this`, if one is.
fn bound(this: This) -> Option<Arc<Shader>> {
    crate::pipeline::hit_shading(glue::with_plain_list_inner(this, |l| l.pipeline)? as This)
}

/// Whether the locked path records the indirect dispatch of list `this`, for `verify`'s copy.
pub(super) fn watched(this: This) -> bool {
    verifying() && bound(this).is_some()
}

/// Whether the indirect dispatch list `this` is about to record is left out: `max` records from
/// title address `record` on.
// shortcut: a list recorded before the first structure and run after it lacks these dispatches that
// once; decide at submission if turning rays on in play shows it.
pub(super) fn left_out(this: This, record: u64, max: u32) -> bool {
    let all = all();
    if !ab::Switch::HitSkip.enabled(all || mode() == PrepMode::On)
        || !all && (super::shaders::builder_runs() || BUILT.load(Relaxed))
        || max != 1
    {
        return false;
    }
    let Some(program) = bound(this) else { return false };
    if all {
        count(Metric::HitSkip, 1);
        return true;
    }
    if ASKED.lock().unwrap_or_else(|e| e.into_inner()).contains(&program.hash) {
        return false;
    }
    // What the last frame's rays left there: a program that finds hits after all is seen here.
    let mut bytes = [0u8; 12];
    if !glue::pools().read_plain(record as usize, &mut bytes) {
        return false;
    }
    let words = std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|b| bytes[i * 4 + b])));
    if rec_trace::groups(words, None) != 0 {
        asked(&program.hash, "when it was recorded");
        return false;
    }
    count(Metric::HitSkip, 1);
    true
}

/// `verify`: the GPU reached a dispatch of `hash` whose record held `groups` groups.
pub(super) fn checked(hash: &str, groups: u64) {
    count(Metric::HitSkipChecked, 1);
    if groups != 0 {
        count(Metric::HitSkipAsked, 1);
        asked(hash, "when the GPU reached it");
    }
}

fn asked(hash: &str, when: &str) {
    if ASKED.lock().unwrap_or_else(|e| e.into_inner()).insert(hash.to_owned()) {
        tracing::warn!("hit-shading program {hash} asked for groups {when}: BAREMETAL_HIT_SKIP never leaves it out from now on");
    }
}

#[cfg(test)]
thread_local! {
    /// The mode on this thread.
    pub(super) static TEST_MODE: std::cell::Cell<Option<PrepMode>> = const { std::cell::Cell::new(None) };
    /// `all` on this thread.
    pub(super) static TEST_ALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// As at launch again: no structure built yet (tests).
#[cfg(test)]
pub(super) fn test_no_structure() {
    BUILT.store(false, Relaxed);
}

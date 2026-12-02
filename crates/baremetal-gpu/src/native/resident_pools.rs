//! Which pools may join the queue's residency set (`BAREMETAL_RESIDENT_POOLS`, #920).
//!
//! The whole pool residency set is all-or-nothing: `Metal::make_resident` adds every pool buffer
//! the submission reaches to one set pinned on each queue, and the fault #920 chases — the arm64
//! builder-on fault at world entry, with `pool buffers were not made resident` before it — fires
//! exactly when the world's pools all become hot at once. The XCL project's differential (their
//! GPU hung at world entry with all three big heaps in driver windows, stable with one) suggests
//! the dose, not the builder on/off binary: vary how many pools are pinned together at entry.
//!
//! This gate slices only the pinning, never the visibility: a pool left out of the set is still
//! wrapped, still encoded, and the encoders name it per use again (`Metal::names` falls back to
//! `useResource` for a buffer the set does not hold), which is what Macs below the pool-set
//! threshold have always done. Off by default; `unset` is the unchanged behaviour.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// The pools `BAREMETAL_RESIDENT_POOLS` names: `None` unset (every pool joins, the default),
/// `Some(ids)` only those do (empty: none). Parsed once; a value that is not a list of numbers
/// warns once and reads as unset, so a typo cannot leave the title's pools unnamed.
pub(in crate::native) fn ids() -> Option<Vec<usize>> {
    #[cfg(test)]
    if let Some(ids) = TEST_IDS.with(|ids| ids.borrow().clone()) {
        return Some(ids);
    }
    static IDS: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        let value = baremetal_core::switches::RESIDENT_POOLS.var().ok()?;
        let value = value.trim();
        if value.is_empty() {
            return Some(Vec::new());
        }
        match value
            .split(',')
            .map(str::trim)
            .map(str::parse::<usize>)
            .collect()
        {
            Ok(ids) => Some(ids),
            Err(_) => {
                tracing::warn!(
                    value,
                    "BAREMETAL_RESIDENT_POOLS is not a comma list of pool ids; every pool joins"
                );
                None
            }
        }
    })
    .clone()
}

/// Drops from `reached` the buffers of every pool outside [`ids`]: the pool table `pools` names
/// each pool's one buffer, so a reached buffer that is one of them and not in the list stays off
/// the residency set. Without the switch every buffer is reached as before.
pub(in crate::native) fn retain_reached<Buf>(
    pools: &RefCell<HashMap<usize, Rc<Buf>>>,
    reached: &mut Vec<&Buf>,
) {
    let Some(only) = ids() else {
        return;
    };
    let excluded: std::collections::HashSet<usize> = pools
        .borrow()
        .iter()
        .filter(|(id, _)| !only.contains(id))
        .map(|(_, buf)| Rc::as_ptr(buf) as usize)
        .collect();
    reached.retain(|buf| !excluded.contains(&(&**buf as *const Buf as usize)));
}

#[cfg(test)]
thread_local! {
    /// The list a test drives ([`with_ids`]); `None` reads the real value.
    static TEST_IDS: RefCell<Option<Vec<usize>>> = const { RefCell::new(None) };
}

/// Runs `test` with the switch set to `ids`, whatever the registry says (tests only).
#[cfg(test)]
pub(in crate::native) fn with_ids<T>(ids: Vec<usize>, test: impl FnOnce() -> T) -> T {
    struct Reset(Option<Vec<usize>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_IDS.with(|cell| *cell.borrow_mut() = self.0.take());
        }
    }
    let _reset = Reset(TEST_IDS.with(|cell| cell.borrow_mut().replace(ids)));
    test()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reached pool buffer outside the named list stays off the set; the named pools' buffers
    /// and every non-pool buffer are reached as before (#920).
    #[test]
    fn reached_pool_buffers_outside_the_list_stay_off_the_set() {
        let pools: RefCell<HashMap<usize, Rc<u8>>> = RefCell::new(HashMap::new());
        let outside = Rc::new(1u8);
        let first = Rc::new(2u8);
        pools.borrow_mut().insert(7, outside.clone());
        pools.borrow_mut().insert(9, first.clone());
        let other = Rc::new(3u8);
        with_ids(vec![9], || {
            let mut reached: Vec<&u8> = vec![&*outside, &*first, &*other];
            retain_reached(&pools, &mut reached);
            assert_eq!(
                reached,
                [&*first, &*other],
                "pool 7 stays off; pool 9 and the non-pool buffer join"
            );
        });
        with_ids(Vec::new(), || {
            let mut reached: Vec<&u8> = vec![&*outside];
            retain_reached(&pools, &mut reached);
            assert!(
                reached.is_empty(),
                "an empty list keeps every pool off the set"
            );
        });
        TEST_IDS.with(|cell| *cell.borrow_mut() = None);
        let mut reached: Vec<&u8> = vec![&*outside];
        retain_reached(&pools, &mut reached);
        assert_eq!(
            reached.len(),
            1,
            "unset, every pool joins, as before the switch existed"
        );
    }

    /// The list parses pool ids; a malformed value reads as unset, so the gate never bites on a
    /// typo.
    #[test]
    fn a_malformed_list_reads_as_unset() {
        let value = "9, 20";
        let parsed: Result<Vec<usize>, _> = value
            .split(',')
            .map(str::trim)
            .map(str::parse::<usize>)
            .collect();
        assert_eq!(parsed, Ok(vec![9, 20]));
        for value in ["9,x", "nine", "-1"] {
            assert!(
                value
                    .split(',')
                    .map(str::trim)
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
                    .is_err(),
                "{value:?} must not read as a list"
            );
        }
    }
}

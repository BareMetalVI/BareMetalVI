//! The lists that the rounds of probes go through (`Title::hot_keys`, `Title::blank_keys`).
//!
//! A texture that goes, or is made again with other levels, leaves both. Each one walked both lists
//! whole for that, under the title lock. The list of blank textures grows as long as a session goes
//! on, to tens of thousands, and a drive through a town lets hundreds of textures go in a picture.
//! With `BAREMETAL_KEY_LISTS=1` a key that leaves is only noted, and one walk takes all of them out
//! before the list is used again: [`KeyList::now`] is the only way to it, so nothing sees a key that
//! left. A round also looks each key up once, not twice. `verify` makes the lists the old way too and
//! compares them: the same keys in the same order.

use std::sync::OnceLock;

use baremetal_core::{fast_hash::FxHashSet, switches};
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{Metric, Timer, count, maximum};

use super::super::command_verify::PrepMode;

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    static FORCED: std::cell::Cell<Option<PrepMode>> = const { std::cell::Cell::new(None) };
}

/// This thread's lists are kept this way until the guard goes.
#[cfg(all(test, target_os = "macos"))]
pub(super) fn force(mode: PrepMode) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCED.set(None);
        }
    }
    FORCED.set(Some(mode));
    Guard
}

pub(super) fn mode() -> PrepMode {
    #[cfg(all(test, target_os = "macos"))]
    if let Some(mode) = FORCED.get() {
        return mode;
    }
    static LAUNCH: OnceLock<PrepMode> = OnceLock::new();
    let launch = *LAUNCH.get_or_init(|| PrepMode::read(&switches::KEY_LISTS));
    #[cfg(target_os = "macos")]
    let launch = super::super::ab::Switch::KeyLists.mode(launch);
    launch
}

/// Whether both ways made the same list.
pub(super) fn same(old: &[usize], new: &[usize]) -> bool {
    if old == new {
        return true;
    }
    #[cfg(target_os = "macos")]
    count(Metric::KeyListsDiffer, 1);
    let (old, new) = (old.len(), new.len());
    tracing::warn!(old, new, "key lists: another list than the old way makes");
    false
}

/// Counts one walk over a list of `len` keys, and times it.
#[cfg(target_os = "macos")]
fn walk(len: usize) -> Timer {
    count(Metric::KeyWalks, 1);
    maximum(Metric::KeyListLen, len as u64);
    Timer::new(Metric::KeyLists)
}

#[derive(Default)]
pub(in crate::native) struct KeyList {
    keys: Vec<usize>,
    /// The keys that left and are still in `keys`.
    left: FxHashSet<usize>,
    /// To verify: `keys` as the old way has it since the first of them left.
    old: Option<Vec<usize>>,
}

impl KeyList {
    /// The list as it is now, for any use but the two below.
    #[inline]
    pub(super) fn now(&mut self) -> &mut Vec<usize> {
        if !self.left.is_empty() {
            self.take_out();
        }
        &mut self.keys
    }

    pub(super) fn push(&mut self, key: usize) {
        if self.left.contains(&key) {
            // It comes back, behind the others: the one that left goes first.
            self.take_out();
        }
        if let Some(old) = &mut self.old {
            old.push(key);
        }
        self.keys.push(key);
    }

    /// The texture of `key` goes, or begins anew.
    pub(super) fn leave(&mut self, key: usize) {
        #[cfg(target_os = "macos")]
        count(Metric::KeysOut, 1);
        match mode() {
            PrepMode::Off => {
                let keys = self.now();
                #[cfg(target_os = "macos")]
                let _walk = walk(keys.len());
                keys.retain(|&k| k != key);
                return;
            }
            PrepMode::On => {}
            PrepMode::Verify => {
                let old = self.old.get_or_insert_with(|| self.keys.clone());
                old.retain(|&k| k != key);
            }
        }
        self.left.insert(key);
    }

    fn take_out(&mut self) {
        #[cfg(target_os = "macos")]
        let _walk = walk(self.keys.len());
        #[cfg(target_os = "macos")]
        count(Metric::KeyWalksSaved, self.left.len() as u64 - 1);
        self.keys.retain(|k| !self.left.contains(k));
        self.left.clear();
        if let Some(old) = self.old.take()
            && !same(&old, &self.keys)
        {
            self.keys = old;
        }
    }
}

/// Tests read and fill a list like the vector it is. The host itself does not build with this.
#[cfg(test)]
impl std::ops::Deref for KeyList {
    type Target = Vec<usize>;
    fn deref(&self) -> &Vec<usize> {
        assert!(self.left.is_empty(), "read without `now`");
        &self.keys
    }
}

#[cfg(test)]
impl std::ops::DerefMut for KeyList {
    fn deref_mut(&mut self) -> &mut Vec<usize> {
        self.now()
    }
}

#[cfg(test)]
impl FromIterator<usize> for KeyList {
    fn from_iter<I: IntoIterator<Item = usize>>(keys: I) -> Self {
        Self {
            keys: keys.into_iter().collect(),
            ..Self::default()
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::{KeyList, PrepMode, force};
    use crate::native::host::mirror_tests::CoveredCopies;

    #[test]
    fn a_key_that_comes_back_before_the_next_use_has_one_place_at_the_end() {
        let _on = force(PrepMode::On);
        let mut list: KeyList = (1..=5).collect();
        list.leave(2);
        list.leave(4);
        assert_eq!((list.keys.len(), list.left.len()), (5, 2), "only noted");
        list.push(2);
        assert_eq!(list.keys, [1, 3, 5, 2]);
        // It goes once more, twice before it is listed again.
        list.leave(2);
        list.leave(2);
        list.push(6);
        list.push(2);
        list.leave(1);
        assert_eq!(*list.now(), [3, 5, 6, 2]);
        assert!(list.left.is_empty());
    }

    /// Any order of leaving, coming and using leaves what a walk for each one leaves, also while a
    /// schedule turns the switch off and on.
    #[test]
    fn taken_out_together_the_lists_are_as_one_by_one() {
        let mut random = 1u32;
        let mut next = |n: u32| {
            random = random.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (random >> 16) % n
        };
        for mode in [PrepMode::On, PrepMode::Verify] {
            let (mut list, mut old, mut together) = (KeyList::default(), Vec::new(), 0);
            for _ in 0..20_000 {
                let _forced = force(if next(10) == 0 { PrepMode::Off } else { mode });
                let key = next(60) as usize;
                match next(8) {
                    0..=2 => {
                        list.leave(key);
                        old.retain(|&k| k != key);
                    }
                    // A key can be listed twice: it is, when a texture turns blank again before a round.
                    3..=6 => {
                        list.push(key);
                        old.push(key);
                    }
                    _ => {
                        together = together.max(list.left.len());
                        assert_eq!(*list.now(), old);
                    }
                }
            }
            assert!(together > 5, "{together} at once");
        }
    }

    /// To verify, a list that is not the old way's is noticed, and the old way's is used.
    #[test]
    fn verify_keeps_the_list_of_the_old_way() {
        let _verify = force(PrepMode::Verify);
        let mut list: KeyList = (1..=5).collect();
        list.leave(2);
        list.keys.swap(0, 4);
        assert_eq!(*list.now(), [1, 3, 4, 5]);
        assert!(list.old.is_none());
    }

    /// Blank textures in the title: some go, one of them comes back, one grows twice, all before the
    /// next sync. They leave the list, in one walk with the switch, and are listed again behind the others.
    #[test]
    fn textures_that_go_and_grow_leave_the_list_together() {
        for (mode, noted) in [(PrepMode::Off, 0), (PrepMode::On, 4), (PrepMode::Verify, 4)] {
            let _forced = force(mode);
            let mut f = CoveredCopies::new();
            f.memory.fill(0);
            let keys: [usize; 12] = std::array::from_fn(|i| f.place(i * 0x1000, 16));
            f.title.sync_dirty();
            let mut stay = f.title.blank_keys.now().clone();
            assert_eq!(stay.len(), keys.len());
            // Another description takes the place of 3 and of 7, then the one of 3 is back.
            let others = [3, 7].map(|i| f.place(i * 0x1000, 8));
            assert_eq!(f.place(3 * 0x1000, 16), keys[3]);
            for _ in 0..2 {
                assert!(f.title.remake(keys[5], 0, 0));
            }
            assert_eq!(
                f.title.blank_keys.left.len(),
                noted,
                "3, 7, the one over 3, and 5 once"
            );
            f.title.sync_dirty();
            let mut back = f.title.blank_keys.now().split_off(9);
            stay.retain(|k| ![keys[3], keys[5], keys[7]].contains(k));
            assert_eq!(*f.title.blank_keys.now(), stay);
            let mut again = [keys[3], keys[5], others[1]];
            back.sort_unstable();
            again.sort_unstable();
            assert_eq!(back, again);
        }
    }
}

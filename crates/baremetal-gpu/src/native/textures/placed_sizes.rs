//! The placed copies that a new placement lies over, found by their sizes.
//!
//! Every placement of a view looks for the older copies over its memory ([`Title::give_up_overlapped`]). One of them
//! may start as far before it as the largest placed texture is long, so each texture placed within those megabytes
//! was looked up, in two maps, only to find that nearly all end long before. The longer a session, the more there are,
//! and a drive through a town makes hundreds of placements a picture. With `BAREMETAL_PLACED_SIZES=1` only those are
//! looked up that are long enough to reach it. `verify` searches both ways.

use std::cell::Cell;
use std::sync::OnceLock;

use baremetal_backend::resources::PresentBackend;
use baremetal_core::switches;
#[cfg(target_os = "macos")]
use baremetal_metal::frame_time::{Metric, count};

use super::super::{
    command_verify::PrepMode,
    host::DescriptorBackend,
    interval_index::{IntervalIndex, SpatialHandle},
};
use super::{Title, covered};

/// Index the same upper bounds as placed_sizes. Ownership and the levels a view
/// actually covers can change without a resize, so look those up at placement.
#[derive(Default)]
pub(in crate::native) struct PlacedIndex {
    ranges: IntervalIndex<u64>,
    handles: baremetal_core::fast_hash::HashMap<u64, SpatialHandle>,
    verify: bool,
}

impl PlacedIndex {
    pub(in crate::native) fn launch() -> Option<Box<Self>> {
        let mode = PrepMode::read(&switches::PLACED_INDEX);
        (mode != PrepMode::Off).then(|| {
            Box::new(Self {
                verify: mode == PrepMode::Verify,
                ..Self::default()
            })
        })
    }

    fn remove(&mut self, address: u64) {
        if let Some(handle) = self.handles.remove(&address) {
            self.ranges.remove(handle);
        }
    }

    fn grow(&mut self, address: u64, size: u64) {
        self.remove(address);
        let handle = self
            .ranges
            .insert(address, address.saturating_add(size), address);
        self.handles.insert(address, handle);
    }

    fn candidates(&self, address: u64, end: u64) -> Vec<u64> {
        let mut starts = Vec::new();
        self.ranges
            .for_each_overlapping(&[(address as usize, end as usize)], |a| {
                if a != address {
                    starts.push(a);
                }
            });
        // A range crossing a bucket boundary can appear twice. Keep BTreeMap order.
        starts.sort_unstable();
        starts.dedup();
        starts
    }
}

fn mode() -> PrepMode {
    static LAUNCH: OnceLock<PrepMode> = OnceLock::new();
    let launch = *LAUNCH.get_or_init(|| PrepMode::read(&switches::PLACED_SIZES));
    #[cfg(target_os = "macos")]
    let launch = match launch {
        PrepMode::Verify => launch,
        _ if super::super::ab::Switch::PlacedSizes.enabled(launch == PrepMode::On) => PrepMode::On,
        _ => PrepMode::Off,
    };
    launch
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(super) fn released_sharers(&self, key: usize) -> Vec<usize> {
        static MODE: OnceLock<PrepMode> = OnceLock::new();
        let mode = if super::is_placed_key(key) {
            let launch = *MODE.get_or_init(|| PrepMode::read(&switches::PLACED_CHEAP));
            #[cfg(target_os = "macos")]
            let launch = super::super::ab::Switch::PlacedCheap.mode(launch);
            launch
        } else {
            PrepMode::Off
        };
        self.find_sharers(key, mode)
    }

    fn find_sharers(&self, key: usize, mode: PrepMode) -> Vec<usize> {
        let scan = || {
            let mut keys: Vec<_> = self.copies_of.iter().filter(|(_, (o, _))| *o == key).map(|(&k, _)| k).collect();
            keys.sort_unstable();
            keys
        };
        if mode == PrepMode::Off {
            return scan();
        }
        // remove_owner only removed the spatial entry. The reverse list stays
        // until the lowest key takes over and rebind_owner moves the rest.
        let mut keys = self.budget.alias_index.sharers_of(key).to_vec();
        keys.sort_unstable();
        #[cfg(target_os = "macos")]
        count(Metric::PlacedCheap, 1);
        if mode == PrepMode::Verify {
            let expected = scan();
            #[cfg(target_os = "macos")]
            count(Metric::PlacedCheapDiffers, u64::from(keys != expected));
            return expected;
        }
        keys
    }

    pub(super) fn sweep_covered(&mut self) {
        #[cfg(target_os = "macos")]
        let _time = baremetal_metal::frame_time::Timer::new(Metric::CoveredSweep);
        self.give_up_covered();
    }

    /// A texture of `size` bytes is placed at `address`.
    pub(super) fn note_placed_size(&mut self, address: u64, size: u64) {
        self.placed_reach = self.placed_reach.max(size);
        let largest = self.placed_sizes.entry(address).or_default();
        if size > *largest {
            *largest = size;
            if let Some(index) = &mut self.placed_index {
                index.grow(address, size);
            }
        }
    }

    pub(super) fn forget_placed_size(&mut self, address: u64) {
        self.placed_sizes.remove(&address);
        if let Some(index) = &mut self.placed_index {
            index.remove(address);
        }
    }

    /// The placed copies over `[address, end)` that start elsewhere, without `key`, and hold only what title memory
    /// does.
    pub(super) fn placed_over(&self, address: u64, key: usize, end: u64) -> Vec<usize> {
        #[cfg(target_os = "macos")]
        let _time = baremetal_metal::frame_time::placed_timer(Metric::PlacedFind);
        let mode = mode();
        let indexed = self.placed_index.as_deref().filter(|_| address < end);
        #[cfg(target_os = "macos")]
        let indexed = indexed.filter(|_| super::super::ab::Switch::PlacedIndex.enabled(true));
        let verify = indexed.is_some_and(|i| i.verify);
        let (over, looked) = self.find_placed_over(
            address,
            key,
            end,
            mode == PrepMode::On && !verify,
            indexed.filter(|i| !i.verify && mode != PrepMode::Verify),
        );
        #[cfg(target_os = "macos")]
        {
            count(Metric::PlacedSearches, 1);
            count(Metric::PlacedLooked, looked);
            if let Some(index) = indexed {
                count(Metric::PlacedIndexed, 1);
                if (verify || mode == PrepMode::Verify)
                    && self.find_placed_over(address, key, end, false, Some(index)).0 != over
                {
                    count(Metric::PlacedIndexMismatch, 1);
                }
            } else if self.placed_index.is_some() && address >= end {
                count(Metric::PlacedIndexEmptyRange, 1);
            }
            if mode == PrepMode::Verify
                && self.find_placed_over(address, key, end, true, None).0 != over
            {
                count(Metric::PlacedSizesMismatch, 1);
                tracing::warn!(
                    "placed sizes: another answer at {address:#x}..{end:#x}, {} copies without them",
                    over.len()
                );
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = looked;
        over
    }

    /// [`Self::placed_over`] and the textures looked up for it. `by_size`: only those that could reach it.
    fn find_placed_over(
        &self,
        address: u64,
        key: usize,
        end: u64,
        by_size: bool,
        index: Option<&PlacedIndex>,
    ) -> (Vec<usize>, u64) {
        let near = address.saturating_sub(self.placed_reach)..end;
        let looked = Cell::new(0);
        let lies_over = |&(&a, &(k, _)): &(&u64, &(usize, usize))| {
            if a == address || k == key {
                return false;
            }
            looked.set(looked.get() + 1);
            self.textures.get(&k).is_some_and(|t| {
                let o = t.info.memory as u64;
                o < end
                    && o + covered::covers(&t.info, self.shown_levels.get(&k).map_or(0, |s| s.sure))
                        as u64
                        > address
                    && self.holds_only_memory(k, t)
            })
        };
        let over = if let Some(index) = index {
            index
                .candidates(address, end)
                .iter()
                .filter_map(|a| self.placed.get_key_value(a))
                .filter(lies_over)
                .map(|(_, p)| p.0)
                .collect()
        } else if by_size {
            // No view covers more than its whole texture, whose size was noted when it was placed.
            let reaching = self
                .placed_sizes
                .range(near)
                .filter(|&(&a, &size)| a + size > address);
            reaching
                .filter_map(|(a, _)| self.placed.get_key_value(a))
                .filter(lies_over)
                .map(|(_, p)| p.0)
                .collect()
        } else {
            self.placed
                .range(near)
                .filter(lies_over)
                .map(|(_, p)| p.0)
                .collect()
        };
        (over, looked.get())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::PrepMode;
    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::switch;

    #[test]
    fn released_sharers_keep_the_lowest_key_first_and_verify_uses_the_scan() {
        let mut f = CoveredCopies::new();
        let (_, owner, _) = f.placed(0, 8, 3);
        for key in [9, 3, 7] {
            let (_, _, info) = f.placed(0, 8, 3);
            f.title.copies_of.insert(key, (owner, info));
            f.title.budget.alias_index.insert_sharer(key, owner, 4096, 64, Some((4096, 64)));
        }
        f.title.budget.alias_index.remove_owner(owner);
        assert_eq!(f.title.find_sharers(owner, PrepMode::On), [3, 7, 9]);
        assert!(f.title.find_sharers(owner + 1, PrepMode::On).is_empty());
        f.title.budget.alias_index.remove_sharer(3, owner);
        assert_eq!(f.title.find_sharers(owner, PrepMode::On), [7, 9]);
        assert_eq!(f.title.find_sharers(owner, PrepMode::Verify), [3, 7, 9]);
    }

    #[test]
    fn crossing_a_bucket_counts_once_and_reuse_forgets_the_old_extent() {
        let mut index = super::PlacedIndex::default();
        let edge = 1 << 20;
        let a = edge - 8;
        index.grow(a, 8);
        assert!(index.candidates(edge, edge + 1).is_empty());
        index.grow(a, 16);
        index.grow(edge, 4);
        assert_eq!(index.candidates(a - 1, edge + 8), vec![a, edge]);
        assert_eq!(index.candidates(a, edge + 8), vec![edge]);
        index.remove(a);
        index.grow(a, 4);
        assert!(index.candidates(edge, edge + 8).is_empty());
    }

    /// All three searches must find the same copies in the same order.
    #[test]
    fn the_sizes_find_what_the_whole_reach_finds() {
        let _on = switch::force(switch::COVERED_LEVELS);
        let mut f = CoveredCopies::new();
        f.title.placed_index = Some(Box::default());
        let (mut random, mut found, mut looked) = (1u32, 0, [0; 2]);
        let mut next = |n: u32| {
            random = random.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (random >> 16) % n
        };
        for _ in 0..400 {
            let mips = 1 + next(6);
            let (at, first) = (next(12) as usize * 0x1000, next(mips) as u8);
            let (address, key, info) = f.placed(at, 1 << mips, mips);
            let end = address + super::covered::covers(&info, first) as u64;
            let ways = [false, true]
                .map(|by_size| f.title.find_placed_over(address, key, end, by_size, None));
            assert_eq!(ways[0].0, ways[1].0);
            let indexed = f.title.find_placed_over(
                address,
                key,
                end,
                false,
                f.title.placed_index.as_deref(),
            );
            assert_eq!(ways[1], indexed);
            found += ways[0].0.len();
            looked = [looked[0] + ways[0].1, looked[1] + ways[1].1];
            f.place_from(at, 1 << mips, mips, first);
        }
        assert!(
            found > 50 && looked[1] < looked[0],
            "{found} found, looked up {looked:?}"
        );
    }
}

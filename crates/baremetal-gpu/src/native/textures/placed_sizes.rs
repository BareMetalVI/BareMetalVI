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

use super::super::{command_verify::PrepMode, host::DescriptorBackend};
use super::{Title, covered};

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
    /// A texture of `size` bytes is placed at `address`.
    pub(super) fn note_placed_size(&mut self, address: u64, size: u64) {
        self.placed_reach = self.placed_reach.max(size);
        let largest = self.placed_sizes.entry(address).or_default();
        *largest = size.max(*largest);
    }

    /// The placed copies over `[address, end)` that start elsewhere, without `key`, and hold only what title memory
    /// does.
    pub(super) fn placed_over(&self, address: u64, key: usize, end: u64) -> Vec<usize> {
        let mode = mode();
        let (over, looked) = self.find_placed_over(address, key, end, mode == PrepMode::On);
        #[cfg(target_os = "macos")]
        {
            count(Metric::PlacedSearches, 1);
            count(Metric::PlacedLooked, looked);
            if mode == PrepMode::Verify && self.find_placed_over(address, key, end, true).0 != over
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
        let over = if by_size {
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
    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::switch;

    /// Textures of all sizes placed over each other in any order: both ways find the same copies, in the same order,
    /// the one by size with fewer lookups.
    #[test]
    fn the_sizes_find_what_the_whole_reach_finds() {
        let _on = switch::force(switch::COVERED_LEVELS);
        let mut f = CoveredCopies::new();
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
            let ways =
                [false, true].map(|by_size| f.title.find_placed_over(address, key, end, by_size));
            assert_eq!(ways[0].0, ways[1].0);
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

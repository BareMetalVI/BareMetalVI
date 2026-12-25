//! What a placed view covers, and which covered copies come back.
//!
//! The title places textures in its own memory without an object, so nothing tells the host when it is
//! done with one: a newer view over the memory of an older texture is taken as the sign ("covered",
//! [`Title::give_up_covered`]), and the entries that showed the older one read null from then on. Two
//! things made that guess hit textures in use (icons, tiles of the water's maps, the clothes' colours):
//!
//! * A view counted with its texture's whole mip chain. The title shows a streamed texture from the
//!   first level that is in memory, and mips lie smallest first: the finer levels are past the end of
//!   what the title gave the texture, over other textures' memory. (4.2 GiB of copies in use stood over
//!   2.6 GiB of title memory.) With `BAREMETAL_COVERED_LEVELS` a view covers, and an older texture is
//!   covered in, the memory of the levels shown. That the title does so is from WinMac
//!   (sahib453/WinMac, `WINMAC_METAL_TEX_VIEW_LEVELS` in `crates/winmac-gpu/src/metal/texture.rs`).
//! * Nothing asked what the tables name. With `BAREMETAL_COVERED_NAMED` a covered copy that a table of
//!   a submission names is made again before that submission's work, so that work the title does once
//!   (packing colour tables, icons) reads it too. After WinMac's rule that whatever a slot names is
//!   there (`crates/winmac-gpu/src/resource.rs`, `texture_at`).
//!
//! `BAREMETAL_COVERED_LEVELS` turned on in a phase of a schedule brings nothing back by itself: what was
//! given up before stays away until the title places it again, or `BAREMETAL_COVERED_NAMED` finds it.

#[cfg(target_os = "macos")]
use baremetal_core::fast_hash::HashMap;
#[cfg(target_os = "macos")]
use std::{collections::BTreeMap, sync::Mutex, time::Instant};

use baremetal_backend::resources::PresentBackend;

use super::super::host::DescriptorBackend;
use super::{TextureInfo, Title};

/// Live copies above which covered ones stay away. Guess: long runs held up to 8.3 GiB; with every copy
/// kept (`BAREMETAL_COVERED_CLEAR=0`) it was 10.7 GiB, and the GPU hung (docs/native-host-textures.md).
/// shortcut: one bound for every Mac, `BAREMETAL_METAL_TEXTURE_BUDGET_MB`'s where that is in use.
pub(in crate::native) const ROOM: u64 = 9 << 30;

pub(in crate::native) fn levels_on() -> bool {
    let launch = super::switch::on(super::switch::COVERED_LEVELS);
    #[cfg(target_os = "macos")]
    let launch = super::super::ab::Switch::CoveredLevels.enabled(launch);
    launch
}

#[cfg(target_os = "macos")]
pub(super) fn named_on() -> bool {
    super::super::ab::Switch::CoveredNamed.enabled(super::switch::on(super::switch::COVERED_NAMED))
}

/// The bytes from its start that a view of `info` from level `first` on covers.
pub(in crate::native) fn covers(info: &TextureInfo, first: u8) -> usize {
    if first > 0 && levels_on() { info.layout.bytes_from(first.into()) as usize } else { info.size }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// The title's last view of placed texture `key` shows level `first` and the smaller ones (kept for
    /// [`covers`], and with `BAREMETAL_COVERED_NAMED` for its log lines).
    #[cfg(target_os = "macos")]
    pub(in crate::native) fn shows_from(&mut self, key: usize, first: u8) {
        let levels = levels_on();
        if first == 0 {
            self.first_levels.remove(&key);
        } else if levels || named_on() {
            self.first_levels.insert(key, first);
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::CoveredLevels, levels.into());
            self.trace_levels();
        }
    }

    /// With `BAREMETAL_TRACE_TEXTURE_SYNC=1`, every 10 s: how much of the live copies no view shows, for
    /// the title has not loaded those levels.
    #[cfg(target_os = "macos")]
    fn trace_levels(&self) {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        if !env_set!("BAREMETAL_TRACE_TEXTURE_SYNC") {
            return;
        }
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed().as_secs() < 10) {
            return;
        }
        *last = Some(Instant::now());
        let (mut copies, mut made, mut shown) = (0, 0, 0);
        for (key, &first) in &self.first_levels {
            if let Some(t) = self.textures.get(key) {
                (copies, made) = (copies + 1, made + t.info.size as u64);
                shown += t.info.layout.bytes_from(first.into());
            }
        }
        tracing::info!("{copies} copies whose view leaves out the finest levels: {} MiB, {} MiB of them shown", made >> 20, shown >> 20);
    }

    /// Makes covered copy `key` again, for good: the placement over it never covers it again. The
    /// bytes it takes, or none if there is no room for it.
    #[cfg(target_os = "macos")]
    pub(in crate::native) fn bring_back(&mut self, key: usize) -> Option<u64> {
        if self.budget.live >= ROOM {
            return None;
        }
        self.host.placed_again(key);
        self.covered_history.revived(key);
        let before = self.budget.live;
        self.realize(key);
        Some(self.budget.live.saturating_sub(before))
    }

    /// Placed texture `key` for a log line: where, what, and how much of it its views show.
    #[cfg(target_os = "macos")]
    pub(super) fn placed_line(&self, key: usize) -> String {
        let info = self.textures.get(&key).map(|t| &t.info).or_else(|| self.pending.get(&key)).or_else(|| self.copies_of.get(&key).map(|c| &c.1));
        let Some(i) = info else { return format!("{key:#x}, gone since") };
        let first = self.first_levels.get(&key).copied().unwrap_or(0);
        format!(
            "{:#x} f{} {}x{}, {} bytes, {} of them from level {first} on",
            i.memory as usize, i.format, i.width, i.height, i.size, i.layout.bytes_from(first.into()),
        )
    }

    /// Brings back covered copies that a submission's tables name, before its sync: by key whether a
    /// dispatch names it, and the program, slot and entry ([`namers`](super::super::list_local::namers)).
    #[cfg(target_os = "macos")]
    pub(in crate::native) fn bring_back_named(&mut self, named: HashMap<usize, (bool, String)>) {
        use baremetal_metal::frame_time::{Metric, count};
        /// Lines logged so far, by side and format.
        static LOGGED: Mutex<BTreeMap<(bool, u32), u32>> = Mutex::new(BTreeMap::new());
        for (key, (dispatch, by)) in named {
            let format = self.pending.get(&key).map_or(0, |i| i.format);
            let lines = {
                let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                let n = logged.entry((dispatch, format)).or_default();
                *n += 1;
                *n
            };
            if lines <= 12 {
                let over = self.covered_history.coverer(key).map_or("one long ago".into(), |k| self.placed_line(k));
                let side = if dispatch { "dispatch" } else { "draw" };
                tracing::info!("covered texture named by a {side}: {}; at {by}; covered by {over}", self.placed_line(key));
            }
            match self.bring_back(key) {
                Some(bytes) => {
                    count(if dispatch { Metric::CoveredDispatch } else { Metric::CoveredDraw }, 1);
                    count(Metric::CoveredKib, bytes >> 10);
                }
                None => count(Metric::CoveredNoRoom, 1),
            }
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use crate::descriptor::{CreatedRealize, View, view_realize};
    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::switch;

    #[test]
    fn a_placement_carries_the_finest_level_its_view_shows() {
        let of = |unordered, dimension| {
            let mut words = [0; 16];
            (words[1], words[4]) = (dimension, 3);
            match view_realize(&View::Placed(unordered, [3; 14], words)) {
                CreatedRealize::Placed(_, _, first) => first,
                _ => panic!("a placed texture"),
            }
        };
        // 4: a 2D shader view. An unordered view's word 1 counts otherwise.
        assert_eq!([of(false, 4), of(false, 5), of(true, 4)], [3, 0, 0]);
    }

    /// 64x64 texels in 4 KiB blocks: level 0 lies from 8 KiB on, over the memory of the texture behind
    /// if the title has the smaller levels only.
    #[test]
    fn a_view_covers_the_memory_of_the_levels_it_shows() {
        // First as launched: suites run with the switch on, too.
        for on in [switch::on(switch::COVERED_LEVELS), true] {
            let _levels = on.then(|| switch::force(switch::COVERED_LEVELS));
            let mut f = CoveredCopies::new();
            let chain = f.place_from(0, 64, 4, 1);
            f.place(0x2000, 16);
            assert_eq!(f.title.covered.contains_key(&chain), !on, "covered behind what it shows");
            let mut f = CoveredCopies::new();
            let behind = f.place(0x2000, 16);
            f.place_from(0, 64, 4, 1);
            assert_eq!(f.title.covered.contains_key(&behind), !on, "covers behind what it shows");
            // The title shows level 0 too: now that memory is the chain's.
            f.place_from(0, 64, 4, 0);
            assert!(f.title.covered.contains_key(&behind));
        }
    }
}

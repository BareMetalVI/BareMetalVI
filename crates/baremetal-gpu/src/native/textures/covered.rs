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
//!   2.6 GiB of title memory.) That the title does so is from WinMac (sahib453/WinMac,
//!   `WINMAC_METAL_TEX_VIEW_LEVELS` in `crates/winmac-gpu/src/metal/texture.rs`). Nor can one view be
//!   believed: the title makes the view of a texture it loads twice, first in an entry it uses for many
//!   textures and always of all levels, then, 0 to 9 frames later, in the texture's own entry and of the
//!   levels it has. With `BAREMETAL_COVERED_LEVELS` a view covers, and an older texture is covered in,
//!   the memory of the levels that it and the texture's view before it both show; a texture's first
//!   view, that of its smallest level. In a record of a start (133,441 views of 53,707 textures) that
//!   took none of the 314 textures that tables named afterwards; the levels of each view alone took 5.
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

/// Whether the levels that views show are kept.
#[cfg(target_os = "macos")]
fn keeps_levels() -> bool {
    levels_on() || named_on() || super::shown::on()
}

/// The bytes from its start that a view of `info` from level `first` on covers.
pub(in crate::native) fn covers(info: &TextureInfo, first: u8) -> usize {
    if first == 0 || !levels_on() {
        return info.size;
    }
    // Slices follow each other, each with all its levels, so levels do not say where the title's memory
    // for an array ends: only its first block is sure. Too little costs memory, too much a picture in use.
    let bytes = info.layout.bytes_from(first.into());
    (if bytes == info.layout.size { bytes.min(info.layout.alignment) } else { bytes }) as usize
}

/// Of a placed texture with several levels: the finest one its last view shows, and the finest one its
/// view before showed too.
#[derive(Clone, Copy, PartialEq)]
pub(in crate::native) struct Shown {
    pub(super) last: u8,
    pub(super) sure: u8,
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// The title placed a view of texture `key` that shows level `first` and the smaller ones: the
    /// bytes from the texture's start that the view covers.
    #[cfg(target_os = "macos")]
    pub(super) fn view_covers(&mut self, key: usize, info: &TextureInfo, first: u8) -> usize {
        use baremetal_metal::frame_time::{Metric, count};
        let smallest = info.layout.mips.len().saturating_sub(1) as u8;
        if smallest == 0 || !keeps_levels() {
            return info.size;
        }
        let last = first.min(smallest);
        let before = self.shown_levels.get(&key).map_or(smallest, |s| s.last);
        // The copies this keeps are whole chains: with no room for more, a view is believed at once.
        let sure = if self.budget.live < ROOM { last.max(before) } else { last };
        self.shown_levels.insert(key, Shown { last, sure });
        if levels_on() {
            count(Metric::CoveredLevels, u64::from(sure > 0));
            count(Metric::CoveredUnsure, u64::from(sure > last));
            count(Metric::CoveredNoRoom, u64::from(sure < before));
        }
        self.trace_levels();
        covers(info, sure)
    }

    /// The title copied the record of a view of texture `key`, of which no placement was seen: it is
    /// in use, so it counts with what it shows.
    #[cfg(target_os = "macos")]
    pub(super) fn view_copied(&mut self, key: usize, first: u8) {
        if keeps_levels() {
            self.shown_levels.entry(key).or_insert(Shown { last: first, sure: first });
        }
    }

    /// Whether the texture's last view showed the same levels and covered them all: another like it
    /// changes nothing.
    #[cfg(target_os = "macos")]
    pub(in crate::native) fn shows_again(&self, key: usize, first: u8) -> bool {
        !levels_on() || self.shown_levels.get(&key).is_none_or(|&s| s == Shown { last: first, sure: first })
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
        for (key, s) in self.shown_levels.iter().filter(|(_, s)| s.last > 0) {
            if let Some(t) = self.textures.get(key) {
                (copies, made) = (copies + 1, made + t.info.size as u64);
                shown += t.info.layout.bytes_from(s.last.into());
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
        let first = self.shown_levels.get(&key).map_or(0, |s| s.sure);
        format!(
            "{:#x} f{} {}x{}, {} bytes, {} of them from level {first} on",
            i.memory as usize, i.format, i.width, i.height, i.size, covers(i, first),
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
        // 4 and 5: a 2D shader view, of an array too. Those of multisampled textures (6) and
        // unordered ones count otherwise.
        assert_eq!([of(false, 4), of(false, 5), of(false, 6), of(true, 4)], [3, 3, 0, 0]);
    }

    /// As the title loads a texture: a view of all levels, then one of those it has. 64x64 texels in
    /// 4 KiB blocks: level 0 lies from 8 KiB on, level 1 from 4 KiB, the others in the first block.
    #[test]
    fn a_view_covers_what_the_one_before_it_showed_too() {
        // First as launched: suites run with the switch on, too.
        for on in [switch::on(switch::COVERED_LEVELS), true] {
            let _levels = on.then(|| switch::force(switch::COVERED_LEVELS));
            let mut f = CoveredCopies::new();
            let within = f.place(0x1000, 16);
            let behind = f.place(0x2000, 16);
            let gone = |f: &CoveredCopies| [within, behind].map(|k| f.title.covered.contains_key(&k));
            let chain = f.place_from(0, 64, 4, 0);
            assert_eq!(gone(&f), [!on; 2], "all levels, claimed once");
            let newer = f.place(0x3000, 16);
            assert_eq!(f.title.covered.contains_key(&chain), !on, "covered behind what is sure");
            if !on {
                continue;
            }
            assert_eq!(f.place_from(0, 64, 4, 1), chain);
            assert_eq!(gone(&f), [true, false], "level 1 is shown twice");
            f.place_from(0, 64, 4, 0);
            assert!(!gone(&f)[1] && !f.title.covered.contains_key(&newer), "level 0 again for once");
            f.place_from(0, 64, 4, 0);
            assert!(gone(&f)[1] && f.title.covered.contains_key(&newer), "it has grown");
            // Shrunk again: what the title places behind it does not cover it, only what is within.
            f.place_from(0, 64, 4, 1);
            f.place(0x2800, 16);
            assert!(!f.title.covered.contains_key(&chain));
            f.place(0x1800, 16);
            assert!(f.title.covered.contains_key(&chain));
        }
    }

    /// A view of all levels of a 32x32 texture of six slices (8 KiB each) covers its first block, and the
    /// whole texture when the next one shows them too.
    #[test]
    fn an_array_shown_once_covers_its_first_block() {
        use baremetal_formats::texture::{Desc, Layout};
        let _levels = switch::force(switch::COVERED_LEVELS);
        let mut f = CoveredCopies::new();
        let behind = f.place(0x1000, 16);
        let (address, key, mut info) = f.placed(0, 32, 3);
        info.layout = Layout::new(&Desc { depth: 6, ..info.layout.desc }).unwrap();
        (info.size, info.depth_or_layers) = (info.layout.size as usize, 6);
        assert_eq!((info.size, info.layout.alignment), (6 * 0x2000, 0x1000));
        for covered in [false, true] {
            f.title.placed_view(address, key, 1, info.clone(), 0, true);
            assert_eq!(f.title.covered.contains_key(&behind), covered);
        }
    }

    /// With the memory for copies used up a view is believed at once, as each copy kept is a whole one.
    #[test]
    fn without_room_the_first_view_covers_all_it_shows() {
        let _levels = switch::force(switch::COVERED_LEVELS);
        let mut f = CoveredCopies::new();
        let behind = f.place(0x2000, 16);
        let live = std::mem::replace(&mut f.title.budget.live, super::ROOM);
        f.place_from(0, 64, 4, 0);
        f.title.budget.live = live + f.title.budget.live - super::ROOM;
        assert!(f.title.covered.contains_key(&behind));
    }
}

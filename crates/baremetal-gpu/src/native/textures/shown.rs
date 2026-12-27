//! Placed textures with only the levels that their views show (`BAREMETAL_SHOWN_LEVELS`).
//!
//! The title shows a texture it streams from the finest level that is in memory. The levels before that
//! one lie past the end of what it gave the texture, over other textures (`covered.rs`): a host texture
//! of the whole chain is made of their bytes, and read again when they change. In a record of a start
//! the whole chains took 9.7 GiB, the levels shown 2.6 GiB.
//!
//! * A texture is made of the levels that its last view shows ([`Title::leave_out_unshown`]):
//!   [`TextureInfo::cut_to`] ends its memory there, and views find their levels as in a texture made
//!   without its top level (`NativeHost::set_dropped_levels`).
//! * An entry that names a finer level asks for it. The next sync makes a texture with that level and
//!   loads it ([`Title::grow_shown`]); until then the entries go on showing the one there is
//!   ([`Title::show_grown`]), which work under way may read, too.
//! * A view that another replaced in its entry before the host looked at it makes no texture
//!   ([`Title::placed_unseen`]): the title first makes a view of all levels in an entry it uses for
//!   many textures.
//! * What the GPU copies from or to, and what a resource object shares, has every level
//!   ([`Title::full_levels`]).
//!
//! From WinMac (sahib453/WinMac), `crates/winmac-gpu/src/metal/texture.rs` (`view_drop`, `refit`,
//! `PREPARED`): the levels follow the views, and a texture takes another's place once it is loaded. WinMac
//! leaves out three levels at most and waits until a finer view has stood for two frames.
//!
//! shortcut: a texture never loses levels again; in the record that would have saved little. If long
//! drives fill the memory, make those smaller whose entries all start later.

use baremetal_backend::resources::PresentBackend;

use super::super::host::DescriptorBackend;
use super::super::memory::PoolTable;
use super::{DEPTH_STENCIL, RENDER_TARGET, TextureInfo, Title, UNORDERED_ACCESS, is_placed_key, switch, unmapped_leading_mips};

#[cfg(target_os = "macos")]
use baremetal_metal::{frame_time::{Metric, count, lap}, gfx::{Why, because}};

pub(in crate::native) fn on() -> bool {
    switch::on(switch::SHOWN_LEVELS)
}

/// Whether an entry that names a level its texture lacks asks for it.
pub(in crate::native) fn asks(key: usize) -> bool {
    on() && is_placed_key(key)
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Before the host texture of `key` is made: `info` without the levels no view shows.
    pub(super) fn leave_out_unshown(&mut self, key: usize, info: &mut TextureInfo, pools: &PoolTable) {
        if info.left_out() > 0 {
            // Given up and made again: its views may show other levels now.
            info.cut_to(0);
        }
        if !on() {
            return;
        }
        if !is_placed_key(key) {
            self.whole_at(info, pools);
            return;
        }
        let first = self.shown_levels.get(&key).map_or(0, |s| s.last).into();
        let first = info.layout.first_tail_mip.min(info.layout.mips.len() as u32 - 1).min(first);
        if first == 0
            || self.full.contains(&key)
            || info.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) != 0
            // It shares that one.
            || self.identical_copy(info, info.pool_origin(pools)).is_some()
        {
            return;
        }
        #[cfg(target_os = "macos")]
        let whole = info.size;
        info.cut_to(first as usize);
        #[cfg(target_os = "macos")]
        if info.left_out() > 0 {
            count(Metric::ShownLevels, 1);
            count(Metric::ShownKib, ((whole - info.size) >> 10) as u64);
        }
    }

    /// An object is made at `info`'s memory: a placed copy there without its finest levels gets them, for
    /// the two are one texture and the GPU may write it through the object.
    fn whole_at(&mut self, info: &TextureInfo, pools: &PoolTable) {
        #[cfg(target_os = "macos")]
        {
            let at_pool = info.pool_origin(pools).and_then(|o| self.at_pool.get(&o));
            let there = self.at_memory.get(&(info.memory as usize)).into_iter().chain(at_pool).flatten();
            let cut: Vec<usize> = there
                .copied()
                .filter(|k| {
                    self.textures.get(k).is_some_and(|t| {
                        let o = &t.info;
                        o.left_out() > 0
                            && (o.width, o.height, o.layout.mips.len()) == (info.width, info.height, info.layout.mips.len())
                    })
                })
                .collect();
            for key in cut {
                self.full_levels(key);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (info, pools);
    }

    /// The title placed a view of texture `key` whose entry it had given to another view before the host
    /// looked: it counts as placed ([`Title::placed_view`]), and the texture is made when an entry shows it.
    #[cfg(target_os = "macos")]
    pub(in crate::native) fn placed_unseen(&mut self, address: u64, key: usize, pool: usize, info: TextureInfo, first: u8) {
        let covers = self.view_covers(key, &info, first);
        let known = self.host.knows(key);
        if switch::on(switch::UNSEEN_WAITS) && !known && self.placed.get(&address).is_some_and(|&(k, _)| k != key) {
            // Entries go on showing the texture there until one shows this view.
            count(Metric::UnseenWaits, 1);
            self.drop_unseen(address, key);
            self.unseen.insert(address, (key, pool, covers));
        } else {
            self.texture_placed(address, key, pool, covers);
        }
        self.note_placed_size(address, info.size as u64);
        if !known {
            count(Metric::ShownUnseen, 1);
            lap(Metric::PlacedTables);
            self.texture_created(key, info);
            lap(Metric::PlacedMade);
        }
    }

    /// An entry shows placed texture `key`: if the texture before it still has its address, that goes now.
    pub(super) fn seen(&mut self, address: u64, key: usize) {
        if let Some(&(_, pool, covers)) = self.unseen.get(&address).filter(|u| u.0 == key) {
            self.texture_placed(address, key, pool, covers);
        }
    }

    /// Another view than one of `key` takes the place of the unseen one at `address`.
    pub(super) fn drop_unseen(&mut self, address: u64, key: usize) {
        if let Some((old, ..)) = self.unseen.remove(&address)
            && old != key
        {
            self.texture_released(old);
            self.shown_levels.remove(&old);
        }
    }

    /// Makes what entries asked for since the last sync, which loads it: textures not made yet, and
    /// textures with finer levels.
    pub(super) fn grow_shown(&mut self) {
        #[cfg(target_os = "macos")]
        let _grow = baremetal_metal::frame_time::stream_timer(Metric::StreamGrow);
        for (key, first) in self.host.take_finer() {
            if !is_placed_key(key) {
                if self.pending.contains_key(&key) && self.realize(key) {
                    #[cfg(target_os = "macos")]
                    count(Metric::PendingNamed, 1);
                }
                continue;
            }
            if let Some(info) = self.pending.get(&key).cloned() {
                self.seen(info.memory as u64, key);
                if !self.alias_placed(info.memory as u64, key, &info) {
                    self.realize(key);
                }
            }
            let owner = self.owner_of(key);
            let Some(t) = self.textures.get(&owner).filter(|t| (first as usize) < t.info.left_out() && !t.kept_from_memory()) else {
                continue;
            };
            let mut info = t.info.clone();
            info.cut_to(first as usize);
            let dropped = unmapped_leading_mips(&info, &self.host.memory());
            #[cfg(target_os = "macos")]
            let _remake = super::late_batch::timer(Metric::GrownRemakeTime);
            if self.remake(owner, first as usize, dropped) {
                self.grown.insert(owner);
                #[cfg(target_os = "macos")]
                count(Metric::ShownGrown, 1);
            }
        }
    }

    /// The entries of textures made with finer levels show them from now on, if they are loaded.
    /// Returns how many asks there are: those after them come from the work about to be encoded.
    pub(in crate::native) fn show_grown(&mut self) -> usize {
        #[cfg(target_os = "macos")]
        self.show_filled();
        let mut loaded = Vec::new();
        for owner in std::mem::take(&mut self.grown) {
            if self.textures.get(&owner).is_some_and(|t| t.last.is_none() && !t.kept_from_memory()) || self.reads_empty(owner) {
                self.grown.insert(owner);
            } else {
                loaded.push(owner);
            }
        }
        #[cfg(target_os = "macos")]
        let (slots, _why) = (self.make_grown_resident(&loaded), because(Why::Grown));
        for owner in loaded {
            #[cfg(target_os = "macos")]
            let _mirror = super::late_batch::timer(Metric::GrownMirrorTime);
            self.show_texture(owner);
        }
        #[cfg(target_os = "macos")]
        {
            for slot in slots {
                self.free_slot(slot);
            }
            self.trace_empty();
        }
        self.host.asked_finer().len()
    }

    /// Counts what a submission was encoded without though its entries name it: finer levels made but not
    /// loaded, and what it asked for itself, after the `asked` asks before it.
    #[cfg(target_os = "macos")]
    pub(in crate::native) fn count_late(&self, asked: usize) {
        let lacks = |&&(key, first): &&(usize, u32)| {
            self.pending.contains_key(&key)
                || self.textures.get(&self.owner_of(key)).is_some_and(|t| (first as usize) < t.info.left_out())
        };
        let unread = self.grown.iter().filter(|k| self.textures.get(k).is_some_and(|t| t.last.is_none())).count();
        let late = unread + self.host.asked_finer().iter().skip(asked).filter(lacks).count();
        count(Metric::ShownLate, late as u64);
        self.count_overdue();
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};

    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::{TextureInfo, batches, prepare, switch};

    fn info(width: u32, height: u32, mips: u32, element_bytes: u32, block: u32, swizzle: Swizzle) -> Option<TextureInfo> {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width, height, depth: 1, mips, element_bytes, block, samples: 1, swizzle,
        }).ok()?;
        Some(TextureInfo {
            dimension: Dimension::Tex2d, format: 28, width, height, depth_or_layers: 1, flags: 0,
            size: layout.size as usize, layout, memory: std::ptr::null(),
        })
    }

    /// Without its finest levels a texture ends where the finest one left out starts, in every layout, and
    /// what is left out is read from its size alone.
    #[test]
    fn a_texture_ends_where_the_levels_left_out_start() {
        let mut seen = 0;
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_64KB_R_X, Swizzle::LINEAR] {
            for (width, height) in [(64, 64), (256, 256), (1024, 512), (2048, 2048), (512, 32), (300, 200)] {
                for (element_bytes, block) in [(4, 1), (8, 4), (16, 4), (1, 1)] {
                    let mips = 32 - u32::max(width, height).leading_zeros();
                    let Some(whole) = info(width, height, mips, element_bytes, block, swizzle) else { continue };
                    let mut cut = whole.clone();
                    for first in 0..=whole.layout.first_tail_mip.min(mips - 1) as usize {
                        cut.cut_to(first);
                        assert_eq!((cut.left_out(), cut.dropped_levels()), (first, first), "{swizzle:?} {width}x{height} {element_bytes}");
                        if first > 0 {
                            assert_eq!(cut.layout.size, whole.layout.mips[first - 1].offset);
                            seen += 1;
                        }
                    }
                    cut.cut_to(0);
                    assert!(cut.layout == whole.layout && cut.size == whole.size);
                }
            }
        }
        assert!(seen > 200, "{seen}");
    }

    /// 64x64 texels in 4 KiB blocks: level 0 lies from 8 KiB on, level 1 from 4 KiB, the other two in the
    /// first block. Its view starts at level 1, then at level 0.
    #[test]
    fn a_finer_level_is_loaded_before_an_entry_shows_it() {
        let _on = switch::force(switch::SHOWN_LEVELS);
        let mut f = CoveredCopies::new();
        let key = f.place_from(0, 64, 4, 1);
        let t = &f.title.textures[&key];
        assert_eq!((t.dropped, t.info.size, t.partial), (1, 8192, false));
        f.title.sync_dirty();
        assert_eq!(f.title.uploads_of(key), 1);
        assert_eq!(f.title.host.backend.uploads.borrow().len(), 3, "levels 1 to 3");
        let heap = f.show_from(key, 1, 3);
        let coarse = f.entry(&heap);
        assert_eq!(coarse.1, (0, 3));
        assert!(f.title.host.asked_finer().is_empty());

        assert_eq!(f.place_from(0, 64, 4, 0), key);
        f.show_from(key, 0, 4);
        assert_eq!(f.entry(&heap), coarse, "the levels there are");
        assert_eq!(*f.title.host.asked_finer(), [(key, 0)]);
        let jobs = f.title.dirty_jobs();
        assert_eq!((f.title.textures[&key].dropped, jobs.len()), (0, 1));
        assert_eq!((f.title.show_grown(), f.entry(&heap)), (0, coarse), "not loaded yet");
        for batch in batches(jobs) {
            let prepared = prepare(&batch);
            f.title.sync_apply(prepared);
        }
        assert_eq!(f.entry(&heap), coarse);
        f.title.show_grown();
        let fine = f.entry(&heap);
        assert!(fine.0 != coarse.0 && fine.1 == (0, 4), "{fine:?}");
        assert_eq!(f.title.host.backend.uploads.borrow().iter().filter(|u| u.0 == fine.0).count(), 4);
        assert!(f.title.grown.is_empty() && f.title.textures[&key].info.size == 3 * 8192);
    }

    /// The title's first view of a texture goes from its entry before the host looks: no texture until
    /// another entry has its record, or names it.
    #[test]
    fn a_view_no_entry_shows_makes_no_texture() {
        let _on = switch::force(switch::SHOWN_LEVELS);
        let mut f = CoveredCopies::new();
        let (address, key, info) = f.placed(0, 64, 4);
        f.title.placed_unseen(address, key, 1, info.clone(), 0);
        assert!(!f.title.host.knows(key) && f.title.placed.contains_key(&address));
        f.title.placed_view(address, key, 1, info, 2, false);
        assert!(f.title.host.knows(key));

        let (address, other, info) = f.placed(0x8000, 64, 4);
        f.title.placed_unseen(address, other, 1, info, 1);
        let heap = f.show_from(other, 1, 3);
        assert_eq!(*f.title.host.asked_finer(), [(other, 1)]);
        f.title.sync_dirty();
        assert_eq!(f.title.textures[&other].dropped, 1);
        assert!(f.title.host.mirror(heap.start).unwrap() && heap.shows_texture(other));
    }

    /// A view no entry shows leaves its address to the texture that entries show there, until its record
    /// is copied. If that texture is placed again first, the view is forgotten.
    #[test]
    fn an_unseen_view_leaves_the_address_to_the_texture_there() {
        let _on = switch::force(switch::SHOWN_LEVELS | switch::UNSEEN_WAITS);
        let mut f = CoveredCopies::new();
        let old = f.place(0, 32);
        f.title.sync_dirty();
        let heap = f.show(old);
        let (address, key, info) = f.placed(0, 64, 4);
        f.title.placed_unseen(address, key, 1, info.clone(), 0);
        assert!(f.title.host.knows(old) && heap.shows_texture(old));
        f.place(0, 32);
        assert!(!f.title.pending.contains_key(&key) && f.title.unseen.is_empty());
        f.title.placed_unseen(address, key, 1, info.clone(), 0);
        f.title.placed_view(address, key, 1, info, 0, false);
        assert!(f.title.host.knows(key) && !f.title.host.knows(old));
        assert_eq!(f.title.placed[&address].0, key);
    }

    /// A resource object at the memory of a copy without its finest level is the same texture: the copy
    /// gets the level, and both show one host texture.
    #[test]
    fn an_object_at_a_shortened_copy_shares_a_whole_one() {
        let _on = switch::force(switch::SHOWN_LEVELS);
        let mut f = CoveredCopies::new();
        let key = f.place_from(0, 64, 4, 1);
        f.title.sync_dirty();
        let (_, _, info) = f.placed(0, 64, 4);
        let object = 0x1000;
        f.title.texture_created(object, info);
        assert!(f.title.realize(object));
        assert_eq!((f.title.owner_of(object), f.title.textures[&key].dropped), (key, 0));
        assert_eq!(f.title.host.dropped_count(object), 0);
        f.title.sync_dirty();
        assert_eq!(f.title.uploads_of(key), 1, "read again, with its level 0");
        f.title.texture_released(object);
        f.title.host.release_resource(object);
    }

    /// A view makes the texture of its object. One that waits still, though an entry names it, is made at the
    /// next sync, and the entry shows it then.
    #[test]
    fn an_object_left_waiting_is_made_once_an_entry_names_it() {
        let mut f = CoveredCopies::new();
        let (_, _, info) = f.placed(0, 64, 1);
        let object = 0x1000;
        f.title.texture_created(object, info);
        for on in [false, true] {
            let _switch = if on { switch::force(switch::CREATIONS_FIRST) } else { switch::force_off(switch::CREATIONS_FIRST) };
            assert!(!f.show_from(object, 0, 1).shows_texture(object));
            f.title.sync_dirty();
            assert_eq!((f.title.host.knows(object), f.title.uploads_of(object)), (on, u64::from(on)));
        }
        f.show(object);
        f.title.texture_released(object);
        f.title.host.release_resource(object);
        crate::descriptor::forget(object);
    }

    /// A copy given up is made again of what its view shows then.
    #[test]
    fn a_copy_made_again_has_the_levels_shown_then() {
        let _on = switch::force(switch::SHOWN_LEVELS | switch::COVERED_LEVELS);
        let mut f = CoveredCopies::new();
        let key = f.place_from(0, 64, 4, 2);
        assert_eq!((f.title.textures[&key].dropped, f.title.textures[&key].info.size), (2, 4096));
        f.place(0x800, 16);
        f.title.sync_dirty();
        assert!(f.title.host.is_covered(key));
        f.place_from(0, 64, 4, 0);
        assert_eq!((f.title.textures[&key].dropped, f.title.textures[&key].info.size), (0, 3 * 8192));
    }
}

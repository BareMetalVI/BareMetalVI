//! An entry shows a placed texture once that was read from memory (`BAREMETAL_LOADED_ENTRIES`).
//!
//! The title writes a view when the texture is in its memory, often over a view of the same one that
//! work under way still reads. The host texture is made when the view is looked at, and filled by the
//! submission's sync, or by the next one's if the view came during that sync. Until then the entry
//! named an empty texture, and what was drawn with it was black for one picture.
//!
//! Now such an entry goes on showing what it did ([`Title::hold_entry`]) until the sync is done, and is
//! written before the submission's work ([`Title::show_loaded`]), which reads what came too late for the
//! sync itself, under the title lock. A draw that names the entry by its number writes it no sooner. No
//! entry is held back while the work is put together, so what it showed before is never read in its place.
//!
//! Read is not filled: the title's memory can still be all zero where the view starts, and such a
//! texture was looked at again only in the next frame (`BAREMETAL_PROBE_ONCE_A_FRAME`). For [`PATIENCE`]
//! frames now each submission looks again, and a texture made again with more of its levels waits as long
//! before entries show it ([`Title::show_grown`]).

use baremetal_backend::resources::{PresentBackend, ResourceBackend};

use super::super::host::DescriptorBackend;
use super::{
    DEPTH_STENCIL, FastSet, PROBE_SAMPLE, RENDER_TARGET, Title, Tracked, UNORDERED_ACCESS,
};
use super::{is_all_zero, is_placed_key, mip_sample_offset, read_into, switch};

#[cfg(target_os = "macos")]
use baremetal_metal::{
    frame_time::{Metric, count, maximum},
    gfx::{Why, because},
};

/// shortcut: a guess, to be raised if `BAREMETAL_TRACE_EMPTY_TEXTURES` shows some that fill later.
const PATIENCE: u64 = 4;

pub(super) fn on() -> bool {
    let launch = switch::on(switch::LOADED_ENTRIES);
    #[cfg(target_os = "macos")]
    let launch = super::super::ab::Switch::LoadedEntries.enabled(launch);
    launch
}

/// Whether nothing but the title's memory fills `t`. What the GPU writes is loaded before its work as without
/// the switch ([`Title::load_before_gpu_writes`]).
pub(super) fn from_memory_alone<B: ResourceBackend>(t: &Tracked<B>) -> bool {
    !t.gpu_written
        && !t.barrier_owned
        && t.info.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) == 0
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// The level of the host texture of `key` that its last view shows first, if there is a texture that only
    /// memory fills and that level was all zero when it was read, or was not read yet.
    pub(super) fn empty_level(&self, key: usize) -> Option<u32> {
        let t = self
            .textures
            .get(&self.owner_of(key))
            .filter(|t| from_memory_alone(t))?;
        let shown = self.shown_levels.get(&key).map(|s| usize::from(s.last));
        let level = shown.unwrap_or(0).max(t.dropped).min(31) as u32;
        // Of a texture whose views are not noted any level will do.
        let filled = if shown.is_some() {
            t.uploaded_mips >> level & 1 != 0
        } else {
            t.uploaded_mips != 0
        };
        (t.last.is_none() || !filled).then_some(level)
    }

    /// Whether placed texture `key` was read and has nothing yet at the level its view shows, for less than
    /// [`PATIENCE`] frames.
    pub(super) fn reads_empty(&mut self, key: usize) -> bool {
        if !on() || self.empty_level(key).is_none() || self.waits_for_sync(key) {
            return false;
        }
        let now = crate::frame::current();
        now.wrapping_sub(*self.empty.entry(key).or_insert(now)) < PATIENCE
    }

    fn waits_for_sync(&self, key: usize) -> bool {
        self.textures
            .get(&self.owner_of(key))
            .is_some_and(|t| t.last.is_none() && from_memory_alone(t))
    }

    /// Whether the view that entry `handle` got waits until placed texture `key` is read.
    pub(in crate::native) fn hold_entry(&mut self, key: usize, handle: u64) -> bool {
        let waits = is_placed_key(key) && on() && self.waits_for_sync(key);
        if waits && self.held_entries.get(&handle).is_none_or(|h| h.0 != key) {
            #[cfg(target_os = "macos")]
            count(Metric::EntriesHeld, 1);
            self.held_entries
                .insert(handle, (key, crate::frame::current()));
        }
        waits
    }

    /// Writes the entries held back, before the work of a submission whose sync is done.
    pub(in crate::native) fn show_loaded(&mut self) {
        if self.held_entries.is_empty() && self.empty.is_empty() {
            return;
        }
        #[cfg(target_os = "macos")]
        let _loaded = baremetal_metal::frame_time::stream_timer(Metric::StreamLoaded);
        let held = std::mem::take(&mut self.held_entries);
        let now = crate::frame::current();
        let mut read: FastSet<usize> = held
            .values()
            .map(|h| self.owner_of(h.0))
            .filter(|k| self.unloaded.contains(k))
            .collect();
        #[cfg(target_os = "macos")]
        count(Metric::EntriesLate, read.len() as u64);
        let filled = self
            .empty
            .iter()
            .filter(|&(&k, &since)| now.wrapping_sub(since) < PATIENCE && self.has_bytes_now(k));
        let filled: Vec<usize> = filled.map(|(&k, _)| self.owner_of(k)).collect();
        #[cfg(target_os = "macos")]
        count(Metric::TexturesFilled, filled.len() as u64);
        read.extend(filled);
        if !read.is_empty() {
            #[cfg(target_os = "macos")]
            let _load = baremetal_metal::frame_time::stream_timer(Metric::StreamLoadNow);
            self.load_with(read.into_iter().collect(), super::late_batch::mode());
        }
        // What has contents by now is new when it reads empty again; those that stay empty are looked up once a frame.
        let all = std::mem::replace(&mut self.empty_checked, now) != now;
        let done = self.empty.iter().filter(|&(&k, &since)| {
            (all || now.wrapping_sub(since) < PATIENCE) && self.empty_level(k).is_none()
        });
        for key in done.map(|(&k, _)| k).collect::<Vec<_>>() {
            self.empty.remove(&key);
        }
        #[cfg(target_os = "macos")]
        let (slots, _why) = (self.make_held_resident(&held), because(Why::Loaded));
        #[cfg(target_os = "macos")]
        let _mirror = super::late_batch::timer(Metric::LoadedMirrorTime);
        for (handle, (key, since)) in held {
            // Notes it for the next submissions to look at again.
            self.reads_empty(key);
            #[cfg(target_os = "macos")]
            maximum(Metric::EntriesHeldFor, now.saturating_sub(since));
            if let Err(e) = self.host.mirror_expected(handle, None) {
                tracing::debug!(error = %e, handle, "an entry held back was not written");
            }
        }
        #[cfg(target_os = "macos")]
        drop(_mirror);
        #[cfg(target_os = "macos")]
        for slot in slots {
            self.free_slot(slot);
        }
    }

    /// Whether memory has something by now where the view of `key` starts.
    fn has_bytes_now(&self, key: usize) -> bool {
        let Some(t) = self.textures.get(&self.owner_of(key)) else {
            return false;
        };
        let at = self
            .empty_level(key)
            .and_then(|level| mip_sample_offset(&t.info.layout, t.info.size, level));
        at.is_some_and(|at| {
            let mut bytes = [0; PROBE_SAMPLE];
            let n = PROBE_SAMPLE.min(t.info.size - at);
            read_into(
                Some(&self.host.memory()),
                t.info.memory as usize + at,
                &mut bytes[..n],
                t.partial,
            );
            !is_all_zero(&bytes[..n])
        })
    }

    /// Entries still held back when a submission has its work: must stay 0.
    #[cfg(target_os = "macos")]
    pub(super) fn count_overdue(&self) {
        count(Metric::EntriesOverdue, self.held_entries.len() as u64);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::{PATIENCE, UNORDERED_ACCESS};
    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::{TextureInfo, switch};

    /// Memory of `info` gets `byte` everywhere.
    fn fill(info: &TextureInfo, byte: u8) {
        // SAFETY: a texture of this description lies in the memory of the test's `CoveredCopies`.
        unsafe { std::ptr::write_bytes(info.memory.cast_mut(), byte, info.size) }
    }

    /// An entry shows a texture and gets the view of another one of its kind: it goes on showing the first until the
    /// second is read, by the sync or, if that is over, before the work. The work, which looks at the entries of its
    /// tables itself, gets the second one in each case, all zero or not.
    #[test]
    fn an_entry_keeps_its_texture_until_the_next_one_is_read() {
        let _on = switch::force(switch::LOADED_ENTRIES);
        for (sync, zero) in [(true, false), (false, false), (true, true), (false, true)] {
            let mut f = CoveredCopies::new();
            let old = f.place(0, 32);
            f.title.sync_dirty();
            let heap = f.show(old);
            assert!(!f.title.hold_entry(old, heap.start), "it is loaded");
            let (address, new, info) = f.placed(0x8000, 32, 1);
            if zero {
                fill(&info, 0);
            }
            f.title.placed_view(address, new, 1, info, 0, true);
            f.write_view(new, 0, 1);
            assert!(f.title.hold_entry(new, heap.start) && heap.shows_texture(old));
            if sync {
                f.title.sync_dirty();
                assert!(heap.shows_texture(old), "the sync alone changes no entry");
            }
            f.title.show_loaded();
            assert!(heap.shows_texture(new) && f.title.held_entries.is_empty());
            f.title
                .submit_synced(1, vec![(CoveredCopies::list(&heap), vec![])]);
            assert!(heap.shows_texture(new) && f.title.held_entries.is_empty());
            assert!(zero || f.title.uploads_of(new) == 1);
            assert_eq!(f.title.empty.contains_key(&new), zero);
            assert!(!f.title.hold_entry(new, heap.start), "it is read");
        }
    }

    /// Memory that was all zero when a texture was read is looked at again by each submission, for some frames.
    #[test]
    fn a_texture_that_reads_zero_is_read_again_before_the_next_work() {
        let _on = switch::force(switch::LOADED_ENTRIES);
        for given_up in [false, true] {
            let mut f = CoveredCopies::new();
            let old = f.place(0, 32);
            let heap = f.show(old);
            let (address, new, info) = f.placed(0x8000, 16, 1);
            fill(&info, 0);
            f.title.placed_view(address, new, 1, info.clone(), 0, true);
            assert!(f.title.hold_entry(new, heap.start));
            f.title.show_loaded();
            f.title.show_loaded();
            let read = f.title.uploads_of(new);
            fill(&info, 0x44);
            if given_up {
                *f.title.empty.get_mut(&new).unwrap() =
                    crate::frame::current().wrapping_sub(PATIENCE);
            }
            f.title.show_loaded();
            assert_eq!(f.title.uploads_of(new) > read, !given_up);
            assert_eq!(f.title.empty_level(new).is_some(), given_up);
            assert_eq!(f.title.empty.is_empty(), !given_up);
        }
    }

    /// The view of a texture that the GPU writes goes into its entry at once, and nothing here reads its memory.
    #[test]
    fn what_the_gpu_writes_is_left_alone() {
        let _on = switch::force(switch::LOADED_ENTRIES);
        let mut f = CoveredCopies::new();
        let old = f.place(0, 32);
        let heap = f.show(old);
        let (address, new, mut info) = f.placed(0x8000, 16, 1);
        info.flags = UNORDERED_ACCESS;
        f.title.placed_view(address, new, 1, info, 0, true);
        assert!(!f.title.hold_entry(new, heap.start) && !f.title.reads_empty(new));
        let written = f.place(0xa000, 16);
        f.title.gpu_written(written);
        assert!(!f.title.hold_entry(written, heap.start) && !f.title.reads_empty(written));
        f.title.show_loaded();
        assert_eq!(
            (f.title.uploads_of(new), f.title.uploads_of(written)),
            (0, 0)
        );
    }
}

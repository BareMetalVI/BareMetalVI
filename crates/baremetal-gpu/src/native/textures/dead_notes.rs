//! Forgets given-up placed textures that nothing can name any more.
//!
//! A texture given up, or never named, leaves a note ([`Title::pending`]) to make it from if an entry names it later.
//! A placed one has no object the title releases, so its note went only when the title placed another description at the
//! very same address or freed the pool: a drive left about 4,600 a minute, near 1 KiB each with what the other tables
//! hold by the same key. The views tell when it is over: a key comes from a view's record, and `BAREMETAL_VIEWS_RECLAIM`
//! frees a view once two sweeps found its record in no heap. With the last view of a texture freed, only a new
//! placement can name it, and that brings the description along.

use baremetal_backend::resources::PresentBackend;
use baremetal_metal::frame_time::{Metric, count};

use super::super::host::DescriptorBackend;
use super::{Title, is_placed_key};

/// Notes a sync checks, one after the other: all of them within some seconds.
const CHECKS: usize = 128;

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(super) fn drop_dead_notes(&mut self) {
        if !crate::descriptor::reclaim::on() || self.budget.frame_names.in_flight {
            return;
        }
        if self.note_queue.is_empty() {
            self.note_queue = self.host.gone_keys();
            self.note_queue.extend(self.pending.keys());
            self.note_queue.retain(|&k| is_placed_key(k));
        }
        let mut keys = self
            .note_queue
            .split_off(self.note_queue.len().saturating_sub(CHECKS));
        crate::descriptor::keep_unnamed(&mut keys, |k| {
            self.pending.get(&k).map(|i| i.memory as u64)
        });
        for key in keys {
            // Made again since, or let go with what the GPU drew: title memory does not have that.
            if self.host.knows(key)
                || self.let_go.is_gone(key)
                || self.shared_by_view.contains_key(&key)
            {
                continue;
            }
            if let Some(address) = self.pending.get(&key).map(|i| i.memory as u64) {
                if self.unseen.get(&address).is_some_and(|u| u.0 == key) {
                    continue;
                }
                if self.placed.get(&address).is_some_and(|p| p.0 == key) {
                    self.placed.remove(&address);
                    self.forget_placed_size(address);
                }
                self.texture_released(key);
                count(Metric::NotesGone, 1);
            }
            self.shown_levels.remove(&key);
            self.host.forget_given_up(key);
            self.notes_gone.insert(key);
        }
        // Once a round, not at each sync: it goes through the whole history.
        if self.note_queue.is_empty() {
            let gone = std::mem::take(&mut self.notes_gone);
            self.covered_history.forget(&gone);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::descriptor::{View, reclaim, record, sweep_views_of};
    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::placed_key;

    /// The record of a view of the texture that [`CoveredCopies::placed`] describes.
    fn view(address: u64, size: u32) -> View {
        let mut words = [0; 16];
        (words[10], words[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, [size; 14], words)
    }

    #[test]
    fn without_reclaim_no_queue_is_built() {
        let mut f = CoveredCopies::new();
        for at in 0..=super::CHECKS {
            let (_, key, info) = f.placed(at * 0x100, 32, 1);
            f.title.pending.insert(key, info);
        }
        let _off = reclaim::force(false);
        f.title.drop_dead_notes();
        assert!(f.title.note_queue.is_empty());
    }

    #[test]
    fn an_old_record_keeps_the_replacement_guard() {
        let mut f = CoveredCopies::new();
        let (address, old, info) = f.placed(0, 16, 1);
        let (_, new, replacement) = f.placed(0, 32, 1);
        let mut slot = [0u32; 8];
        let _on = reclaim::force(true);
        record(slot.as_mut_ptr() as u64, view(address, 16));
        record(slot.as_mut_ptr() as u64, view(address, 32));
        f.title.placed.insert(address, (new, 1));
        f.title.pending.insert(new, replacement);
        sweep_views_of(new);
        f.title.drop_dead_notes();
        f.title.placed_view(address, old, 1, info, 0, false);
        assert!(!f.title.host.knows(old));
        assert_eq!(f.title.placed[&address].0, new);
        sweep_views_of(old);
        f.title.drop_dead_notes();
        assert!(!f.title.placed.contains_key(&address));
    }

    #[test]
    fn a_forgotten_placement_leaves_no_exemption() {
        let mut f = CoveredCopies::new();
        let (address, key, info) = f.placed(0, 32, 1);
        let (_, other, _) = f.placed(0x100, 32, 1);
        f.title.placed.insert(address, (key, 1));
        f.title.pending.insert(key, info);
        f.title.covered_history.exempt(other, key);
        let _on = reclaim::force(true);
        f.title.drop_dead_notes();
        assert!(f.title.covered_history.placed_over(other, key));
    }

    /// Textures placed over one another at ever new addresses: once the title's heaps name the old ones no more,
    /// no table keeps anything of them. One whose record is still there keeps its note and is made from it.
    #[test]
    fn given_up_textures_that_no_view_shows_are_forgotten() {
        let mut f = CoveredCopies::new();
        let _on = reclaim::force(true);
        let mut slot = [0u32; 8];
        let mut old = Vec::new();
        for i in 0..32 {
            let (address, key, _) = f.placed(i * 0x100, 32, 1);
            record(slot.as_mut_ptr() as u64, view(address, 32));
            assert_eq!(key, placed_key(address, &[32; 14]));
            f.place(i * 0x100, 32);
            f.show(key);
            old.push(key);
        }
        let last = old.pop().unwrap();
        for _ in 0..4 {
            f.title.sync_dirty();
        }
        assert_eq!(f.title.pending.len(), 31, "all but the last are given up");
        let kept = old.pop().unwrap();
        for &key in &old {
            sweep_views_of(key);
        }
        for _ in 0..4 {
            f.title.sync_dirty();
        }
        assert_eq!(f.title.pending.keys().collect::<Vec<_>>(), [&kept]);
        assert_eq!((f.title.placed.len(), f.title.placed_sizes.len()), (2, 2));
        assert!(f.title.shown_levels.len() <= 2);
        assert!(f.title.host.gone_keys().iter().all(|k| *k == kept));
        assert!(old.iter().all(|&k| !f.title.host.is_covered(k)) && f.title.host.is_covered(kept));
        assert!(f.title.host.knows(last));
        // The title places a forgotten one again: made as if for the first time, and shown.
        assert_eq!(f.place(0, 32), old[0]);
        f.show(old[0]);
        f.title.sync_dirty();
        assert_eq!(f.title.uploads_of(old[0]), 1);
        assert!(f.title.bring_back(kept).is_some() && f.title.host.knows(kept));
        sweep_views_of(kept);
        sweep_views_of(last);
    }
}

//! `BAREMETAL_GROWN_RESIDENT`: a texture made again is resident before the title's entries show it.
//! `BAREMETAL_LOADED_RESIDENT`: so is one that entries were held back for until it was read (`loaded.rs`).
//!
//! The GPU reads an entry when a shader runs, so work under way reads what [`Title::show_grown`] and
//! [`Title::show_loaded`] write there, too. What an entry names joins the heap's residency set only as the
//! next command buffer uses the heap, and the texture before leaves it then. Between the two that work finds
//! a texture under its entry that is not resident (a guess, not shown yet: it reads zero, and a thing is
//! black or missing in one picture).
//!
//! `1`: an entry that no shader reads names the new texture, the set is committed, and only then do the
//! title's entries change. Work under way sees a texture that joined so (measured outside the title, 12 of 12
//! rounds). Another such entry keeps the texture before in the set until the work sent by then is done: a
//! shader may have read the title's entry already. `verify`: all goes as without the switch, and `grown_early`
//! (`loaded_early`) counts the textures (entries) shown while such work ran.

use std::collections::VecDeque;
use std::rc::Rc;

use baremetal_backend::resources::{GraphicsBackend, HeapKind, PresentBackend};
use baremetal_core::fast_hash::{HashMap, HashSet};
use baremetal_core::switches::{GROWN_RESIDENT, LOADED_RESIDENT};
use baremetal_metal::{
    frame_time::{Metric, Timer, count, maximum},
    gfx::{Why, because},
};

use super::super::host::DescriptorBackend;
use super::super::list::NativeHeap;
use super::super::{ab::Switch, addr};
use super::{Title, names::Mode};

pub(in crate::native) struct Resident {
    /// What the switches say at launch.
    grown: Mode,
    loaded: Mode,
    /// The textures shown before that running work may still read, oldest first.
    before: VecDeque<Before>,
    /// Of the `slots` made so far, those that name nothing.
    free: Vec<usize>,
    slots: usize,
}

struct Before {
    /// Behind the work that may read it.
    mark: u64,
    slot: usize,
    /// The frame in which the entries left it.
    since: u64,
    kib: u64,
}

impl Default for Resident {
    fn default() -> Self {
        Self {
            grown: Mode::of(&GROWN_RESIDENT.value()),
            loaded: Mode::of(&LOADED_RESIDENT.value()),
            before: VecDeque::new(),
            free: Vec::new(),
            slots: 0,
        }
    }
}

/// The mode that `switch`, `at_launch`, has now.
fn now(switch: Switch, at_launch: Mode) -> Mode {
    let launch = at_launch != Mode::Off;
    match switch.enabled(launch) {
        false => Mode::Off,
        true if launch => at_launch,
        true => Mode::On,
    }
}

/// Where `heap` has slot `slot`: down from its null views. The light views have theirs at the other
/// end of the entries that no shader reads (`light_views.rs`).
fn spare<B: GraphicsBackend>(heap: &NativeHeap<B>, slot: usize) -> Option<usize> {
    let at = (baremetal_shader::emit::NULL_BUFFER_VIEW as usize).checked_sub(2 + slot)?;
    let unread = heap.count + addr::active_reserved();
    (heap.kind == HeapKind::Resource && addr::fits(heap.count) && at >= unread).then_some(at)
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// A slot that `write` fills in every heap.
    fn set_aside(&mut self, write: impl Fn(&B, &NativeHeap<B>, usize)) -> usize {
        let _why = because(Why::Aside);
        let resident = &mut self.grown_resident;
        let slot = resident.free.pop().unwrap_or_else(|| {
            resident.slots += 1;
            resident.slots - 1
        });
        for heap in self.host.heaps.borrow().iter() {
            match spare(heap, slot) {
                Some(at) => write(&self.host.backend, heap, at),
                None => count(
                    Metric::ResidentNoRoom,
                    u64::from(heap.kind == HeapKind::Resource),
                ),
            }
        }
        slot
    }

    /// A slot that names `texture` in every heap.
    fn set_texture_aside(&mut self, texture: &B::Texture) -> usize {
        self.set_aside(|backend, heap, at| backend.write_texture(&heap.heap, at, texture, 0.0))
    }

    pub(super) fn free_slot(&mut self, slot: usize) {
        for heap in self.host.heaps.borrow().iter() {
            if let Some(at) = spare(heap, slot) {
                self.host.backend.clear_entry(&heap.heap, at);
            }
        }
        self.grown_resident.free.push(slot);
    }

    /// Frees what is not read any more. Then, if `n` things are about to change and running work is to be spared that,
    /// the mark behind that work.
    fn work_to_spare(
        &mut self,
        mode: Mode,
        n: usize,
        [resident, early]: [Metric; 2],
    ) -> Option<u64> {
        while let Some(&Before { mark, slot, .. }) = self.grown_resident.before.front()
            && self.host.backend.work_done(mark)
        {
            self.grown_resident.before.pop_front();
            self.free_slot(slot);
        }
        let before = &self.grown_resident.before;
        if let Some(oldest) = before.front() {
            maximum(Metric::GrownWaits, before.len() as u64);
            maximum(Metric::GrownWaitsKib, before.iter().map(|b| b.kib).sum());
            maximum(
                Metric::GrownWaitsFor,
                crate::frame::current().saturating_sub(oldest.since),
            );
        }
        if n == 0 {
            return None;
        }
        let mark = self
            .host
            .backend
            .work_mark()
            .filter(|&mark| !self.host.backend.work_done(mark))?;
        match mode {
            Mode::Off => None,
            Mode::Verify => {
                count(early, n as u64);
                None
            }
            Mode::On => {
                count(resident, n as u64);
                Some(mark)
            }
        }
    }

    /// The textures `new` and what is `before` in slots (with its KiB) are resident from here on: the latter until the work
    /// before `mark` is done, the former until the slots returned are freed, once the entries have changed.
    fn join(&mut self, mark: u64, new: &[Rc<B::Texture>], before: Vec<(usize, u64)>) -> Vec<usize> {
        let slots = new
            .iter()
            .map(|texture| self.set_texture_aside(texture))
            .collect();
        let since = crate::frame::current();
        self.grown_resident
            .before
            .extend(before.into_iter().map(|(slot, kib)| Before {
                mark,
                slot,
                since,
                kib,
            }));
        for heap in self.host.heaps.borrow().iter() {
            self.host.backend.join_heap(&heap.heap);
        }
        slots
    }

    /// The entries of `owners` are about to change to the textures these have now. Returns the slots to
    /// free once they have.
    pub(super) fn make_grown_resident(&mut self, owners: &[usize]) -> Vec<usize> {
        // The way of a blank texture to its own rests on it.
        let mode = if self.blank_share.on() {
            Mode::On
        } else {
            now(Switch::GrownResident, self.grown_resident.grown)
        };
        let Some(mark) = self.work_to_spare(
            mode,
            owners.len(),
            [Metric::GrownResident, Metric::GrownEarly],
        ) else {
            return Vec::new();
        };
        let _join = Timer::new(Metric::GrownJoin);
        let new: Vec<_> = owners
            .iter()
            .filter_map(|owner| self.textures.get(owner))
            .map(|t| t.texture.clone())
            .collect();
        let old: Vec<_> = owners
            .iter()
            .filter_map(|&owner| self.host.texture_at(owner))
            .collect();
        let before = old
            .iter()
            .map(|t| {
                (
                    self.set_texture_aside(t),
                    self.host.backend.texture_bytes(t) >> 10,
                )
            })
            .collect();
        self.join(mark, &new, before)
    }

    /// Entries that show nothing are about to show the texture of `key`, which had been let go. Returns the slots to free
    /// once they do.
    pub(super) fn make_again_resident(&mut self, key: usize) -> Vec<usize> {
        let Some(mark) =
            self.work_to_spare(Mode::On, 1, [Metric::GrownResident, Metric::GrownEarly])
        else {
            return Vec::new();
        };
        let _join = Timer::new(Metric::GrownJoin);
        let texture = self.textures[&key].texture.clone();
        self.join(mark, &[texture], Vec::new())
    }

    /// The entries `held` back ([`Title::hold_entry`]) are about to show the textures of their keys. Returns the slots to
    /// free once they do.
    pub(super) fn make_held_resident(&mut self, held: &HashMap<u64, (usize, u64)>) -> Vec<usize> {
        let mode = now(Switch::LoadedResident, self.grown_resident.loaded);
        let Some(mark) = self.work_to_spare(
            mode,
            held.len(),
            [Metric::LoadedResident, Metric::LoadedEarly],
        ) else {
            return Vec::new();
        };
        let _join = Timer::new(Metric::LoadedJoin);
        // The host has the new textures under their keys already: what was shown before is in the entries alone.
        let (mut before, mut seen) = (Vec::new(), HashSet::default());
        for &handle in held.keys() {
            let Some((heap, index)) = self.host.heap_at(handle) else {
                continue;
            };
            let shows = heap.owner(index);
            // An image has a texture and no address.
            let Some([0, texture, _]) = self.host.backend.argument_words(&heap.heap, shows) else {
                continue;
            };
            if texture != 0 && seen.insert((heap.start, texture)) {
                let old = self.host.backend.capture_descriptor(&heap.heap, shows);
                let slot = self.set_aside(|backend, other, at| {
                    if other.start == heap.start {
                        backend.write_descriptor(&other.heap, at, &old);
                    }
                });
                before.push((slot, 0));
            }
        }
        let keys: HashMap<usize, usize> = held
            .values()
            .map(|&(key, _)| (self.owner_of(key), key))
            .collect();
        let new: Vec<_> = keys
            .values()
            .filter_map(|&key| self.host.texture_at(key))
            .collect();
        self.join(mark, &new, before)
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, spare};
    use crate::native::host::mirror_tests::CoveredCopies;
    use crate::native::textures::switch;

    /// The entry of `f` has gone from texture `old` to `new` while the work behind mark 4 and before mark 7 was under way.
    fn check(f: &mut CoveredCopies, old: usize, mode: Mode) {
        let heap = f.title.host.heaps.borrow()[0].clone();
        let new = f.entry(&heap).0;
        assert!(new != old, "shown at once");
        // The textures named by the title's entries, and by those no shader reads.
        let first = spare(&heap, 10).unwrap();
        let named = |entries: &[(usize, usize)], aside: bool| {
            let of = entries.iter().filter(|e| (e.0 >= first) == aside);
            let mut of: Vec<_> = of.map(|e| e.1).filter(|t| [old, new].contains(t)).collect();
            of.sort_unstable();
            of
        };
        let joins = f.title.host.backend.joins.take();
        if mode != Mode::On {
            assert!(joins.is_empty() && f.title.grown_resident.slots == 0);
            return;
        }
        let [join] = &joins[..] else {
            panic!("one commit for all: {joins:?}")
        };
        assert_eq!(named(join, false), [old], "the entry changes after it");
        assert_eq!(named(join, true), [old, new], "both are resident from it");
        for (next, done, kept) in [(7, 4, &[old][..]), (9, 6, &[old]), (9, 7, &[])] {
            f.title.host.backend.work.set(Some((next, done)));
            f.title.show_grown();
            let now: Vec<_> = heap.heap.borrow().iter().map(|(&i, e)| (i, e.0)).collect();
            assert_eq!(named(&now, true), kept, "with all before {done} done");
        }
        assert_eq!(f.title.grown_resident.free.len(), 2);
        let joins = f.title.host.backend.joins.take();
        assert!(joins.is_empty(), "no commit without a new texture");
    }

    #[test]
    fn a_texture_made_again_is_resident_before_an_entry_shows_it() {
        let _on = switch::force(switch::SHOWN_LEVELS);
        for mode in [Mode::Off, Mode::Verify, Mode::On] {
            let mut f = CoveredCopies::new();
            f.title.grown_resident.grown = mode;
            let key = f.place_from(0, 64, 4, 1);
            f.title.sync_dirty();
            let heap = f.show_from(key, 1, 3);
            let old = f.entry(&heap).0;
            f.title.host.backend.work.set(Some((7, 4)));
            f.place_from(0, 64, 4, 0);
            f.show_from(key, 0, 4);
            f.title.sync_dirty();
            assert_eq!(f.entry(&heap).0, *f.title.textures[&key].texture);
            // `BAREMETAL_BLANK_SHARE=1` takes this way whatever the switch says.
            let mode = if f.title.blank_share.on() {
                Mode::On
            } else {
                mode
            };
            check(&mut f, old, mode);
        }
    }

    #[test]
    fn a_texture_read_for_an_entry_held_back_is_resident_before_that_shows_it() {
        let _on = switch::force(switch::LOADED_ENTRIES);
        for mode in [Mode::Off, Mode::Verify, Mode::On] {
            let mut f = CoveredCopies::new();
            f.title.grown_resident.loaded = mode;
            let key = f.place(0, 32);
            f.title.sync_dirty();
            let heap = f.show(key);
            let old = f.entry(&heap).0;
            f.title.host.backend.work.set(Some((7, 4)));
            let key = f.place(0x8000, 32);
            f.write_view(key, 0, 1);
            assert!(f.title.hold_entry(key, heap.start));
            f.title.sync_dirty();
            f.title.show_loaded();
            assert_eq!(f.entry(&heap).0, *f.title.textures[&key].texture);
            check(&mut f, old, mode);
        }
    }
}

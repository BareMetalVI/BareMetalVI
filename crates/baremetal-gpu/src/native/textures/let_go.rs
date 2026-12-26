//! `BAREMETAL_TARGETS_LET_GO`: render targets that nothing names any more give their memory back.
//!
//! The title makes targets for all it can draw and uses a part of them. Each of ours is a texture of its own, so an idle one
//! costs its full size. The console keeps a target's bytes in the title's memory, we do not: only one that holds what a new
//! one does, zeros, can go and be made again without a trace. Its bytes say whether it does. The notes of what wrote it are
//! not enough for colour, as they miss a pixel shader's writes through views. Depth cannot be read by the processor, so it
//! goes by the notes: never drawn into, cleared or copied into, and never shown for unordered access.
//!
//! Attachments, copies, clears and indices in constants name a target through [`Title::realize`], which makes it again. What
//! the tables name is read for the first submission of a picture only, so targets about to go are watched first: every
//! submission's names are read until the work sent before that has finished and their bytes were looked at. No work under way
//! names them then. A submission whose tables name one later has it again itself ([`NativeHost::make_let_go_again`]), also
//! where a program takes the texture it writes from the heap at an index in a buffer. If such an index is not known, it may
//! be that of any target that an entry shows for unordered access: these stay while such programs run, and are made again for
//! the first one.
//!
//! shortcut: what the title's processor writes to a target's memory is not looked for, as we do not show it either
//! (`BAREMETAL_SCAN_TARGETS` is off); with that on, a write while the target is gone is lost.
//!
//! [`NativeHost::make_let_go_again`]: super::super::host::NativeHost::make_let_go_again

use std::rc::Rc;
use std::sync::mpsc::{Receiver, TryRecvError};

use baremetal_backend::resources::PresentBackend;
use baremetal_core::fast_hash::HashMap;
use baremetal_core::switches::TARGETS_LET_GO;
use baremetal_metal::frame_time::{Metric, count, maximum};

use super::super::host::DescriptorBackend;
use super::Title;

/// The pictures from one watch to the next.
const EVERY: u64 = 64;
/// About how many bytes are looked at together: the look takes milliseconds, and makes pages real that nothing has touched.
const AT_ONCE: u64 = 64 << 20;
/// The pictures of `verify`: in a drive half of what is idle for so long is not idle for 300.
const VERIFIED: u64 = 60;

pub(in crate::native) struct LetGo {
    /// For how many pictures nothing has named a target that may go. `None`: none goes.
    pub(super) after: Option<u64>,
    /// None goes. What would is noted instead, and must hold zeros still when something names it next.
    pub(super) verify: bool,
    /// The render targets that are there.
    targets: HashMap<usize, Target>,
    /// Those that are not, with the bytes they took.
    gone: HashMap<usize, u64>,
    watched: Option<Watched>,
    /// This picture, the one of the next watch, and the last in which a program picked a texture to write that is not known.
    now: u64,
    next: u64,
    picked: Option<u64>,
}

struct Target {
    /// The picture that last named it.
    named: u64,
    /// It held something when it was looked at, and nothing has named it since.
    holds: bool,
}

struct Watched {
    /// The idle targets not looked at yet, the one idle for longest last.
    keys: Vec<usize>,
    /// Behind the work whose names were not all read.
    mark: Option<u64>,
    /// Targets whose bytes are looked at, and whether each holds only zeros.
    look: Option<(Vec<usize>, Receiver<Vec<bool>>)>,
}

impl Default for LetGo {
    fn default() -> Self {
        let value = TARGETS_LET_GO.value();
        let verify = value == "verify";
        let after = if verify {
            VERIFIED
        } else {
            value.parse().unwrap_or(0)
        };
        Self {
            after: (after != 0).then_some(after),
            verify,
            targets: Default::default(),
            gone: Default::default(),
            watched: None,
            now: 0,
            next: 0,
            picked: None,
        }
    }
}

impl LetGo {
    /// Whether the names of every submission are needed.
    pub(super) fn reads_names(&self) -> bool {
        self.watched.is_some() || self.verify && !self.gone.is_empty()
    }

    /// Target `key` is not there any more.
    pub(super) fn forget(&mut self, key: usize) {
        self.targets.remove(&key);
        self.gone.remove(&key);
    }

    pub(super) fn is_gone(&self, key: usize) -> bool {
        self.gone.contains_key(&key)
    }

    /// Whether nothing has happened since picture `last` for as long as a target must be idle.
    fn is_old(&self, last: u64) -> bool {
        self.after
            .is_some_and(|after| self.now.saturating_sub(last) >= after)
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Something names texture `key`, which is there.
    pub(super) fn target_named(&mut self, key: usize) {
        let Some(target) = self.let_go.targets.get_mut(&key) else {
            return;
        };
        *target = Target {
            named: self.let_go.now,
            holds: false,
        };
        if self.let_go.verify && self.let_go.gone.remove(&key).is_some() {
            count(Metric::TargetsMadeAgain, 1);
            if !self.is_as_made_anew(key) {
                count(Metric::TargetsLetGoWrong, 1);
                let what = self
                    .info_of(key)
                    .map(|i| (i.format, i.width, i.height, i.flags));
                tracing::warn!(
                    target = format!("{key:#x}"),
                    ?what,
                    "a target that would have been let go was written, and no name of it was seen"
                );
            }
        }
    }

    /// Whether target `key` holds what a new one does. Of depth that is not known.
    fn is_as_made_anew(&self, key: usize) -> bool {
        self.host.is_depth(key) || self.look_for_zeros(&[key]).recv() == Ok(vec![true])
    }

    fn look_for_zeros(&self, keys: &[usize]) -> Receiver<Vec<bool>> {
        self.host
            .backend
            .look_for_zeros(keys.iter().map(|key| &*self.textures[key].texture))
    }

    /// Texture `key` has just been made, `again` if it had been let go. Returns the slots to free once its entries show it
    /// ([`Title::free_slot`]).
    pub(super) fn target_made(&mut self, key: usize, again: bool) -> Vec<usize> {
        if self.let_go.after.is_none()
            || !self.info_of(key).is_some_and(|info| info.render_target())
        {
            return Vec::new();
        }
        self.let_go.gone.remove(&key);
        self.let_go.targets.insert(
            key,
            Target {
                named: self.let_go.now,
                holds: false,
            },
        );
        if !again {
            return Vec::new();
        }
        count(Metric::TargetsMadeAgain, 1);
        self.make_again_resident(key)
    }

    /// Once a picture, at its first submission, whose names are read: lets targets go that nothing has named for long enough.
    pub(super) fn let_targets_go(&mut self, frame: u64) {
        if self.let_go.after.is_none() {
            return;
        }
        self.let_go.now = frame;
        let (picked, any) = self.host.take_picked();
        if any {
            self.let_go.picked = Some(frame);
        }
        for key in picked {
            // Its program may have written it by now, so there is nothing left to verify.
            if self.let_go.verify {
                self.let_go.gone.remove(&key);
            }
            self.target_named(key);
        }
        maximum(
            Metric::TargetsLetGoMb,
            self.let_go.gone.values().sum::<u64>() >> 20,
        );
        if let Some(watched) = self.let_go.watched.take() {
            self.let_go.watched = self.go_on(watched);
        } else if frame >= self.let_go.next {
            self.let_go.next = frame + EVERY;
            self.let_go.watched = self.watch_idle();
        }
    }

    /// The next step of a watch. `None`: it is over.
    fn go_on(&mut self, mut watched: Watched) -> Option<Watched> {
        if let Some((keys, answer)) = watched.look.take() {
            match answer.try_recv() {
                Ok(zeros) => self.let_looked_at_go(keys.into_iter().zip(zeros)),
                Err(TryRecvError::Empty) => {
                    watched.look = Some((keys, answer));
                    return Some(watched);
                }
                // Nobody looks: they stay.
                Err(TryRecvError::Disconnected) => return None,
            }
        }
        let Some(mark) = watched.mark else {
            watched.mark = self.host.backend.work_mark();
            return watched.mark.is_some().then_some(watched);
        };
        if self.host.backend.work_done(mark) {
            let (mut keys, mut bytes) = (Vec::new(), 0);
            while bytes < AT_ONCE
                && let Some(key) = watched.keys.pop()
            {
                if self.is_idle(key) {
                    bytes += self.textures[&key].host_bytes;
                    keys.push(key);
                } else if self.heap_read_lately(key) {
                    // An index in a buffer names it, of which the bake keeps a note only meanwhile.
                    self.target_named(key);
                }
            }
            if keys.is_empty() {
                return None;
            }
            watched.look = Some((keys.clone(), self.look_for_zeros(&keys)));
        }
        Some(watched)
    }

    fn let_looked_at_go(&mut self, looked_at: impl Iterator<Item = (usize, bool)>) {
        let (mut went, mut bytes) = (0, 0);
        for (key, zeros) in looked_at {
            if !self.is_idle(key) {
                continue;
            }
            if zeros || self.host.is_depth(key) {
                bytes += self.let_target_go(key);
                went += 1;
            } else {
                self.keep_target(key);
            }
        }
        if went != 0 {
            let (gone, there) = (&self.let_go.gone, &self.let_go.targets);
            tracing::info!(
                went,
                mib = bytes >> 20,
                gone = gone.len(),
                gone_mib = gone.values().sum::<u64>() >> 20,
                there = there.len(),
                hold_something = there.values().filter(|t| t.holds).count(),
                "render targets let go"
            );
        }
    }

    /// The idle targets, to be watched, if there are any.
    fn watch_idle(&mut self) -> Option<Watched> {
        let let_go = &self.let_go;
        let old = let_go
            .targets
            .iter()
            .filter(|(key, t)| !t.holds && let_go.is_old(t.named) && !let_go.is_gone(**key));
        let mut old: Vec<_> = old
            .map(|(&key, t)| (std::cmp::Reverse(t.named), key))
            .collect();
        old.sort_unstable();
        let (mut keys, mut picked) = (Vec::new(), 0);
        for (_, key) in old {
            if !self.never_written(key) {
                self.keep_target(key);
            } else if self.may_be_picked(key) {
                picked += self.textures[&key].host_bytes;
            } else if self.is_idle(key) {
                keys.push(key);
            }
        }
        maximum(Metric::TargetsPickedMb, picked >> 20);
        (!keys.is_empty()).then_some(Watched {
            keys,
            mark: None,
            look: None,
        })
    }

    /// Whether target `key` is there, nothing has named it for long enough and nothing but our own tables holds it.
    fn is_idle(&self, key: usize) -> bool {
        self.let_go
            .targets
            .get(&key)
            .is_some_and(|t| self.let_go.is_old(t.named))
            && self.never_written(key)
            && !self.may_be_picked(key)
            && !self.heap_read_lately(key)
            && self.textures.get(&key).is_some_and(|t| {
                Rc::strong_count(&t.texture) == 2 + usize::from(self.host.is_depth(key))
                    && t.target_views.iter().all(|v| Rc::strong_count(&v.1) == 1)
            })
    }

    /// Whether nothing is known to have written target `key`.
    fn never_written(&self, key: usize) -> bool {
        self.textures
            .get(&key)
            .is_some_and(|t| !t.gpu_written && t.uploads == 0)
            && !(self.host.is_depth(key) && self.host.ever_unordered(key))
    }

    /// Whether target `key` may be one that a program picked to write and that is not known.
    fn may_be_picked(&self, key: usize) -> bool {
        self.let_go.picked.is_some_and(|at| !self.let_go.is_old(at))
            && self.host.ever_unordered(key)
    }

    /// Target `key` holds something, so it stays until something names it and leaves it alone again.
    fn keep_target(&mut self, key: usize) {
        if let Some(target) = self.let_go.targets.get_mut(&key) {
            target.holds = true;
            count(Metric::TargetsKeptForContents, 1);
        }
    }

    /// Gives up the texture of target `key`. Returns its bytes.
    fn let_target_go(&mut self, key: usize) -> u64 {
        let t = &self.textures[&key];
        let bytes = t.host_bytes;
        if !self.let_go.verify {
            let (info, desc) = (t.info.clone(), t.info.host_desc_without(t.dropped));
            self.host
                .let_target_go(key, desc.expect("it was made as this says"));
            self.texture_released(key);
            // Made again when something names it ([`Self::realize`]).
            self.pending.insert(key, info);
        }
        self.let_go.gone.insert(key, bytes);
        count(Metric::TargetsLetGo, 1);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::super::bake::{FastMode, Work};
    use super::super::names::Mode;
    use super::super::{DEPTH_STENCIL, RENDER_TARGET, UNORDERED_ACCESS};
    use super::*;
    use crate::descriptor::{View, forget, record};
    use crate::native::host::mirror_tests::{CoveredCopies, Recording};
    use crate::native::list::NativeHeap;
    use baremetal_formats::texture::Swizzle;

    /// An object of the title.
    const TARGET: usize = 0x53_0110_0000;
    /// Formats of the title.
    const COLOUR: u32 = 28;
    const DEPTH: u32 = 40;

    /// A target, which goes once nothing has named it for 10 pictures, and an entry that shows it.
    struct World {
        /// Its records stay where the heap has them.
        f: Box<CoveredCopies>,
        heap: Rc<NativeHeap<Recording>>,
        key: usize,
        picture: u64,
        /// What a list holds.
        held: Option<Rc<usize>>,
    }

    impl World {
        fn new(format: u32, flags: u32) -> Self {
            Self::of(TARGET, format, flags)
        }

        fn of(key: usize, format: u32, flags: u32) -> Self {
            let mut f = Box::new(CoveredCopies::new());
            let (.., mut info) = f.placed(0, 64, 1);
            (info.format, info.flags) = (format, flags);
            (f.title.let_go.after, f.title.let_go.verify) = (Some(10), false);
            f.title.host.backend.work.set(Some((1, 1)));
            f.title.texture_created(key, info);
            assert!(f.title.realize(key));
            let heap = f.show_from(key, 0, 1);
            if flags & UNORDERED_ACCESS != 0 {
                let mut uav = [0; 10];
                (uav[0], uav[1]) = (format, 4);
                record(heap.start, View::Unordered(key, 0, Some(uav)));
                f.title.host.mirror(heap.start).unwrap();
            }
            assert!(
                heap.shows_texture(key)
                    && f.title.host.ever_unordered(key) == (flags & UNORDERED_ACCESS != 0)
            );
            f.title.host.submit_picks(vec![], false);
            Self {
                f,
                heap,
                key,
                picture: 0,
                held: None,
            }
        }

        /// The first submission of the next picture, whose tables name `named`.
        fn picture(&mut self, named: &[usize]) {
            self.picture += 1;
            let t = &mut self.f.title;
            let names =
                t.names_for_frame(self.picture, Mode::On, |_| named.iter().copied().collect());
            t.keep_to_budget_for_frame(self.picture);
            t.finish_submission_names(names);
        }

        fn is_there(&self) -> bool {
            self.f.title.textures.contains_key(&self.key)
        }

        fn texture(&self) -> Rc<usize> {
            self.f.title.textures[&self.key].texture.clone()
        }

        /// Nothing names the target until it has gone.
        fn let_it_go(&mut self) {
            let (texture, live) = (Rc::downgrade(&self.texture()), self.f.title.budget.live);
            (0..75).for_each(|_| self.picture(&[]));
            assert!(
                !self.is_there() && texture.upgrade().is_none() && self.f.title.budget.live < live,
                "its memory is free"
            );
            assert!(
                self.f.title.let_go.is_gone(self.key)
                    && self.f.title.pending.contains_key(&self.key)
            );
            assert_eq!(self.heap.heap.borrow()[&0], (0, 0));
        }
    }

    impl Drop for World {
        fn drop(&mut self) {
            self.f.title.host.release_resource(self.key);
            self.f.title.texture_released(self.key);
            forget(self.key);
        }
    }

    #[test]
    fn a_table_that_names_a_target_let_go_has_it_again_at_once() {
        for flags in [RENDER_TARGET, RENDER_TARGET | UNORDERED_ACCESS] {
            let mut w = World::new(COLOUR, flags);
            w.let_it_go();
            w.f.title.host.mirror(w.heap.start).unwrap();
            assert_eq!(
                w.heap.heap.borrow()[&0],
                (0, 0),
                "all that a read without a write before would find"
            );
            w.f.title.host.submit_picks(vec![], false);
            let made =
                w.f.title
                    .host
                    .texture_at(TARGET)
                    .expect("made for this submission");
            assert_eq!(w.heap.heap.borrow()[&0].0, *made);
            // Notes of writes come before the sync at which the title takes it over.
            if flags & UNORDERED_ACCESS != 0 {
                w.f.title.gpu_written(TARGET);
            }
            w.f.title.sync_dirty();
            assert!(Rc::ptr_eq(&made, &w.texture()) && w.f.title.pending.is_empty());
            assert_eq!(w.heap.heap.borrow()[&0].0, *made);
            drop(made);
            // It may go again, but not if it was written.
            (0..135).for_each(|_| w.picture(&[]));
            assert_eq!(w.is_there(), flags & UNORDERED_ACCESS != 0);
        }
    }

    #[test]
    fn a_target_stays_that_holds_something_or_that_work_may_name() {
        // What happens before a picture. Of the 75 the 65th begins a watch, the 67th has the bytes looked at.
        let cases: [(&str, u32, u32, fn(&mut World)); 10] = [
            ("holds something", COLOUR, RENDER_TARGET, |w| {
                w.f.title
                    .host
                    .backend
                    .filled
                    .borrow_mut()
                    .extend([*w.texture()])
            }),
            ("noted as written", COLOUR, RENDER_TARGET, |w| {
                w.f.title.gpu_written(TARGET)
            }),
            (
                "depth, which nobody can look at, that a view may have written",
                DEPTH,
                DEPTH_STENCIL | UNORDERED_ACCESS,
                |_| {},
            ),
            ("a list holds it", COLOUR, RENDER_TARGET, |w| {
                w.held = Some(w.texture())
            }),
            (
                "work from before the watch is under way",
                COLOUR,
                RENDER_TARGET,
                |w| w.f.title.host.backend.work.set(Some((9, 8))),
            ),
            ("named now and then", COLOUR, RENDER_TARGET, |w| {
                if w.picture % 9 == 0 {
                    w.picture(&[TARGET])
                }
            }),
            ("named while it is watched", COLOUR, RENDER_TARGET, |w| {
                if w.picture == 65 {
                    w.f.title.realize(TARGET);
                }
            }),
            (
                "named while its bytes are looked at",
                COLOUR,
                RENDER_TARGET,
                |w| {
                    if w.picture == 67 {
                        w.f.title.target_named(TARGET);
                    }
                },
            ),
            (
                "a program picks it to write",
                COLOUR,
                RENDER_TARGET | UNORDERED_ACCESS,
                |w| {
                    w.f.title
                        .host
                        .submit_picks(vec![(w.heap.clone(), 0)], false)
                },
            ),
            (
                "it may be what a program picks",
                COLOUR,
                RENDER_TARGET | UNORDERED_ACCESS,
                |w| w.f.title.host.submit_picks(vec![], true),
            ),
        ];
        for (why, format, flags, before) in cases {
            let mut w = World::new(format, flags);
            for _ in 0..75 {
                before(&mut w);
                w.picture(&[]);
            }
            assert!(w.is_there(), "{why}");
            // A watch goes on once the work is done.
            w.f.title.host.backend.work.set(Some((9, 9)));
            (0..2).for_each(|_| w.picture(&[]));
            assert_eq!(w.is_there(), !why.starts_with("work"), "{why}");
        }
        World::new(DEPTH, DEPTH_STENCIL).let_it_go();
    }

    /// The entry of a target that is gone names nothing, so the program's write would be lost.
    #[test]
    fn a_program_that_picks_what_is_not_known_has_all_that_it_may_pick() {
        for flags in [RENDER_TARGET, RENDER_TARGET | UNORDERED_ACCESS] {
            let mut w = World::new(COLOUR, flags);
            w.let_it_go();
            w.f.title.host.submit_picks(vec![], true);
            let made = w.f.title.host.texture_at(TARGET);
            assert_eq!(
                made.is_some(),
                flags & UNORDERED_ACCESS != 0,
                "no entry lets it write the other"
            );
            assert_eq!(w.heap.heap.borrow()[&0].0, made.map_or(0, |t| *t));
            w.f.title.sync_dirty();
            assert_eq!(w.is_there(), flags & UNORDERED_ACCESS != 0);
        }
    }

    #[test]
    fn an_index_in_a_buffer_names_a_target_while_it_is_watched() {
        // The bake asks the object whether it is a texture.
        let memory = vec![0u32; 64 * 64];
        let object = crate::resource::test_texture_at(
            memory.as_ptr() as u64,
            (64, 64),
            1,
            COLOUR,
            Swizzle::LINEAR.0,
            RENDER_TARGET,
        );
        let mut w = World::of(object as usize, COLOUR, RENDER_TARGET);
        let named = |w: &mut World| {
            w.f.title.heap_read.clear();
            w.f.title.ensure_sources_with_fast(
                &w.heap.clone(),
                &[0],
                "",
                1,
                Work::Draws,
                None,
                FastMode::On,
            );
            w.f.title.heap_read_lately(w.key)
        };
        assert!(
            named(&mut w) && !named(&mut w),
            "found in place, it is not noted"
        );
        (0..65).for_each(|_| w.picture(&[]));
        assert!(w.f.title.let_go.reads_names() && named(&mut w));
        (0..5).for_each(|_| w.picture(&[]));
        assert!(
            w.is_there()
                && !w.f.title.let_go.reads_names()
                && w.f.title.let_go.targets[&w.key].named > 65
        );
    }

    #[test]
    fn a_target_made_again_is_resident_before_an_entry_shows_it() {
        let mut w = World::new(COLOUR, RENDER_TARGET);
        w.let_it_go();
        w.f.title.host.backend.work.set(Some((7, 4)));
        w.f.title.host.backend.joins.take();
        assert!(w.f.title.realize(TARGET));
        let (made, joins) = (*w.texture(), w.f.title.host.backend.joins.take());
        let [join] = &joins[..] else {
            panic!("one commit: {joins:?}")
        };
        assert!(
            join.iter().any(|e| e.1 == made) && !join.contains(&(0, made)),
            "{join:?}"
        );
        assert_eq!(w.heap.heap.borrow()[&0].0, made);
    }

    #[test]
    fn verify_lets_none_go_and_finds_a_write_that_no_name_told_of() {
        let mut w = World::new(COLOUR, RENDER_TARGET);
        w.f.title.let_go.verify = true;
        assert!(!w.f.title.let_go.reads_names());
        (0..75).for_each(|_| w.picture(&[]));
        assert!(w.is_there() && w.f.title.let_go.is_gone(TARGET) && w.f.title.let_go.reads_names());
        assert!(w.f.title.is_as_made_anew(TARGET));
        w.f.title
            .host
            .backend
            .filled
            .borrow_mut()
            .insert(*w.texture());
        assert!(!w.f.title.is_as_made_anew(TARGET));
        w.picture(&[TARGET]);
        assert!(!w.f.title.let_go.is_gone(TARGET) && !w.f.title.let_go.reads_names());
        // One that a program picks is named too.
        w.f.title.host.backend.filled.borrow_mut().clear();
        (0..135).for_each(|_| w.picture(&[]));
        assert!(w.f.title.let_go.is_gone(TARGET));
        w.f.title
            .host
            .submit_picks(vec![(w.heap.clone(), 0)], false);
        w.picture(&[]);
        assert!(!w.f.title.let_go.is_gone(TARGET));
    }

    #[test]
    fn a_target_released_while_it_is_gone_leaves_nothing_behind() {
        let mut w = World::new(COLOUR, RENDER_TARGET | UNORDERED_ACCESS);
        w.let_it_go();
        w.f.title.host.release_resource(TARGET);
        w.f.title.texture_released(TARGET);
        let t = &w.f.title;
        assert!(t.let_go.gone.is_empty() && t.let_go.targets.is_empty() && t.pending.is_empty());
        t.host.mirror(w.heap.start).unwrap();
        w.f.title.host.submit_picks(vec![], true);
        assert!(w.f.title.host.texture_at(TARGET).is_none());
    }
}

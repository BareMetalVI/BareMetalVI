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
//! `BAREMETAL_TARGETS_PACK`: one that was drawn and that nothing has named for longer goes the same way, but what it holds is
//! packed first and is there again before any work can name it. It stays if it would keep more than half of its size, as do
//! depth, and what other textures are kept equal to. A view that the title places at its memory brings it back too.
//!
//! [`NativeHost::make_let_go_again`]: super::super::host::NativeHost::make_let_go_again

use std::rc::Rc;
use std::sync::mpsc::{Receiver, TryRecvError};

use baremetal_backend::resources::{Packed, PresentBackend};
use baremetal_core::fast_hash::HashMap;
use baremetal_core::switches;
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
    /// For how many pictures nothing has named a drawn target that is packed. `None`: none is.
    pub(super) pack: Option<u64>,
    /// None of these goes. It must hold what was packed still when something names it next.
    pub(super) pack_verify: bool,
    /// Those of `gone` that were packed.
    packed: HashMap<usize, Away>,
    /// What `pack_verify` compares with.
    compared: HashMap<usize, Packed>,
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

/// A packed target.
struct Away {
    /// The bytes it takes packed.
    bytes: u64,
    /// Where it lies in the title's memory, and its age among the textures there ([`super::Tracked::serial`]).
    at: usize,
    serial: u64,
    barrier_owned: bool,
}

struct Watched {
    /// The idle targets not looked at yet, the one idle for longest last.
    keys: Vec<usize>,
    /// Behind the work whose names were not all read.
    mark: Option<u64>,
    /// Targets whose bytes are looked at, since this picture.
    look: Option<(Vec<usize>, Look, u64)>,
}

enum Look {
    /// Whether each holds only zeros.
    Zeros(Receiver<Vec<bool>>),
    Pack(Receiver<Vec<Option<Packed>>>),
}

impl Default for LetGo {
    fn default() -> Self {
        let value = switches::TARGETS_LET_GO.value();
        let verify = value == "verify";
        let after = if verify {
            VERIFIED
        } else {
            value.parse().unwrap_or(0)
        };
        let pack = switches::TARGETS_PACK.value();
        let pack_verify = pack == "verify";
        let pack_after = if pack_verify {
            VERIFIED
        } else {
            pack.parse().unwrap_or(0)
        };
        Self {
            after: (after != 0).then_some(after),
            verify,
            pack: (after != 0 && pack_after != 0).then_some(pack_after),
            pack_verify: pack_verify || verify,
            packed: Default::default(),
            compared: Default::default(),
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
        self.watched.is_some() || self.verify && !self.gone.is_empty() || !self.compared.is_empty()
    }

    /// Target `key` is not there any more.
    pub(super) fn forget(&mut self, key: usize) {
        self.targets.remove(&key);
        self.gone.remove(&key);
        self.packed.remove(&key);
        self.compared.remove(&key);
    }

    pub(super) fn is_packed(&self, key: usize) -> bool {
        self.packed.contains_key(&key)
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
        if let Some(packed) = self.let_go.compared.remove(&key) {
            count(Metric::TargetsUnpacked, 1);
            if !(self.host.backend).holds_packed(&packed, &self.textures[&key].texture) {
                count(Metric::TargetsPackWrong, 1);
                let what = self
                    .info_of(key)
                    .map(|i| (i.format, i.width, i.height, i.flags));
                tracing::warn!(
                    target = format!("{key:#x}"),
                    ?what,
                    "a target that would have been packed was written, and no name of it was seen"
                );
            }
        }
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
        // The GPU's still, not the title's memory's.
        match self.let_go.packed.remove(&key) {
            Some(away) if away.barrier_owned => self.gpu_owned_by_barrier(key),
            Some(_) => self.gpu_written(key),
            None => {}
        }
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
            self.let_go.compared.remove(&key);
            self.target_named(key);
        }
        maximum(
            Metric::TargetsLetGoMb,
            self.let_go.gone.values().sum::<u64>() >> 20,
        );
        if !self.let_go.packed.is_empty() {
            let (gone, packed) = (&self.let_go.gone, &self.let_go.packed);
            let textures: u64 = packed.keys().map(|key| gone[key]).sum();
            let bytes = packed.values().map(|away| away.bytes).sum();
            maximum(Metric::TargetsPackedMb, textures >> 20);
            maximum(
                Metric::TargetsPackSavedMb,
                textures.saturating_sub(bytes) >> 20,
            );
        }
        if let Some(watched) = self.let_go.watched.take() {
            self.let_go.watched = self.go_on(watched);
        } else if frame >= self.let_go.next {
            self.let_go.next = frame + EVERY;
            self.let_go.watched = self.watch_idle();
        }
    }

    /// The next step of a watch. `None`: it is over.
    fn go_on(&mut self, mut watched: Watched) -> Option<Watched> {
        if let Some((keys, look, since)) = watched.look.take() {
            let answer = match &look {
                Look::Zeros(answer) => answer.try_recv().map(|zeros| {
                    zeros
                        .into_iter()
                        .map(|zeros| zeros.then_some(None))
                        .collect::<Vec<_>>()
                }),
                Look::Pack(answer) => answer
                    .try_recv()
                    .map(|packed| packed.into_iter().map(|p| p.map(Some)).collect()),
            };
            match answer {
                Ok(may_go) => self.let_looked_at_go(since, keys.into_iter().zip(may_go)),
                Err(TryRecvError::Empty) => {
                    watched.look = Some((keys, look, since));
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
            let written = watched.keys.last().is_some_and(|&key| self.is_drawn(key));
            while bytes < AT_ONCE
                && let Some(key) = watched.keys.pop_if(|key| self.is_drawn(*key) == written)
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
                return (!watched.keys.is_empty()).then_some(watched);
            }
            let look = if written {
                let textures = keys.iter().map(|key| &*self.textures[key].texture);
                Look::Pack(self.host.backend.pack_textures(textures))
            } else {
                Look::Zeros(self.look_for_zeros(&keys))
            };
            watched.look = Some((keys, look, self.let_go.now));
        }
        Some(watched)
    }

    /// Each target that was looked at since picture `since`, and what is to be kept of one that may go.
    fn let_looked_at_go(
        &mut self,
        since: u64,
        looked_at: impl Iterator<Item = (usize, Option<Option<Packed>>)>,
    ) {
        let (mut went, mut bytes) = (0, 0);
        for (key, may_go) in looked_at {
            // Named meanwhile, it may hold something else, however long the look took.
            if !self.is_idle(key) || self.let_go.targets[&key].named >= since {
                continue;
            }
            let depth = self.host.is_depth(key).then_some(None);
            if let Some(packed) = may_go.or(depth) {
                bytes += self.let_target_go(key, packed);
                went += 1;
            } else {
                if self.is_drawn(key) {
                    count(Metric::TargetsPackPoor, 1);
                }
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
            .filter(|(key, t)| !t.holds && let_go.is_old(t.named) && !let_go.is_gone(**key))
            .filter(|(key, _)| !let_go.compared.contains_key(key));
        let mut old: Vec<_> = old
            .map(|(&key, t)| (std::cmp::Reverse(t.named), key))
            .collect();
        old.sort_unstable();
        // Those that were drawn come after the others.
        let (mut keys, mut drawn, mut picked) = (Vec::new(), Vec::new(), 0);
        for (_, key) in old {
            if self.let_go.pack.is_some() && self.is_drawn(key) {
                if self.is_idle(key) {
                    drawn.push(key);
                }
            } else if !self.never_written(key) {
                self.keep_target(key);
            } else if self.may_be_picked(key) {
                picked += self.textures[&key].host_bytes;
            } else if self.is_idle(key) {
                keys.push(key);
            }
        }
        maximum(Metric::TargetsPickedMb, picked >> 20);
        drawn.append(&mut keys);
        let keys = drawn;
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
            && (self.never_written(key) || self.is_drawn(key) && self.may_be_packed(key))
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

    /// Whether target `key` holds what the GPU wrote there, in all its levels and as the processor can read it.
    fn is_drawn(&self, key: usize) -> bool {
        self.textures
            .get(&key)
            .is_some_and(|t| t.gpu_written && t.dropped == 0)
            && !self.host.is_depth(key)
    }

    /// Whether nothing has named drawn target `key` for long enough, and no texture follows it.
    fn may_be_packed(&self, key: usize) -> bool {
        let old = |after| {
            self.let_go
                .now
                .saturating_sub(self.let_go.targets[&key].named)
                >= after
        };
        self.let_go.pack.is_some_and(old)
            && !(self.alias_copies.iter())
                .any(|(of, (views, _))| *of == key || views.contains(&key))
            && !self.shared.contains_key(&key)
    }

    /// The title places a view at `address`: the newest texture there must be one that is there, not a packed one.
    pub(super) fn unpack_at(&mut self, address: u64) {
        let there = self
            .at_memory
            .get(&(address as usize))
            .into_iter()
            .flatten();
        let objects = there.filter(|&&key| !super::is_placed_key(key));
        let newest = objects
            .filter_map(|key| self.textures.get(key))
            .map(|t| t.serial)
            .max();
        let packed = self.let_go.packed.iter();
        let last = packed
            .filter(|(_, away)| away.at == address as usize)
            .max_by_key(|(_, away)| away.serial);
        if let Some((&key, away)) = last
            && newest.is_none_or(|newest| newest < away.serial)
        {
            self.realize(key);
        }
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

    /// Gives up the texture of target `key`, which holds nothing but what is `packed`. Returns its bytes.
    fn let_target_go(&mut self, key: usize, packed: Option<Packed>) -> u64 {
        let t = &self.textures[&key];
        let bytes = t.host_bytes;
        let away = packed.as_ref().map(|packed| Away {
            bytes: packed.bytes as u64,
            at: t.info.memory as usize,
            serial: t.serial,
            barrier_owned: t.barrier_owned,
        });
        if away.is_some() {
            count(Metric::TargetsPacked, 1);
        }
        if self.let_go.pack_verify
            && let Some(packed) = packed
        {
            self.let_go.compared.insert(key, packed);
            return bytes;
        }
        if !self.let_go.verify {
            let (info, desc) = (t.info.clone(), t.info.host_desc_without(t.dropped));
            self.host
                .let_target_go(key, desc.expect("it was made as this says"), packed);
            self.texture_released(key);
            // Made again when something names it ([`Self::realize`]).
            self.pending.insert(key, info);
        }
        self.let_go.gone.insert(key, bytes);
        if let Some(away) = away {
            self.let_go.packed.insert(key, away);
        }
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

    impl World {
        /// A target that was drawn, and goes once nothing has named it for 20 pictures.
        fn drawn(flags: u32) -> Self {
            let mut w = Self::new(COLOUR, flags);
            (w.f.title.let_go.pack, w.f.title.let_go.pack_verify) = (Some(20), false);
            w.f.title.host.backend.packs.set(true);
            w.draw();
            w
        }

        fn draw(&mut self) {
            let texture = *self.texture();
            (self.f.title.host.backend.filled.borrow_mut()).insert(texture);
            self.f.title.gpu_written(TARGET);
        }

        fn holds_something(&self) -> bool {
            (self.f.title.host.backend.filled.borrow()).contains(&*self.texture())
        }
    }

    /// The map page is opened, closed and opened again: the title may show it before it draws it anew.
    #[test]
    fn a_drawn_target_comes_back_with_what_it_held() {
        for flags in [RENDER_TARGET, RENDER_TARGET | UNORDERED_ACCESS] {
            let mut w = World::drawn(flags);
            // By a draw into it, by a table that shows it, and by the draw again.
            for by_table in [false, true, false] {
                let before = *w.texture();
                w.let_it_go();
                assert!(w.f.title.let_go.is_packed(TARGET));
                w.f.title.host.backend.filled.borrow_mut().clear();
                w.f.title.host.backend.uploads.borrow_mut().clear();
                if by_table {
                    w.f.title.host.mirror(w.heap.start).unwrap();
                    w.f.title.host.submit_picks(vec![], false);
                    let made = w.f.title.host.texture_at(TARGET).expect("made for it");
                    assert!(w.f.title.host.backend.filled.borrow().contains(&*made));
                    w.f.title.sync_dirty();
                } else {
                    assert!(w.f.title.realize(TARGET));
                }
                assert!(w.is_there() && *w.texture() != before && w.holds_something());
                assert!(!w.f.title.let_go.is_packed(TARGET));
                // It is the GPU's: the title's memory, which has none of it, is not put over it.
                w.f.title.sync_dirty();
                assert!(
                    w.f.title.textures[&TARGET].kept_from_memory()
                        && w.f.title.host.backend.uploads.borrow().is_empty()
                );
                assert_eq!(w.heap.heap.borrow()[&0].0, *w.texture());
            }
        }
    }

    #[test]
    fn a_drawn_target_stays_that_packs_badly_or_that_is_not_to_be_packed() {
        let cases: [(&str, fn(&mut World)); 5] = [
            ("packs badly", |w| w.f.title.host.backend.packs.set(false)),
            ("switched off", |w| w.f.title.let_go.pack = None),
            ("not idle for long enough", |w| {
                w.f.title.let_go.pack = Some(1000)
            }),
            ("a texture is kept equal to it", |w| {
                w.f.title.alias_copies.insert(TARGET, (vec![], 0));
            }),
            ("without its top level", |w| {
                w.f.title.textures.get_mut(&TARGET).unwrap().dropped = 1
            }),
        ];
        for (why, change) in cases {
            let mut w = World::drawn(RENDER_TARGET);
            change(&mut w);
            (0..200).for_each(|_| w.picture(&[]));
            assert!(w.is_there() && w.holds_something(), "{why}");
            w.f.title.textures.get_mut(&TARGET).unwrap().dropped = 0;
        }
    }

    #[test]
    fn verify_packs_a_drawn_target_and_finds_a_write_that_no_name_told_of() {
        let mut w = World::drawn(RENDER_TARGET);
        w.f.title.let_go.pack_verify = true;
        for lost in [false, true] {
            (0..140).for_each(|_| w.picture(&[]));
            let packed = &w.f.title.let_go.compared[&TARGET];
            assert!(w.is_there() && w.f.title.let_go.reads_names());
            if lost {
                w.f.title.host.backend.filled.borrow_mut().clear();
            }
            assert_eq!(
                (w.f.title.host.backend).holds_packed(packed, &w.texture()),
                !lost
            );
            w.picture(&[TARGET]);
            assert!(w.f.title.let_go.compared.is_empty() && !w.f.title.let_go.reads_names());
        }
    }

    #[test]
    fn what_was_packed_does_not_count_once_the_target_was_named_again() {
        let mut w = World::drawn(RENDER_TARGET);
        while !(w.f.title.let_go.watched.as_ref()).is_some_and(|w| w.look.is_some()) {
            w.picture(&[]);
        }
        // Any wait is long enough now.
        (w.f.title.let_go.after, w.f.title.let_go.pack) = (Some(0), Some(0));
        w.draw();
        w.f.title.target_named(TARGET);
        w.picture(&[]);
        assert!(w.is_there());
    }

    /// A placed view takes the newest object at its memory.
    #[test]
    fn a_view_placed_over_a_packed_target_brings_it_back_unless_a_newer_one_is_there() {
        for newer in [false, true] {
            let mut w = World::drawn(RENDER_TARGET);
            let info = w.f.title.textures[&TARGET].info.clone();
            w.let_it_go();
            let other = TARGET + 0x1000;
            if newer {
                w.f.title.texture_created(other, info.clone());
                assert!(w.f.title.realize(other));
            }
            w.f.title.unpack_at(info.memory as u64 + 1);
            assert!(!w.is_there(), "other memory");
            w.f.title.unpack_at(info.memory as u64);
            assert_eq!(w.is_there(), !newer);
            if newer {
                w.f.title.host.release_resource(other);
                w.f.title.texture_released(other);
            }
        }
    }
}

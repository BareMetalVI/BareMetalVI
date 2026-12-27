//! `BAREMETAL_COVER_AGAIN`: a submission whose slots are out of date is read once more in one go.
//!
//! [`super::slot_runs`] reads the slots of all tables of a submission first. When the title maps a page under one of them, or
//! makes or drops a resource, while the commands are prepared, that reading no longer holds, and each command behind read
//! its own tables again: 1.8 us each, for up to 5,000 commands in a picture. Here the tables of the commands to come are read
//! as at the start of a submission. Entries that only commands before use are left alone, as they were.
use super::*;

/// So often in a submission at most. The title can map without end, and then each reading is for nothing.
const TIMES: u32 = 2;
/// Not for fewer commands than this.
const LEAST: u32 = 64;

/// A table a command binds: the command's number, its heap's place in [`SlotRuns::wanted`], and its slots.
type Table = (u32, u32, Range<u32>);

pub(super) struct Again {
    pub(super) mode: PrepMode,
    /// The tables of this submission, by command. Empty with the switch off.
    tables: RefCell<Vec<Table>>,
    commands: Cell<u32>,
    /// The commands that have looked at their tables. One that is dropped before does not count: too much is read then.
    seen: Cell<u32>,
    times: Cell<u32>,
    /// Whether the cover of now is such a reading's.
    pub(super) covers: Cell<bool>,
    spare: RefCell<Vec<Wanted>>,
    pub(super) least: u32,
}

impl Again {
    pub(super) fn new() -> Self {
        Self {
            mode: PrepMode::read(&baremetal_core::switches::COVER_AGAIN),
            tables: RefCell::default(),
            commands: Cell::new(0),
            seen: Cell::new(0),
            times: Cell::new(0),
            covers: Cell::new(false),
            spare: RefCell::default(),
            least: LEAST,
        }
    }

    /// A submission begins. Its tables, to be filled, if the switch is on now.
    pub(super) fn begin(&self) -> Option<RefMut<'_, Vec<Table>>> {
        self.forget();
        crate::native::ab::Switch::CoverAgain
            .enabled(self.mode != PrepMode::Off)
            .then(|| self.tables.borrow_mut())
    }

    pub(super) fn forget(&self) {
        self.tables.borrow_mut().clear();
        for n in [&self.commands, &self.seen, &self.times] {
            n.set(0);
        }
        self.covers.set(false);
    }

    pub(super) fn gathered(&self, commands: u32) {
        self.commands.set(commands);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// A command is about to look at its tables.
    #[inline]
    pub(in crate::native) fn cover_again_next(&self) {
        self.slots.again.seen.set(self.slots.again.seen.get() + 1);
    }

    /// For a command that finds the cover out of date: reads its tables and those of all behind it. Whether they are covered now.
    #[cold]
    pub(in crate::native::host) fn cover_again(&self, sample: &mut Option<Sample>) -> bool {
        let again = &self.slots.again;
        let from = again.seen.get().saturating_sub(1);
        let left = again.commands.get().saturating_sub(from);
        // Without a cover a command has written a slot, or one could not be read: the others are clean, or this would not help.
        if again.tables.borrow().is_empty()
            || left < again.least
            || again.times.get() >= TIMES
            || self.clean_tables.covered.get().is_none()
        {
            return false;
        }
        // A sample stands for several commands, and this is one.
        std::mem::forget(sample.take());
        let _time = Timer::new(Metric::SlotTime);
        let _own = Timer::new(Metric::CoverAgainMs);
        let whole = self.slots.wanted.borrow();
        let heaps = self.heaps.borrow().clone();
        let mut spare = again.spare.borrow_mut();
        // By place in `whole`.
        let mut tails: Vec<Option<(Rc<NativeHeap<B>>, bool, Wanted)>> =
            whole.iter().map(|_| None).collect();
        let tables = again.tables.borrow();
        for (_, of, slots) in &tables[tables.partition_point(|t| t.0 < from)..] {
            let of = *of as usize;
            if tails[of].is_none() {
                // Gone since: its commands look for themselves.
                let Some(heap) = heaps.iter().find(|h| Rc::as_ptr(h).cast() == whole[of].0) else {
                    return false;
                };
                let mut wanted = spare.pop().unwrap_or_default();
                wanted.fit(heap.count);
                tails[of] = Some((heap.clone(), self.reads_heap(heap), wanted));
            }
            let (.., wanted) = tails[of].as_mut().expect("made above");
            wanted.add(slots.start as usize..slots.end as usize, TypedPromote::None);
        }
        for (tail, whole) in tails.iter_mut().zip(whole.iter()) {
            let Some((.., wanted)) = tail else { continue };
            wanted.sort();
            // What a command before reads as typed stays so too.
            for &(word, _) in &wanted.list {
                wanted.typed[word as usize] = whole.1.typed[word as usize];
            }
        }
        let mut covered = false;
        while !covered && again.times.get() < TIMES {
            again.times.set(again.times.get() + 1);
            frame_time::count(Metric::CoverAgain, 1);
            let deps = self.batch_dependencies();
            self.slots.kept.borrow_mut().clear();
            if again.mode == PrepMode::Verify && self.slots.mode != PrepMode::Verify {
                let bytes = tails
                    .iter()
                    .flatten()
                    .filter(|t| t.1)
                    .map(|(heap, _, wanted)| {
                        let bytes = self.slot_bytes(heap, wanted);
                        let reached = vec![false; bytes.len()];
                        (Rc::as_ptr(heap).cast(), bytes, reached)
                    });
                self.slots.kept.borrow_mut().extend(bytes);
            }
            let mut clean = true;
            for (heap, reads, wanted) in tails.iter().flatten() {
                clean &= if *reads {
                    self.read_heap(heap, wanted)
                } else {
                    self.read_tables(heap, wanted)
                };
            }
            if !clean {
                break;
            }
            covered = self.batch_dependencies() == deps;
            if covered {
                self.clean_tables.cover(deps);
            }
        }
        for (.., mut wanted) in tails.into_iter().flatten() {
            wanted.clear();
            spare.push(wanted);
        }
        if covered {
            self.slots.reach.borrow_mut().forget();
            again.covers.set(true);
        }
        covered
    }

    /// For each command that is covered. `verify`: its own scan, as without the switch, must find nothing else.
    #[inline]
    pub(in crate::native) fn cover_again_used(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) {
        if self.slots.again.covers.get() {
            frame_time::count(Metric::CoverAgainUsed, 1);
            if self.slots.again.mode == PrepMode::Verify {
                self.verify_again(root, binding);
            }
        }
    }

    #[cold]
    fn verify_again(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        // `BAREMETAL_SLOT_RUNS=verify` compares by itself.
        let Some(deps) = self
            .clean_tables
            .covered
            .get()
            .filter(|_| self.slots.mode != PrepMode::Verify)
        else {
            return;
        };
        let texture = |heap: &NativeHeap<B>, index| {
            self.backend
                .argument_words(&heap.heap, index)
                .filter(|entry| entry[0] == 0)
                .map(|entry| entry[1])
        };
        let mut textures = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else {
                continue;
            };
            let span = Self::table_span(heap, slot, *first, binding);
            self.clean_tables
                .invalidate(heap.start, span.start, span.end);
            textures.extend(span.filter_map(|index| Some((heap, index, texture(heap, index)?))));
        }
        let before = self.slots.differs.get();
        self.verify_kept(root, binding, deps);
        // That one takes any texture for the other.
        for (heap, index, was) in textures {
            let now = texture(heap, index);
            let kept = self.slots.kept.borrow();
            let read = kept
                .iter()
                .find(|k| k.0 == Rc::as_ptr(heap).cast())
                .and_then(|k| noted(&k.1, index));
            if now.is_some_and(|now| now != was)
                && read.is_some_and(|read| self.read_guest_slot(heap, index, true) == Some(*read))
            {
                self.slot_differs(format_args!("slot {index} of the heap at {:#x} was read again and shows texture {was:#x}, today {now:x?}", heap.start));
            }
        }
        frame_time::count(Metric::CoverAgainChecked, 1);
        frame_time::count(Metric::CoverAgainDiffers, self.slots.differs.get() - before);
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct_vsharp::tests::{cbv_vsharp, write_guest_slot};
    use super::super::tests::{TEXTURES, World, pool, texture_view};
    use super::*;
    use crate::native::memory::PoolObserver;

    fn world(mode: PrepMode, least: u32) -> World {
        let mut world = World::new((PrepMode::On, true)).names();
        (
            world.host.slots.keep,
            world.host.slots.again.mode,
            world.host.slots.again.least,
        ) = (true, mode, least);
        for (index, key) in TEXTURES.into_iter().enumerate() {
            world.host.register_texture(key, &Rc::new(key));
            world.record(index * 16, &texture_view(key, false));
        }
        world
    }

    fn texture(world: &World, index: usize) -> u64 {
        world
            .host
            .backend
            .argument_words(&world.heap.heap, index)
            .unwrap()[1]
    }

    /// Prepares a command over each of three tables with a texture; before the second one `change` happens.
    fn prepare(world: &World, change: impl Fn(&World)) {
        world.submit(&[]);
        let list = world.list(&[(0, 16, None), (16, 16, None), (32, 16, None)]);
        let _tables = world.host.clean_tables.begin(true);
        world.host.take_slots(&[&list]);
        let mut check = world.host.batch_tables(&[&list]);
        for (n, (root, binding)) in world.host.table_commands(&[&list]).enumerate() {
            if n == 1 {
                change(world);
            }
            check.sync_tables(&world.host, root, binding);
        }
    }

    #[test]
    fn a_texture_made_anew_shows_in_the_commands_to_come_and_not_in_those_before() {
        let anew = |world: &World| {
            for key in TEXTURES {
                world.host.register_texture(key, &Rc::new(key + 1));
            }
        };
        for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
            let world = world(mode, 1);
            prepare(&world, |_| ());
            assert_eq!(world.host.slots.again.times.get(), 0, "nothing has changed");
            let old = [0, 16, 32].map(|index| texture(&world, index));
            prepare(&world, anew);
            let new = [0, 16, 32].map(|index| texture(&world, index));
            assert_eq!(
                [0, 1, 2].map(|n| old[n] == new[n]),
                [true, false, false],
                "{mode:?}"
            );
            assert_eq!(world.host.slots.again.covers.get(), mode != PrepMode::Off);
            assert_eq!(
                world.host.slots.differs.get(),
                0,
                "{}",
                world.host.slots.last.borrow()
            );
        }
        // Too few commands are left.
        let world = world(PrepMode::On, 3);
        prepare(&world, anew);
        assert_eq!(world.host.slots.again.times.get(), 0);
    }

    #[test]
    fn it_is_read_twice_at_most() {
        let world = world(PrepMode::On, 1);
        let memory = std::ptr::from_ref(&world.host.memory);
        world.host.slots.meanwhile.replace(Some(Box::new(move || {
            // SAFETY: the host is not moved or dropped before its slots are read, by this thread.
            unsafe { &*memory }.mapped(0x7100_0000, 0x1_0000, &pool(1), 0x1_0000);
        })));
        // Something is mapped in each reading: the commands look for themselves.
        prepare(&world, |_| ());
        assert!(
            world.host.slots.again.times.get() <= TIMES && !world.host.slots.again.covers.get()
        );
    }

    #[test]
    fn verify_finds_an_entry_that_is_not_what_the_slot_says() {
        for buffer in [true, false] {
            let mut world = world(PrepMode::Verify, 1);
            if buffer {
                write_guest_slot(
                    &mut world.records[32],
                    u32::MAX,
                    1,
                    cbv_vsharp(0x7000_0400, 256),
                );
            }
            world.submit(&[]);
            let list = world.list(&[(0, 16, None), (32, 16, None)]);
            let _tables = world.host.clean_tables.begin(true);
            world.host.take_slots(&[&list]);
            let mut check = world.host.batch_tables(&[&list]);
            world
                .host
                .register_texture(TEXTURES[0], &Rc::new(TEXTURES[0] + 2));
            for (n, (root, binding)) in world.host.table_commands(&[&list]).enumerate() {
                check.sync_tables(&world.host, root, binding);
                assert!(world.host.slots.again.covers.get());
                assert_eq!(
                    world.host.slots.differs.get() > 0,
                    n == 1,
                    "buffer: {buffer}, command {n}"
                );
                // As if a reading had left out what the second command reads.
                world
                    .host
                    .memory
                    .mapped(0x7000_0000, 0x1_0000, &pool(3), 0x1_0000);
                world
                    .host
                    .register_texture(TEXTURES[2], &Rc::new(TEXTURES[2] + 1));
                world
                    .host
                    .clean_tables
                    .cover(world.host.batch_dependencies());
            }
        }
    }
}

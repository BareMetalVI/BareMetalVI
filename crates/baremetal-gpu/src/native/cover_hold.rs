//! `BAREMETAL_COVER_HOLD`: the slots read for a submission stay read for all of it, whatever the title maps meanwhile.
//!
//! With a full streaming pool the title maps pages without end, some hundred times under one picture. Each mapping made the
//! commands behind it read their tables again, 7,700 of 9,200 in the pictures over 100 ms. There is one copy of a heap's
//! entries, so what such a command wrote again the ones before it found too, and a slot that none read again kept the old
//! pages. Now all find the pages as they were when the submission was read, as if the title had mapped behind it.
//! The next submission reads every slot again.
//!
//! Not over a resource made or gone, nor over a released pool: its memory goes once nothing names it.
use super::*;
use table_clean::Dependencies;

pub(in crate::native) struct Hold {
    pub(in crate::native) mode: PrepMode,
    /// The mappings the slots of this submission were read under.
    read: Cell<u64>,
    /// Whether the cover has outlived a mapping in this submission.
    pub(super) held: Cell<bool>,
    /// `verify`: the slots found by [`Cause`], those of the control after them.
    found: Cell<[u64; 8]>,
    /// `verify`: the covered commands before any mapping.
    free: Cell<u64>,
}

/// Why a slot shows something else than today's scan makes of it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cause {
    /// The title wrote the slot since it was read: the next submission sees that.
    Written,
    /// The same memory, through another buffer over it.
    Same,
    /// The title mapped other pages.
    Moved,
    Unexplained,
}

/// Of the covered commands before any mapping, one in this many is the control.
const FREE: u64 = 8;

impl Hold {
    pub(super) fn new() -> Self {
        Self {
            mode: PrepMode::read(&baremetal_core::switches::COVER_HOLD),
            read: Cell::new(0),
            held: Cell::new(false),
            found: Cell::default(),
            free: Cell::default(),
        }
    }

    pub(super) fn now(&self) -> PrepMode {
        crate::native::ab::Switch::CoverHold.mode(self.mode)
    }

    /// The slots are about to be read under `memory`.
    pub(super) fn reading(&self, memory: u64) {
        self.read.set(memory);
        self.held.set(false);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Whether what was read under `was` is as good for the rest of the submission, now at `now`.
    fn may_hold(&self, was: Dependencies, now: Dependencies) -> bool {
        self.slots.hold.now() != PrepMode::Off
            && was.resources == now.resources
            && !self.memory.released_pending()
            && self
                .held_pools
                .borrow()
                .back()
                .is_none_or(|pools| pools.release_gen <= was.memory)
    }

    /// `BAREMETAL_SLOT_RUNS=verify` compares by itself.
    fn compares_held(&self) -> bool {
        self.slots.hold.now() == PrepMode::Verify && self.slots.mode != PrepMode::Verify
    }

    /// For a command that finds the cover out of date: whether it holds all the same.
    #[cold]
    pub(in crate::native) fn hold_cover(&self) -> bool {
        let now = self.batch_dependencies();
        let Some(was) = self
            .clean_tables
            .covered
            .get()
            .filter(|&was| self.may_hold(was, now))
        else {
            return false;
        };
        frame_time::count(Metric::CoverHeld, 1);
        self.slots.hold.held.set(true);
        if self.compares_held() {
            // Each command then reads its tables again, which it does not where they are marked for the mappings of now.
            self.clean_tables.covered.set(Some(now));
        } else {
            self.clean_tables.renew(was, now);
        }
        true
    }

    /// For a submission whose slots were read from `was` on, while the title mapped pages: whether they are covered now. A
    /// buffer made over several pools meanwhile can be shown by a slot read before: such a reading counts only as the `last`.
    pub(super) fn hold_read(
        &self,
        heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)],
        was: Dependencies,
        last: bool,
    ) -> bool {
        let now = self.batch_dependencies();
        if !self.may_hold(was, now) || was.spans != now.spans && !last {
            return false;
        }
        frame_time::count(Metric::CoverHeldRead, 1);
        self.slots.hold.held.set(true);
        if !self.compares_held() {
            self.mark_read(heaps, now);
        }
        self.clean_tables.cover(now);
        true
    }

    /// `verify`, for each command covered over a mapping: its own scan, as without the switch. An entry may change only for a
    /// [`Cause`]. The control does the same where the switch has done nothing yet.
    #[cold]
    pub(in crate::native) fn verify_held(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
    ) {
        let hold = &self.slots.hold;
        if !self.compares_held() {
            return;
        }
        let Some(deps) = self.clean_tables.covered.get() else {
            return;
        };
        let control = !hold.held.get();
        if control {
            hold.free.set(hold.free.get() + 1);
            if !hold.free.get().is_multiple_of(FREE) {
                return;
            }
        }
        frame_time::count(
            if control {
                Metric::CoverFreeChecked
            } else {
                Metric::CoverHeldChecked
            },
            1,
        );
        let mut shown = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else {
                continue;
            };
            let span = Self::table_span(heap, slot, *first, binding);
            if control {
                // Else that scan passes over slots known clean.
                self.clean_tables
                    .invalidate(heap.start, span.start, span.end);
            }
            shown.extend(
                span.map(|index| (heap, (slot, *first), index, self.will_show(heap, index))),
            );
        }
        self.remirror_tables(root, binding);
        shown.retain_mut(|(heap, _, index, was)| {
            was.zip(self.will_show(heap, *index))
                .is_some_and(|(was, now)| was != now)
        });
        // After the last look: a title thread can map pages right now.
        let changed = self.memory.changed_since(hold.read.get());
        for (heap, (slot, first), index, was) in shown {
            let Some((was, now)) = was.zip(self.will_show(heap, index)) else {
                continue;
            };
            let kept = self.slots.kept.borrow();
            let read = kept
                .iter()
                .find(|k| k.0 == Rc::as_ptr(heap).cast())
                .and_then(|k| noted(&k.1, index));
            let span = heap
                .spanned
                .borrow()
                .get(&index)
                .map(|&((at, len), _)| (at as u64, len as u64));
            let title = heap
                .title_views
                .borrow()
                .get(&index)
                .map(|&(at, len, _)| (at, len));
            let range = span.or_else(|| heap.guest.borrow().range(index)).or(title);
            let moved = range.is_some_and(|(at, len)| {
                let (from, to) = (at as usize, at.saturating_add(len) as usize);
                changed.as_ref().is_none_or(|changed| {
                    changed.iter().any(|&(start, end)| start < to && from < end)
                })
            });
            let cause = if read
                .is_some_and(|read| self.read_guest_slot(heap, index, true) != Some(*read))
            {
                Cause::Written
            } else if was[2] == now[2]
                && range.is_some_and(|range| self.one_memory(range, was[0], now[0]))
            {
                Cause::Same
            } else if moved {
                Cause::Moved
            } else {
                Cause::Unexplained
            };
            let place = cause as usize + if control { 4 } else { 0 };
            frame_time::count(
                [
                    Metric::CoverHeldWritten,
                    Metric::CoverHeldSame,
                    Metric::CoverHeldMoved,
                    Metric::CoverHeldDiffers,
                    Metric::CoverFreeWritten,
                    Metric::CoverFreeSame,
                    Metric::CoverFreeMoved,
                    Metric::CoverFreeDiffers,
                ][place],
                1,
            );
            let mut found = hold.found.get();
            found[place] += 1;
            hold.found.set(found);
            if found[place] <= 20 {
                let kind = |[gpu, texture, _]: [u64; 3]| match (gpu, texture) {
                    (0, 0) => "nothing",
                    (0, _) => "a texture",
                    _ => "a buffer",
                };
                let used = index < first + table_check_count(slot, binding, 0);
                tracing::warn!(
                    n = found[place],
                    control,
                    used,
                    submission = self.submissions.get(),
                    "BAREMETAL_COVER_HOLD: {cause:?}: slot {index} of the heap at {:#x}, table {slot} from {first}: {} {was:x?}, today {} {now:x?}, memory {range:x?}, read {read:x?}",
                    heap.start,
                    kind(was),
                    kind(now)
                );
            }
            if cause == Cause::Unexplained && !control {
                self.slot_differs(format_args!("slot {index} of the heap at {:#x} was held: {was:x?}, today {now:x?}, memory {range:x?}", heap.start));
            }
        }
        // That scan ends the cover where it writes an entry.
        self.clean_tables.covered.set(Some(deps));
    }

    /// `verify`: the slots as this submission reads them.
    pub(super) fn note_held(&self, heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)]) {
        if self.compares_held() {
            self.slots
                .kept
                .borrow_mut()
                .extend(heaps.iter().filter(|h| h.1).map(|(heap, _, wanted)| {
                    let bytes = self.slot_bytes(heap, wanted);
                    let reached = vec![false; bytes.len()];
                    (Rc::as_ptr(heap).cast(), bytes, reached)
                }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct_vsharp::tests::{cbv_vsharp, write_guest_slot};
    use super::super::tests::{TEXTURES, World, pool};
    use super::*;
    use crate::native::memory::PoolObserver;

    fn world(mode: PrepMode) -> World {
        let mut world = World::new((PrepMode::On, true)).names();
        world.host.slots.keep = false;
        world.host.slots.hold.mode = mode;
        for index in [0, 16, 32] {
            write_guest_slot(
                &mut world.records[index],
                u32::MAX,
                1,
                cbv_vsharp(0x7000_0400 + index as u64 * 0x100, 256),
            );
        }
        world
    }

    fn map(world: &World, id: usize) {
        world
            .host
            .memory
            .mapped(0x7000_0000, 0x1_0000, &pool(id), 0x1_0000);
    }

    /// Prepares three commands with a slot each, with `change` before the second. What each finds in its slot.
    fn prepare(world: &World, change: impl Fn(&World)) -> [Option<[u64; 3]>; 3] {
        world.submit(&[]);
        let list = world.list(&[(0, 16, None), (16, 16, None), (32, 16, None)]);
        let _tables = world.host.clean_tables.begin(true);
        world.host.take_slots(&[&list]);
        let mut check = world.host.batch_tables(&[&list]);
        let mut found = [None; 3];
        for (n, (root, binding)) in world.host.table_commands(&[&list]).enumerate() {
            if n == 1 {
                change(world);
            }
            // As the command finds it: `verify` reads it again.
            let before = world.host.will_show(&world.heap, n * 16);
            check.sync_tables(&world.host, root, binding);
            found[n] = if world.host.slots.hold.mode == PrepMode::Verify {
                before
            } else {
                world.host.will_show(&world.heap, n * 16)
            };
        }
        found
    }

    #[test]
    fn a_submission_keeps_the_pages_it_was_read_with_and_the_next_one_has_the_new_ones() {
        for mode in [PrepMode::Off, PrepMode::On, PrepMode::Verify] {
            let world = world(mode);
            let old = prepare(&world, |_| ());
            let held = prepare(&world, |world| map(world, 3));
            assert_eq!(held[0], old[0], "{mode:?}");
            assert_eq!(
                [held[1] == old[1], held[2] == old[2]],
                [mode != PrepMode::Off; 2],
                "{mode:?}"
            );
            let new = prepare(&world, |_| ());
            assert!((0..3).all(|n| new[n] != old[n]), "{mode:?}");
            assert_eq!(
                world.host.slots.differs.get(),
                0,
                "{}",
                world.host.slots.last.borrow()
            );
        }
    }

    #[test]
    fn a_resource_made_or_a_pool_released_ends_it() {
        let world = world(PrepMode::On);
        prepare(&world, |world| {
            world
                .host
                .register_texture(TEXTURES[0], &Rc::new(TEXTURES[0]))
        });
        assert!(!world.host.slots.hold.held.get());
        prepare(&world, |world| world.host.memory.pool_released(&pool(3)));
        assert!(!world.host.slots.hold.held.get());
        prepare(&world, |world| map(world, 2));
        assert!(world.host.slots.hold.held.get());
    }

    #[test]
    fn pages_mapped_in_every_reading_leave_it_covered() {
        for mode in [PrepMode::Off, PrepMode::On] {
            let world = world(mode);
            let memory = std::ptr::from_ref(&world.host.memory);
            world.host.slots.meanwhile.replace(Some(Box::new(move || {
                // SAFETY: the host is not moved or dropped before its slots are read, by this thread.
                unsafe { &*memory }.mapped(0x7100_0000, 0x1_0000, &pool(1), 0x1_0000);
            })));
            world.submit(&[]);
            let list = world.list(&[(0, 16, None)]);
            let _tables = world.host.clean_tables.begin(true);
            world.host.take_slots(&[&list]);
            assert_eq!(
                world.host.clean_tables.covered.get().is_some(),
                mode == PrepMode::On,
                "{mode:?}"
            );
        }
    }

    /// A page behind the border of two pieces lies in the second piece and in the buffer of a view over the border. Which of
    /// the two today's scan takes for a named buffer hangs on the view it looked up last.
    #[test]
    fn verify_tells_another_buffer_over_the_same_memory_from_a_wrong_entry() {
        use crate::descriptor::View;
        let mut world = world(PrepMode::Verify);
        world.cut(1);
        world.host.backend.inner.apart.set(true);
        let buffer = |at: u64, size: u32| View::Constant(at, size);
        world.host.memory.mapped(0x7010_0000, 0x4_0000, &pool(2), 0);
        world.record(0, &buffer(0x7010_8000, 0x1_c000));
        world.record(16, &buffer(0x7011_0100, 256));
        world.records[32] = [0; 8];
        prepare(&world, |world| map(world, 3));
        let found = world.host.slots.hold.found.get();
        assert_ne!(found[Cause::Same as usize], 0, "{found:?}");
        assert_eq!(found[Cause::Unexplained as usize], 0, "{found:?}");
        assert_eq!(world.host.slots.differs.get(), 0);
    }

    #[test]
    fn verify_names_the_cause_and_the_control_finds_the_same_without_a_mapping() {
        // What happens before the second command, and the cause; with `map` the submission holds.
        let write = |world: &World| {
            let slot = world.heap.start + 16 * 32;
            let mut new = [0u32; 8];
            write_guest_slot(&mut new, u32::MAX, 1, cbv_vsharp(0x7000_0900, 256));
            // SAFETY: the slot lies in the world's records, which nothing borrows now.
            unsafe { (slot as *mut [u32; 8]).write(new) };
        };
        // An entry that something else wrote.
        let spoil = |world: &World| {
            let (entries, _) = world
                .host
                .backend
                .direct_pool_slots_ptr(&world.heap.heap)
                .unwrap();
            // SAFETY: an entry of the heap, which only this thread uses.
            unsafe { (*entries.add(16))[0] += 64 };
        };
        for mapped in [true, false] {
            for (cause, change) in [
                (Cause::Written, &write as &dyn Fn(&World)),
                (Cause::Unexplained, &spoil),
            ] {
                let world = world(PrepMode::Verify);
                // The control takes the second command.
                world.host.slots.hold.free.set(FREE - 2);
                prepare(&world, |world| {
                    if mapped {
                        world
                            .host
                            .memory
                            .mapped(0x7100_0000, 0x1_0000, &pool(1), 0x1_0000);
                    }
                    change(world);
                });
                let mut wanted = [0; 8];
                wanted[cause as usize + if mapped { 0 } else { 4 }] = 1;
                assert_eq!(
                    world.host.slots.hold.found.get(),
                    wanted,
                    "{cause:?}, mapped {mapped}"
                );
            }
        }
    }
}

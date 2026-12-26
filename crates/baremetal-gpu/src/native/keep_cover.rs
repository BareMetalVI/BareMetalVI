//! `BAREMETAL_KEEP_COVER`: a submission's slots stay read when the title maps pages that none of them shows.
//!
//! The title's threads map pages at any time, up to some 50 times under one submission on the road. Each command after that
//! read its tables again, 2.3 us for each of up to 2,000, and found the entries as they were. Here the first command after a
//! mapping asks whether a slot of the submission shows memory on the changed pages. If none does, the entries are as good
//! for the new mappings. Else, or if that is not known of a slot, the rest of the submission goes the old way.
use super::*;
use table_clean::Dependencies;

/// The pages that the slots of this submission show.
#[derive(Default)]
pub(super) struct Reach {
    pages: Wanted,
    /// `None` until a command asks. `false`: this submission keeps nothing more.
    pub(super) keeps: Option<bool>,
}

impl Reach {
    pub(super) fn forget(&mut self) {
        self.pages.clear();
        self.keeps = None;
    }

    fn add(&mut self, (addr, len): (u64, u64)) {
        let end = addr.saturating_add(len).div_ceil(1 << PAGE);
        let pages = (addr >> PAGE).min(PAGES as u64) as usize..end.min(PAGES as u64) as usize;
        if !pages.is_empty() {
            self.pages.add(pages, TypedPromote::None);
        }
    }

    /// Whether a slot shows memory on the pages from address `from` up to `to`.
    fn shows(&self, from: usize, to: usize) -> bool {
        let (first, end) = (from >> PAGE, to.div_ceil(1 << PAGE));
        // Views are not looked for beyond.
        if first >= end || end > PAGES {
            return first < end;
        }
        let (list, last) = (&self.pages.list, end - 1);
        let words = list[list.partition_point(|w| (w.0 as usize) < first / 64)..].iter();
        words
            .take_while(|w| w.0 as usize <= last / 64)
            .any(|&(word, mut bits)| {
                if word as usize == first / 64 {
                    bits &= !0 << (first % 64);
                }
                if word as usize == last / 64 {
                    bits &= !0 >> (63 - last % 64);
                }
                bits != 0
            })
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// For a command that finds the cover out of date: whether it holds all the same, as only mappings have changed since and
    /// none under a slot of this submission. Then it holds for the mappings of now.
    #[cold]
    pub(in crate::native) fn keep_cover(&self) -> bool {
        if !crate::native::ab::Switch::KeepCover.enabled(self.slots.keep) {
            return false;
        }
        // Before the log is read: the next command sees what changes from here on.
        let now = self.batch_dependencies();
        let Some(was) = self.clean_tables.covered.get() else {
            return false;
        };
        let mut reach = self.slots.reach.borrow_mut();
        if reach.keeps == Some(false)
            || (Dependencies {
                memory: now.memory,
                ..was
            }) != now
        {
            return false;
        }
        let known = reach.keeps.unwrap_or_else(|| {
            let known = self.find_reach(&mut reach);
            reach.pages.sort();
            known
        });
        let changed = self.memory.changed_since(was.memory).filter(|_| known);
        let kept =
            changed.is_some_and(|changed| !changed.iter().any(|&(from, to)| reach.shows(from, to)));
        reach.keeps = Some(kept);
        let metric = match (kept, known) {
            (true, _) => Metric::CoverKept,
            (_, true) => Metric::CoverTouched,
            _ => Metric::CoverUnsure,
        };
        frame_time::count(metric, 1);
        // For `verify` each command reads its tables again, which it does not where they are marked for the mappings of now.
        if kept && self.slots.mode == PrepMode::Verify {
            self.clean_tables.covered.set(Some(now));
        } else if kept {
            self.clean_tables.renew(was, now);
        }
        kept
    }

    /// Gathers the pages of every slot this submission has read. Whether they are known of each.
    fn find_reach(&self, reach: &mut Reach) -> bool {
        reach.pages.fit(PAGES);
        let heaps = self.heaps.borrow();
        for (of, wanted) in self
            .slots
            .wanted
            .borrow()
            .iter()
            .filter(|w| !w.1.list.is_empty())
        {
            let Some(heap) = heaps.iter().find(|heap| Rc::as_ptr(heap).cast() == *of) else {
                return false;
            };
            if heap.kind == HeapKind::Sampler {
                continue;
            }
            let (guest, title) = (heap.guest.borrow(), heap.title_views.borrow());
            let (spanned, own) = (heap.spanned.borrow(), heap.own_buffers.borrow());
            let left = heap.pending_mirror.borrow();
            for &(word, mut bits) in &wanted.list {
                while bits != 0 {
                    let index = word as usize * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(range) = guest.range(index) {
                        reach.add(range);
                        continue;
                    }
                    let entry = self
                        .backend
                        .argument_words(&heap.heap, index)
                        .unwrap_or([!0; 3]);
                    let (gpu, size) = (entry[0], entry[2] & 0xffff_ffff);
                    if gpu == 0 && entry[1] != 0 {
                        continue; // An image.
                    }
                    let nothing = gpu == 0 || size == 0;
                    let span = spanned
                        .get(&index)
                        .map(|&((start, len), _)| (start as u64, len as u64));
                    // A view of memory that is not mapped shows nothing and has a range too.
                    let range = title.get(&index).map(|&(addr, len, _)| (addr, len));
                    let own = || {
                        let key = own.of.get(&index)?;
                        let resources = self.resources.borrow();
                        crate::native::descriptors::registered_buffer(&resources, *key)
                    };
                    let range = range
                        .filter(|range| nothing || size == range.1)
                        .or_else(own);
                    match (span, range) {
                        // A mapping changes no entry that shows nothing, and none of a slot whose view could not be made: one of
                        // a ray structure, or of a resource that is not registered yet.
                        (None, None) if nothing || left.contains_key(&index) => {}
                        (None, None) => {
                            static TOLD: AtomicUsize = AtomicUsize::new(0);
                            if TOLD.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::info!(
                                    "BAREMETAL_KEEP_COVER: slot {index} of the heap at {:#x} shows {entry:x?}, of memory not known",
                                    heap.start
                                );
                            }
                            return false;
                        }
                        (span, range) => {
                            [span, range]
                                .into_iter()
                                .flatten()
                                .for_each(|range| reach.add(range));
                        }
                    }
                }
            }
        }
        true
    }

    /// `verify`: reads the tables of a command that the cover was kept for again, as without it. What they show must stay.
    #[cold]
    pub(super) fn verify_kept(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        deps: Dependencies,
    ) {
        let mut shown = Vec::new();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(heap, first)) = r else {
                continue;
            };
            shown.extend(
                Self::table_span(heap, slot, *first, binding)
                    .map(|index| (heap, index, self.will_show(heap, index))),
            );
        }
        self.remirror_tables(root, binding);
        let kept = self.slots.kept.borrow();
        for (heap, index, was) in shown {
            let now = self.will_show(heap, index);
            // The next command sees what the title maps meanwhile, and the next submission what it writes. That scan leaves
            // anything in a slot that holds no view.
            let read = kept
                .iter()
                .find(|k| k.0 == Rc::as_ptr(heap).cast())
                .and_then(|k| noted(&k.1, index));
            let read = read.filter(|read| read[..4] == VIEW_TAG.to_le_bytes());
            if was.zip(now).is_some_and(|(was, now)| was != now)
                && self.memory.generation() == deps.memory
                && read.is_some_and(|read| self.read_guest_slot(heap, index, true) == Some(*read))
            {
                self.slot_differs(format_args!("slot {index} of the heap at {:#x} was kept: {read:x?}, {was:x?}, today {now:x?}", heap.start));
            }
        }
        // That scan ends the cover where it writes an entry.
        self.clean_tables.covered.set(Some(deps));
    }

    /// The words of entry `index` as the commands of this submission will find it, those of a typed buffer as of a plain one.
    /// `None` where the GPU is to translate a view that no one mapping holds: the CPU then writes it at the end.
    fn will_show(&self, heap: &NativeHeap<B>, index: usize) -> Option<[u64; 3]> {
        let guest = heap.guest.borrow();
        if let Some((addr, size)) = guest.range(index).filter(|_| guest.claims(index)) {
            let mut pages = self.slots.pages.borrow_mut();
            pages.follow(&self.memory, self.memory.generation());
            return if size == 0 {
                Some([0; 3])
            } else {
                let gpu = pages.gpu(self, heap, addr, size)?;
                Some([gpu, 0, size])
            };
        }
        let [gpu, texture, size] = self
            .backend
            .argument_words(&heap.heap, index)
            .unwrap_or_default();
        Some(match size & 0xffff_ffff {
            _ if gpu == 0 => [0, u64::from(texture != 0), 0],
            0 => [0; 3],
            size => [gpu, 0, size],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct_vsharp::tests::{cbv_vsharp, struct_vsharp, write_guest_slot};
    use super::super::tests::{TEXTURES, World, pool, random, texture_view, typed_view};
    use super::*;
    use crate::descriptor::View;
    use crate::native::memory::PoolObserver;
    use PrepMode::{On, Verify};

    /// Memory of the title's own, outside the pools, and a page that no slot shows.
    const OWN: u64 = 0x7800_0000;
    const ELSEWHERE: u64 = 0x7100_0000;

    /// A host whose GPU takes its jobs.
    fn world(mode: PrepMode, keep: bool) -> World {
        let mut world = World::new((mode, true)).names();
        world.host.slots.keep = keep;
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        world.host.backend.recalls.set(true);
        for key in TEXTURES {
            world.host.register_texture(key, &Rc::new(key));
        }
        world.host.register_own_buffer(0xb0f, OWN, 0x1_0000);
        world
    }

    fn map(world: &World, page: u64, id: usize) {
        world
            .host
            .memory
            .mapped(page as usize, 0x1_0000, &pool(id), 0x1_0000);
    }

    /// What a command finds in the slots of its table.
    type Found = Vec<(usize, Option<[u64; 3]>)>;

    /// Prepares a submission of a command over each of `tables`, with `between` before each but the first. The GPU then runs.
    fn prepare(
        world: &World,
        tables: &[(usize, usize, Option<u64>)],
        mut between: impl FnMut(usize),
    ) -> Vec<Found> {
        // What a submission does first.
        world.submit(&[]);
        let list = world.list(tables);
        let _tables = world.host.clean_tables.begin(true);
        world.host.take_slots(&[&list]);
        let mut check = world.host.batch_tables(&[&list]);
        let mut found = Vec::new();
        for (n, (root, binding)) in world.host.table_commands(&[&list]).enumerate() {
            if n != 0 {
                between(n);
            }
            check.sync_tables(&world.host, root, binding);
            world.host.materialize_typed_buffers(root, binding, None);
            let Some(Root::Table(heap, first)) = &root[0] else {
                unreachable!()
            };
            let slots = NativeHost::table_span(heap, 0, *first, binding);
            let mut finds = |index| {
                // Above the pools: a span, a buffer of this host's own.
                let shown = world.host.will_show(heap, index);
                (index, shown.map(|[gpu, a, b]| [gpu.min(1 << 32), a, b]))
            };
            found.push(slots.map(&mut finds).collect());
        }
        world.host.translate_guests();
        world.host.keep_typed_views();
        while world.run_job() {}
        assert_eq!(
            world.host.slots.differs.get(),
            0,
            "{}",
            world.host.slots.last.borrow()
        );
        found
    }

    fn keeps(world: &World) -> Option<bool> {
        world.host.slots.reach.borrow().keeps
    }

    /// The slots 0 to 9 with a view of each kind.
    fn fill(world: &mut World) {
        for (index, view) in [
            cbv_vsharp(0x7000_0400, 256),
            struct_vsharp(0x7001_0400, 32, 8),
            // Over two pools, and of memory of the title's own.
            struct_vsharp(0x7001_ff00, 16, 32),
            cbv_vsharp(OWN + 0x400, 256),
            NULL_VSHARP,
        ]
        .into_iter()
        .enumerate()
        {
            write_guest_slot(&mut world.records[index], u32::MAX, 1, view);
        }
        world.record(5, &View::Constant(0x7002_0400, 256));
        world.record(6, &typed_view(0x7003_0000, 64));
        world.record(7, &texture_view(TEXTURES[0], false));
        world.record(8, &View::Constant(0, 256));
        world.records[9] = [0; 8];
    }

    #[test]
    fn a_page_that_no_slot_shows_leaves_the_slots_read() {
        for mode in [On, Verify] {
            let [mut old, mut new] = [false, true].map(|keep| world(mode, keep));
            for world in [&mut old, &mut new] {
                fill(world);
                // The first command makes typed buffers of the two that can be.
                let table = |typed| (0, 10, typed);
                prepare(
                    world,
                    &[table(Some(0b100_0010)), table(None), table(None)],
                    |n| {
                        // A slot that a command writes is then the only one to read again.
                        let gaps = |deps| world.host.slot_gaps(&world.heap, 0..10, deps);
                        assert!(
                            n == 1 || gaps(world.host.batch_dependencies()).is_empty(),
                            "{mode:?}"
                        );
                        map(world, ELSEWHERE, n);
                    },
                );
            }
            assert_eq!([keeps(&old), keeps(&new)], [None, Some(true)], "{mode:?}");
            for index in 0..10 {
                let [old, new] = [&old, &new].map(|world| world.shown(index).0);
                assert_eq!(
                    (old.0, old.1, old.2),
                    (new.0, new.1, new.2),
                    "{mode:?}, slot {index}"
                );
            }
            assert_eq!(
                [&old, &new].map(|world| world.heap.is_pure(0)),
                [false, mode == On],
                "{mode:?}: only a scan ends that"
            );
            assert_ne!(
                new.shown(3).0.0,
                [1 << 32, 0, 0],
                "a view of the title's own memory"
            );
        }
    }

    #[test]
    fn a_page_under_a_slot_is_seen_by_the_next_command() {
        for mode in [On, Verify] {
            // The slot, and the page mapped anew: the last for the first time.
            for (index, page) in [
                (0, 0x7000_0000),
                (1, 0x7001_0000),
                (2, 0x7002_0000),
                (3, OWN),
                (5, 0x7002_0000),
                (6, 0x7003_0000),
                (9, 0x7200_0000),
            ] {
                let mut worlds = [false, true].map(|keep| world(mode, keep));
                for world in &mut worlds {
                    fill(world);
                    world.record(9, &View::Constant(0x7200_0400, 256));
                    prepare(world, &[(0, 10, None)], |_| {});
                    let before = world.shown(index).0;
                    // One elsewhere first: what the slots show is gathered only once.
                    prepare(world, &[(0, 10, None); 3], |n| {
                        map(world, [ELSEWHERE, page][n - 1], 3)
                    });
                    assert!(
                        index == 2 || world.shown(index).0.0 != before.0,
                        "{mode:?}, slot {index}: {before:x?}"
                    );
                }
                assert_eq!(
                    worlds.each_ref().map(keeps),
                    [None, Some(false)],
                    "{mode:?}, slot {index}"
                );
                let [old, new] = worlds.each_ref().map(|world| world.shown(index).0);
                assert_eq!(
                    (old.0, old.1, old.2),
                    (new.0, new.1, new.2),
                    "{mode:?}, slot {index}"
                );
            }
        }
    }

    #[test]
    fn a_slot_of_unknown_memory_or_written_again_ends_it() {
        let mut world = world(On, true);
        fill(&mut world);
        prepare(&world, &[(0, 10, None); 2], |_| {
            world.heap.title_views.borrow_mut().remove(&0);
            map(&world, ELSEWHERE, 1);
        });
        assert_eq!(keeps(&world), Some(false), "nothing says what slot 0 shows");
        prepare(&world, &[(0, 10, None); 2], |_| {
            world.heap.title_views.borrow_mut().remove(&0);
            let mut left = world.heap.pending_mirror.borrow_mut();
            left.insert(0, ([0; 12], 0, 0));
            map(&world, ELSEWHERE, 1);
        });
        assert_eq!(keeps(&world), Some(true), "no view could be made of slot 0");
        prepare(&world, &[(0, 10, None); 2], |_| map(&world, ELSEWHERE, 2));
        assert_eq!(keeps(&world), Some(true), "the next submission starts anew");
        prepare(&world, &[(0, 10, None); 2], |_| {
            world.host.clean_tables.invalidate(world.heap.start, 0, 1);
            map(&world, ELSEWHERE, 1);
        });
        assert_eq!(keeps(&world), None);
        prepare(&world, &[(0, 10, None); 2], |_| {
            world
                .host
                .register_texture(TEXTURES[1], &Rc::new(TEXTURES[2]));
            map(&world, ELSEWHERE, 2);
        });
        assert_eq!(keeps(&world), None, "a slot may show that texture");
        prepare(&world, &[(0, 10, None); 2], |_| {
            (0..20_000).for_each(|n| map(&world, ELSEWHERE, 1 + n % 2))
        });
        assert_eq!(keeps(&world), Some(false), "the log does not reach back");
    }

    #[test]
    #[should_panic(expected = "was kept")]
    fn verify_counts_a_page_that_was_missed() {
        let mut world = world(Verify, true);
        fill(&mut world);
        prepare(&world, &[(0, 10, None); 3], |n| {
            if n == 2 {
                world.host.slots.reach.borrow_mut().pages.clear();
            }
            map(&world, [ELSEWHERE, 0x7000_0000][n - 1], 3);
        });
    }

    #[test]
    fn the_reach_is_the_pages_of_its_views() {
        for seed in 1..200 {
            let mut random = random(seed);
            let mut reach = Reach::default();
            for _ in 0..2 {
                reach.forget();
                reach.pages.fit(PAGES);
                let base = random(1 << 40);
                let mut any = |most: u64| (base + random(1 << 26), random(most));
                let views: Vec<_> = (0..20)
                    .map(|n| any(if n == 0 { 1 << 25 } else { 1 << 17 }))
                    .collect();
                views.iter().for_each(|&view| reach.add(view));
                reach.pages.sort();
                for _ in 0..200 {
                    let (from, len) = any(1 << 20);
                    let pages = |(at, len): (u64, u64)| at >> PAGE..(at + len).div_ceil(1 << PAGE);
                    let changed = pages((from, len));
                    let shown = views.iter().any(|&view| {
                        let view = pages(view);
                        changed.start.max(view.start) < changed.end.min(view.end)
                    });
                    let beyond = changed.end > PAGES as u64;
                    assert_eq!(
                        reach.shows(from as usize, (from + len) as usize),
                        !changed.is_empty() && (shown || beyond),
                        "seed {seed}: {from:#x}+{len:#x}"
                    );
                }
            }
        }
    }

    /// Slots, tables and mappings changing at random, most of these where no slot shows them, with a host that keeps the cover
    /// and one that reads the tables of each later command again.
    #[test]
    fn every_command_finds_what_it_finds_when_it_reads_its_tables_again() {
        let (mut kept, mut ended) = (0, 0);
        for seed in 1..=60 {
            let mut random = random(seed);
            let mut worlds =
                [(On, false), (On, true), (Verify, true)].map(|(mode, keep)| world(mode, keep));
            for step in 0..50 {
                for _ in 0..random(24) {
                    let (index, from, kind, few) = (
                        random(200) as usize,
                        random(200) as usize,
                        random(12),
                        random(3) as usize,
                    );
                    let (at, size) = (
                        0x7000_0000 + random(4) * 0x1_0000 + random(256) * 256,
                        16 * (1 + random(180) as u32),
                    );
                    let stride = [4, 8, 16, 32, 48][random(5) as usize];
                    for world in &mut worlds {
                        let copied = world.records[from];
                        let slot = &mut world.records[index];
                        match kind {
                            0..=2 => write_guest_slot(slot, u32::MAX, 1, cbv_vsharp(at, size)),
                            3..=5 => write_guest_slot(
                                slot,
                                u32::MAX,
                                1,
                                struct_vsharp(at, size.div_ceil(stride), stride),
                            ),
                            6 => write_guest_slot(
                                slot,
                                u32::MAX,
                                1,
                                [NULL_VSHARP, cbv_vsharp(OWN + 256, 256)][few % 2],
                            ),
                            7 => *slot = [0; 8],
                            8 => world.record(index, &texture_view(TEXTURES[few], false)),
                            9 => world.record(index, &View::Constant(at, size)),
                            10 => world.record(
                                index,
                                &typed_view(0x7000_0000 + few as u64 * 0x1_8000, 64),
                            ),
                            _ => *slot = copied,
                        }
                    }
                }
                let tables: Vec<_> = (0..random(8))
                    .map(|_| {
                        let (at, slots) = (random(200) as usize, 1 + random(90) as usize);
                        let typed = (at..(at + 64).min(200))
                            .filter(|&i| worlds[0].is_typed(i))
                            .fold(0, |mask, i| mask | 1 << (i - at));
                        (
                            at,
                            slots,
                            (random(3) == 0).then(|| typed & random(u64::MAX)),
                        )
                    })
                    .collect();
                let changes: Vec<_> = tables
                    .iter()
                    .map(|_| {
                        (
                            random(3),
                            random(8),
                            random(4) * 0x1_0000,
                            1 + random(3) as usize,
                        )
                    })
                    .collect();
                let found = worlds.each_ref().map(|world| {
                    prepare(world, &tables, |n| match changes[n] {
                        (0, ..) => {}
                        (_, 0, page, id) => map(world, 0x7000_0000 + page, id),
                        (_, 1, page, _) => world
                            .host
                            .memory
                            .unmapped((ELSEWHERE + page) as usize, 0x1_0000),
                        (_, _, page, id) => map(world, ELSEWHERE + page, id),
                    })
                });
                for (n, command) in found[0].iter().enumerate() {
                    for (slot, &(index, old)) in command.iter().enumerate() {
                        for new in [1, 2].map(|world| found[world][n][slot].1) {
                            assert!(
                                old.zip(new).is_none_or(|(old, new)| old == new),
                                "seed {seed}, step {step}, command {n}, slot {index}: {old:x?}, {new:x?}"
                            );
                        }
                    }
                }
                for index in 0..200 {
                    let [last_old, last_new] = [0, 1].map(|world| {
                        let mut slots = found[world].iter().rev().flatten();
                        slots.find(|slot| slot.0 == index).map(|slot| slot.1)
                    });
                    if last_old.is_none() {
                        continue;
                    }
                    let [old, new, verified] = [0, 1, 2].map(|n| worlds[n].shown(index).0);
                    // A page can be mapped under a slot after the last command that reads it. The GPU then shows it, and what the
                    // CPU wrote for that command stays: a typed buffer, of which the next command to read the slot again can
                    // make the GPU's. (That writes the two rows too, here only the entry.)
                    let stayed = [(old.0, last_old), (new.0, last_new)]
                        .iter()
                        .any(|(entry, last)| *last == Some(Some(*entry)));
                    assert!(
                        old.0 == verified.0
                            && (old.0 == new.0 || stayed)
                            && [new, verified]
                                .iter()
                                .all(|w| old.3 || w.3 || (old.1, old.2) == (w.1, w.2)),
                        "seed {seed}, step {step}, slot {index}: {old:x?}, {new:x?}, {verified:x?}, last {last_old:x?}, {last_new:x?}"
                    );
                }
                kept += usize::from(keeps(&worlds[1]) == Some(true));
                ended += usize::from(keeps(&worlds[1]) == Some(false));
            }
        }
        assert!(
            kept > 1_000 && ended > 200,
            "{kept} submissions kept their slots, {ended} did not"
        );
    }
}

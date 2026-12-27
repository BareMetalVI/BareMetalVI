//! `BAREMETAL_SLOT_THREADS`: the slots of a submission read on several threads.
//!
//! Reading a slot is mostly waiting for memory: a thread of the title wrote it, and what it becomes goes where nobody has
//! looked since the ring came by last. So this thread and the kept helpers (`textures/helpers.rs`) first share the wanted
//! slots out, by words of 64. Each loads and checks those of its share, and writes the entries of the plain buffers among
//! them, which hang on nothing but the slot, the title pages looked up so far and what the entry shows: what the chip reads,
//! and the title range. It also clears the entries of slots that hold no view any more. All else that the host keeps of an
//! entry stays with this thread, which then goes over the slots in order, as without the switch, by the bytes that were
//! loaded. Of most words only counts are left to it.
//!
//! The helpers do one piece of work at a time. The list scan (`textures/list_split.rs`) uses them too, but holds the title
//! lock as this read does, so the two take turns. Should another thread's work have them, this thread reads its slots alone.
use super::*;
use crate::native::list::{LentTitles, TitleViews};
use crate::native::{ab, textures::helpers};
use std::sync::Mutex;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

/// The switch, and what its threads fill.
pub(super) struct Threads {
    /// How many read, this one among them; 0 for the way without the switch.
    count: usize,
    /// `verify`: in every other submission this thread then reads the slots alone, as without the switch, and compares. The
    /// others go the new way, for `BAREMETAL_SLOT_RUNS=verify` to compare what is kept of each entry too.
    verify: bool,
    turn: Cell<bool>,
    /// How many words of 64 slots a thread takes at a time.
    share: usize,
    looks: RefCell<Vec<Look>>,
    /// Slots that the helpers read, and those that `verify` found different.
    pub(super) used: Cell<u64>,
    pub(super) differs: Cell<u64>,
    /// `verify`: slots left alone whose entries a job of the GPU wrote while the threads read.
    by_chip: Cell<u64>,
    /// When the present second of `verify`'s lines began, and how many it has.
    told: Cell<Option<(Instant, u32)>>,
    /// Runs once, while the threads read.
    #[cfg(test)]
    pub(super) during: RefCell<Option<Box<dyn FnOnce()>>>,
    /// Whether this thread reads only once another has a share, so that what the others read hangs on no clock.
    #[cfg(test)]
    pub(super) after_others: Cell<bool>,
}

impl Threads {
    /// As this run was started.
    pub(super) fn launch() -> Self {
        let value = baremetal_core::switches::SLOT_THREADS.value();
        let count = match value.trim() {
            "1" | "verify" => helpers::HELPERS + 1,
            count => count.parse().unwrap_or(0),
        };
        Self::new(count, value.trim() == "verify", 8)
    }

    pub(super) fn new(count: usize, verify: bool, share: usize) -> Self {
        Self {
            count,
            verify,
            turn: Cell::new(false),
            share,
            looks: RefCell::default(),
            used: Cell::new(0),
            differs: Cell::new(0),
            by_chip: Cell::new(0),
            told: Cell::new(None),
            #[cfg(test)]
            during: RefCell::default(),
            #[cfg(test)]
            after_others: Cell::new(false),
        }
    }

    /// Whether the threads read `list` now, and whether that is compared. This one reads a few slots in the time that the
    /// others take to come.
    pub(super) fn now(&self, list: &[(u32, u64)]) -> (bool, bool) {
        let on = list.len() > 2 * self.share && ab::Switch::SlotThreads.enabled(self.count != 0);
        (on, on && self.verify && self.turn.get())
    }

    /// Whether one more line fits: four a second.
    fn tells(&self) -> bool {
        let now = Instant::now();
        let second = self
            .told
            .get()
            .filter(|told| now - told.0 < Duration::from_secs(1));
        let (from, lines) = second.unwrap_or((now, 0));
        self.told.set(Some((from, lines + 1)));
        lines < 4
    }

    /// A submission begins.
    pub(super) fn turn(&self) {
        self.turn.set(!self.turn.get());
    }

    /// Before [`Self::read`], for each word of `list`: the entries that something is kept of besides, and their title ranges.
    pub(super) fn lend(
        &self,
        list: &[(u32, u64)],
        mut lent: impl FnMut(usize, u64) -> (u64, LentTitles, bool),
    ) {
        let mut looks = self.looks.borrow_mut();
        if looks.len() < list.len() {
            looks.resize_with(list.len(), Look::default);
        }
        for (look, &(word, bits)) in looks.iter_mut().zip(list) {
            let (held, titles, sample) = lent(word as usize, bits);
            look.sample = sample;
            (look.held, look.titles) = (held, Some(titles));
        }
    }

    /// Reads the slots of `list` on several threads: a look for each of its words.
    pub(super) fn read<B: DescriptorBackend>(
        &self,
        shared: &Shared<'_, B>,
        list: &[(u32, u64)],
    ) -> Ref<'_, [Look]> {
        let _time = Timer::new(Metric::SlotThreadsTime);
        #[cfg(test)]
        if let Some(run) = self.during.take() {
            run();
        }
        let mut looks = self.looks.borrow_mut();
        let (own, others) = (std::thread::current().id(), AtomicU64::new(0));
        let shares = Mutex::new(looks.chunks_mut(self.share).zip(list.chunks(self.share)));
        #[cfg(test)]
        let (waits, taken) = (self.after_others.get(), AtomicBool::new(false));
        let work = || {
            let mut read = 0;
            loop {
                let next = shares.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((looks, words)) = next else { break };
                #[cfg(test)]
                taken.fetch_or(std::thread::current().id() != own, Ordering::Relaxed);
                for (look, &(word, slots)) in looks.iter_mut().zip(words) {
                    shared.read(word as usize, slots, look);
                    read += u64::from(slots.count_ones());
                }
            }
            if std::thread::current().id() != own {
                others.fetch_add(read, Ordering::Relaxed);
            }
        };
        let beside_others = || {
            #[cfg(test)]
            while waits && std::thread::current().id() == own && !taken.load(Ordering::Relaxed) {
                std::thread::yield_now();
            }
            work();
        };
        if self.count < 2 || !helpers::run_on(self.count - 1, &beside_others) {
            frame_time::count(Metric::SlotThreadsAlone, 1);
            work();
        }
        let others = others.into_inner();
        frame_time::count(Metric::SlotThreadsUsed, others);
        self.used.set(self.used.get() + others);
        drop(shares);
        drop(looks);
        Ref::map(self.looks.borrow(), |looks| &looks[..list.len()])
    }
}

/// What the threads share of a read.
pub(super) struct Shared<'a, B: DescriptorBackend> {
    /// Where the heap's slots are, or for `verify` the slots as they were.
    pub(super) start: u64,
    pub(super) before: Option<&'a SlotBytes>,
    pub(super) rows: &'a Rows<'a, B>,
    pub(super) title: &'a TitleViews,
    pub(super) pages: &'a PageWords,
    pub(super) handed: &'a Handed,
    pub(super) pure: &'a [u64],
    /// The slots that shaders read as typed buffers.
    pub(super) typed: &'a [u64],
    pub(super) light: bool,
    /// Whether a buffer of small strides can stay the texel buffer it is ([`Rows::unread`]).
    pub(super) once: bool,
    pub(super) trace: bool,
}

// SAFETY: the threads read what this refers to, which stays as it is while they do, and write no rows but those of the slots in
// their share. Of the two tables they use the address and the length alone.
unsafe impl<B: DescriptorBackend> Sync for Shared<'_, B> {}

impl<B: DescriptorBackend> Shared<'_, B> {
    /// [`Look::read`], and what [`Scan::read`] would write of the slots that it finds to be plain buffers or empty. Not of a
    /// buffer that asks for more: whose page is not looked up yet, that a job of the GPU may still write, or that is or
    /// becomes a texel buffer.
    fn read(&self, word: usize, wanted: u64, look: &mut Look) {
        let mut clock = SlotClock::default();
        clock.start(look.sample);
        look.read(self.start, self.before, word, wanted);
        clock.end(RAW);
        if self.trace {
            look.same_pure = self.rows.same_buffers(word, self.pure[word], look);
            clock.resume();
        }
        let (typed, all_pure) = (self.typed[word], self.pure[word]);
        let titles = look.titles.as_mut().expect("lent before");
        let mut bits = look.valid;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (index, bit, tail) = (word * 64 + i, 1u64 << i, &look.tails[i]);
            let (v, pure) = (words(tail), all_pure & bit != 0);
            // As for a page that is not looked up, the null view is left to this thread.
            if v == NULL_VSHARP || !pure && self.handed.unfinished(index) {
                continue;
            }
            let (addr, size, stride) = vsharp_range(v);
            let Some(gpu) = self.pages.known(addr, size) else {
                continue;
            };
            let plain = [gpu, 0, size];
            let entry = if !is_typed_candidate_v(tail) {
                Some(plain)
            } else if typed & bit != 0 {
                None
            } else if self.once {
                self.rows.unread(index, plain, pure)
            } else {
                (self.light && !self.rows.texels(index, tail)).then_some(plain)
            };
            let Some(entry) = entry else { continue };
            clock.end(MAKE);
            titles.insert(self.title, i, (addr, size, None));
            clock.end(BOOKS);
            self.rows.write_buffer(index, v, entry, stride);
            clock.end(WRITE);
            look.written |= bit;
        }
        clock.end(MAKE);
        if self.light {
            look.emptied = wanted & !look.tagged & (look.held | all_pure);
            bits = look.emptied;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                titles.remove(i);
                clock.end(BOOKS);
                self.rows.write(word * 64 + i, [0; 3], &[0; 8], [0; 2]);
                clock.end(WRITE);
            }
        }
        if look.sample {
            clock.report();
        }
    }
}

/// What is written of a slot: its entry, its rows of the two tables and its title range.
type Row = (
    [u64; 3],
    Option<[u32; 8]>,
    Option<[u32; 2]>,
    Option<TitleView>,
);

/// `verify`: the rows of the wanted slots, in order, as they were and as the threads left them.
pub(super) struct Twice {
    old: Vec<Row>,
    threads: Vec<Row>,
    /// How long after the first the second were read.
    after: Duration,
}

impl<B: DescriptorBackend> Rows<'_, B> {
    fn row(&self, title: &TitleViews, index: usize) -> Row {
        let views = baremetal_shader::emit::HEAP_VIEWS as usize;
        // SAFETY: as in [`Self::write`]; the two tables hold a row for each slot, that of strides up to `HEAP_VIEWS`.
        let (entry, address, strides) = unsafe {
            (
                self.entries.add(index).read_volatile(),
                self.addresses
                    .map(|pages| pages.ptr().cast::<[u32; 8]>().add(index).read_volatile()),
                self.strides.filter(|_| index < views).map(|pages| {
                    [index, views + index]
                        .map(|at| pages.ptr().cast::<u32>().add(at).read_volatile())
                }),
            )
        };
        (entry, address, strides, title.get(&index).copied())
    }

    pub(super) fn all(&self, title: &TitleViews, slots: &SlotBytes) -> Vec<Row> {
        slots.iter().map(|slot| self.row(title, slot.0)).collect()
    }
}

impl Twice {
    /// Puts the rows of `slots` back as they were at `since`, for this thread to write. Not those that a job of the GPU may
    /// still write: it can have done so since, and nobody would write them again.
    #[cold]
    pub(super) fn back<B: DescriptorBackend>(
        rows: &Rows<'_, B>,
        title: &mut TitleViews,
        slots: &SlotBytes,
        handed: &Handed,
        (old, since): (Vec<Row>, Instant),
    ) -> Self {
        let (threads, after) = (rows.all(title, slots), since.elapsed());
        for (&(index, _), &(entry, address, strides, range)) in slots.iter().zip(&old) {
            if !handed.unfinished(index) {
                rows.write(
                    index,
                    entry,
                    &address.unwrap_or_default(),
                    strides.unwrap_or_default(),
                );
            }
            match range {
                Some(range) => title.insert(index, range),
                None => title.remove(&index),
            };
        }
        Self {
            old,
            threads,
            after,
        }
    }
}

impl<B: DescriptorBackend> Scan<'_, B> {
    /// `verify`: compares what the threads found of the slots `before` and wrote for them with what this thread, which has
    /// read them alone since, has found and written.
    #[cold]
    pub(super) fn compare(
        &self,
        looks: &[Look],
        list: &[(u32, u64)],
        before: &SlotBytes,
        twice: &Twice,
    ) {
        let (threads, mut own, mut at) = (&self.host.slots.threads, Look::default(), 0);
        for (look, &(word, wanted)) in looks.iter().zip(list) {
            let word = word as usize;
            own.read(0, Some(before), word, wanted);
            let mut bits = wanted;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (index, bit) = (word * 64 + i, 1u64 << i);
                let (old, theirs, ours) = (
                    &twice.old[at],
                    &twice.threads[at],
                    self.rows.row(&self.title, index),
                );
                at += 1;
                let (written, emptied) = (look.written & bit != 0, look.emptied & bit != 0);
                // What the threads leave alone shows what it did, unless a job of the GPU has run since.
                let late = !written && self.handed.unfinished(index);
                let expected = if written || emptied { &ours } else { old };
                let kept = (theirs.0, theirs.1, theirs.2) == (expected.0, expected.1, expected.2);
                if late && !kept {
                    frame_time::count(Metric::SlotThreadsByChip, 1);
                    threads.by_chip.set(threads.by_chip.get() + 1);
                }
                let same = (kept || late)
                    && theirs.3 == expected.3
                    && (!(written || emptied) || (self.pure[word] & bit != 0) == written);
                let differ =
                    look.tagged ^ own.tagged | look.checked ^ own.checked | look.valid ^ own.valid;
                let read = look.heads[i] == own.heads[i]
                    && (own.checked & bit == 0 || look.tails[i] == own.tails[i]);
                if same && read && differ & bit == 0 {
                    continue;
                }
                frame_time::count(Metric::SlotThreadsDiffer, 1);
                let n = threads.differs.get() + 1;
                threads.differs.set(n);
                if threads.tells() {
                    tracing::warn!(
                        n,
                        after_us = twice.after.as_micros() as u64,
                        "BAREMETAL_SLOT_THREADS: slot {index} of the heap at {:#x}, GPU job open {late}, written by the threads {written}, emptied {emptied}: {theirs:x?}, this thread {ours:x?}, before {old:x?}, slot {:x?} {:x?}",
                        self.heap.start,
                        own.heads[i],
                        own.tails[i]
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::direct_vsharp::tests::{
        cbv_vsharp, setup_direct_host, struct_vsharp, write_guest_slot,
    };
    use super::super::tests::World;
    use super::*;
    use std::sync::atomic::{AtomicBool, fence};

    /// A thread of the title writes the slots while they are read, slowly, so that many are read half written; and another
    /// one's work has the helpers at times. An entry then shows one view of its slot, whole, and in the end the last one.
    #[test]
    fn a_slot_written_while_it_is_read_shows_one_of_its_views() {
        // Each view of each slot has a place and a size of its own.
        let view = |index: usize, n: usize| (16 * index + n % 16) as u32;
        let v = |view: u32| cbv_vsharp(0x7000_0000 + u64::from(view) * 16, 16 * (view + 1));
        for (count, verify) in [
            (0, false),
            (1, false),
            (2, false),
            (4, false),
            (8, false),
            (8, true),
        ] {
            let mut world = World::new((PrepMode::On, true));
            world.host.slots.threads = Threads::new(count, verify, 1);
            let (slots, done, mut torn) = (
                world.records.as_mut_ptr() as usize,
                AtomicBool::new(false),
                0,
            );
            let last = std::thread::scope(|scope| {
                let title = scope.spawn(|| {
                    for n in 0.. {
                        for index in 0..200 {
                            let mut slot = [0; 8];
                            write_guest_slot(&mut slot, u32::MAX, 1, v(view(index, n)));
                            // SAFETY: a slot of `world`. In the order of `descriptor::try_record_direct_guest_in`.
                            unsafe {
                                let at = (slots as *mut u32).add(8 * index);
                                at.add(3).write_volatile(0);
                                fence(Ordering::Release);
                                for i in [0, 1, 2, 4, 5, 6, 7] {
                                    at.add(i).write_volatile(slot[i]);
                                    std::hint::spin_loop();
                                }
                                fence(Ordering::Release);
                                at.add(3).write_volatile(slot[3]);
                            }
                        }
                        // Both threads end by themselves should a submission panic.
                        if done.load(Ordering::Relaxed) || n == 1_000_000 {
                            return n;
                        }
                    }
                    unreachable!()
                });
                scope.spawn(|| {
                    for _ in 0..200_000 {
                        if done.load(Ordering::Relaxed) {
                            break;
                        }
                        helpers::run_on(1, &|| std::thread::sleep(Duration::from_micros(50)));
                        std::thread::sleep(Duration::from_micros(50));
                    }
                });
                for step in 0..1500 {
                    world.submit(&[(0, 200, None)]);
                    torn += world
                        .host
                        .slots
                        .threads
                        .looks
                        .borrow()
                        .iter()
                        .map(|look| (look.checked & !look.valid).count_ones())
                        .sum::<u32>();
                    for index in 0..200 {
                        let ((entry, address, stride, _), range) = world.shown(index);
                        if address == [0; 8] {
                            assert_eq!(
                                (entry, stride, range),
                                ([0; 3], 0, None),
                                "{count} threads, step {step}, slot {index}"
                            );
                            continue;
                        }
                        let shown = (0..16)
                            .map(|n| v(view(index, n)))
                            .find(|v| v[..] == address[..4]);
                        let shown = shown.unwrap_or_else(|| {
                            panic!("{count} threads, step {step}, slot {index}: {address:x?}")
                        });
                        let (at, size, step_of) = vsharp_range(shown);
                        // Of a slot last seen half written the range can be gone, with one thread too.
                        assert_eq!(
                            (entry, stride, range.unwrap_or((at, size))),
                            (world.entry_of(shown), step_of, (at, size)),
                            "{count} threads, step {step}, slot {index}"
                        );
                    }
                }
                done.store(true, Ordering::Relaxed);
                title.join().unwrap()
            });
            world.submit(&[(0, 200, None)]);
            for index in 0..200 {
                assert_eq!(
                    world.shown(index).0.1[..4],
                    v(view(index, last)),
                    "{count} threads, slot {index}"
                );
            }
            let threads = &world.host.slots.threads;
            assert_eq!(
                (threads.differs.get(), threads.used.get() > 0),
                (0, count > 1),
                "{count} threads"
            );
            assert!(
                torn > 0 || count == 0,
                "{count} threads: no slot was read half written"
            );
        }
    }

    /// A job of an earlier submission writes its entry while the threads read: no fault of theirs, and what it wrote stays.
    #[test]
    fn an_entry_that_the_chip_writes_during_the_read_is_no_difference() {
        let mut world = World::new((PrepMode::On, false));
        world.host.typed_once = TypedOnce::new(PrepMode::Off); // else the CPU translates the view
        world.host.slots.threads = Threads::new(2, true, 1);
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        let v = struct_vsharp(0x7000_0400, 8, 8);
        write_guest_slot(&mut world.records[0], u32::MAX, 1, v);
        // Every other submission compares: the first and the third.
        for _ in 0..2 {
            world.submit(&[(0, 200, None)]);
        }
        assert_ne!(world.shown(0).0.0, world.entry_of(v), "the job has not run");
        let world = Rc::new(world);
        let late = world.clone();
        let run = move || assert!(late.run_job());
        world.host.slots.threads.during.replace(Some(Box::new(run)));
        world.submit(&[(0, 200, None)]);
        assert!(world.host.slots.threads.during.borrow().is_none());
        assert_eq!(
            world.shown(0).0.0,
            world.entry_of(v),
            "as the chip wrote it"
        );
        let threads = &world.host.slots.threads;
        assert_eq!((threads.differs.get(), threads.by_chip.get()), (0, 1));
        // An entry that no job has is still compared.
        let entries = world.host.backend.direct_pool_slots_ptr(&world.heap.heap);
        let entries = entries.unwrap().0;
        // SAFETY: slot 1 has an entry, which only this thread uses.
        let wrong = move || unsafe { entries.add(1).write([1; 3]) };
        world.submit(&[(0, 200, None)]);
        threads.during.replace(Some(Box::new(wrong)));
        world.submit(&[(0, 200, None)]);
        assert_eq!((threads.differs.get(), threads.by_chip.get()), (1, 1));
    }

    /// The time of a read, for this thread, of 6,000 slots of a ring that another thread wrote just before.
    #[test]
    #[ignore = "CPU benchmark: run --release --ignored --nocapture"]
    fn the_time_of_a_read_by_the_number_of_threads() {
        const READ: usize = 6000;
        let mut records = vec![[0u32; 8]; 1 << 20];
        let (mut host, heap) = setup_direct_host(&mut records);
        host.slots = SlotRuns::new(PrepMode::On, true);
        let ways = [
            (0, false),
            (1, false),
            (2, false),
            (3, false),
            (4, false),
            (6, false),
            (4, true),
            (6, true),
        ];
        let (mut times, mut others, mut at) =
            (vec![Vec::new(); ways.len()], vec![0; ways.len()], 0);
        for step in 0..ways.len() * 700 {
            let (way, (count, ahead)) = (step % ways.len(), ways[step % ways.len()]);
            let slots = &mut records[at..at + READ];
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    for (i, slot) in slots.iter_mut().enumerate() {
                        // One in five holds no view.
                        *slot = [0; 8];
                        if i % 5 != 0 {
                            write_guest_slot(
                                slot,
                                u32::MAX,
                                1,
                                cbv_vsharp(0x7000_0000 + ((i * 7 + step) % 480) as u64 * 256, 256),
                            );
                        }
                    }
                });
            });
            let mut wanted = Wanted::default();
            wanted.fit(records.len());
            wanted.add(at..at + READ, TypedPromote::None);
            wanted.sort();
            host.slots.threads = Threads {
                looks: host.slots.threads.looks.take().into(),
                ..Threads::new(count, false, 8)
            };
            if ahead {
                helpers::wake_ahead();
                let woken = Instant::now();
                while woken.elapsed() < Duration::from_micros(100) {
                    std::hint::spin_loop();
                }
            }
            let start = Instant::now();
            assert!(host.read_heap(&heap, &wanted));
            times[way].push(start.elapsed());
            others[way] += host.slots.threads.used.get();
            at = if at + 2 * READ > records.len() {
                0
            } else {
                at + READ
            };
        }
        for (((count, ahead), mut times), others) in ways.into_iter().zip(times).zip(others) {
            let reads = times.len();
            times.sort();
            println!(
                "{count} threads{}: {:.0} us (a quarter under {:.0}, a quarter over {:.0}), {:.0} of 100 slots read by others",
                if ahead { ", woken ahead" } else { "" },
                times[reads / 2].as_secs_f64() * 1e6,
                times[reads / 4].as_secs_f64() * 1e6,
                times[3 * reads / 4].as_secs_f64() * 1e6,
                100.0 * others as f64 / (reads * READ) as f64
            );
        }
    }
}

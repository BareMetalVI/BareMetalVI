//! `BAREMETAL_TRACE_EARLY_REUSE`: what changes under a submission that the GPU has not finished.
//!
//! The GPU reads the entries of a table from the host's heap. There is one copy of it, and each submission writes the slots
//! that changed into it when it is made, however many before it have yet to run. Constants the GPU reads from the title's
//! memory. So the title may write neither before it knows that the GPU is done with them: by a value that the lists write
//! behind their commands, or by a fence behind them. Here each submission is kept until its command buffers have finished,
//! with the slots its shaders say they read, some of its constants, its values and the title's next signal on its queue.
//!
//! A find counts once the GPU's own end time shows that the submission still ran [`MARGIN`] later (`early_ran_on`: how much):
//! - `early_slots`: slots the title wrote anew; `early_slots_told`: those whose list it could know to be done by then;
//! - `early_entries`: entries of the heap that show something else; `early_entries_ours`: those whose slot the title left alone;
//! - `early_constants`: constants the title changed, of the [`SAMPLES`] looked at;
//! - `early_told`: submissions the title could know to be done.
//!
//! `early_looked` counts what was looked at of unfinished submissions, `early_by_chip` copies and fills that write slots.
//! Not seen: entries the GPU's own translation writes (their slots are), those a command writes again in its turn
//! (`slot_late`), slots that a shader reaches by an index it computes, and all but the last submission that reads a slot.
use super::*;
use crate::native::list::View;
use crate::native::title::read_title;
use baremetal_backend::guest_descriptor::CONSTANT_DWORD3;
use baremetal_metal::frame_time::host_seconds;
use std::fmt::Write as _;

/// The constants looked at of a submission, spread over its commands.
const SAMPLES: usize = 64;
/// In seconds: a submission's values land a moment before it ends.
const MARGIN: f64 = 0.0003;
/// The first finds have a log line, then those of one frame in [`EVERY`].
const LINES: u32 = 100;
const EVERY: u64 = 64;

/// A table that a shader reads, by its heap and the slots it says it reads.
struct Table {
    heap: *const (),
    slots: Range<usize>,
    /// The place of its list in the submission.
    list: usize,
    /// The pipeline.
    program: Rc<str>,
}

/// A submission until its command buffers have finished.
struct Sent<F> {
    /// How many times the title had presented.
    frame: u64,
    /// Its place among the frame's submissions with lists, from 1.
    nth: u32,
    queue: usize,
    /// Its command buffers. No end: it is being made. Empty: they have finished.
    marks: Range<u64>,
    at: f64,
    tables: Vec<Table>,
    /// The slots of `tables`, each once, until it is made.
    slots: Vec<(*const (), usize)>,
    constants: Vec<(u64, [u8; 32], Rc<str>)>,
    /// Where its lists write a value behind their commands, in how many bytes, and which; with the list's place.
    values: Vec<(usize, (u64, u8, u64))>,
    /// The title's first signal behind it.
    signal: Option<(Rc<F>, u64)>,
    /// Whether the title can know that it is done.
    told: bool,
    finds: Vec<(Metric, u64, f64)>,
    /// Whether a line was written about it.
    lined: bool,
}

impl<F> Sent<F> {
    fn runs(&self) -> bool {
        !self.marks.is_empty()
    }

    fn name(&self) -> String {
        let Self {
            frame,
            nth,
            queue,
            marks,
            ..
        } = self;
        format!("submission {nth} of frame {frame} (queue {queue:x}, command buffers {marks:?})")
    }
}

pub(super) struct Early<F> {
    on: bool,
    open: VecDeque<Sent<F>>,
    /// The number of the first of `open`, from 1.
    first: u32,
    /// For each slot of a heap, the last submission whose shaders say they read it.
    reads: Vec<(*const (), Vec<Read>)>,
    frame: u64,
    nth: u32,
    lines: u32,
    #[cfg(test)]
    counted: Vec<(Metric, u64)>,
}

impl<F> Early<F> {
    pub(super) fn new(on: bool) -> Self {
        Self {
            on,
            open: VecDeque::new(),
            first: 1,
            reads: Vec::new(),
            frame: 0,
            nth: 0,
            lines: 0,
            #[cfg(test)]
            counted: Vec::new(),
        }
    }

    fn unfinished(&self, number: u32) -> bool {
        number
            .checked_sub(self.first)
            .and_then(|at| self.open.get(at as usize))
            .is_some_and(Sent::runs)
    }

    /// Whether the next find has a line.
    fn line(&self) -> bool {
        self.lines < LINES || self.frame % EVERY == 0
    }
}

/// What a submission found in a slot.
#[derive(Clone, Copy, Default)]
struct Read {
    /// The submission's number.
    by: u32,
    /// The slot's [`stamp`].
    stamp: u32,
    /// The entry once its commands were made, unless the GPU's translation was still to write it.
    entry: Option<[u64; 3]>,
    /// The last job of the GPU's translation with the entry.
    job: u32,
}

/// A slot that is no longer as an unfinished submission found it.
struct Change {
    /// Its heap's place among those of the new submission.
    heap: usize,
    slot: usize,
    was: Read,
    entry: Option<[u64; 3]>,
    /// Whether the entry shows something else.
    other: bool,
    /// Whether the title wrote the slot.
    title: bool,
}

/// What of a slot changes when the title writes another view there.
#[inline]
fn stamp<B: GraphicsBackend>(heap: &NativeHeap<B>, slot: usize) -> u32 {
    // SAFETY: `reads_heap` found every slot of the heap readable.
    let head = unsafe { read_volatile_16((heap.start + slot as u64 * 32) as *const u8) };
    let word = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().expect("4 bytes"));
    word(0) ^ word(4).rotate_left(8) ^ word(8).rotate_left(16) ^ word(12)
}

/// Whether a reader of the entry `was` finds the same in `now`: also in the texel buffer made of a plain one.
pub(super) fn shows(was: [u64; 3], now: [u64; 3]) -> bool {
    now == was || was[1] == 0 && now[0] == was[0] && now[2] as u32 == was[2] as u32
}

fn constant(address: u64) -> Option<[u8; 32]> {
    let mut bytes = [0; 32];
    crate::native::safe_read(address as *const u8, &mut bytes).then_some(bytes)
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Whether the title can know that `sent` is done.
    fn early_told(&self, sent: &Sent<B::Fence>) -> bool {
        let signal = sent.signal.as_ref();
        signal.is_some_and(|(fence, value)| self.backend.completed(fence) >= *value)
            || !sent.values.is_empty() && sent.values.iter().all(|v| self.early_landed(&v.1))
    }

    fn early_landed(&self, &(at, bytes, value): &(u64, u8, u64)) -> bool {
        read_title(&self.memory, at, bytes).is_some_and(|now| now >= value)
    }

    /// The submission just made is the title's on `queue`.
    pub(in crate::native) fn early_sent(&self, queue: usize) {
        let mut early = self.slots.early.borrow_mut();
        let early = &mut *early;
        let Some(last) = early.open.back_mut().filter(|s| s.marks.end == u64::MAX) else {
            return;
        };
        (last.queue, last.marks.end) = (queue, self.backend.work_mark().unwrap_or(0));
        let slots = std::mem::take(&mut last.slots);
        for heap in &*self.heaps.borrow() {
            let key = Rc::as_ptr(heap).cast();
            let Some((_, reads)) = early.reads.iter_mut().find(|r| r.0 == key) else {
                continue;
            };
            let handed = heap.handed.borrow();
            for &(_, slot) in slots.iter().filter(|s| s.0 == key) {
                let read = &mut reads[slot];
                read.job = handed.last.get(slot).copied().unwrap_or(0);
                read.entry = (!handed.unfinished(slot))
                    .then(|| self.backend.argument_words(&heap.heap, slot))
                    .flatten();
            }
        }
    }

    /// The title presents: what is submitted from now on is of the next frame.
    pub(in crate::native) fn early_presented(&self) {
        let mut early = self.slots.early.borrow_mut();
        (early.frame, early.nth) = (early.frame + 1, 0);
    }

    /// The title is about to signal `fence` on `queue`.
    pub(in crate::native) fn early_signal(&self, queue: usize, fence: &Rc<B::Fence>, value: u64) {
        let mut early = self.slots.early.borrow_mut();
        if !early.on || self.backend.completed(fence) >= value {
            return;
        }
        for sent in early.open.iter_mut().filter(|s| s.queue == queue) {
            sent.signal.get_or_insert_with(|| (fence.clone(), value));
        }
    }

    /// At the start of a submission: looks at the unfinished ones, and settles the finds of those that have finished.
    pub(super) fn early_follow(&self) {
        let mut early = self.slots.early.borrow_mut();
        if !early.on {
            return;
        }
        let early = &mut *early;
        if let Some(last) = early.open.back_mut() {
            last.marks.end = last.marks.end.min(self.backend.work_mark().unwrap_or(0));
        }
        let mut looked = 0;
        // What the title knows of one, it knows of those before it on the queue.
        let mut told = Vec::new();
        for sent in early.open.iter_mut().rev().filter(|s| s.runs()) {
            looked += 1;
            if !sent.told && (told.contains(&sent.queue) || self.early_told(sent)) {
                sent.told = true;
                sent.finds.push((Metric::EarlyTold, 1, host_seconds()));
            }
            if sent.told {
                told.push(sent.queue);
            }
        }
        // The next to finish: a change stays to be seen until then.
        for at in 0..early.open.len().min(2) {
            let mut constants = std::mem::take(&mut early.open[at].constants);
            looked += constants.len() as u64;
            let changed: Vec<_> = constants
                .extract_if(.., |c| constant(c.0) != Some(c.1))
                .collect();
            early.open[at].constants = constants;
            if let Some((address, was, program)) = changed.first() {
                let found = [(Metric::EarlyConstants, changed.len() as u64)];
                self.early_found(early, at, &found, |line| {
                    let now = constant(*address);
                    let _ = write!(line, "{} constants changed, first {address:#x} of {program}: {was:x?}, now {now:x?}", changed.len());
                });
            }
        }
        frame_time::count(Metric::EarlyLooked, looked);
        for at in 0..early.open.len() {
            let marks = early.open[at].marks.clone();
            if marks.is_empty() || self.backend.unfinished(marks.clone()) > 0 {
                continue;
            }
            let ended = self.backend.last_end(marks).unwrap_or_else(host_seconds);
            let sent = &mut early.open[at];
            let (mut ran_on, mut knew) = (None::<f64>, None);
            for (metric, n, found) in sent.finds.drain(..) {
                let later = ended - found;
                ran_on = Some(ran_on.map_or(later, |r| r.max(later)));
                if later < MARGIN {
                    continue;
                }
                if metric == Metric::EarlyTold {
                    knew = Some(later);
                }
                frame_time::count(metric, n);
                frame_time::maximum(Metric::EarlyRanOn, (later * 1e9) as u64);
                #[cfg(test)]
                early.counted.push((metric, n));
            }
            let (name, lined) = (sent.name(), sent.lined);
            (sent.marks, sent.tables, sent.constants) = (0..0, Vec::new(), Vec::new());
            if let Some(knew) = knew
                && early.line()
            {
                early.lines += 1;
                tracing::warn!(
                    "BAREMETAL_TRACE_EARLY_REUSE: the title could know {name} to be done {:.2} ms before it was",
                    knew * 1e3
                );
            } else if lined && let Some(ran_on) = ran_on {
                tracing::warn!(
                    "BAREMETAL_TRACE_EARLY_REUSE: {name} ended {:.2} ms after the first find",
                    ran_on * 1e3
                );
            }
        }
        while early.open.front().is_some_and(|s| !s.runs()) {
            early.open.pop_front();
            early.first += 1;
        }
    }

    /// Notes finds in the submission `at`, with a line that `what` ends if Metal has not reported it finished.
    fn early_found(
        &self,
        early: &mut Early<B::Fence>,
        at: usize,
        found: &[(Metric, u64)],
        what: impl FnOnce(&mut String),
    ) {
        let now = host_seconds();
        let sent = &mut early.open[at];
        let finds = found.iter().filter(|f| f.1 > 0);
        sent.finds
            .extend(finds.map(|&(metric, n)| (metric, n, now)));
        let (frame, told, age) = (sent.frame, sent.told, (now - sent.at) * 1e3);
        if self.backend.unfinished(sent.marks.clone()) == 0 || !early.line() {
            return;
        }
        early.lines += 1;
        early.open[at].lined = true;
        let values = &early.open[at].values;
        let landed = values.iter().filter(|v| self.early_landed(&v.1)).count();
        let of_frame = early.open.iter().filter(|s| s.frame == frame && s.runs());
        let of_frame: usize = of_frame
            .map(|s| self.backend.unfinished(s.marks.clone()))
            .sum();
        let all = self.backend.unfinished(0..u64::MAX);
        let mut line = String::new();
        what(&mut line);
        let (name, of) = (early.open[at].name(), values.len());
        tracing::warn!(
            "BAREMETAL_TRACE_EARLY_REUSE: {name}, {age:.1} ms old, is unfinished, as are {of_frame} command buffers of its frame and \
             {all} in all; the title can know it done: {told}, by {landed} of {of} values. In submission {} of frame {}: {line}",
            early.nth + 1,
            early.frame
        );
    }

    /// Once the slots of `lists` are read, looks at those of them that an unfinished submission reads, and takes this one in.
    pub(super) fn early_read(
        &self,
        lists: &[&NativeList<B>],
        heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)],
    ) {
        let mut early = self.slots.early.borrow_mut();
        if !early.on {
            return;
        }
        let early = &mut *early;
        let mut looked = 0;
        let mut changed: Vec<(u32, Vec<Change>)> = Vec::new();
        for (at, (heap, _, wanted)) in heaps.iter().enumerate().filter(|h| h.1.1) {
            let key = Rc::as_ptr(heap).cast();
            let Some((_, reads)) = early.reads.iter().find(|r| r.0 == key) else {
                continue;
            };
            let handed = heap.handed.borrow();
            wanted.runs(|run| {
                for slot in run {
                    let was = reads[slot];
                    if !early.unfinished(was.by) {
                        continue;
                    }
                    looked += 1;
                    let title = stamp(heap, slot) != was.stamp;
                    let entry = self.backend.argument_words(&heap.heap, slot);
                    let other = was
                        .entry
                        .zip(entry)
                        .is_some_and(|(was, now)| !shows(was, now))
                        && handed.last.get(slot).is_none_or(|&job| job == was.job);
                    if !title && !other {
                        continue;
                    }
                    let change = Change {
                        heap: at,
                        slot,
                        was,
                        entry,
                        other,
                        title,
                    };
                    match changed.iter_mut().find(|c| c.0 == was.by) {
                        Some(of) => of.1.push(change),
                        None => changed.push((was.by, vec![change])),
                    }
                }
            });
        }
        frame_time::count(Metric::EarlyLooked, looked);
        for (reader, slots) in &changed {
            let at = (reader - early.first) as usize;
            let sent = &early.open[at];
            let told = sent.told || self.early_told(sent);
            // Up to this list the title can know it is done, by a value in the middle.
            let landed = sent
                .values
                .iter()
                .filter(|v| self.early_landed(&v.1))
                .map(|v| v.0)
                .max();
            let (mut title, mut known, mut entries, mut ours) = (0, 0, 0, 0);
            let table = |c: &Change| {
                let key = Rc::as_ptr(&heaps[c.heap].0).cast();
                let mut tables = sent.tables.iter().rev();
                tables.find(|t| t.heap == key && t.slots.contains(&c.slot))
            };
            for c in slots {
                title += u64::from(c.title);
                entries += u64::from(c.other);
                ours += u64::from(!c.title);
                let in_reach =
                    || landed.is_some() && table(c).is_some_and(|t| landed >= Some(t.list));
                known += u64::from(c.title && (told || in_reach()));
            }
            let mut first = String::new();
            let shown = if early.line() { 6 } else { 0 };
            let others = slots.iter().filter(|c| c.other);
            for c in others.chain(slots.iter().filter(|c| !c.other)).take(shown) {
                let heap = &heaps[c.heap].0;
                let (program, now) = (
                    table(c).map(|t| &t.program),
                    self.read_guest_slot(heap, c.slot, true),
                );
                let _ = write!(
                    first,
                    "; slot {} of the heap at {:#x} for {program:?}, by the title {}: {:x?} to {:x?}, slot now {now:x?}",
                    c.slot, heap.start, c.title, c.was.entry, c.entry
                );
            }
            let found = [
                (Metric::EarlySlots, title),
                (Metric::EarlySlotsTold, known),
                (Metric::EarlyEntries, entries),
                (Metric::EarlyEntriesOurs, ours),
            ];
            self.early_found(early, at, &found, |line| {
                let _ = write!(line, "{title} slots written by the title ({known} it can know done), {entries} entries changed ({ours} without it){first}");
            });
        }
        if !lists.is_empty() {
            let sent = self.early_take(early, lists, heaps);
            early.open.push_back(sent);
        }
    }

    /// The submission of `lists`, now the last to read the slots its shaders say they read.
    fn early_take(
        &self,
        early: &mut Early<B::Fence>,
        lists: &[&NativeList<B>],
        heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)],
    ) -> Sent<B::Fence> {
        early.nth += 1;
        let number = early.first + early.open.len() as u32;
        let commands = lists.iter().map(|l| l.cmds.len());
        let stride = commands.sum::<usize>() / SAMPLES + 1;
        let (mut tables, mut constants) = (Vec::new(), Vec::new());
        let commands = (0..lists.len())
            .flat_map(|at| self.table_commands(&lists[at..=at]).map(move |c| (at, c)));
        for (n, (list, (root, binding))) in commands.enumerate() {
            let Some(binding) = binding else { continue };
            let mut sample = |address: u64| {
                if n % stride == 0
                    && constants.len() < SAMPLES
                    && let Some(bytes) = constant(address)
                {
                    constants.push((address, bytes, binding.name.clone()));
                }
            };
            for (slot, r) in root.iter().enumerate() {
                match r {
                    Some(Root::Table(heap, first)) => {
                        let last = *first + table_check_count(slot, Some(binding), 0);
                        let span = *first..last.min(heap.count);
                        if span.is_empty() || !heaps.iter().any(|h| h.1 && Rc::ptr_eq(&h.0, heap)) {
                            continue;
                        }
                        for index in span.clone().take(if n % stride == 0 { 4 } else { 0 }) {
                            let Some(view) = self.read_guest_slot(heap, index, true) else {
                                continue;
                            };
                            let v = std::array::from_fn(|i| {
                                u32::from_le_bytes(
                                    view[16 + 4 * i..20 + 4 * i].try_into().expect("4 bytes"),
                                )
                            });
                            if view[..4] == VIEW_TAG.to_le_bytes() && v[3] == CONSTANT_DWORD3 {
                                sample(vsharp_range(v).0);
                            }
                        }
                        tables.push(Table {
                            heap: Rc::as_ptr(heap).cast(),
                            slots: span,
                            list,
                            program: binding.name.clone(),
                        });
                    }
                    Some(Root::View(address))
                        if binding.views.contains(&(slot as u8, View::Cbv)) =>
                    {
                        sample(*address)
                    }
                    _ => {}
                }
            }
        }
        let mut slots = Vec::new();
        for (heap, ..) in heaps.iter().filter(|h| h.1) {
            let key = Rc::as_ptr(heap).cast();
            let at = early.reads.iter().position(|r| r.0 == key);
            let at = at.unwrap_or_else(|| {
                early.reads.push((key, Vec::new()));
                early.reads.len() - 1
            });
            let reads = &mut early.reads[at].1;
            reads.resize(heap.count, Read::default());
            for slot in tables
                .iter()
                .filter(|t| t.heap == key)
                .flat_map(|t| t.slots.clone())
            {
                if reads[slot].by != number {
                    reads[slot] = Read {
                        by: number,
                        stamp: stamp(heap, slot),
                        ..Read::default()
                    };
                    slots.push((key, slot));
                }
            }
        }
        let over = |at: u64, len: usize| {
            heaps
                .iter()
                .any(|(h, ..)| at < h.start + h.count as u64 * 32 && h.start < at + len as u64)
        };
        let writes = lists.iter().flat_map(|l| &l.cmds).filter(|cmd| match cmd {
            Cmd::Copy { dst, len, .. }
            | Cmd::Fill { dst, len, .. }
            | Cmd::CopyTextureToBuffer { dst, len, .. } => over(*dst, *len),
            _ => false,
        });
        frame_time::count(Metric::EarlyByChip, writes.count() as u64);
        let values = lists.iter().enumerate();
        let values = values.flat_map(|(at, l)| l.value_writes.iter().map(move |v| (at, *v)));
        Sent {
            frame: early.frame,
            nth: early.nth,
            queue: 0,
            marks: self.backend.work_mark().unwrap_or(0)..u64::MAX,
            at: host_seconds(),
            tables,
            slots,
            constants,
            values: values.filter(|v| !self.early_landed(&v.1)).collect(),
            signal: None,
            told: false,
            finds: Vec::new(),
            lined: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::direct_vsharp::tests::{cbv_vsharp, struct_vsharp, write_guest_slot};
    use super::super::tests::{World, pool};
    use super::*;
    use crate::native::memory::PoolObserver;

    /// `light`: `BAREMETAL_SLOT_VIEWS`. Without it the GPU translates each buffer of small strides.
    fn world(light: bool) -> World {
        let mut world = World::new((PrepMode::On, light));
        world.host.typed_once = TypedOnce::new(PrepMode::Off); // else the CPU translates it
        world.host.slots.early.replace(Early::new(true));
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        // The GPU ends a command buffer long after any find.
        world.host.backend.ended.set(f64::MAX);
        world
    }

    /// One submission of `list` to queue 1, with a command buffer of its own.
    fn send(
        world: &World,
        list: &NativeList<super::super::super::direct_vsharp::tests::DirectRecording>,
    ) {
        world.host.execute(&(), &[list], &[], &[]).unwrap();
        world
            .host
            .backend
            .jobs
            .borrow_mut()
            .as_mut()
            .unwrap()
            .push_back(Vec::new());
        world.host.early_sent(1);
    }

    /// What counts once the GPU has finished all there is.
    fn settled(world: &World) -> Vec<(Metric, u64)> {
        while world.run_job() {}
        world.host.early_follow();
        assert!(world.host.slots.early.borrow().open.is_empty());
        std::mem::take(&mut world.host.slots.early.borrow_mut().counted)
    }

    #[test]
    fn a_slot_written_under_an_unfinished_submission_counts_and_no_other() {
        let first = [(0, 2, None)];
        let write = |world: &mut World, slot: usize, at: u64| {
            write_guest_slot(
                &mut world.records[slot],
                u32::MAX,
                at as u32,
                cbv_vsharp(0x7000_0000 + at, 256),
            )
        };
        let start = |light| {
            let mut world = world(light);
            for slot in 0..4 {
                write(&mut world, slot, 256);
            }
            send(&world, &world.list(&first));
            world
        };
        let found = vec![(Metric::EarlySlots, 1), (Metric::EarlyEntries, 1)];

        let mut early = start(true);
        write(&mut early, 1, 512);
        send(&early, &early.list(&first));
        assert_eq!(settled(&early), found);

        let mut finished = start(true);
        finished.run_job();
        write(&mut finished, 1, 512);
        send(&finished, &finished.list(&first));
        assert_eq!(settled(&finished), []);

        let mut reported_late = start(true);
        write(&mut reported_late, 1, 512);
        send(&reported_late, &reported_late.list(&first));
        reported_late.host.backend.ended.set(0.0);
        assert_eq!(settled(&reported_late), [], "it had ended before the find");

        let mut neighbour = start(true);
        write(&mut neighbour, 3, 512);
        send(&neighbour, &neighbour.list(&first));
        assert_eq!(
            settled(&neighbour),
            [],
            "read with the table, but no shader says it reads it"
        );

        // The GPU's translation writes the entry behind the submission, in its turn.
        let mut translated = start(false);
        write_guest_slot(
            &mut translated.records[1],
            u32::MAX,
            7,
            struct_vsharp(0x7000_0200, 8, 8),
        );
        send(&translated, &translated.list(&first));
        assert!(translated.heap.handed.borrow().unfinished(1));
        send(&translated, &translated.list(&first));
        assert!(translated.run_job() && translated.run_job());
        send(&translated, &translated.list(&first));
        assert_eq!(settled(&translated), [(Metric::EarlySlots, 1)]);

        let moved = start(true);
        moved.host.memory.mapped(0x7000_0000, 0x1_0000, &pool(2), 0);
        send(&moved, &moved.list(&first));
        assert_eq!(
            settled(&moved),
            [(Metric::EarlyEntries, 2), (Metric::EarlyEntriesOurs, 2)]
        );
    }

    #[test]
    fn constants_values_and_fences_are_followed_until_the_submission_ends() {
        let mut world = world(true);
        // The title's memory: constants, and a value behind the commands.
        let mut memory = Box::new([0u8; 128]);
        let at = memory.as_mut_ptr() as u64;
        let set = |offset: u64, value: u8| {
            // SAFETY: in `memory`, which only this thread uses.
            unsafe { ((at + offset) as *mut u8).write_volatile(value) }
        };
        write_guest_slot(&mut world.records[0], u32::MAX, 1, cbv_vsharp(at, 64));
        let mut list = world.list(&[(0, 1, None)]);
        list.write_value(at + 64, 5, 4);
        send(&world, &list);
        set(3, 1);
        world.host.early_follow();
        set(3, 2);
        world.host.early_follow();
        assert_eq!(settled(&world), [(Metric::EarlyConstants, 1)], "once");

        send(&world, &list);
        set(64, 5);
        write_guest_slot(
            &mut world.records[0],
            u32::MAX,
            2,
            cbv_vsharp(0x7000_0100, 256),
        );
        world.submit(&[(0, 1, None)]);
        let found = settled(&world);
        assert!(
            found.contains(&(Metric::EarlyTold, 1)) && found.contains(&(Metric::EarlySlotsTold, 1)),
            "{found:?}"
        );

        // The value is there from before: it says nothing of this one.
        let fence = Rc::new(Cell::new(0));
        send(&world, &list);
        world.host.early_follow();
        world.host.early_signal(2, &fence, 6);
        world.host.early_signal(1, &fence, 7);
        fence.set(6);
        world.host.early_follow();
        assert!(!world.host.slots.early.borrow().open[0].told);
        fence.set(7);
        world.host.early_follow();
        assert_eq!(settled(&world), [(Metric::EarlyTold, 1)]);
        drop(memory);
    }
}

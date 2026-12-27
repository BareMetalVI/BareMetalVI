//! `BAREMETAL_TRACE_DRAW_TABLES=<pixel program>,...` (diagnostic, off unless set): whether the entries of a draw's tables show
//! what the title's records name, for a draw that is wrong in single pictures.
//!
//! Each draw of these programs is looked at once all entries of its submission are written: the GPU finds them so. Nothing is
//! settled or written for it. A line (`draw tables`) has the draw, its first corners and, for each slot its programs say they
//! read, the title's record, what that names, what the entry shows and its words. A second one follows when the work is done,
//! if the words changed before that.
//! - `draw_tables_seen`: draws looked at;
//! - `draw_tables_differ`: those with an entry that does not show what its record names;
//! - `draw_tables_changed`: those with an entry that changed [`MARGIN`] or more before their work was done.
//!
//! A wrong picture with neither: the entries are right. Then it is what the texture or the constants held, or the root
//! arguments gave the GPU another table.
//! Not judged: entries that the GPU's own translation writes, views of depth textures, and buffers that no single pool holds.
use super::*;
use crate::native::list::StageHeapElem;
use baremetal_backend::resources::DrawCall;
use baremetal_metal::frame_time::host_seconds;

/// The most programs.
const PROGRAMS: usize = 64;
/// The most lines a run. A right draw has one of the first [`FIRST`], then only in one picture of [`EVERY`], and leaves the
/// last [`KEPT`] to the wrong ones.
const LINES: u32 = 400;
const FIRST: u32 = 64;
const EVERY: u64 = 8;
const KEPT: u32 = 100;
/// In seconds: a change found later than that may lie behind the end of the work.
const MARGIN: f64 = 0.0003;
/// So many bytes are shown of a vertex stream, and of a buffer that a record names.
const SHOWN: u32 = 128;

pub(super) struct Traced {
    programs: Vec<String>,
    /// Those whose work was not done at the last look.
    draws: Vec<Draw>,
    lines: u32,
    #[cfg(test)]
    told: Vec<String>,
}

struct Draw {
    name: String,
    /// The start of its heap, its place there and its words, for each entry.
    entries: Vec<(u64, usize, [u64; 3])>,
    /// Its command buffers. No end: they are being made.
    marks: Range<u64>,
    /// When entries were first found changed, and which.
    changed: Option<(f64, String)>,
}

/// An entry of a draw's table.
struct Look {
    record: Option<GuestSlot>,
    /// What the record names, else its view; neither if the title has none of that number.
    names: Result<Decoded, Option<crate::descriptor::View>>,
    /// The record it was made of, where that is kept, and the key of the texture it shows.
    made_of: Option<[u8; 12]>,
    shows: Option<usize>,
    /// `None` if the GPU's translation writes them.
    words: Option<[u64; 3]>,
    wrong: bool,
}

impl Traced {
    pub(super) fn from_switch() -> Self {
        let programs = baremetal_core::switches::TRACE_DRAW_TABLES
            .var()
            .unwrap_or_default();
        Self::new(crate::pipeline::parse_skip_hashes(&programs))
    }

    fn new(mut programs: Vec<String>) -> Self {
        programs.truncate(PROGRAMS);
        Self {
            programs,
            draws: Vec::new(),
            lines: 0,
            #[cfg(test)]
            told: Vec::new(),
        }
    }

    /// Whether a draw of `picture` has a line.
    fn line(&self, wrong: bool, picture: u64) -> bool {
        self.lines
            < if wrong {
                LINES
            } else if picture % EVERY == 0 {
                LINES - KEPT
            } else {
                FIRST
            }
    }

    fn tell(&mut self, line: String) {
        self.lines += 1;
        tracing::info!("draw tables: {line}");
        #[cfg(test)]
        self.told.push(line);
    }
}

/// What title memory holds at `at`, as floats: at most [`SHOWN`] of the `size` bytes.
fn floats(at: u64, size: u32) -> Option<Vec<f32>> {
    let mut bytes = vec![0; size.min(SHOWN) as usize];
    let read = crate::native::safe_read(at as *const u8, &mut bytes);
    read.then(|| {
        bytes
            .chunks_exact(4)
            .map(|f| f32::from_le_bytes(f.try_into().expect("4 bytes")))
            .collect()
    })
}

/// Each vertex stream by its slot, size and stride, from the draw's first vertex on (stride 0, the pipeline's: from its start).
fn corners(
    vertex: &[(usize, u64, u32, u32)],
    call: &DrawCall,
) -> Vec<(usize, u32, u32, Option<Vec<f32>>)> {
    let first = if let DrawCall::Arrays { first_vertex, .. } = *call {
        first_vertex
    } else {
        0
    };
    vertex
        .iter()
        .map(|&(slot, at, size, stride)| {
            let skip = stride.saturating_mul(first).min(size);
            (
                slot,
                size,
                stride,
                floats(at + u64::from(skip), size - skip),
            )
        })
        .collect()
}

/// Whether the programs of `binding` say they read entry `offset` of the table at root argument `slot`.
fn reads(binding: &Binding, slot: usize, offset: usize) -> bool {
    let stages = [
        Some(&binding.heap_access),
        crate::native::descriptor_trace::pixel_access(binding),
    ];
    stages.into_iter().flatten().any(|stage| {
        let at = |e: &StageHeapElem| matches!(*e, StageHeapElem::Table { slot: s, offset: o, .. } if (usize::from(s), o as usize) == (slot, offset));
        stage.unbounded || stage.bounded.iter().any(at)
    })
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// All entries of the submission of `lists` are written.
    pub(in crate::native) fn trace_draw_tables(&self, lists: &[&NativeList<B>], submission: u64) {
        let traced = &mut *self.slots.traced.borrow_mut();
        if traced.programs.is_empty() {
            return;
        }
        self.draw_tables_follow(traced);
        let picture = crate::native::glue::presents();
        let commands = lists.iter().enumerate().flat_map(|(l, list)| {
            list.cmds
                .iter()
                .enumerate()
                .map(move |(c, cmd)| (l, c, cmd))
        });
        for (list, command, cmd) in commands {
            let Cmd::Draw {
                binding: Some(binding),
                root,
                vertex,
                call,
                state,
                ..
            } = cmd
            else {
                continue;
            };
            if !traced
                .programs
                .iter()
                .any(|program| binding.name.contains(program.as_str()))
            {
                continue;
            }
            let mut looks = Vec::new();
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else {
                    continue;
                };
                if heap.kind != HeapKind::Resource {
                    continue;
                }
                let declared = 0..table_check_count(slot, Some(binding), 0)
                    .min(heap.count.saturating_sub(*first));
                let read = declared.filter(|&offset| reads(binding, slot, offset));
                looks.extend(read.map(|offset| {
                    (
                        slot,
                        offset,
                        heap,
                        first + offset,
                        self.look_at_entry(heap, first + offset),
                    )
                }));
            }
            let wrong = looks.iter().any(|look| look.4.wrong);
            frame_time::count(Metric::DrawTablesSeen, 1);
            frame_time::count(Metric::DrawTablesDiffer, wrong.into());
            let name = format!(
                "picture {picture} submission {submission} list {list} command {command}, {}",
                binding.name
            );
            if traced.line(wrong, picture) {
                let entries: Vec<_> = looks
                    .iter()
                    .map(|(slot, offset, heap, index, look)| {
                        let verdict = if look.wrong { " WRONG" } else { "" };
                        format!(
                            "table {slot} slot {offset} entry {index}{verdict}: {}",
                            self.entry_line(heap, *index, look)
                        )
                    })
                    .collect();
                let (view, clip, corners) = (state.viewport, state.scissor, corners(vertex, call));
                traced.tell(format!(
                    "{name}: {call:?}, {view:?}, {clip:?}, corners {corners:?}; {}",
                    entries.join("; ")
                ));
            }
            let entries = looks
                .iter()
                .filter_map(|(.., heap, index, look)| Some((heap.start, *index, look.words?)))
                .collect();
            traced.draws.push(Draw {
                name,
                entries,
                marks: self.backend.work_mark().unwrap_or(0)..u64::MAX,
                changed: None,
            });
        }
    }

    /// The work of the submission just traced is on its way.
    pub(in crate::native) fn draw_tables_sent(&self) {
        for draw in self
            .slots
            .traced
            .borrow_mut()
            .draws
            .iter_mut()
            .filter(|draw| draw.marks.end == u64::MAX)
        {
            draw.marks.end = self.backend.work_mark().unwrap_or(0);
        }
    }

    /// Looks at the entries of the draws before whose work is not done, and lets go of the others.
    fn draw_tables_follow(&self, traced: &mut Traced) {
        let (now, mark) = (host_seconds(), self.backend.work_mark().unwrap_or(0));
        let mut told = Vec::new();
        traced.draws.retain_mut(|draw| {
            // One that failed was not sent.
            draw.marks.end = draw.marks.end.min(mark);
            if self.backend.unfinished(draw.marks.clone()) == 0 {
                let ended = self.backend.last_end(draw.marks.clone()).unwrap_or(now);
                if let Some((found, what)) = draw
                    .changed
                    .take()
                    .filter(|changed| ended - changed.0 >= MARGIN)
                {
                    told.push(format!(
                        "{} CHANGED {:.2} ms before its work was done: {what}",
                        draw.name,
                        (ended - found) * 1e3
                    ));
                }
                return false;
            }
            if draw.changed.is_none() {
                let heaps = self.heaps.borrow();
                let changed: Vec<_> = draw
                    .entries
                    .iter()
                    .filter_map(|&(start, index, was)| {
                        let heap = heaps.iter().find(|heap| heap.start == start)?;
                        let words = self
                            .words_by_cpu(heap, index)
                            .filter(|&words| !early_reuse::shows(was, words))?;
                        Some(format!(
                            "entry {index} from {was:x?} to {words:x?}, {}",
                            self.entry_line(heap, index, &self.look_at_entry(heap, index))
                        ))
                    })
                    .collect();
                if !changed.is_empty() {
                    draw.changed = Some((now, changed.join("; ")));
                }
            }
            true
        });
        for line in told {
            frame_time::count(Metric::DrawTablesChanged, 1);
            if traced.lines < LINES {
                traced.tell(line);
            }
        }
    }

    /// The words of entry `index`, unless the GPU's translation is to write them. An older job that has the entry must leave
    /// alone what the CPU wrote since.
    fn words_by_cpu(&self, heap: &NativeHeap<B>, index: usize) -> Option<[u64; 3]> {
        if heap.guest.borrow().claims(index) {
            None
        } else {
            self.backend.argument_words(&heap.heap, index)
        }
    }

    fn look_at_entry(&self, heap: &NativeHeap<B>, index: usize) -> Look {
        let record = self.read_guest_slot(heap, index, false);
        let view = self.entry_view_of(heap, index);
        let names = view
            .as_ref()
            .and_then(|view| decode(view, &self.resources.borrow()))
            .ok_or(view);
        let light = heap.light.borrow().shown(index);
        let made_of = light
            .map(|view| view.0)
            .or_else(|| heap.mirrored.borrow().get(&index).map(|stamp| stamp.record));
        let shows = light.map_or_else(
            || heap.images.borrow_mut().of.get(&index).copied(),
            |view| view.1,
        );
        let words = self.words_by_cpu(heap, index);
        let right = match names {
            Ok(Decoded::Image { resource: 0, .. } | Decoded::Buffer { addr: 0, .. }) => {
                shows.is_none()
            }
            Ok(Decoded::Image { resource, .. }) => {
                [&heap.twin_uavs, &heap.twin_srvs, &heap.depth_srvs]
                    .iter()
                    .any(|depth| depth.borrow().contains_key(&index))
                    || shows == Some(resource) && self.entry_has_texture(heap, index, resource)
            }
            Ok(Decoded::Buffer { addr, size }) => {
                let pool = self.resolve_pool_followed(addr, size.into()).ok().flatten();
                let made =
                    pool.and_then(|(buffer, at, _)| self.backend.buffer_words(&buffer, at, size));
                made.zip(words)
                    .is_none_or(|(made, words)| early_reuse::shows(made, words))
            }
            Ok(Decoded::Sampler { .. }) => true,
            // The entry of a view that the host cannot read shows what it showed before.
            Err(_) => record.is_none_or(|record| record[..4] != VIEW_TAG.to_le_bytes()),
        };
        Look {
            record,
            names,
            made_of,
            shows,
            words,
            wrong: !right,
        }
    }

    /// Whether the chip finds the texture registered for `key` in entry `index`, which is noted to show it.
    fn entry_has_texture(&self, heap: &NativeHeap<B>, index: usize, key: usize) -> bool {
        let resources = self.resources.borrow();
        let Some(Res::Texture(texture)) = resources.get(&key) else {
            return false;
        };
        let owner = heap.owner(index);
        let texture_of = |index| {
            self.backend
                .argument_words(&heap.heap, index)
                .map(|words| words[1])
        };
        texture_of(index) == texture_of(owner)
            && self
                .backend
                .texture_id(texture)
                .is_none_or(|id| self.backend.entry_texture_id(&heap.heap, owner) == Some(id))
    }

    fn entry_line(&self, heap: &NativeHeap<B>, index: usize, look: &Look) -> String {
        let texture = |key: usize| match self.resources.borrow().get(&key) {
            Some(Res::Texture(texture)) => {
                format!("{key:#x} of {} bytes", self.backend.texture_bytes(texture))
            }
            _ => format!("{key:#x}, not registered"),
        };
        let dwords = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|d| u32::from_le_bytes(d.try_into().expect("4 bytes")))
                .collect()
        };
        let Look {
            record,
            names,
            made_of,
            shows,
            words,
            ..
        } = look;
        let (record, made_of) = (record.map(|r| dwords(&r)), made_of.map(|r| dwords(&r)));
        let holds = match *names {
            Ok(Decoded::Image { resource, .. }) => texture(resource),
            Ok(Decoded::Buffer { addr, size }) => format!("{:?}", floats(addr, size)),
            _ => String::new(),
        };
        let (owner, waits) = (
            heap.owner(index),
            heap.pending_mirror.borrow().contains_key(&index),
        );
        format!(
            "record {record:08x?}, made of {made_of:08x?}, waits {waits}, names {names:x?} ({holds}), shows {:?}, words {words:x?} of {owner}",
            shows.map(texture)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::direct_vsharp::tests::{
        DirectRecording, cbv_vsharp, struct_vsharp, write_guest_slot,
    };
    use super::super::tests::{TEXTURES, World, texture_view};
    use super::*;
    use crate::native::list::{StageHeapAccess, Targets};
    use baremetal_backend::resources::{DrawState, Topology};

    /// Where the tables of the two draws start: a texture, constants and a slot that no program reads. The view of the texture
    /// is known by the second, whose entry is a light one.
    const SLOTS: [usize; 2] = [0, 3];

    fn world() -> World {
        let mut world = World::new((PrepMode::On, true));
        world
            .host
            .slots
            .traced
            .replace(Traced::new(vec!["a1f23b1756077215".into()]));
        for key in TEXTURES {
            world.host.register_texture(key, &Rc::new(key));
        }
        for slot in SLOTS {
            world.record(slot, &texture_view(TEXTURES[0], false));
            write_guest_slot(
                &mut world.records[slot + 1],
                u32::MAX,
                1,
                cbv_vsharp(0x7000_0400, 256),
            );
            world.records[slot + 2] = [VIEW_TAG, 9999, 1, 0, 0, 0, 0, 0];
            world.submit(&[(slot, 3, None)]);
        }
        world
    }

    fn list(world: &World, name: &str) -> NativeList<DirectRecording> {
        let mut list = NativeList::default();
        let bounded = [0, 1]
            .map(|offset| StageHeapElem::Table {
                slot: 0,
                offset,
                writes: false,
            })
            .into();
        let binding = Rc::new(Binding {
            table_entries: vec![(0, 3)],
            heap_access: StageHeapAccess {
                unbounded: false,
                unbounded_writes: false,
                bounded,
            },
            name: name.into(),
            ..Binding::default()
        });
        for slot in SLOTS {
            list.cmds.push(Cmd::Draw {
                pso: Rc::new(()),
                binding: Some(binding.clone()),
                topology: Topology::Triangles,
                root: vec![Some(Root::Table(world.heap.clone(), slot))],
                heaps: (None, None),
                targets: Targets {
                    color: Rc::from([Rc::new(1usize)]),
                    depth: None,
                },
                vertex: vec![],
                index: None,
                state: DrawState::default(),
                call: DrawCall::Arrays {
                    vertex_count: 4,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                indirect: None,
                count: None,
                records: (0, 1),
            });
        }
        list
    }

    /// One submission of `list`, with a command buffer of its own.
    fn send(world: &World, list: &NativeList<DirectRecording>) {
        world.host.execute(&(), &[list], &[], &[]).unwrap();
        if let Some(jobs) = &mut *world.host.backend.jobs.borrow_mut() {
            jobs.push_back(Vec::new());
        }
        world.host.draw_tables_sent();
    }

    fn told(world: &World) -> Vec<String> {
        std::mem::take(&mut world.host.slots.traced.borrow_mut().told)
    }

    const BOX: &str = "vertex 6719e1bc1f82443a pixel a1f23b1756077215";

    #[test]
    fn an_entry_that_does_not_show_what_its_record_names_is_told_and_a_right_one_is_not() {
        type Fault = fn(&mut World, usize);
        let faults: [(Fault, &str); 4] = [
            // The slot is not looked at again, and the entry keeps the view of before.
            (
                |world, slot| world.record(slot, &texture_view(TEXTURES[1], false)),
                "shows Some(\"0x5107100000 of 0 bytes\")",
            ),
            (
                |world, slot| world.record(slot, &texture_view(0x51_0740_0000, false)),
                "names Err(Some(Shader(5107400000, None)))",
            ),
            (
                |world, slot| {
                    write_guest_slot(
                        &mut world.records[slot + 1],
                        u32::MAX,
                        2,
                        cbv_vsharp(0x7000_0800, 256),
                    )
                },
                "addr: 70000800",
            ),
            // The words alone are another texture's: known of an entry with a view of its own in the test's backend.
            (
                |world, slot| {
                    let entries = world
                        .host
                        .backend
                        .direct_pool_slots_ptr(&world.heap.heap)
                        .unwrap()
                        .0;
                    // SAFETY: an entry of the heap, which only this thread uses.
                    unsafe { entries.add(slot).write([0, TEXTURES[2] as u64, 1]) };
                },
                "words Some([0, 5107300000, 1])",
            ),
        ];
        for (n, (fault, says)) in faults.into_iter().enumerate() {
            for (at, slot) in SLOTS.into_iter().enumerate().skip((n == 3).into()) {
                let mut world = world();
                let list = list(&world, BOX);
                send(&world, &list);
                assert_eq!(world.heap.light.borrow().word(0), 1 << SLOTS[1]);
                let right = told(&world);
                assert!(
                    right.len() == 2 && right.iter().all(|line| !line.contains("WRONG")),
                    "{right:#?}"
                );
                assert!(
                    right[at].contains(&format!("command {at}, {BOX}"))
                        && right[at].contains("shows Some(\"0x5107100000 of 0 bytes\")"),
                    "{right:#?}"
                );
                fault(&mut world, slot);
                world.host.trace_draw_tables(&[&list], 2);
                let wrong = told(&world);
                assert_eq!(
                    [0, 1].map(|line| wrong[line].contains("WRONG")),
                    [at == 0, at == 1],
                    "{wrong:#?}"
                );
                assert!(wrong[at].contains(says), "{wrong:#?}");
            }
        }
        let world = world();
        send(
            &world,
            &list(&world, "vertex 6719e1bc1f82443a pixel 46447d58f4954cd1"),
        );
        assert!(told(&world).is_empty(), "a program that is not named");
    }

    #[test]
    fn a_change_before_the_work_is_done_is_told_and_a_later_one_is_not() {
        for (ran, ended, expected) in [(false, f64::MAX, 2), (true, f64::MAX, 0), (false, 0.0, 0)] {
            let world = world();
            world.host.backend.jobs.replace(Some(VecDeque::new()));
            world.host.backend.ended.set(ended);
            let list = list(&world, BOX);
            send(&world, &list);
            send(&world, &list);
            assert!(told(&world).len() == 4, "the same again is no change");
            if ran {
                while world.run_job() {}
            }
            world.record(SLOTS[0], &texture_view(TEXTURES[1], false));
            send(&world, &list);
            assert_eq!(told(&world).len(), 2, "not before the work is done");
            while world.run_job() {}
            world.host.trace_draw_tables(&[], 4);
            let told = told(&world);
            assert_eq!(told.len(), expected, "{told:#?}");
            assert!(
                told.iter().all(|line| line.contains("CHANGED")
                    && line.contains("command 0,")
                    && line.contains("from [0, 5107100000, 1] to [0, 5107200000, 1]")),
                "{told:#?}"
            );
            assert!(world.host.slots.traced.borrow().draws.is_empty());
        }
    }

    /// The slot held a buffer that the GPU translates, and that job runs only once the texture's view is written.
    #[test]
    fn a_late_job_that_puts_the_older_view_back_is_told() {
        let mut world = world();
        world.host.backend.jobs.replace(Some(VecDeque::new()));
        world.host.backend.ended.set(f64::MAX);
        world.host.typed_once = typed_once::TypedOnce::new(PrepMode::Off); // else the CPU translates it
        world.host.slots.light = false;
        write_guest_slot(
            &mut world.records[SLOTS[0]],
            u32::MAX,
            1,
            struct_vsharp(0x7000_0800, 8, 8),
        );
        world.submit(&[(SLOTS[0], 3, None)]);
        assert!(world.heap.guest.borrow().claims(SLOTS[0]));
        world.host.slots.light = true;
        world.record(SLOTS[0], &texture_view(TEXTURES[0], false));
        send(&world, &list(&world, BOX));
        assert!(
            world.heap.handed.borrow().unfinished(SLOTS[0])
                && told(&world).iter().all(|line| !line.contains("WRONG"))
        );
        assert!(world.run_job());
        world.host.trace_draw_tables(&[], 3);
        while world.run_job() {}
        world.host.trace_draw_tables(&[], 4);
        let told = told(&world);
        assert!(
            told.len() == 1
                && told[0].contains("CHANGED")
                && told[0].contains("from [0, 5107100000, 1] to [30000800, 0, 40]"),
            "{told:#?}"
        );
    }

    #[test]
    fn right_draws_leave_lines_to_the_wrong_ones() {
        let mut traced = Traced::new(vec![String::new(); 100]);
        assert_eq!(traced.programs.len(), 64);
        for (lines, expected) in [
            (0, [true; 3]),
            (64, [false, true, true]),
            (300, [false, false, true]),
            (400, [false; 3]),
        ] {
            traced.lines = lines;
            assert_eq!(
                [(false, 9), (false, 16), (true, 9)]
                    .map(|(wrong, picture)| traced.line(wrong, picture)),
                expected,
                "after {lines}"
            );
        }
    }
}

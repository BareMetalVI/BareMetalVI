//! `BAREMETAL_ENCODE_DISPATCHES`: the loop over a compute pass's dispatches, and the gates of a
//! render pass's indirect draws, run on the encode thread, as [`super::encode_draws`] does with the
//! draws and for the same reasons.
//!
//! What they read there besides:
//! - the plan, which dispatches run and what barrier goes before each, and the list of the gates'
//!   records: the submitting thread makes them and hands them over whole;
//! - the gates' kernels, the buffer their words go to and the one for tables too long to go inline:
//!   retained here. That thread's rings give both places to nobody else until the GPU is done.
//!
//! The compact descriptors' own dispatches, fences and residency sets stay with that thread.

use super::super::check_early::Ahead;
use super::super::compute_hazards::PlannedPass;
use super::super::*;
use super::encode_draws::{Live, Mode, compare};
use super::{Buf, CommandBuffer, ComputeEncoder, Encoder, Recorder, noted, recorder_of};
use crate::encode_parallel::{INLINE_TABLE, encode_gate_core, encode_gates_core};
use baremetal_core::switches;
use std::sync::Arc;

pub(super) static DISPATCHES: Live = Live::of(switches::ENCODE_DISPATCHES);

pub fn set_encode_dispatches(on: Option<bool>) {
    DISPATCHES.set(on);
}

/// How the calls of a compute encoder get to the encode thread.
struct Way<'a> {
    cb: &'a CommandBuffer,
    recorder: &'a Recorder,
    mode: Mode,
    reader: Arc<()>,
}

impl Way<'_> {
    /// Has that thread make the calls of `make`, for `n` dispatches, on the encoder open in `cb`.
    ///
    /// # Safety
    /// What `make` borrows must stay as it is while `reader` has clones.
    unsafe fn hand_over(self, n: usize, make: impl Fn(&ComputeEncoder) -> Result<(), String>) {
        let Self {
            cb,
            recorder,
            mode,
            reader,
        } = self;
        let make = move |e: &ComputeEncoder| {
            if let Err(e) = make(e) {
                tracing::error!("a compute pass lost dispatches on the encode thread: {e}");
            }
        };
        let expected = (mode == Mode::Verify).then(|| noted(cb, &make).1);
        recorder.push(move |player| {
            if let Encoder::Compute(e) = &player.on {
                let _time = Timer::new(Metric::EncodeDispatches);
                frame_time::count(Metric::EncodeDispatchesMoved, n as u64);
                match expected {
                    None => make(e),
                    Some(expected) => {
                        let (calls, made) = noted(player.cb, &make);
                        calls.play(player);
                        let to = [
                            Metric::EncodeDispatchesChecked,
                            Metric::EncodeDispatchesDiffers,
                        ];
                        compare(&expected, &made, n, "dispatches", to);
                    }
                }
            }
            drop(make);
            // Last: from then on the submitting thread may free what `make` read or use it again.
            drop(reader);
        });
    }
}

type Kernel = ProtocolObject<dyn MTLComputePipelineState>;

/// What gating records on the encode thread takes.
struct Gates {
    gate: Retained<Kernel>,
    gates: Retained<Kernel>,
    /// For tables too long to go inline, one behind the other, and how much is there.
    tables: Option<(Retained<Buf>, usize, usize)>,
    set_on_queue: bool,
    dedup: bool,
}

impl Gates {
    /// A wave's records at once; `at`: where in `tables` a long table goes.
    fn encode(
        &self,
        e: &ComputeEncoder,
        records: &[GateRecord<'_>],
        out: (&Buf, usize, usize),
        post_barrier: bool,
        at: &mut usize,
    ) -> Result<(), String> {
        let place = |bytes: usize| -> Result<_, String> {
            let end = *at + bytes;
            let (buf, start, _) = self
                .tables
                .as_ref()
                .filter(|(_, _, room)| end <= *room)
                .ok_or("no room for a table of gates")?;
            let place = (buf.clone(), start + *at);
            *at = end.next_multiple_of(GATE_RING_ALIGN);
            Ok(place)
        };
        encode_gates_core(
            &self.gates,
            None,
            &mut Vec::new(),
            &mut Default::default(),
            place,
            e,
            records,
            self.set_on_queue,
            self.dedup,
            out,
            None,
            post_barrier,
            || {},
            || {},
        )
    }
}

/// Makes the calls of `planned`'s dispatches and of their gates.
fn pass_loop(
    planned: PlannedPass<'_, '_>,
    pass: ComputePass,
    gate_out: Option<(Retained<Buf>, usize)>,
    ahead: Vec<Ahead<'_>>,
    gates: Gates,
) -> impl Fn(&ComputeEncoder) -> Result<(), String> {
    move |e| {
        let mut at = 0;
        encode_compute_dispatches_into(
            e,
            &planned,
            pass,
            gate_out.as_ref().map(|(g, off)| (&**g, *off)),
            &ahead,
            |op| match op {
                ComputeGateOp::Batch(records, out, early) => {
                    gates.encode(e, records, out, early.is_none(), &mut at)
                }
                ComputeGateOp::Ahead(records, out) => gates.encode(e, records, out, false, &mut at),
                ComputeGateOp::Single(count, record, pipe, out) => encode_gate_core(
                    &gates.gate,
                    None,
                    e,
                    count,
                    record,
                    3,
                    2,
                    gates.set_on_queue,
                    pipe,
                    out,
                    || {},
                    || {},
                ),
            },
            |_| {},
            || {},
            |_, _, _| {},
        )
    }
}

impl Metal {
    /// None: the submitting thread makes the calls, as without the switch.
    fn way<'a>(&self, cb: &'a CommandBuffer, reader: Option<&Arc<()>>) -> Option<Way<'a>> {
        let mode = DISPATCHES.mode();
        // The traces of failed command buffers and of gates are kept by that thread.
        if mode == Mode::Off || self.trace_fails || self.gate_stats.is_some() {
            return None;
        }
        Some(Way {
            cb,
            recorder: recorder_of(cb)?,
            mode,
            reader: reader?.clone(),
        })
    }

    fn gates_for(&self, records: usize, set_on_queue: bool) -> Result<Gates, String> {
        let bytes = records * GATE_STRIDE;
        // Each table there is over 4 KiB: rounding up its place takes less than a sixteenth more.
        let room = bytes + bytes / 16;
        let mut ring = self.gate_table_ring.borrow_mut();
        let tables = (bytes > INLINE_TABLE)
            .then(|| ring.alloc(&self.dev, room, GATE_RING_ALIGN))
            .transpose()?
            .map(|(buf, start)| (buf, start, room));
        Ok(Gates {
            gate: self.gate_pipeline()?.retain(),
            gates: self.gate_kernel(&self.gates, "gates")?.retain(),
            tables,
            set_on_queue,
            dedup: encode_dedup(),
        })
    }

    /// Has the encode thread make `planned`'s calls on the compute encoder open in `cb`, or returns
    /// false: then the caller makes them, as without the switch. `on_heaps` is told of the
    /// dispatches' heaps here, since residency sets belong to this thread.
    ///
    /// # Safety
    /// The dispatches and what they borrow must stay as they are while `reader` has clones.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gfx) unsafe fn hand_over_dispatches(
        &self,
        cb: &CommandBuffer,
        planned: &mut PlannedPass<'_, '_>,
        reader: Option<&Arc<()>>,
        pass: ComputePass,
        records: usize,
        gate_out: &Option<(Retained<Buf>, usize)>,
        ahead: &mut [Ahead<'_>],
        mut on_heaps: impl FnMut(&Heaps<'_, Metal>),
    ) -> Result<bool, String> {
        let Some(way) = self.way(cb, reader) else {
            return Ok(false);
        };
        let ahead: Vec<_> = ahead.iter_mut().filter_map(Ahead::take).collect();
        let records = records + ahead.iter().map(|a| a.records.len()).sum::<usize>();
        let gates = self.gates_for(records, pass.set_on_queue)?;
        let mut heaps = None;
        for (d, _) in &planned.active {
            if set_if_changed(&mut heaps, heap_key(&d.heaps)) {
                on_heaps(&d.heaps);
            }
        }
        let n = planned.active.len();
        let make = pass_loop(
            std::mem::take(planned),
            pass,
            gate_out.clone(),
            ahead,
            gates,
        );
        // SAFETY: the caller's.
        unsafe { way.hand_over(n, make) };
        Ok(true)
    }

    /// [`Self::hand_over_dispatches`] for the gates of a render pass's `records`.
    ///
    /// # Safety
    /// What the records borrow must stay as it is while `reader` has clones.
    pub(in crate::gfx) unsafe fn hand_over_gates(
        &self,
        cb: &CommandBuffer,
        records: &mut Vec<GateRecord<'_>>,
        reader: Option<&Arc<()>>,
        set_on_queue: bool,
        (out, base_off): (&Retained<Buf>, usize),
    ) -> Result<bool, String> {
        let Some(way) = self.way(cb, reader) else {
            return Ok(false);
        };
        let gates = self.gates_for(records.len(), set_on_queue)?;
        let (records, out) = (std::mem::take(records), out.clone());
        let n = records.len();
        let make =
            move |e: &ComputeEncoder| gates.encode(e, &records, (&out, base_off, 0), false, &mut 0);
        // SAFETY: the caller's.
        unsafe { way.hand_over(n, make) };
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::encode_draws::{
        DRAWS,
        tests::{Reader, Switched, target, triangle},
    };
    use super::super::hold_encode_thread;
    use super::*;
    use crate::backend::{BarrierBefore, Dispatch};
    use crate::gfx::compute_barriers::{ComputeBarriers, Mode::Narrow};
    use crate::gfx::render_target_tests::green_pipeline;
    use crate::metal::Pipeline;
    use objc2_foundation::NSString;

    /// What is in `out` after some of these shows how many there were, and in which order.
    const STEP: &str = "
        #include <metal_stdlib>
        using namespace metal;
        struct Root { device uint *out; ulong n; };
        kernel void step(constant Root &root [[buffer(2)]], uint at [[thread_position_in_grid]]) {
            root.out[at] = root.out[at] * 3 + uint(root.n);
        }";

    fn step(metal: &Metal) -> Pipeline {
        let source = NSString::from_str(STEP);
        let library = metal.dev.newLibraryWithSource_options_error(&source, None);
        let function = library
            .unwrap()
            .newFunctionWithName(&NSString::from_str("step"));
        let pso = metal
            .dev
            .newComputePipelineStateWithFunction_error(&function.unwrap());
        Pipeline(pso.unwrap(), None, true)
    }

    /// `out[at] = out[at] * 3 + n`, after everything before it.
    fn dispatch<'a>(
        metal: &Metal,
        pipeline: &'a Pipeline,
        (out, at): (&'a Buffer, *mut u8),
        n: u64,
    ) -> Dispatch<'a, Metal> {
        let root = [metal.gpu_address(out, at).to_le_bytes(), n.to_le_bytes()];
        Dispatch {
            pipeline,
            root: root.concat().leak(),
            resources: vec![out].leak(),
            heaps: Heaps::default(),
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        }
    }

    /// What `BAREMETAL_ENCODE_DISPATCHES=verify` rests on: a pass has the same notes twice, and
    /// others as soon as anything its loop reads has changed.
    #[test]
    fn the_notes_of_a_pass_change_with_what_its_loop_reads() {
        let metal = Metal::new().unwrap();
        let queue = metal.create_queue().unwrap();
        let cb = queue.0.commandBuffer().unwrap();
        let (first, other) = (step(&metal), step(&metal));
        let (buf, at) = metal.host_buffer(256).unwrap();
        let (more, more_at) = metal.host_buffer(256).unwrap();
        let of = |n| dispatch(&metal, &first, (&buf, at), n);
        let mut pass = vec![of(1), of(2)];
        let out = metal.gate_buffer(pass.len()).unwrap();
        let (early, draws) = (Cell::new(None), Cell::new(0));
        let notes = |pass: &[Dispatch<'_, Metal>]| {
            let planned = PlannedPass {
                active: pass.iter().map(|d| (d, d.barrier_before)).collect(),
                buffer_only_synthetic: vec![false; pass.len()],
                trailing: BarrierBefore::None,
            };
            let settings = ComputePass {
                barriers: ComputeBarriers::new(Narrow, &planned.active, true),
                mode: Narrow,
                barriers_enabled: true,
                pass_buffer_only: false,
                batch_gates: true,
                set_on_queue: false,
                dedup: true,
                early: early.get(),
            };
            let gates = metal.gates_for(pass.len(), false).unwrap();
            let records = |_| Ahead {
                gates: Vec::new(),
                records: vec![GateRecord {
                    count: None,
                    record: (&buf, at.cast_const()),
                    words: 4,
                    kind: 0,
                    pipe: 0,
                }],
                behind: ("a draw pass", BarrierBefore::None),
                early: Some((out.clone(), out.1)),
            };
            let ahead = (0..draws.get()).map(records).collect();
            let make = pass_loop(planned, settings, Some(out.clone()), ahead, gates);
            noted(&cb, |e: &ComputeEncoder| make(e).unwrap()).1
        };
        let mut last = notes(&pass);
        let mut changed = |pass: &[Dispatch<'_, Metal>], what: &str| {
            let now = notes(pass);
            assert_ne!(now, last, "{what} is not in the notes");
            assert_eq!(now, notes(pass), "{what}: other notes the second time");
            last = now;
        };
        pass[1].root = of(3).root;
        changed(&pass, "an argument");
        pass[1].pipeline = &other;
        changed(&pass, "the pipeline");
        pass[1].resources = vec![&buf, &more].leak();
        changed(&pass, "a buffer");
        pass[1].groups = [1, 2, 1];
        changed(&pass, "the groups");
        pass[1].threads_per_group = [2, 1, 1];
        changed(&pass, "their size");
        pass[1].barrier_before = BarrierBefore::None;
        changed(&pass, "the barrier");
        pass[1].indirect = Some((&buf, at.cast_const()));
        changed(&pass, "where the groups are");
        pass[1].count = Some((&more, more_at.cast_const(), 1));
        changed(&pass, "where their count is");
        pass[1].count = Some((&more, more_at.cast_const(), 2));
        changed(&pass, "which of them it is");
        pass[1].barrier_before = BarrierBefore::Plain;
        changed(&pass, "the barrier that makes no arguments");
        early.set(Some(out.1));
        changed(&pass, "a check one wave early");
        draws.set(1);
        changed(&pass, "a draw pass whose records are checked here");
        pass.swap(0, 1);
        changed(&pass, "the order");
        pass.pop();
        changed(&pass, "a dispatch");
    }

    /// The dispatches wait for the encode thread, which then makes what the submitting thread
    /// would have made, and lets go of them before the GPU is done.
    #[test]
    fn dispatches_are_made_by_the_encode_thread_which_then_lets_go_of_them() {
        /// More records behind one barrier than a table that goes inline has.
        const MANY: usize = 150;
        // With `verify` in the environment the loop would stay with the submitting thread.
        set_check_early(Some(!crate::gfx::check_early::verifies()));
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap();
        let step = step(&metal);
        let words = 1 + 2 * MANY;
        let (records, record) = metal.host_buffer(12).unwrap();
        // SAFETY: three words of a buffer the GPU has not seen yet.
        unsafe { record.cast::<[u32; 3]>().write([1; 3]) };
        let record = Some((&records, record.cast_const()));
        for (live, handed_over) in [(1, 0), (2, 1), (3, 1)] {
            let _switched = Switched::to(&DISPATCHES, live);
            let (out, at) = metal.host_buffer(words * 4).unwrap();
            // SAFETY: as above.
            unsafe { at.cast::<u32>().write_bytes(0, words) };
            let of = |word: usize, n| dispatch(&metal, &step, (&out, at.wrapping_add(word * 4)), n);
            // Three on one word, the second indirect; then two waves of many, a word for each.
            let mut pass: Vec<_> = (1..4).map(|n| of(0, n)).collect();
            pass[1].indirect = record;
            for n in 0..2 * MANY {
                let mut d = of(1 + n, n as u64);
                d.indirect = record;
                d.barrier_before = match n {
                    0 => BarrierBefore::Required,
                    // Its records are checked in the wave before it.
                    MANY => BarrierBefore::Plain,
                    _ => BarrierBefore::None,
                };
                pass.push(d);
            }
            let (queue, fence) = (
                metal.create_queue().unwrap(),
                metal.create_fence(0).unwrap(),
            );
            let work = PassSubmission {
                waits: &[],
                passes: &[Pass::Compute(&pass)],
                signals: &[(&fence, 1)],
            };
            let reader = Reader::default();
            let held = hold_encode_thread();
            // SAFETY: `pass` and what it borrows live, unchanged, until `reader` is gone.
            unsafe { metal.submit_passes_kept(&queue, &work, Some(&reader.0)) }.unwrap();
            assert_eq!(Arc::strong_count(&reader.0), 1 + handed_over, "live {live}");
            drop(held);
            assert!(metal.wait(&fence, 1, 5000), "live {live}");
            assert_eq!(Arc::strong_count(&reader.0), 1, "live {live}");
            // SAFETY: the GPU has finished with the `words` words.
            let got = unsafe { std::slice::from_raw_parts(at.cast::<u32>(), words) };
            assert_eq!(got[0], (3 + 2) * 3 + 3, "live {live}: not in order");
            for (n, got) in got[1..].iter().enumerate() {
                assert_eq!(*got, n as u32, "live {live}, indirect dispatch {n}");
            }
        }
        set_check_early(None);
    }

    /// The same of the gates of a render pass, whose draws stay here.
    #[test]
    fn gates_of_draws_are_made_by_the_encode_thread() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap();
        let green = green_pipeline(&metal, false, None);
        let (buf, at) = metal.host_buffer(256).unwrap();
        let _draws = Switched::to(&DRAWS, 1);
        // SAFETY: four words of a buffer the GPU has not seen yet: a triangle.
        unsafe { at.cast::<[u32; 4]>().write([3, 1, 0, 0]) };
        for (live, handed_over) in [(1, 0), (2, 1), (3, 1)] {
            let _switched = Switched::to(&DISPATCHES, live);
            let target = target(&metal);
            let mut draw = triangle(&green, &buf);
            draw.indirect = Some((&buf, at.cast_const()));
            let passes = [Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &target,
                    clear: Some([1.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: &[draw],
                barrier_before: BarrierBefore::Title,
            })];
            let (queue, fence) = (
                metal.create_queue().unwrap(),
                metal.create_fence(0).unwrap(),
            );
            let work = PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&fence, 1)],
            };
            let reader = Reader::default();
            let held = hold_encode_thread();
            // SAFETY: `passes` and what they borrow live, unchanged, until `reader` is gone.
            unsafe { metal.submit_passes_kept(&queue, &work, Some(&reader.0)) }.unwrap();
            assert_eq!(Arc::strong_count(&reader.0), 1 + handed_over, "live {live}");
            drop(held);
            assert!(metal.wait(&fence, 1, 5000), "live {live}");
            assert_eq!(Arc::strong_count(&reader.0), 1, "live {live}");
            let mut pixels = [0; 8 * 8 * 4];
            metal.read_texture(&target, 0, 0, &mut pixels, 8 * 4, 0);
            assert_eq!(
                pixels.as_chunks::<4>().0,
                [[0, 255, 0, 255]; 64],
                "live {live}"
            );
        }
    }
}

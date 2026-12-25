//! `BAREMETAL_CHECK_EARLY`: indirect records of a wave or a draw pass are checked beside the wave
//! before it.
//!
//! An indirect command runs the checked copy of its record (`GATE`). Made at the start of its own
//! wave, or in an encoder in front of its draw pass, the copies cost a wait in which the GPU does
//! nothing else. The title may use a record only once a barrier has made its buffer an indirect
//! argument, and may not write it from there on. So where no barrier in front of a wave or in it
//! makes arguments (`BarrierBefore::makes_arguments`), its records were final before the wave in
//! front of it, and are checked beside that one. The same holds for a draw pass and the last wave of
//! the compute pass before it.
//! A command runs the checked copy all the same: a record that changes after it was copied gives
//! its old count for one frame, never an unchecked one.
//!
//! `verify` makes the copies at both places, runs those of the old one and compares.

use super::*;
use crate::backend::BarrierBefore;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Verify,
}

/// An A/B phase's choice: 0 the launch's, 1 off, 2 on. A test's: 3 verify.
static LIVE: AtomicU8 = AtomicU8::new(0);

pub fn set_check_early(on: Option<bool>) {
    LIVE.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

fn launch() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match baremetal_core::switches::CHECK_EARLY.value().as_str() {
            "1" => Mode::On,
            "verify" => Mode::Verify,
            _ => Mode::Off,
        },
    )
}

pub(super) fn mode() -> Mode {
    match (LIVE.load(Relaxed), launch()) {
        (0, launch) | (2, launch @ Mode::Verify) => launch,
        (1, _) => Mode::Off,
        (2, _) => Mode::On,
        _ => Mode::Verify,
    }
}

/// Whether this run tells the programs whose records differ.
pub(crate) fn verifies() -> bool {
    launch() == Mode::Verify
}

impl Mode {
    /// Where the early copies of an encoder's `records` start when its own start at `base`.
    pub(super) fn place(self, base: usize, records: usize) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::On => Some(base),
            Self::Verify => Some(base + records * GATE_STRIDE),
        }
    }
}

/// What runs a record, and all barriers between that and the place of its early copy.
type Behind = (&'static str, BarrierBefore);

/// A record copied at both places: its number in the encoder, the words that run, its pipeline
/// (`GateRecord::pipe`).
pub(super) struct Twice {
    at: usize,
    words: u32,
    pipe: u32,
    behind: Behind,
}

/// `records` of one encoder, numbered from `first` on.
pub(super) fn twice(
    records: &[GateRecord<'_>],
    first: usize,
    behind: Behind,
) -> impl Iterator<Item = Twice> {
    records.iter().zip(first..).map(move |(r, at)| Twice {
        at,
        words: r.words,
        pipe: r.pipe,
        behind,
    })
}

/// A buffer of checked copies and where they start in it.
type Checked = (Retained<ProtocolObject<dyn MTLBuffer>>, usize);

/// The indirect records of a render pass (`collect_render_gate_records`).
pub(crate) struct Ahead<'a> {
    pub(super) gates: Vec<Option<usize>>,
    pub(super) records: Vec<GateRecord<'a>>,
    pub(super) behind: Behind,
    /// Where they are checked beside the wave before the pass: the copies it runs, and where in that
    /// buffer the early ones start. The same place but in `verify`.
    pub(super) early: Option<(Checked, usize)>,
}

impl<'a> Ahead<'a> {
    pub(super) fn of(rp: &'a RenderPass<'a, Metal>) -> Self {
        let (gates, records) = collect_render_gate_records(rp);
        Self {
            gates,
            records,
            behind: ("a draw pass", rp.barrier_before),
            early: None,
        }
    }

    /// For the thread that makes the calls: the records, if they have a place. The pass then needs
    /// only the copies.
    pub(super) fn take(&mut self) -> Option<Self> {
        Some(Self {
            gates: Vec::new(),
            early: Some(self.early.clone()?),
            records: std::mem::take(&mut self.records),
            behind: self.behind,
        })
    }
}

/// The first render passes of `passes`, up to a barrier that makes arguments. Nothing else is
/// stepped over: a copy may change a record, and the barrier in front of it is not told here.
fn ahead<'a>(passes: &'a [Pass<'a, Metal>]) -> Vec<Ahead<'a>> {
    let mut found = Vec::new();
    let mut behind = ("a draw pass", BarrierBefore::None);
    for pass in passes {
        let Pass::Render(rp) = pass else { break };
        behind.1 = behind.1.and(rp.barrier_before);
        if behind.1.makes_arguments() {
            break;
        }
        found.push(Ahead {
            behind,
            ..Ahead::of(rp)
        });
        behind.0 = "a later draw pass";
    }
    found
}

/// The records of one encoder that wait to be compared.
pub(crate) struct Copies {
    /// Those that run, and as many places for the early ones.
    out: Retained<ProtocolObject<dyn MTLBuffer>>,
    twice: Vec<Twice>,
    /// [`work_mark`] once the encoder's command buffer is handed over.
    mark: Option<u64>,
}

impl Copies {
    /// The records whose copies differ, with what ran and the early copy. The GPU is done with them.
    fn differing(&self) -> impl Iterator<Item = (&Twice, &[u32], &[u32])> {
        // SAFETY: a shared buffer of whole words that nothing writes any more.
        let words = unsafe {
            std::slice::from_raw_parts(
                self.out.contents().as_ptr().cast::<u32>(),
                self.out.length() / 4,
            )
        };
        let (ran, early) = words.split_at(words.len() / 2);
        self.twice.iter().filter_map(move |t| {
            let from = t.at * GATE_STRIDE / 4;
            let [ran, early] = [ran, early].map(|copies| &copies[from..from + t.words as usize]);
            (ran != early).then_some((t, ran, early))
        })
    }
}

impl Metal {
    /// The draw passes right behind a compute pass whose records are checked beside its last wave;
    /// `passes` is what follows it in its command buffer.
    pub(super) fn passes_ahead<'a>(
        &self,
        order: Ordering<'_>,
        passes: &'a [Pass<'a, Metal>],
    ) -> Vec<Ahead<'a>> {
        // The trace reads the copies of an encoder in front of the pass. And with fences between
        // waves only, nothing would hold the pass back until the copies are made.
        if mode() == Mode::Off || self.trace_fails || order.is_some_and(|o| o.single.is_none()) {
            return Vec::new();
        }
        ahead(passes)
    }

    pub(super) fn place_ahead(&self, ahead: &mut [Ahead<'_>]) -> Result<(), String> {
        let mode = mode();
        for pass in ahead.iter_mut().filter(|pass| !pass.records.is_empty()) {
            let copies = self.checked_copies(mode, pass.records.len())?;
            let at = mode.place(copies.1, pass.records.len());
            pass.early = at.map(|at| (copies, at));
        }
        Ok(())
    }

    /// Room for the checked copies of an encoder's `records`, and in `verify` for the early ones.
    pub(super) fn checked_copies(&self, mode: Mode, records: usize) -> Result<Checked, String> {
        if mode != Mode::Verify {
            return self.gate_buffer(records);
        }
        let out = self.dev.newBufferWithLength_options(
            2 * records * GATE_STRIDE,
            MTLResourceOptions::StorageModeShared,
        );
        Ok((
            out.ok_or("no buffer for both copies of the indirect records")?,
            0,
        ))
    }

    pub(super) fn compare_later(
        &self,
        out: Retained<ProtocolObject<dyn MTLBuffer>>,
        twice: Vec<Twice>,
    ) {
        self.checked_twice.borrow_mut().push_back(Copies {
            out,
            twice,
            mark: None,
        });
    }

    /// Compares what the GPU is done with. Called when a command buffer is handed over; `mark`
    /// is [`work_mark`] after it.
    pub(super) fn compare_checks(&self, mark: u64) {
        /// Differences so far, by program and barrier.
        static SEEN: Mutex<BTreeMap<(String, String), u64>> = Mutex::new(BTreeMap::new());
        let mut waiting = self.checked_twice.borrow_mut();
        for new in waiting.iter_mut().rev().take_while(|c| c.mark.is_none()) {
            new.mark = Some(mark);
        }
        while waiting
            .front()
            .is_some_and(|c| c.mark.is_some_and(work_done))
        {
            let copies = waiting.pop_front().expect("one stands in front");
            frame_time::count(Metric::CheckEarlyCompared, copies.twice.len() as u64);
            #[cfg(test)]
            COMPARED.set((
                COMPARED.get().0 + copies.twice.len(),
                COMPARED.get().1 + copies.differing().count(),
            ));
            for (t, ran, early) in copies.differing() {
                frame_time::count(Metric::CheckEarlyDiffers, 1);
                let names = self.pipe_names.borrow();
                let name = names
                    .iter()
                    .find(|(key, _)| **key as u32 == t.pipe)
                    .map_or_else(|| format!("{:#x}", t.pipe), |(_, name)| name.clone());
                let behind = format!("{} behind a {:?} barrier", t.behind.0, t.behind.1);
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let count = seen.entry((name.clone(), behind.clone())).or_default();
                *count += 1;
                if count.is_power_of_two() {
                    tracing::warn!(
                        "BAREMETAL_CHECK_EARLY=verify: {count} records of {name} in {behind} changed after their early copy: {ran:?} ran, {early:?} was early"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Records compared on this thread, and those that differed.
    static COMPARED: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Dispatch;
    use crate::metal::{Fence, Pipeline};
    use BarrierBefore::{Arguments, None as Nothing, Plain, PlainBuffers, Title};
    use objc2_foundation::NSString;

    const WORDS: usize = 256;
    /// The word of record `n`; the first 64 words are counters.
    const fn record(n: usize) -> usize {
        64 + 4 * n
    }

    /// A dispatch: the barrier in front of it, the record it runs (none: one group), the counter
    /// each of its groups adds one to, and the records its first group writes at the end of a long
    /// loop, with their groups.
    type Step = (BarrierBefore, Option<usize>, usize, [(usize, u32); 2]);

    /// The counter of a dispatch without groups.
    const IDLE: usize = 63;

    /// Who makes the calls: this thread, this one for the encode thread to repeat, or that one.
    const ENCODE: [u8; 3] = [0, 1, 2];

    /// A draw pass: the barrier in front of it and the record its draw runs. The counter of the same
    /// number ends as its vertices.
    type DrawPass = (BarrierBefore, usize);

    struct Bench {
        metal: Metal,
        queue: Queue,
        fence: Fence,
        done: u64,
        step: Pipeline,
        draw: RenderPipeline,
        target: Texture,
        heap: Heap,
        buf: Buffer,
        at: *mut u8,
    }

    impl Bench {
        /// The mode as `LIVE` gives it and only the title's barriers, until dropped.
        fn new(with: impl FnOnce(Metal) -> Metal) -> Option<Self> {
            let metal = crate::msc::test_resource(Metal::new())?.with_residency_sets(true);
            let metal = with(metal);
            let source = r#"
                #include <metal_stdlib>
                using namespace metal;
                struct Entry { ulong gpu; ulong tex; ulong meta; };
                struct Step { uint counter; uint spin; uint at[2]; uint groups[2]; };
                kernel void step(device const Entry *heap [[buffer(0)]], constant Step &s [[buffer(2)]],
                                 uint group [[threadgroup_position_in_grid]]) {
                    device uint *words = (device uint *)heap[0].gpu;
                    atomic_fetch_add_explicit((device atomic_uint *)words + s.counter, 1, memory_order_relaxed);
                    if (group != 0) return;
                    // Never 0: it starts odd, each step flips its lowest bit, `spin` is even. Keeps the loop.
                    uint x = 1;
                    for (uint i = 0; i < s.spin; i++) x = x * 1664525u + 1013904223u;
                    for (uint k = 0; k < 2; k++) {
                        if (s.at[k] == 0) continue;
                        words[s.at[k]] = x == 0 ? 0 : s.groups[k];
                        words[s.at[k] + 1] = words[s.at[k] + 2] = 1;
                    }
                }
                // The record's third word makes the first vertex number 1.
                vertex void draw(device const Entry *heap [[buffer(0)]], constant Step &s [[buffer(2)]],
                                 uint number [[vertex_id]]) {
                    device uint *words = (device uint *)heap[0].gpu;
                    atomic_fetch_max_explicit((device atomic_uint *)words + s.counter, number, memory_order_relaxed);
                }
            "#;
            let library = metal
                .dev
                .newLibraryWithSource_options_error(&NSString::from_str(source), None)
                .unwrap();
            let function = library
                .newFunctionWithName(&NSString::from_str("step"))
                .unwrap();
            let step = Pipeline(
                metal
                    .dev
                    .newComputePipelineStateWithFunction_error(&function)
                    .unwrap(),
                None,
                true,
            );
            let desc = MTLRenderPipelineDescriptor::new();
            let function = library
                .newFunctionWithName(&NSString::from_str("draw"))
                .unwrap();
            desc.setVertexFunction(Some(&function));
            desc.setRasterizationEnabled(false);
            // SAFETY: the descriptor has a colour attachment at index 0.
            unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            let draw = metal
                .dev
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .unwrap();
            let target = metal
                .create_texture(&TextureDesc {
                    render_target: true,
                    ..TextureDesc::d2(Format::Rgba8Unorm, 8, 8)
                })
                .unwrap();
            let (buf, at) = metal.host_buffer(WORDS * 4).unwrap();
            let heap = metal.create_heap(HeapKind::Resource, 8).unwrap();
            metal.write_buffer(&heap, 0, &buf, at, (WORDS * 4) as u32);
            let (queue, fence) = (
                metal.create_queue().unwrap(),
                metal.create_fence(0).unwrap(),
            );
            set_barrier_after(Some(true));
            Some(Self {
                metal,
                queue,
                fence,
                done: 0,
                step,
                draw: RenderPipeline::test_msl(draw),
                target,
                heap,
                buf,
                at,
            })
        }

        /// Between two submissions only: the GPU has finished with them.
        fn words(&mut self) -> &mut [u32] {
            // SAFETY: a shared buffer of `WORDS` words that nothing else uses now.
            unsafe { std::slice::from_raw_parts_mut(self.at.cast::<u32>(), WORDS) }
        }

        /// What the counters say after `steps` and `draws`, and the records compared and different.
        fn run(
            &mut self,
            live: u8,
            encode: u8,
            steps: &[Step],
            draws: &[DrawPass],
        ) -> (Vec<u32>, (usize, usize)) {
            eprintln!(
                "  mode {live}, encode {encode}, {} dispatches, {} draw passes",
                steps.len(),
                draws.len()
            );
            LIVE.store(live, Relaxed);
            set_encode_thread(Some(encode > 0));
            set_encode_draws(Some(encode > 1));
            set_encode_dispatches(Some(encode > 1));
            COMPARED.set((0, 0));
            self.words()[..64].fill(0);
            let ranges = [crate::backend::HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            }];
            let heap_access = HeapAccess {
                ranges: &ranges,
                ranges_complete: true,
                buffer_only: true,
                ..Default::default()
            };
            // SAFETY: inside the buffer.
            let at_record = |n: usize| {
                (
                    &self.buf,
                    unsafe { self.at.add(record(n) * 4) }.cast_const(),
                )
            };
            let resources = [&self.buf];
            let dispatches: Vec<_> = steps
                .iter()
                .map(|&(barrier_before, from, counter, writes)| {
                    let [a, b] = writes.map(|(n, _)| if n == 0 { 0 } else { record(n) as u32 });
                    let spin = if a + b == 0 { 0 } else { 400_000 };
                    Dispatch {
                        pipeline: &self.step,
                        root: [counter as u32, spin, a, b, writes[0].1, writes[1].1]
                            .map(u32::to_le_bytes)
                            .concat()
                            .leak(),
                        resources: &resources,
                        heaps: Heaps {
                            resource: Some(&self.heap),
                            sampler: None,
                        },
                        heap_access,
                        root_heap_views: None,
                        groups: [usize::from(counter != IDLE); 3],
                        threads_per_group: [1; 3],
                        indirect: from.map(at_record),
                        count: None,
                        barrier_before,
                    }
                })
                .collect();
            let roots: Vec<_> = draws
                .iter()
                .map(|(_, n)| [*n as u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat())
                .collect();
            let draw_calls: Vec<_> = draws
                .iter()
                .zip(&roots)
                .map(|(&(_, n), root)| Draw {
                    pipeline: &self.draw,
                    topology: Topology::Points,
                    state: DrawState::default(),
                    root,
                    fragment_root: None,
                    object_root: None,
                    heaps: Heaps {
                        resource: Some(&self.heap),
                        sampler: None,
                    },
                    heap_access,
                    resources: &resources,
                    vertex_buffers: &[],
                    index_buffer: None,
                    call: DrawCall::Arrays {
                        vertex_count: 0,
                        instance_count: 0,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    indirect: Some(at_record(n)),
                    count: None,
                })
                .collect();
            let mut passes = vec![Pass::Compute(&dispatches)];
            for (&(barrier_before, _), draw) in draws.iter().zip(&draw_calls) {
                passes.push(Pass::Render(RenderPass {
                    color: vec![ColorTarget {
                        texture: &self.target,
                        clear: None,
                    }],
                    depth: None,
                    draws: std::slice::from_ref(draw),
                    barrier_before,
                }));
            }
            self.done += 1;
            let work = PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[(&self.fence, self.done)],
            };
            let reader = std::sync::Arc::new(());
            // SAFETY: the dispatches and what they borrow live, unchanged, until after the wait.
            unsafe {
                self.metal
                    .submit_passes_kept(&self.queue, &work, Some(&reader))
            }
            .unwrap();
            assert!(self.metal.wait(&self.fence, self.done, 5000));
            // The completed handler runs after the fence.
            let start = std::time::Instant::now();
            while !self.metal.checked_twice.borrow().is_empty() {
                assert!(
                    start.elapsed().as_secs() < 5,
                    "the copies were not compared"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
                self.metal.compare_checks(work_mark());
            }
            (self.words()[..64].to_vec(), COMPARED.get())
        }
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            set_check_early(None);
            set_encode_thread(None);
            set_encode_draws(None);
            set_encode_dispatches(None);
            set_barrier_after(None);
        }
    }

    /// Every wave writes the record of the one behind it, or of the one after that. Those are checked
    /// one wave early, and a record that asks for too much runs nothing there either.
    #[test]
    fn waves_checked_early_run_what_their_records_ask_for() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(mut bench) = Bench::new(|metal| metal) else {
            return;
        };
        const TOO_MANY: usize = 40;
        bench.words()[record(TOO_MANY)..][..3].copy_from_slice(&[4_194_305, 1, 1]);
        for round in 0..3 {
            for encode in ENCODE {
                for live in [1, 2, 3] {
                    let groups =
                        |wave: usize| 1 + (wave as u32 * 5 + round * 7 + u32::from(live)) % 13;
                    let mut steps: Vec<Step> =
                        vec![(Nothing, None, 0, [(1, groups(1)), (2, groups(2))])];
                    for wave in (1..12).step_by(2) {
                        steps.push((Title, Some(wave), wave, [(0, 0); 2]));
                        let plain = if wave % 4 == 1 { Plain } else { PlainBuffers };
                        steps.push((
                            plain,
                            Some(wave + 1),
                            wave + 1,
                            [(wave + 2, groups(wave + 2)), (wave + 3, groups(wave + 3))],
                        ));
                        steps.push((Nothing, Some(TOO_MANY), TOO_MANY, [(0, 0); 2]));
                    }
                    let (counted, compared) = bench.run(live, encode, &steps, &[]);
                    let expected: Vec<_> = (0..13)
                        .map(|wave| if wave == 0 { 1 } else { groups(wave) })
                        .collect();
                    assert_eq!(
                        (&counted[..13], counted[TOO_MANY]),
                        (&expected[..], 0),
                        "mode {live}, encode {encode}"
                    );
                    assert_eq!(
                        compared,
                        if mode() == Mode::Verify {
                            (12, 0)
                        } else {
                            (0, 0)
                        },
                        "two records in each of six waves"
                    );
                }
            }
        }
    }

    /// The records of the first two draw passes were final before the last wave, which writes the
    /// third's. With `sets` a fence orders the passes, without them Metal does.
    #[test]
    fn draw_passes_checked_early_run_what_their_records_ask_for() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        for sets in [true, false] {
            let Some(mut bench) = Bench::new(|metal| metal.with_residency_sets(sets)) else {
                return;
            };
            for encode in ENCODE {
                for live in [1, 2, 3] {
                    let count = |n: usize| 3 + (n as u32 * 5 + u32::from(live)) % 13;
                    let steps: [Step; 2] = [
                        (Nothing, None, 0, [(1, count(1)), (2, count(2))]),
                        (Title, None, 0, [(3, count(3)), (0, 0)]),
                    ];
                    let draws = [(Nothing, 1), (Plain, 2), (Title, 3)];
                    let (counted, compared) = bench.run(live, encode, &steps, &draws);
                    assert_eq!(
                        counted[1..4],
                        [count(1), count(2), count(3)],
                        "sets {sets}, mode {live}, encode {encode}"
                    );
                    assert_eq!(
                        compared,
                        if mode() == Mode::Verify {
                            (2, 0)
                        } else {
                            (0, 0)
                        }
                    );
                }
            }
        }
    }

    /// A title that breaks the console's rule: the wave right before writes the record, and the
    /// barrier between them does not say so. The checked copy runs with the old count, and `verify`
    /// runs the new one and tells.
    #[test]
    fn a_record_that_changes_after_its_early_copy_runs_its_old_count_and_is_told() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(mut bench) = Bench::new(|metal| metal.with_passes_per_buffer(2)) else {
            return;
        };
        for (draw, encode) in [false, true]
            .into_iter()
            .flat_map(|draw| ENCODE.map(|e| (draw, e)))
        {
            let mut run = |live, before, groups| {
                let write: Step = (Nothing, None, 0, [(1, groups), (0, 0)]);
                let (counted, compared) = if draw {
                    bench.run(live, encode, &[write], &[(before, 1)])
                } else {
                    let read = (before, Some(1), 1, [(0, 0); 2]);
                    bench.run(live, encode, &[write, read], &[])
                };
                (counted[1], compared)
            };
            assert_eq!(run(1, Plain, 5), (5, (0, 0)), "off");
            // A launch with `verify` checks in a phase "on" too.
            let on = if verifies() { (7, (1, 1)) } else { (5, (0, 0)) };
            assert_eq!(run(2, Plain, 7), on, "on: the copy made before the write");
            assert_eq!(
                run(2, Title, 8),
                (8, (0, 0)),
                "on, behind a barrier that says so"
            );
            assert_eq!(run(3, Plain, 9), (9, (1, 1)), "verify");
            assert_eq!(
                run(3, Title, 10),
                (10, (0, 0)),
                "verify, behind a barrier that says so"
            );
        }
        // What else says so in front of a draw pass: a barrier that orders nothing in the last wave,
        // one in front of a dispatch that does not run, and the end of the command buffer.
        for (groups, last, draws) in [
            (6, (Arguments, None, 0), [(Nothing, 1)].as_slice()),
            (7, (Title, None, IDLE), &[(Nothing, 1)]),
            (8, (Nothing, None, 0), &[(Nothing, 2), (Nothing, 1)]),
        ] {
            let write: Step = (Nothing, None, 0, [(1, groups), (0, 0)]);
            let last = (last.0, last.1, last.2, [(0, 0); 2]);
            for encode in ENCODE {
                bench.words()[record(1)] = 0;
                let (counted, _) = bench.run(2, encode, &[write, last], draws);
                assert_eq!(counted[1], groups, "encode {encode}");
            }
        }
    }

    #[test]
    fn the_look_ahead_ends_at_a_barrier_that_makes_arguments_and_at_a_copy() {
        let render = |barrier_before| {
            Pass::Render(RenderPass {
                color: Vec::new(),
                depth: None,
                draws: &[],
                barrier_before,
            })
        };
        let found = |passes: &[Pass<'_, Metal>]| -> Vec<_> {
            ahead(passes).iter().map(|a| a.behind).collect()
        };
        let passes = [Nothing, Plain, PlainBuffers, Arguments, Nothing].map(render);
        let expected = [
            ("a draw pass", Nothing),
            ("a later draw pass", Plain),
            ("a later draw pass", Plain),
        ];
        assert_eq!(found(&passes), expected);
        assert!(found(&[render(Title), render(Nothing)]).is_empty());
        let copy = [render(Nothing), Pass::Blit(Vec::new()), render(Nothing)];
        assert_eq!(found(&copy), expected[..1]);
    }
}

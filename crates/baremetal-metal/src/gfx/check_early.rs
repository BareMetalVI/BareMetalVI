//! `BAREMETAL_CHECK_EARLY`: a wave's indirect records are checked beside the wave before it.
//!
//! An indirect command runs the checked copy of its record (`GATE`). Made at the start of its own
//! wave, the copies cost a wait in which the GPU does nothing else. The title may use a record only
//! once a barrier has made its buffer an indirect argument, and may not write it from there on. So
//! where no barrier in front of a wave or in it makes arguments (`BarrierBefore::makes_arguments`),
//! its records were final before the wave in front of it, and are checked beside that one.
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

/// A record copied at both places: its number in the encoder, the words that run, its pipeline
/// (`GateRecord::pipe`), and the barrier in front of its wave.
pub(super) struct Twice {
    pub(super) at: usize,
    pub(super) words: u32,
    pub(super) pipe: u32,
    pub(super) behind: BarrierBefore,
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
    /// Room for the checked copies of an encoder's `records`, and in `verify` for the early ones.
    pub(super) fn checked_copies(
        &self,
        mode: Mode,
        records: usize,
    ) -> Result<(Retained<ProtocolObject<dyn MTLBuffer>>, usize), String> {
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
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let count = seen
                    .entry((name.clone(), format!("{:?}", t.behind)))
                    .or_default();
                *count += 1;
                if count.is_power_of_two() {
                    tracing::warn!(
                        "BAREMETAL_CHECK_EARLY=verify: {count} records of {name} behind a {:?} barrier changed after their early copy: {ran:?} ran, {early:?} was early",
                        t.behind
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
    use BarrierBefore::{None as Nothing, Plain, PlainBuffers, Title};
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

    struct Bench {
        metal: Metal,
        queue: Queue,
        fence: Fence,
        done: u64,
        step: Pipeline,
        heap: Heap,
        buf: Buffer,
        at: *mut u8,
    }

    impl Bench {
        /// The mode as `LIVE` gives it and only the title's barriers, until dropped.
        fn new() -> Option<Self> {
            let metal = crate::msc::test_resource(Metal::new())?.with_residency_sets(true);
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

        /// What the counters say after `steps`, and the records compared and different.
        fn run(
            &mut self,
            live: u8,
            encode_thread: bool,
            steps: &[Step],
        ) -> (Vec<u32>, (usize, usize)) {
            eprintln!(
                "  mode {live}, encode thread {encode_thread}, {} dispatches",
                steps.len()
            );
            LIVE.store(live, Relaxed);
            set_encode_thread(Some(encode_thread));
            COMPARED.set((0, 0));
            self.words()[..64].fill(0);
            let ranges = [crate::backend::HeapRange {
                start: 0,
                end: 1,
                writes: true,
                fragment: false,
                pool_pairs: false,
            }];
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
                        heap_access: HeapAccess {
                            ranges: &ranges,
                            ranges_complete: true,
                            buffer_only: true,
                            ..Default::default()
                        },
                        root_heap_views: None,
                        groups: [1; 3],
                        threads_per_group: [1; 3],
                        // SAFETY: inside the buffer.
                        indirect: from.map(|n| {
                            (
                                &self.buf,
                                unsafe { self.at.add(record(n) * 4) }.cast_const(),
                            )
                        }),
                        count: None,
                        barrier_before,
                    }
                })
                .collect();
            self.done += 1;
            let work = PassSubmission {
                waits: &[],
                passes: &[Pass::Compute(&dispatches)],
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
            set_barrier_after(None);
        }
    }

    /// Every wave writes the record of the one behind it, or of the one after that. Those are checked
    /// one wave early, and a record that asks for too much runs nothing there either.
    #[test]
    fn waves_checked_early_run_what_their_records_ask_for() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(mut bench) = Bench::new() else {
            return;
        };
        const TOO_MANY: usize = 40;
        bench.words()[record(TOO_MANY)..][..3].copy_from_slice(&[4_194_305, 1, 1]);
        for round in 0..3 {
            for encode_thread in [false, true] {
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
                    let (counted, compared) = bench.run(live, encode_thread, &steps);
                    let expected: Vec<_> = (0..13)
                        .map(|wave| if wave == 0 { 1 } else { groups(wave) })
                        .collect();
                    assert_eq!(
                        (&counted[..13], counted[TOO_MANY]),
                        (&expected[..], 0),
                        "mode {live}, encode thread {encode_thread}"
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

    /// A title that breaks the console's rule: the wave right before writes the record, and the
    /// barrier between them does not say so. The checked copy runs with the old count, and `verify`
    /// runs the new one and tells.
    #[test]
    fn a_record_that_changes_after_its_early_copy_runs_its_old_count_and_is_told() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let Some(mut bench) = Bench::new() else {
            return;
        };
        bench.words()[record(1)..][..3].copy_from_slice(&[5, 1, 1]);
        for encode_thread in [false, true] {
            let mut steps = |live, before, groups| {
                let steps: [Step; 2] = [
                    (Nothing, None, 0, [(1, groups), (0, 0)]),
                    (before, Some(1), 1, [(0, 0); 2]),
                ];
                let (counted, compared) = bench.run(live, encode_thread, &steps);
                (counted[1], compared)
            };
            // A launch with `verify` checks in a phase "on" too.
            let on = if verifies() { (7, (1, 1)) } else { (5, (0, 0)) };
            assert_eq!(steps(2, Plain, 7), on, "on: the copy made before the write");
            assert_eq!(
                steps(2, Title, 8),
                (8, (0, 0)),
                "on, behind a barrier that says so"
            );
            assert_eq!(steps(3, Plain, 9), (9, (1, 1)), "verify");
            assert_eq!(
                steps(3, Title, 10),
                (10, (0, 0)),
                "verify, behind a barrier that says so"
            );
            assert_eq!(steps(1, Plain, 5), (5, (0, 0)), "off");
        }
    }
}

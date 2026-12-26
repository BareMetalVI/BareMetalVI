//! `BAREMETAL_ENCODE_DRAWS`: the loop that turns a render pass's draws into Metal's calls runs on
//! the encode thread, as one call of the recording ([`super`]); the submitting thread only hands
//! it the draws.
//!
//! What the loop reads there, and why that is still there and the same:
//! - the draws, with their argument blocks and lists of buffers, and the pipelines, heaps and
//!   buffers they borrow: the caller of `submit_passes_kept` keeps them as they are while `reader`
//!   has clones, and [`Moved`] drops its clone last;
//! - whether a buffer is resident: `make_resident` ran before the submission, and a buffer that is
//!   stays so;
//! - the gates' buffer and the default depth state: retained here, as a recorded call's are.
//!
//! The order in the encoder is the recording's. Gates, fences and residency sets stay with the
//! submitting thread, which needs nothing back but the draws, and never waits for them.

use super::super::*;
use super::{Buf, CommandBuffer, Encoder, Player, RenderEncoder, noted, recorder_of};
use baremetal_core::switches::{self, Switch};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    /// On, and each pass's calls are compared with those the submitting thread would have made.
    Verify,
}

/// A switch with these modes that an A/B phase can turn.
pub(super) struct Live {
    switch: Switch,
    launch: OnceLock<Mode>,
    /// A phase's choice: 0 the launch's, 1 off, 2 on. A test's: 3 verify.
    pub(super) choice: AtomicU8,
}

impl Live {
    pub(super) const fn of(switch: Switch) -> Self {
        Self {
            switch,
            launch: OnceLock::new(),
            choice: AtomicU8::new(0),
        }
    }

    pub(super) fn set(&self, on: Option<bool>) {
        self.choice
            .store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
    }

    pub(super) fn mode(&self) -> Mode {
        let launch = *self
            .launch
            .get_or_init(|| match self.switch.value().as_str() {
                "1" => Mode::On,
                "verify" => Mode::Verify,
                _ => Mode::Off,
            });
        match (self.choice.load(Relaxed), launch) {
            (0, _) | (2, Mode::Verify) => launch,
            (1, _) => Mode::Off,
            (2, _) => Mode::On,
            _ => Mode::Verify,
        }
    }
}

pub(super) static DRAWS: Live = Live::of(switches::ENCODE_DRAWS);

pub fn set_encode_draws(on: Option<bool>) {
    DRAWS.set(on);
}

/// The draws of one render pass, on their way to the encode thread.
struct Moved {
    draws: *const [Draw<'static, Metal>],
    /// Per draw, and the buffer they lead into: `encode_render_draws_slice`'s.
    gates: Vec<Option<usize>>,
    gated: Option<(Retained<Buf>, usize)>,
    default_depth: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    rt_size: (usize, usize),
    targetless: bool,
    set_on_queue: bool,
    dedup: bool,
    /// Dropped last: from then on the submitting thread may free the draws or use them again.
    _reader: Arc<()>,
}

impl Moved {
    /// Makes the draws' calls on `e`; how many it drew.
    fn encode(&self, e: &RenderEncoder) -> u64 {
        // SAFETY: `hand_over_draws`'s caller keeps them as they are while `_reader` lives.
        let draws = unsafe { &*self.draws };
        let mut drawn = 0;
        let made = encode_render_draws_slice(
            e,
            draws,
            &self.gates,
            self.gated.as_ref().map(|(g, off)| (&**g, *off)),
            &self.default_depth,
            self.rt_size,
            self.targetless,
            self.set_on_queue,
            self.dedup,
            |_| {},
            || {},
            || drawn += 1,
        );
        if let Err(e) = made {
            tracing::error!("a render pass lost draws: `refused` does not know that {e}");
        }
        drawn
    }

    /// `expected`: what the submitting thread would have called, to compare with.
    fn replay(self, player: &mut Player<'_>, expected: Option<Vec<u64>>) {
        let Encoder::Render(e) = &player.on else {
            return;
        };
        let _time = Timer::new(Metric::EncodeDraws);
        let drawn = match expected {
            None => self.encode(e),
            Some(expected) => {
                let mut drawn = 0;
                let (calls, made) = noted(player.cb, |e| drawn = self.encode(e));
                calls.play(player);
                let to = [Metric::EncodeDrawsChecked, Metric::EncodeDrawsDiffers];
                compare(&expected, &made, self.draws.len(), "draws", to);
                drawn
            }
        };
        frame_time::count(Metric::Draws, drawn);
        frame_time::count(Metric::EncodeDrawsMoved, drawn);
    }
}

/// Counts a pass of `n` draws or dispatches as checked, and as different if the two threads' calls are.
pub(super) fn compare(
    expected: &[u64],
    made: &[u64],
    n: usize,
    what: &str,
    [checked, differs]: [Metric; 2],
) {
    frame_time::count(checked, n as u64);
    if expected == made {
        return;
    }
    frame_time::count(differs, 1);
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Relaxed) >= 20 {
        return;
    }
    let same = expected
        .iter()
        .zip(made)
        .take_while(|(a, b)| a == b)
        .count();
    let from = |notes: &[u64]| format!("{:x?}", &notes[same..notes.len().min(same + 8)]);
    tracing::warn!(
        "verify: a pass of {n} {what} is encoded differently from word {same} of {}: expected {}, made {}",
        expected.len(),
        from(expected),
        from(made),
    );
}

/// Whether `encode_render_draws_slice` may refuse the pass for `d`: only the submitting thread can
/// still tell its caller.
pub(super) fn refused(d: &Draw<'_, Metal>) -> bool {
    (d.topology == Topology::Rectangles && !matches!(d.call, DrawCall::Arrays { .. }))
        || (d.indirect.is_some()
            && d.index_buffer.is_none()
            && matches!(d.call, DrawCall::Indexed { .. }))
}

impl Metal {
    /// Has the encode thread make `draws`' calls on the render encoder open in `cb`, or returns
    /// false: then the caller makes them, as without the switch. `on_heaps` is told of the draws'
    /// heaps here, since residency sets belong to this thread.
    ///
    /// # Safety
    /// The draws and what they borrow must stay as they are while `reader` has clones.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gfx) unsafe fn hand_over_draws(
        &self,
        cb: &CommandBuffer,
        draws: &[Draw<'_, Metal>],
        reader: Option<&Arc<()>>,
        gates: &mut Vec<Option<usize>>,
        gated: &Option<(Retained<Buf>, usize)>,
        rt_size: (usize, usize),
        targetless: bool,
        set_on_queue: bool,
        mut on_heaps: impl FnMut(&Heaps<'_, Metal>),
    ) -> bool {
        let mode = DRAWS.mode();
        let (Some(reader), Some(recorder)) = (reader, recorder_of(cb)) else {
            return false;
        };
        if mode == Mode::Off || draws.is_empty() || draws.iter().any(refused) {
            return false;
        }
        let mut heaps = None;
        // Also of draws the loop leaves out: a heap that is resident for nothing.
        for d in draws {
            if set_if_changed(&mut heaps, heap_key(&d.heaps)) {
                on_heaps(&d.heaps);
            }
        }
        let moved = Moved {
            // Its lifetime is `_reader`'s from here on.
            draws: std::ptr::from_ref(draws) as *const [Draw<'static, Metal>],
            gates: std::mem::take(gates),
            gated: gated.clone(),
            default_depth: self.default_depth.clone(),
            rt_size,
            targetless,
            set_on_queue,
            dedup: encode_dedup(),
            _reader: reader.clone(),
        };
        let expected = (mode == Mode::Verify).then(|| noted(cb, |e| _ = moved.encode(e)).1);
        recorder.push(move |player| moved.replay(player, expected));
        true
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::encode_dispatches::DISPATCHES;
    use super::super::{hold_encode_thread, set_encode_thread};
    use super::*;
    use crate::gfx::render_target_tests::green_pipeline;

    /// The encode thread on, with a switch as given, until dropped.
    pub(in crate::gfx::rec) struct Switched(&'static Live);

    impl Switched {
        pub(in crate::gfx::rec) fn to(switch: &'static Live, live: u8) -> Self {
            set_encode_thread(Some(true));
            switch.choice.store(live, Relaxed);
            Self(switch)
        }
    }

    impl Drop for Switched {
        fn drop(&mut self) {
            set_encode_thread(None);
            self.0.set(None);
        }
    }

    /// The reader of a submission. Its end waits, as the real caller's does: what the encode thread
    /// still reads must not go when a check fails.
    #[derive(Default)]
    pub(in crate::gfx::rec) struct Reader(pub(in crate::gfx::rec) Arc<()>);

    impl Drop for Reader {
        fn drop(&mut self) {
            while Arc::strong_count(&self.0) > 1 {
                std::thread::yield_now();
            }
        }
    }

    pub(in crate::gfx::rec) fn triangle<'a>(
        pipeline: &'a RenderPipeline,
        buf: &'a Buffer,
    ) -> Draw<'a, Metal> {
        Draw {
            pipeline,
            topology: Topology::Triangles,
            state: DrawState::default(),
            root: &[7; 16],
            fragment_root: None,
            object_root: None,
            heaps: Heaps::default(),
            heap_access: Default::default(),
            resources: vec![buf].leak(),
            vertex_buffers: &[],
            index_buffer: None,
            call: DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            indirect: None,
            count: None,
        }
    }

    const INDEXED: DrawCall = DrawCall::Indexed {
        index_count: 3,
        instance_count: 1,
        first_index: 0,
        base_vertex: 0,
        first_instance: 0,
        wide: true,
    };

    pub(in crate::gfx::rec) fn target(metal: &Metal) -> Texture {
        let desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        metal
            .create_texture(&TextureDesc {
                render_target: true,
                ..desc
            })
            .unwrap()
    }

    /// What `BAREMETAL_ENCODE_DRAWS=verify` rests on: a pass has the same notes twice, and others
    /// as soon as anything its loop reads has changed.
    #[test]
    fn the_notes_of_a_pass_change_with_what_its_loop_reads() {
        let metal = Metal::new().unwrap();
        let queue = metal.create_queue().unwrap();
        let cb = queue.0.commandBuffer().unwrap();
        let (green, other) = (
            green_pipeline(&metal, false, None),
            green_pipeline(&metal, false, None),
        );
        let (buf, at) = metal.host_buffer(256).unwrap();
        let mut draws = vec![triangle(&green, &buf), triangle(&green, &buf)];
        let notes = |draws: &[Draw<'_, Metal>]| {
            let moved = Moved {
                draws: std::ptr::from_ref(draws) as *const [Draw<'static, Metal>],
                gates: vec![None; draws.len()],
                gated: None,
                default_depth: metal.default_depth.clone(),
                rt_size: (8, 8),
                targetless: false,
                set_on_queue: false,
                dedup: true,
                _reader: Arc::new(()),
            };
            noted(&cb, |e: &RenderEncoder| {
                assert_eq!(moved.encode(e), draws.len() as u64)
            })
            .1
        };
        let mut last = notes(&draws);
        let mut changed = |draws: &[Draw<'_, Metal>], what: &str| {
            let now = notes(draws);
            assert_ne!(now, last, "{what} is not in the notes");
            assert_eq!(now, notes(draws), "{what}: other notes the second time");
            last = now;
        };
        draws[1].root = &[7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 7, 7, 7, 7, 7, 7];
        changed(&draws, "an argument");
        draws[1].state.scissor = Some([0, 0, 4, 4]);
        changed(&draws, "the scissor");
        draws[1].state.blend_factor = [0.5; 4];
        changed(&draws, "the blend factor");
        draws[1].pipeline = &other;
        changed(&draws, "the pipeline");
        draws[1].vertex_buffers = vec![(0, &buf, at.cast_const(), None)].leak();
        changed(&draws, "a vertex buffer");
        draws[1].vertex_buffers = vec![(0, &buf, at.wrapping_add(16).cast_const(), None)].leak();
        changed(&draws, "its offset");
        draws[1].vertex_buffers = vec![(0, &buf, at.wrapping_add(16).cast_const(), Some(24))].leak();
        changed(&draws, "its stride");
        draws[1].index_buffer = Some((&buf, at));
        draws[1].call = INDEXED;
        changed(&draws, "the call");
        draws[1].indirect = Some((&buf, at));
        changed(&draws, "where its counts are");
        draws.swap(0, 1);
        changed(&draws, "the order");
        draws.pop();
        changed(&draws, "a draw");
        let culled = noted(&cb, |e: &RenderEncoder| e.setCullMode(MTLCullMode(1))).1;
        let clipped = noted(&cb, |e: &RenderEncoder| {
            e.setDepthClipMode(MTLDepthClipMode(1))
        })
        .1;
        assert_ne!(culled, clipped, "the notes do not say which call it was");
    }

    /// The draws wait for the encode thread, which then makes what the submitting thread would
    /// have made, and lets go of them before the GPU is done.
    #[test]
    fn draws_are_made_by_the_encode_thread_which_then_lets_go_of_them() {
        // Alone: ENCODE_PASSES hands these over as well.
        let _passes = Switched::to(&crate::gfx::rec::encode_passes::PASSES, 1);
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap();
        let green = green_pipeline(&metal, false, None);
        let (buf, _) = metal.host_buffer(256).unwrap();
        for (live, handed_over) in [(1, 0), (2, 1), (3, 1)] {
            let _switched = Switched::to(&DRAWS, live);
            let target = target(&metal);
            let mut left = triangle(&green, &buf);
            left.state.scissor = Some([0, 0, 4, 8]);
            let passes = [Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &target,
                    clear: Some([1.0, 0.0, 0.0, 1.0]),
                }],
                depth: None,
                draws: &[left],
                barrier_before: true,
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
            for (i, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
                let want = if i % 8 < 4 {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(*pixel, want, "live {live}, pixel {i}");
            }
        }
    }

    /// What the loop refuses a pass for is still the caller's error, not a pass without draws. The
    /// gates of its indirect draws may be on their way to the encode thread by then.
    #[test]
    fn a_pass_the_loop_refuses_stays_with_the_submitting_thread() {
        // Alone: ENCODE_PASSES hands these over as well.
        let _passes = Switched::to(&crate::gfx::rec::encode_passes::PASSES, 1);
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap();
        let green = green_pipeline(&metal, false, None);
        let (buf, at) = metal.host_buffer(256).unwrap();
        let queue = metal.create_queue().unwrap();
        let target = target(&metal);
        let mut no_indices = triangle(&green, &buf);
        (no_indices.call, no_indices.indirect) = (INDEXED, Some((&buf, at.cast_const())));
        let mut rectangles = triangle(&green, &buf);
        (rectangles.call, rectangles.topology) = (INDEXED, Topology::Rectangles);
        for (draw, gates, error) in [
            (no_indices, 1, "without an index buffer"),
            (rectangles, 0, "non-indexed draw"),
        ] {
            let passes = [Pass::Render(RenderPass {
                color: vec![ColorTarget {
                    texture: &target,
                    clear: None,
                }],
                depth: None,
                draws: &[draw],
                barrier_before: true,
            })];
            let work = PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[],
            };
            for (live, handed_over) in [(1, 0), (2, gates)] {
                let _draws = Switched::to(&DRAWS, 2);
                let _dispatches = Switched::to(&DISPATCHES, live);
                let reader = Reader::default();
                let held = hold_encode_thread();
                // SAFETY: `passes` and what they borrow live, unchanged, until `reader` is gone.
                let refused = unsafe { metal.submit_passes_kept(&queue, &work, Some(&reader.0)) };
                let read = Arc::strong_count(&reader.0) - 1;
                assert_eq!(read, handed_over, "live {live}: {error}");
                drop(held);
                let said = refused.unwrap_err().to_string();
                assert!(said.contains(error), "{said}");
            }
        }
    }
}

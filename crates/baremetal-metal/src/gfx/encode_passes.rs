//! `BAREMETAL_ENCODE_PASSES`: a render pass goes to the encode thread whole, as one call of the
//! recording ([`super`]): its descriptor, the gates of its indirect draws, its fences and its draws.
//! With it go what [`super::encode_dispatches`] and [`super::encode_let_go`] move with switches of
//! their own.
//!
//! What stays with the submitting thread is all that later submissions or the title can see:
//! - the serial and the flight ([`work_done`]), taken before the recording is handed off, so
//!   whatever is kept until the work made so far is done waits for passes nobody has encoded yet;
//! - the places in the rings of gates, which are given to nobody else until then;
//! - the heaps' residency sets, the queue's events and the title's fences.
//!
//! A pass Metal or the loop over its draws could refuse is not moved: only here can its caller
//! still be told. The encode thread reads what [`super::encode_draws`] lists, and the targets.

use super::super::*;
use super::encode_dispatches::Gates;
use super::encode_draws::{Live, Mode, compare, refused};
use super::{Buf, CommandBuffer, noted, recorder_of};
use baremetal_core::switches;
use std::sync::Arc;

pub(super) static PASSES: Live = Live::of(switches::ENCODE_PASSES);

/// Off in a run with `BAREMETAL_EXACT_FENCES`: the encode thread does not know its fences.
pub(super) fn mode() -> Mode {
    static FENCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FENCED.get_or_init(exact_fences::at_launch) {
        return Mode::Off;
    }
    PASSES.mode()
}

pub fn set_encode_passes(on: Option<bool>) {
    PASSES.set(on);
}

/// A render pass on its way to the encode thread.
struct Moved {
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    /// Its lifetime is `_reader`'s.
    pass: RenderPass<'static, Metal>,
    /// For its indirect draws: what gates them, and where their words go.
    gates: Option<(Gates, Retained<Buf>, usize)>,
    /// The command buffer's fence, and whether an encoder before this pass updates it.
    fence: Option<(MtlFence, bool)>,
    default_depth: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    set_on_queue: bool,
    dedup: bool,
    /// Dropped last: from then on the submitting thread may free what the pass borrows.
    _reader: Arc<()>,
}

impl Moved {
    /// Makes the pass's encoders in `cb`; how many draws it drew.
    fn encode(&self, cb: &CommandBuffer) -> Result<u64, String> {
        let rp = &self.pass;
        let Some((desc, rt_size, targetless)) = prepare_render_pass_desc(&self.dev, rp, true)?
        else {
            return Ok(0);
        };
        let order = self.fence.as_ref().map(|(fence, updated)| Order {
            dev: &self.dev,
            single: Some((fence.clone(), Cell::new(*updated))),
            fence_pool: None,
            pool_cursor: Cell::default(),
            prev_wave: RefCell::default(),
            curr_wave: RefCell::default(),
            exact: None,
        });
        let order = order.as_ref();
        let (at, records) = collect_render_gate_records(rp);
        if let Some((gates, out, base_off)) = &self.gates {
            let c = Encoding(cb.computeCommandEncoder().ok_or("no compute encoder")?);
            if let Some(o) = order {
                o.wait_compute(&c);
            }
            gates.encode(&c, &records, (out, *base_off, 0), false, &mut 0)?;
            finish_gate_compute_fence(&c, order);
            c.end();
        }
        let e = cb.renderCommandEncoderWithDescriptor(&desc);
        let e = Encoding(e.ok_or_else(|| render_encoder_error(rp))?);
        if let Some(o) = order {
            o.wait_render(&e);
        }
        let mut drawn = 0;
        encode_render_draws_slice(
            &e,
            rp.draws,
            &at,
            self.gates.as_ref().map(|(_, out, off)| (&**out, *off)),
            &self.default_depth,
            rt_size,
            targetless,
            self.set_on_queue,
            self.dedup,
            |_| {},
            || {},
            || drawn += 1,
        )?;
        if let Some(o) = order {
            o.update_render(&e);
        }
        e.end();
        Ok(drawn)
    }
}

impl Metal {
    /// `rp` for the encode thread, with its places and its turn at the fence; none if the submitting
    /// thread has to encode it.
    ///
    /// # Safety
    /// [`Self::hand_over_pass`]'s.
    unsafe fn take_pass(
        &self,
        cb: &CommandBuffer,
        rp: &RenderPass<'_, Metal>,
        reader: &Arc<()>,
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
    ) -> Result<Option<Moved>, String> {
        let mut targets =
            (rp.color.iter().map(|c| c.texture)).chain(rp.depth.iter().map(|d| d.texture));
        // A pass without targets may come to nothing, and then updates no fence.
        let Some(first) = targets.next() else {
            return Ok(None);
        };
        let alike = |t: &Texture| (t.meta.sample_count, t.target_layers);
        let waves = order.is_some_and(|o| o.single.is_none());
        if waves || self.samples.borrow().is_some() || targets.any(|t| alike(t) != alike(first)) {
            return Ok(None);
        }
        let mut records = 0;
        for d in rp.draws {
            if refused(d) {
                return Ok(None);
            }
            records += usize::from(d.indirect.is_some());
        }
        let gates = if records > 0 {
            let (out, off) = self.gate_buffer(records)?;
            Some((self.gates_for(records, set_on_queue)?, out, off))
        } else {
            None
        };
        let mut heaps = None;
        // Also of draws the loop leaves out: a heap that is resident for nothing.
        for d in rp.draws {
            if set_if_changed(&mut heaps, heap_key(&d.heaps)) {
                for h in [d.heaps.resource, d.heaps.sampler].into_iter().flatten() {
                    self.use_heap_cb(h, attached_heaps, |set| cb.useResidencySet(set));
                }
            }
        }
        let pass = RenderPass {
            color: rp.color.iter().map(|c| ColorTarget { ..*c }).collect(),
            depth: rp.depth.as_ref().map(|d| DepthTarget { ..*d }),
            ..*rp
        };
        Ok(Some(Moved {
            dev: self.dev.clone(),
            // SAFETY: only the lifetime changes, which `_reader` keeps from here on.
            pass: unsafe {
                std::mem::transmute::<RenderPass<'_, Metal>, RenderPass<'static, Metal>>(pass)
            },
            gates,
            fence: order
                .and_then(|o| o.single.as_ref())
                .map(|(fence, started)| (fence.clone(), started.replace(true))),
            default_depth: self.default_depth.clone(),
            set_on_queue,
            dedup: encode_dedup(),
            _reader: reader.clone(),
        }))
    }

    /// Has the encode thread encode `rp` into `cb`, or returns false: then the caller does, as
    /// without the switch.
    ///
    /// # Safety
    /// The pass's draws and targets, and what they borrow, must stay as they are while `reader` has
    /// clones.
    pub(in crate::gfx) unsafe fn hand_over_pass(
        &self,
        cb: &CommandBuffer,
        rp: &RenderPass<'_, Metal>,
        reader: Option<&Arc<()>>,
        set_on_queue: bool,
        order: Ordering<'_>,
        attached_heaps: &mut Vec<*const Heap>,
    ) -> Result<bool, String> {
        let mode = mode();
        let (true, Some(reader), Some(recorder)) = (mode != Mode::Off, reader, recorder_of(cb))
        else {
            return Ok(false);
        };
        // SAFETY: the caller's.
        let moved = unsafe { self.take_pass(cb, rp, reader, set_on_queue, order, attached_heaps) }?;
        let Some(moved) = moved else {
            return Ok(false);
        };
        let expected = (mode == Mode::Verify).then(|| noted(cb, |cb| _ = moved.encode(cb)).1);
        recorder.push(move |player| {
            let _time = Timer::new(Metric::EncodePasses);
            frame_time::count(Metric::EncodePassesMoved, 1);
            let made = match expected {
                None => moved.encode(player.cb),
                Some(expected) => {
                    let mut made = Ok(0);
                    let (calls, notes) = noted(player.cb, |cb| made = moved.encode(cb));
                    calls.play(player);
                    let to = [Metric::EncodePassesChecked, Metric::EncodePassesDiffers];
                    compare(&expected, &notes, 1, "render pass", to);
                    made
                }
            };
            match made {
                Ok(drawn) => frame_time::count(Metric::Draws, drawn),
                Err(e) => {
                    player.refused += 1;
                    tracing::error!("a render pass was lost on the encode thread: {e}");
                }
            }
        });
        Ok(true)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::encode_draws::{
        DRAWS,
        tests::{Reader, Switched, target, triangle},
    };
    use super::super::hold_encode_thread;
    use super::*;
    use crate::gfx::render_target_tests::green_pipeline;
    use std::sync::atomic::{AtomicBool, Ordering::Acquire};

    pub(in crate::gfx::rec) const RED: Option<[f64; 4]> = Some([1.0, 0.0, 0.0, 1.0]);

    pub(in crate::gfx::rec) fn onto<'a>(
        texture: &'a Texture,
        clear: Option<[f64; 4]>,
        draws: &'a [Draw<'a, Metal>],
    ) -> RenderPass<'a, Metal> {
        RenderPass {
            color: vec![ColorTarget { texture, clear }],
            depth: None,
            draws,
            barrier_before: true,
        }
    }

    /// A completed command buffer is out of flight a little after its fence.
    pub(in crate::gfx::rec) fn settle() {
        let start = std::time::Instant::now();
        while !work_done(work_mark()) {
            assert!(start.elapsed().as_secs() < 10, "the work before hangs");
            std::thread::yield_now();
        }
    }

    /// Both ways make the same calls for each kind of pass, and `BAREMETAL_ENCODE_PASSES=verify`
    /// would see it if the encode thread found another pass than the one handed over.
    #[test]
    fn a_pass_is_encoded_as_the_submitting_thread_does_it() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap().with_residency_sets(true);
        let queue = metal.create_queue().unwrap();
        let cb = queue.0.commandBuffer().unwrap();
        let green = green_pipeline(&metal, false, None);
        let (buf, at) = metal.host_buffer(256).unwrap();
        let (one, other) = (target(&metal), target(&metal));
        let depth = TextureDesc::d2(Format::D32Float, 8, 8);
        let depth = (metal.create_texture(&TextureDesc {
            render_target: true,
            ..depth
        }))
        .unwrap();
        let indirect = || Draw {
            indirect: Some((&buf, at.cast_const())),
            ..triangle(&green, &buf)
        };
        let two = [triangle(&green, &buf), triangle(&green, &buf)];
        let mixed = [triangle(&green, &buf), indirect()];
        // Their table is too long to go inline.
        let many: Vec<_> = (0..150).map(|_| indirect()).collect();
        let with_depth = |clear, clear_stencil| RenderPass {
            depth: Some(DepthTarget {
                texture: &depth,
                clear,
                clear_stencil,
            }),
            ..onto(&one, None, &[])
        };
        let passes = [
            onto(&one, RED, &[]),
            onto(&other, RED, &[]),
            onto(&other, None, &[]),
            onto(&other, Some([0.5; 4]), &[]),
            with_depth(None, None),
            with_depth(Some(1.0), None),
            with_depth(Some(0.5), None),
            onto(&one, RED, &two),
            onto(&one, RED, &mixed),
            onto(&one, RED, &many),
        ];
        // Both ways start at the same places of the rings.
        let rings = [&metal.gate_ring, &metal.gate_table_ring];
        for ring in rings {
            ring.borrow_mut()
                .alloc(&metal.dev, 1, GATE_RING_ALIGN)
                .unwrap();
        }
        let order = Order::new(&metal.dev, false);
        let notes = |started: bool, encode: &dyn Fn(&CommandBuffer)| {
            for ring in rings {
                ring.borrow_mut().active.as_mut().unwrap().1 = 0;
            }
            let (_, fenced) = order.single.as_ref().unwrap();
            fenced.set(started);
            let notes = noted(&cb, |cb: &CommandBuffer| encode(cb)).1;
            assert!(fenced.get(), "the next pass has to wait for this one");
            notes
        };
        let mut seen = Vec::new();
        for (n, rp) in passes.iter().enumerate() {
            for started in [false, true] {
                let old = notes(started, &|cb| {
                    let order = Some(&order);
                    metal
                        .encode_render(cb, rp, None, true, order, &mut Vec::new())
                        .unwrap()
                });
                let new = notes(started, &|cb| {
                    let (reader, order) = (Arc::new(()), Some(&order));
                    // SAFETY: `rp` outlives this call, the only one that reads it.
                    let moved =
                        unsafe { metal.take_pass(cb, rp, &reader, true, order, &mut Vec::new()) };
                    let drawn = moved.unwrap().expect("nothing keeps it here").encode(cb);
                    assert_eq!(drawn, Ok(rp.draws.len() as u64));
                });
                assert_eq!(old, new, "pass {n}, started {started}");
                assert!(!seen.contains(&new), "pass {n} has the notes of another");
                seen.push(new);
            }
        }
    }

    /// The encode thread stands still while submissions go ahead of it, each with a pass whose gates
    /// need a place of their own, and with memory let go of behind it. As long as nobody has encoded
    /// them, their work must not count as done: no place may go to a second pass, nothing kept may
    /// be freed. Then every target gets its own submission's draw.
    #[test]
    fn nothing_is_let_go_or_used_again_before_the_encode_thread_got_to_it() {
        nothing_is_let_go_or_used_again(&PASSES, |metal, queue, work, reader| {
            // SAFETY: the draws and targets live, unchanged, until `reader` is gone.
            unsafe { metal.submit_passes_kept(queue, work, Some(&reader.0)) }
        });
    }

    /// With `switch` on, `submit` hands over the passes, which the test keeps for the reader.
    pub(in crate::gfx::rec) fn nothing_is_let_go_or_used_again(
        switch: &'static Live,
        submit: impl Fn(
            &Metal,
            &Queue,
            &PassSubmission<'_, Metal>,
            &Reader,
        ) -> Result<(), SubmitFailure>,
    ) {
        const AHEAD: usize = 6;
        // Alone: what other tests have in flight would hide work that is missing.
        let _flight = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap().with_residency_sets(true);
        // A buffer for each pass, which the ring gives out again as soon as it may.
        let shared = MTLResourceOptions::StorageModeShared;
        *metal.gate_ring.borrow_mut() = BufferRing::new(shared, GATE_RING_ALIGN);
        let green = green_pipeline(&metal, false, None);
        let (buf, at) = metal.host_buffer(AHEAD * AHEAD * 16).unwrap();
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let targets: Vec<_> = (0..AHEAD).map(|_| target(&metal)).collect();
        // Submission `n` draws a column for each submission, but of no vertices except in its own.
        let draws: Vec<Vec<_>> = (0..AHEAD)
            .map(|n| {
                let column = |k: usize| {
                    let record = at.wrapping_add((n * AHEAD + k) * 16);
                    // SAFETY: four words of the buffer, which the GPU has not seen yet.
                    unsafe {
                        record
                            .cast::<[u32; 4]>()
                            .write([if k == n { 3 } else { 0 }, 1, 0, 0])
                    };
                    let mut draw = triangle(&green, &buf);
                    draw.state.scissor = Some([k as i32, 0, k as i32 + 1, 8]);
                    draw.indirect = Some((&buf, record.cast_const()));
                    draw
                };
                (0..AHEAD).map(column).collect()
            })
            .collect();
        let passes: Vec<_> = (0..AHEAD)
            .map(|n| [Pass::Render(onto(&targets[n], RED, &draws[n]))])
            .collect();
        for live in [2, 3] {
            settle();
            let _switched = Switched::to(switch, live);
            let done = u64::from(live) * 100;
            let reader = Reader::default();
            let held = hold_encode_thread();
            let layout = std::alloc::Layout::from_size_align(65536, 65536).unwrap();
            let mut kept = Vec::new();
            for n in 0..AHEAD {
                let work = PassSubmission {
                    waits: &[],
                    passes: &passes[n],
                    signals: &[(&fence, done + n as u64)],
                };
                submit(&metal, &queue, &work, &reader).unwrap();
                // SAFETY: the size is not zero; freed only once `freed` says that nothing wraps it.
                let mem = unsafe { std::alloc::alloc_zeroed(layout) };
                let freed = Arc::new(AtomicBool::new(false));
                let wrap = metal
                    .wrap_title_memory_tracked(mem, layout.size(), freed.clone())
                    .unwrap();
                metal.keep_until_done(
                    vec![ProtocolObject::from_retained(wrap.buf.clone())],
                    vec![],
                );
                kept.push((mem, freed, work_mark()));
            }
            assert_eq!(
                Arc::strong_count(&reader.0),
                1 + AHEAD,
                "the passes were not moved"
            );
            // Time for the GPU, had it been given anything.
            std::thread::sleep(std::time::Duration::from_millis(50));
            metal.let_go_of_done();
            for (n, (_, freed, mark)) in kept.iter().enumerate() {
                assert!(
                    !work_done(*mark),
                    "submission {n} counts as done, but nobody has encoded it"
                );
                assert!(!freed.load(Acquire), "what submission {n} may use is freed");
            }
            drop(held);
            assert!(
                metal.wait(&fence, done + AHEAD as u64 - 1, 5000),
                "live {live}"
            );
            assert_eq!(Arc::strong_count(&reader.0), 1, "live {live}");
            for (n, target) in targets.iter().enumerate() {
                let mut pixels = [0; 8 * 8 * 4];
                metal.read_texture(target, 0, 0, &mut pixels, 8 * 4, 0);
                for (i, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
                    let want = if i % 8 == n {
                        [0, 255, 0, 255]
                    } else {
                        [255, 0, 0, 255]
                    };
                    assert_eq!(*pixel, want, "live {live}, submission {n}, pixel {i}");
                }
            }
            settle();
            metal.let_go_of_done();
            for (mem, freed, _) in kept {
                assert!(freed.load(Acquire), "live {live}: it is never freed");
                // SAFETY: allocated above; Metal has let go of it.
                unsafe { std::alloc::dealloc(mem, layout) };
            }
        }
    }

    /// What Metal or the loop would refuse a pass for is still the caller's error.
    #[test]
    fn a_pass_that_is_refused_stays_with_the_submitting_thread() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap().with_residency_sets(true);
        let green = green_pipeline(&metal, false, None);
        let (buf, _) = metal.host_buffer(256).unwrap();
        let queue = metal.create_queue().unwrap();
        let one = target(&metal);
        let layers = TextureDesc {
            dim: TexDim::D2Array,
            depth_or_layers: 2,
            render_target: true,
            ..TextureDesc::d2(Format::Rgba8Unorm, 8, 8)
        };
        let mut layers = metal.create_texture(&layers).unwrap();
        // As a view of both would have.
        layers.target_layers = 2;
        let mut rectangles = triangle(&green, &buf);
        rectangles.topology = Topology::Rectangles;
        rectangles.call = DrawCall::Indexed {
            index_count: 3,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
            wide: true,
        };
        let mut unlike = onto(&one, None, &[]);
        unlike.color.push(ColorTarget {
            texture: &layers,
            clear: None,
        });
        let _passes = Switched::to(&PASSES, 2);
        for (pass, error) in [
            (onto(&one, None, &[rectangles]), "non-indexed draw"),
            (unlike, "different slice counts"),
        ] {
            let passes = [Pass::Render(pass)];
            let work = PassSubmission {
                waits: &[],
                passes: &passes,
                signals: &[],
            };
            let reader = Reader::default();
            // SAFETY: `passes` and what they borrow live, unchanged, until `reader` is gone.
            let refused = unsafe { metal.submit_passes_kept(&queue, &work, Some(&reader.0)) };
            let said = refused.unwrap_err().to_string();
            assert!(said.contains(error), "{said}");
        }
    }

    /// The submitting thread's time for a picture like the busy town's: 16 submissions with 154
    /// render passes of 64 draws, most of them indirect.
    #[test]
    #[ignore = "a measurement"]
    fn time_of_a_town_like_picture() {
        let _flight = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap().with_residency_sets(true);
        let green = green_pipeline(&metal, false, None);
        let (buf, at) = metal.host_buffer(256).unwrap();
        // SAFETY: four words of a buffer the GPU has not seen yet: nothing to draw.
        unsafe { at.cast::<[u32; 4]>().write([0; 4]) };
        let draw = |n: usize| {
            let mut draw = triangle(&green, &buf);
            draw.indirect = (n % 8 != 0).then_some((&buf, at.cast_const()));
            draw
        };
        let draws: Vec<_> = (0..64).map(draw).collect();
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let targets: Vec<_> = (0..4).map(|_| target(&metal)).collect();
        let _draws = Switched::to(&DRAWS, 2);
        let mut times = [Vec::new(), Vec::new()];
        for picture in 0..400u64 {
            let on = picture % 2;
            let _passes = Switched::to(&PASSES, 1 + on as u8);
            let reader = Reader::default();
            let mut spent = std::time::Duration::ZERO;
            for n in 0..16usize {
                let passes: Vec<_> = (0..if n < 10 { 10 } else { 9 })
                    .map(|_| RenderPass {
                        color: targets
                            .iter()
                            .map(|texture| ColorTarget {
                                texture,
                                clear: None,
                            })
                            .collect(),
                        ..onto(&targets[0], None, &draws)
                    })
                    .map(Pass::Render)
                    .collect();
                let last = [(&fence, picture + 1)];
                let work = PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: if n == 15 { &last } else { &[] },
                };
                let start = std::time::Instant::now();
                // SAFETY: the draws and targets live, unchanged, until `reader` is gone.
                unsafe { metal.submit_passes_kept(&queue, &work, Some(&reader.0)) }.unwrap();
                spent += start.elapsed();
            }
            assert!(metal.wait(&fence, picture + 1, 5000));
            times[on as usize].push(spent.as_secs_f64() * 1e3);
        }
        for (what, mut times) in ["off", "on"].into_iter().zip(times) {
            times.sort_by(f64::total_cmp);
            println!(
                "{what}: {:.2} ms a picture, median of {}",
                times[times.len() / 2],
                times.len()
            );
        }
    }
}

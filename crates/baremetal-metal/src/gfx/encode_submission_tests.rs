//! Submissions whose passes the encode thread makes and encodes ([`super`]).

use super::super::encode_dispatches::tests::{dispatch, step};
use super::super::encode_draws::tests::{Reader, Switched, target, triangle};
use super::super::encode_passes::tests::{RED, nothing_is_let_go_or_used_again, onto, settle};
use super::super::{hold_encode_thread, on_encode_thread, wait_handed_off};
use super::*;
use crate::backend::{BarrierBefore, Dispatch};
use crate::gfx::render_target_tests::green_pipeline;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Submissions handed over, and those the comparison found different.
pub(super) static SENT: AtomicU64 = AtomicU64::new(0);
pub(super) static CHANGED: AtomicU64 = AtomicU64::new(0);

/// `BAREMETAL_ENCODE_SUBMISSION` as given, with what it needs, until dropped. By then something must
/// have been handed over if it was on.
pub(in crate::gfx) struct Whole {
    _switched: Switched,
    live: u8,
    sent: u64,
}

impl Whole {
    /// 1 off, 2 on, 3 verify.
    pub(in crate::gfx) fn at(live: u8) -> Self {
        own_barriers::set_barrier_after(Some(true));
        Self {
            _switched: Switched::to(&SUBMISSION, live),
            live,
            sent: SENT.load(Relaxed),
        }
    }
}

impl Drop for Whole {
    fn drop(&mut self) {
        own_barriers::set_barrier_after(None);
        let sent = SENT.load(Relaxed) > self.sent;
        assert!(std::thread::panicking() || sent == (self.live > 1));
    }
}

/// What a submission's `make` heard about its passes.
#[derive(Default)]
struct Told {
    times: u32,
    failure: Option<SubmitFailure>,
    _kept: Option<Arc<()>>,
}

/// Gives `run` the passes of `work` as the host hands them over.
///
/// # Safety
/// What `work` borrows must stay as it is until `told` has no clone.
unsafe fn with_later<R>(
    work: &PassSubmission<'_, Metal>,
    told: &Arc<Mutex<Told>>,
    run: impl FnOnce(LaterPasses<'_, Metal>) -> R,
) -> R {
    let (mut heaps, mut structures, mut fills) = (Vec::new(), Vec::new(), Vec::new());
    let of = |h: &Heaps<'_, Metal>| [h.resource, h.sampler].map(|h| h.map(std::ptr::from_ref));
    for pass in work.passes {
        match pass {
            Pass::Compute(dispatches) => heaps.extend(dispatches.iter().flat_map(|d| of(&d.heaps))),
            Pass::Render(rp) => heaps.extend(rp.draws.iter().flat_map(|d| of(&d.heaps))),
            Pass::Structures(prepared) => structures.push(*prepared),
            Pass::Blit(ops) => fills.extend(ops.iter().filter_map(|op| match op {
                BlitOp::Fill { dst, len, value } => Some(BlitOp::Fill {
                    dst: *dst,
                    len: *len,
                    value: *value,
                }),
                _ => None,
            })),
            _ => unreachable!("only the submitting thread encodes it"),
        }
    }
    // SAFETY: `work` borrows them.
    let heaps: Vec<_> = (heaps.into_iter().flatten())
        .map(|h| unsafe { &*h })
        .collect();
    // SAFETY: as the caller promises; the closure goes with its clone of `told`.
    let passes = unsafe {
        std::mem::transmute::<&[Pass<'_, Metal>], &'static [Pass<'static, Metal>]>(work.passes)
    };
    let (told, refuse) = (told.clone(), REFUSE_BLITS.take());
    SENT.fetch_add(1, Relaxed);
    run(LaterPasses {
        waits: work.waits,
        signals: work.signals,
        passes: passes.len(),
        heaps: &heaps,
        fills,
        structures: &structures,
        make: Box::new(move |encode| {
            REFUSE_BLITS.set(refuse);
            let failure = encode(passes);
            REFUSE_BLITS.set(0);
            let mut told = told.lock().unwrap();
            told.times += 1;
            told.failure = failure;
        }),
    })
}

/// While the switch is on, [`Metal::submit_passes`] goes this way in every test; the caller hears of
/// refused passes all the same. `None` if the submission cannot.
pub(in crate::gfx) fn submit(
    metal: &Metal,
    queue: &Queue,
    work: &PassSubmission<'_, Metal>,
) -> Option<Result<(), SubmitFailure>> {
    let alone = |pass: &Pass<'_, Metal>| {
        !matches!(
            pass,
            Pass::Compute(_) | Pass::Render(_) | Pass::Structures(_) | Pass::Blit(_)
        )
    };
    // As the host does it, nothing goes without passes. Fills refused twice are only told of there:
    // nothing holds the fences back any more.
    if work.passes.is_empty()
        || REFUSE_BLITS.get().count_ones() > 1
        || !metal.takes_passes_later(work.passes.len())
        || work.passes.iter().any(alone)
    {
        return None;
    }
    let told = Arc::default();
    // SAFETY: this waits until nobody has the closure.
    let sent = unsafe { with_later(work, &told, |later| metal.submit_passes_later(queue, later)) };
    wait_handed_off(|| Arc::strong_count(&told) == 1);
    assert_eq!(
        CHANGED.swap(0, Relaxed),
        0,
        "the encode thread made other calls"
    );
    let failure = told.lock().unwrap().failure.take();
    Some(sent.and(failure.map_or(Ok(()), Err)))
}

/// Both threads make the same calls for submissions of each kind, as `verify` checks it.
#[test]
fn a_submission_is_encoded_as_the_submitting_thread_does_it() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let _whole = Whole::at(3);
    let metal = Metal::new().unwrap().with_residency_sets(true);
    let queue = metal.create_queue().unwrap();
    let cb = queue.0.commandBuffer().unwrap();
    let (green, step) = (green_pipeline(&metal, false, None), step(&metal));
    let (buf, at) = metal.host_buffer(4096).unwrap();
    let (one, other) = (target(&metal), target(&metal));
    let twin = |format| {
        let desc = TextureDesc::d2(format, 8, 8);
        let render_target = true;
        metal.create_texture(&TextureDesc {
            render_target,
            ..desc
        })
    };
    let (depth, color) = (
        twin(Format::D32Float).unwrap(),
        twin(Format::R32Float).unwrap(),
    );
    let indirect = || Draw {
        indirect: Some((&buf, at.cast_const())),
        ..triangle(&green, &buf)
    };
    let two = [triangle(&green, &buf), indirect()];
    // Their tables are too long to go inline.
    let many: Vec<_> = (0..150).map(|_| indirect()).collect();
    let kinds = [
        BarrierBefore::None,
        BarrierBefore::Arguments,
        BarrierBefore::PlainBuffers,
        BarrierBefore::TitleBuffers,
        BarrierBefore::Plain,
        BarrierBefore::Title,
        BarrierBefore::Required,
    ];
    let dispatches: Vec<_> = (0..200)
        .map(|n| Dispatch {
            barrier_before: kinds[n / 10 % kinds.len()],
            indirect: (n % 3 == 0).then_some((&buf, at.wrapping_add(n * 12).cast_const())),
            ..dispatch(&metal, &step, (&buf, at), n as u64)
        })
        .collect();
    let idle = [Dispatch {
        groups: [0; 3],
        ..dispatch(&metal, &step, (&buf, at), 1)
    }];
    let part = |at: usize| (&buf, buf.base.wrapping_add(at));
    let copies = || {
        let (size, row) = ([8, 8, 1], 32);
        let copy = |stencil, to_texture| BlitOp::CopyDepthPlane {
            texture: &depth,
            color: &color,
            mip: 0,
            slice: 0,
            stencil,
            to_texture,
            size: [8, 8],
            row_pitch: row,
        };
        Pass::Blit(vec![
            BlitOp::Fill {
                dst: part(0),
                len: 256,
                value: 7,
            },
            BlitOp::Copy {
                src: part(0),
                dst: part(1024),
                len: 64,
            },
            BlitOp::CopyTexture {
                src: &one,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0; 3],
                size,
                dst: &other,
                dst_mip: 0,
                dst_slice: 0,
                dst_origin: [0; 3],
            },
            BlitOp::CopyBufferToTexture {
                src: part(2048),
                len: row * 8,
                row_pitch: row,
                slice_pitch: row * 8,
                size,
                dst: &one,
                dst_mip: 0,
                dst_slice: 0,
                dst_origin: [0; 3],
            },
            BlitOp::CopyTextureToBuffer {
                src: &one,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0; 3],
                size,
                dst: part(3072),
                len: row * 8,
                row_pitch: row,
                slice_pitch: row * 8,
            },
            copy(false, false),
            copy(false, true),
        ])
    };
    // Refused: a view of two layers beside a target of one.
    let mut layers = target(&metal);
    layers.target_layers = 2;
    let unlike = || {
        let mut pass = onto(&one, None, &two);
        pass.color.push(ColorTarget {
            texture: &layers,
            clear: None,
        });
        Pass::Render(pass)
    };
    let beside = |texture, draws| {
        Pass::Render(RenderPass {
            barrier_before: false,
            ..onto(texture, None, draws)
        })
    };
    let submissions = [
        vec![],
        vec![Pass::Render(onto(&one, RED, &two))],
        vec![Pass::Compute(&dispatches)],
        vec![Pass::Compute(&idle), Pass::Compute(&dispatches[..7])],
        vec![copies()],
        vec![
            beside(&one, &two),
            beside(&other, &many),
            Pass::Compute(&dispatches[..90]),
            copies(),
            Pass::Render(onto(&one, RED, &many)),
            Pass::Compute(&dispatches[90..]),
        ],
        vec![Pass::Compute(&dispatches[..9]), unlike(), copies()],
        vec![unlike(), Pass::Compute(&dispatches[..9])],
    ];
    // So that both start in buffers they stay in.
    for ring in [&metal.gate_ring, &metal.gate_table_ring] {
        let made = ring.borrow_mut().alloc(&metal.dev, 1, GATE_RING_ALIGN);
        made.unwrap();
    }
    let mut own = Own {
        ctx: EncodeContext::new(metal.gate_ring.borrow().options),
        plans: PlanScratch::default(),
    };
    let mut seen = Vec::new();
    let mut both = |passes: &[Pass<'_, Metal>], guests: Vec<guest::Pending>| {
        let work = PassSubmission {
            waits: &[],
            passes,
            signals: &[],
        };
        let (told, order, mut attached) =
            (Arc::default(), Order::new(&metal.dev, false), Vec::new());
        let take = |later: LaterPasses<'_, Metal>| {
            metal.take_submission(&cb, later, guests, Some(&order), &mut attached)
        };
        // SAFETY: `moved` goes before the passes do.
        let moved = unsafe { with_later(&work, &told, take) }.unwrap();
        let (expected, at) = metal
            .expect(&cb, &moved, &mut attached)
            .expect("its gates stay in one buffer");
        let (_, made, refused) = moved.noted_from(&cb, &mut own, at);
        let n = seen.len();
        assert_eq!(expected, made, "submission {n}");
        assert!(!seen.contains(&made), "submission {n} has another's notes");
        seen.push(made);
        let told = told.lock().unwrap();
        assert_eq!(told.times, 2);
        let named = told.failure.as_ref().map_or(0, |f| f.refused.len());
        assert_eq!(refused, named as u64, "submission {n}");
        refused
    };
    let refused: Vec<_> = submissions.iter().map(|s| both(s, Vec::new())).collect();
    assert_eq!(refused, [0, 0, 0, 0, 0, 0, 1, 1]);
    // Behind descriptor jobs, which go into the first encoder or one of their own.
    guest::tests::with_verify_job(&metal, |heap, job, _| {
        for passes in &submissions {
            assert!(metal.translate_guest(heap, job).is_empty());
            both(passes, metal.guest.pending.take());
        }
    });
    // For the jobs' handlers.
    cb.commit();
    cb.waitUntilCompleted();
}

/// `verify` sees a heap the submitting thread was not told of: nothing it names would be resident.
#[test]
fn a_heap_left_out_is_among_the_calls_that_differ() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let _whole = Whole::at(3);
    let metal = Metal::new().unwrap().with_residency_sets(true);
    let queue = metal.create_queue().unwrap();
    let cb = queue.0.commandBuffer().unwrap();
    let step = step(&metal);
    let (buf, at) = metal.host_buffer(256).unwrap();
    let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
    let dispatches = [Dispatch {
        heaps: Heaps {
            resource: Some(&heap),
            sampler: None,
        },
        ..dispatch(&metal, &step, (&buf, at), 1)
    }];
    let work = PassSubmission {
        waits: &[],
        passes: &[Pass::Compute(&dispatches)],
        signals: &[],
    };
    let order = Order::new(&metal.dev, false);
    let same = |named: bool| {
        let (told, mut attached) = (Arc::default(), Vec::new());
        let take = |mut later: LaterPasses<'_, Metal>| {
            if !named {
                later.heaps = &[];
            }
            metal.take_submission(&cb, later, Vec::new(), Some(&order), &mut attached)
        };
        // SAFETY: `moved` goes before the passes do.
        let moved = unsafe { with_later(&work, &told, take) }.unwrap();
        let (expected, at) = metal.expect(&cb, &moved, &mut attached).unwrap();
        let mut own = Own {
            ctx: EncodeContext::new(moved.ring),
            plans: PlanScratch::default(),
        };
        moved.noted_from(&cb, &mut own, at).1 == expected
    };
    assert!(same(true));
    assert!(!same(false));
}

/// Work handed over whole is not done as long as nobody has encoded it, either.
#[test]
fn nothing_is_let_go_or_used_again_before_the_passes_were_made() {
    // A buffer for each pass, which the encode thread's ring gives out again as soon as it may.
    on_encode_thread(|| {
        let shared = MTLResourceOptions::StorageModeShared;
        let mut ctx = EncodeContext::new(shared);
        ctx.gate_ring = BufferRing::new(shared, GATE_RING_ALIGN);
        let plans = PlanScratch::default();
        OWN.set(Some(Own { ctx, plans }));
    });
    own_barriers::set_barrier_after(Some(true));
    nothing_is_let_go_or_used_again(&SUBMISSION, |metal, queue, work, reader| {
        assert!(metal.takes_passes_later(work.passes.len()));
        let told = Arc::new(Mutex::new(Told {
            _kept: Some(reader.0.clone()),
            ..Told::default()
        }));
        // SAFETY: as the test keeps them for `reader`.
        unsafe { with_later(work, &told, |later| metal.submit_passes_later(queue, later)) }
    });
    own_barriers::set_barrier_after(None);
    on_encode_thread(|| OWN.set(None));
}

/// The encode thread stands still behind the hand-over: a pass it then cannot encode is told to
/// whoever made it, its value writes and all other passes are there before the fence.
#[test]
fn a_pass_refused_on_the_encode_thread_is_told_and_its_fills_land() {
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let metal = Metal::new().unwrap().with_residency_sets(true);
    let green = green_pipeline(&metal, false, None);
    let queue = metal.create_queue().unwrap();
    let fence = metal.create_fence(0).unwrap();
    let (buf, at) = metal.host_buffer(4096).unwrap();
    let target = target(&metal);
    let draws = [triangle(&green, &buf)];
    for live in [2, 3] {
        let _whole = Whole::at(live);
        let fill = |from: usize, value| {
            Pass::Blit(vec![BlitOp::Fill {
                dst: (&buf, at.wrapping_add(from).cast_const()),
                len: 1024,
                value,
            }])
        };
        let passes = [
            fill(0, live),
            Pass::Render(onto(&target, RED, &draws)),
            fill(1024, live + 1),
        ];
        let value = u64::from(live);
        let work = PassSubmission {
            waits: &[],
            passes: &passes,
            signals: &[(&fence, value)],
        };
        let reader = Reader::default();
        let told = Arc::new(Mutex::new(Told {
            _kept: Some(reader.0.clone()),
            ..Told::default()
        }));
        let held = hold_encode_thread();
        REFUSE_BLITS.set(0b1); // The first pass; not the fills of it that are encoded again.
        // SAFETY: what the passes borrow stays until `reader` is alone.
        let sent = unsafe { with_later(&work, &told, |l| metal.submit_passes_later(&queue, l)) };
        assert!(sent.is_ok(), "nobody can know yet");
        // This thread makes them too with verify, which a run that has it does not leave.
        let made = u32::from(mode() == Mode::Verify);
        assert_eq!(told.lock().unwrap().times, made);
        drop(held);
        assert!(metal.wait(&fence, value, 5000));
        wait_handed_off(|| Arc::strong_count(&told) == 1);
        let failure = told.lock().unwrap().failure.take().unwrap();
        assert!(failure.committed);
        assert_eq!(failure.refused, [0]);
        // SAFETY: shared bytes the GPU is done with.
        let bytes = unsafe { std::slice::from_raw_parts(at, 2048) };
        assert_eq!(bytes[..1024], [live; 1024]);
        assert_eq!(bytes[1024..], [live + 1; 1024]);
        let mut pixels = [0; 8 * 8 * 4];
        metal.read_texture(&target, 0, 0, &mut pixels, 8 * 4, 0);
        assert_eq!(pixels[..4], [0, 255, 0, 255]);
    }
    settle();
}

/// After a stop nobody makes the passes: the CPU pays what they owe, and lets go of them at once.
#[test]
fn a_submission_after_a_stop_is_paid_and_let_go_of_unmade() {
    struct Closed;
    impl Drop for Closed {
        fn drop(&mut self) {
            *RESIDENCY.0.write().unwrap_or_else(|e| e.into_inner()) = true;
        }
    }
    let _flight = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
    let metal = Metal::new().unwrap().with_residency_sets(true);
    let queue = metal.create_queue().unwrap();
    let fence = metal.create_fence(0).unwrap();
    let (buf, at) = metal.host_buffer(4096).unwrap();
    let _whole = Whole::at(2);
    let passes = [Pass::Blit(vec![BlitOp::Fill {
        dst: (&buf, at.cast_const()),
        len: 1024,
        value: 7,
    }])];
    let work = PassSubmission {
        waits: &[],
        passes: &passes,
        signals: &[(&fence, 1)],
    };
    assert!(metal.takes_passes_later(1));
    let closed = Closed;
    *RESIDENCY.0.write().unwrap() = false;
    let told = Arc::default();
    // SAFETY: nobody has them after the call, as checked below.
    unsafe {
        with_later(&work, &told, |later| {
            metal.submit_passes_later(&queue, later)
        })
    }
    .unwrap();
    drop(closed);
    assert_eq!(Arc::strong_count(&told), 1, "somebody still has the passes");
    // This thread makes them with verify, as above; nobody else does.
    let made = u32::from(mode() == Mode::Verify);
    assert_eq!(told.lock().unwrap().times, made);
    assert_eq!(metal.completed(&fence), 1);
    // SAFETY: shared bytes the GPU never saw.
    assert_eq!(unsafe { std::slice::from_raw_parts(at, 1024) }, [7; 1024]);
}

/// Descriptor jobs land and tell what they found, in an encoder of their own and in a pass's.
#[test]
fn descriptor_jobs_run_before_the_passes_they_came_with() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
    let metal = metal.with_residency_sets(true);
    let queue = metal.create_queue().unwrap();
    let step = step(&metal);
    let (buf, at) = metal.host_buffer(4096).unwrap();
    let count = [dispatch(&metal, &step, (&buf, at), 1)];
    let fill = BlitOp::Fill {
        dst: (&buf, at.cast_const()),
        len: 4096,
        value: 0,
    };
    guest::tests::with_verify_job(&metal, |heap, job, _| {
        for passes in [[Pass::Blit(vec![fill])], [Pass::Compute(&count)]] {
            for live in [1, 2, 3] {
                let _whole = Whole::at(live);
                assert!(metal.translate_guest(heap, job).is_empty());
                let work = PassSubmission {
                    waits: &[],
                    passes: &passes,
                    signals: &[],
                };
                metal.submit_passes(&queue, &work).unwrap();
                settle();
                let feedback = metal.take_guest_feedback(heap);
                assert_eq!((feedback.matched, feedback.gpu_differs), (0, 1), "{live}");
            }
        }
    });
}

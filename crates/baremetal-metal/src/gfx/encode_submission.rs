//! `BAREMETAL_ENCODE_SUBMISSION`: a submission's passes go to the encode thread whole, as one call of
//! the recording ([`super`]). There they are made from what the host kept for them
//! ([`LaterPasses::make`]) and encoded.
//!
//! What stays with the submitting thread is all that others can see before the passes are encoded:
//! - the serial, the flight and what the command buffer owes ([`Owed`]), so what this work uses is
//!   kept for passes nobody has made yet;
//! - its place among the queue's command buffers, the queue's order event and the title's fences;
//! - the heaps' residency sets;
//! - what descriptor jobs and structure builds do once the command buffer has run.
//!
//! The encode thread has gate rings of its own, so no place in one is given out before.

use super::super::parallel_submit::{WorkerShared, encode_each, encode_pass_worker};
use super::super::*;
use super::encode_draws::{Live, Mode, compare};
use super::{Calls, CommandBuffer, Encoder, Player, noted, recorder_of};
use crate::encode_parallel::EncodeContext;
use baremetal_core::switches;
use compute_hazards::PlanScratch;
use std::sync::{Arc, Mutex};

pub(super) static SUBMISSION: Live = Live::of(switches::ENCODE_SUBMISSION);

/// Off in a run with `BAREMETAL_EXACT_FENCES`: the encode thread does not know its fences.
pub(super) fn mode() -> Mode {
    static FENCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FENCED.get_or_init(exact_fences::at_launch) {
        return Mode::Off;
    }
    SUBMISSION.mode()
}

pub fn set_encode_submission(on: Option<bool>) {
    SUBMISSION.set(on);
}

/// How many gates a ring's buffers hold at least, as in [`EncodeContext::new`].
const SLAB: usize = 256 * 1024;

/// What the encoding thread keeps from one submission to the next.
struct Own {
    ctx: EncodeContext,
    plans: PlanScratch,
}
thread_local! { static OWN: RefCell<Option<Own>> = const { RefCell::new(None) }; }

/// Where a ring gives out its next place.
type Place = Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>;

/// The calls the submitting thread would have made, and where its two rings stood before them.
/// `None` if one of them went on to another buffer.
type Expected = Option<(Vec<u64>, [Place; 2])>;

/// A submission's passes on their way to the encode thread.
struct Moved {
    make: MakePasses<Metal>,
    passes: usize,
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    gate: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    gates: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    default_depth: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    ring: MTLResourceOptions,
    /// The command buffer's fence; none in one of an unordered queue.
    fence: Option<MtlFence>,
    set_on_queue: bool,
    dedup: bool,
    early: check_early::Mode,
    /// [`Metal::barrier_after`], if barriers of ours are asked for.
    after: Option<Vec<usize>>,
    guests: Option<(guest::Kernels, Arc<Mutex<Vec<guest::Pending>>>)>,
    decoder: Option<structures::Decoder>,
    /// The places in the rings are free once the work made before this is done.
    mark: u64,
}

/// Encodes `passes` into `cb` behind the descriptor jobs `guest`; those that were refused.
fn encode_all(
    cb: &CommandBuffer,
    order: Ordering<'_>,
    passes: &[Pass<'_, Metal>],
    guest: Option<GuestCalls<'_>>,
    mut encode: impl FnMut(&Pass<'_, Metal>, Option<GuestCalls<'_>>) -> Result<(), String>,
) -> Option<SubmitFailure> {
    let mut guest = guest;
    let mut lost = None;
    if !takes_guests(passes)
        && let Some(calls) = guest.take()
    {
        let alone = cb
            .computeCommandEncoder()
            .ok_or("no guest descriptor encoder".to_string());
        let ended = alone.map(Encoding).and_then(|e| {
            calls(&e)?;
            guest::end_guests(e, order)
        });
        lost = ended.err();
    }
    let (refused, error, fills) = encode_each(order, passes.iter().enumerate(), |_, pass| {
        encode(pass, guest.take())
    });
    // As in `submit_work`: in the GPU's order, before the fences.
    if !fills.is_empty()
        && let Err(e) = encode(&Pass::Blit(fills), None)
    {
        tracing::error!("the value writes of passes {refused:?} are lost too: {e}");
    }
    let error = lost.or(error)?;
    Some(SubmitFailure {
        committed: true,
        refused,
        error,
    })
}

impl Moved {
    fn order(&self) -> Option<Order<'_>> {
        self.fence.as_ref().map(|fence| Order {
            dev: &self.dev,
            single: Some((fence.clone(), Cell::new(false))),
            fence_pool: None,
            pool_cursor: Cell::default(),
            prev_wave: RefCell::default(),
            curr_wave: RefCell::default(),
            exact: None,
        })
    }

    /// Makes the passes and has `encode` encode them, with the descriptor jobs' calls for the first.
    fn encode_with(
        &self,
        cb: &CommandBuffer,
        order: Ordering<'_>,
        mut encode: impl FnMut(&Pass<'_, Metal>, Option<GuestCalls<'_>>) -> Result<(), String>,
    ) {
        (self.make)(&mut |passes| {
            let mut calls = |e: &ProtocolObject<dyn MTLComputeCommandEncoder>| {
                if let Some((kernels, jobs)) = &self.guests {
                    guest::guest_calls(kernels, e, &jobs.lock().unwrap_or_else(|e| e.into_inner()));
                }
                Ok(())
            };
            let guest: Option<GuestCalls<'_>> = match self.guests {
                Some(_) => Some(&mut calls),
                None => None,
            };
            encode_all(cb, order, passes, guest, &mut encode)
        });
    }

    /// Encodes the submission; how many passes were refused.
    fn encode(&self, cb: &CommandBuffer, Own { ctx, plans }: &mut Own) -> u64 {
        let concurrent = concurrent_compute();
        let shared = WorkerShared {
            dev: &self.dev,
            gate_pso: self.gate.as_deref(),
            gates_pso: self.gates.as_deref(),
            default_depth: &self.default_depth,
            set_on_queue: self.set_on_queue,
            fence_on_barrier: false,
            narrow_mode: narrow_barriers_mode(),
            batch_gates: compute_batch_gates(),
            concurrent,
            dedup: self.dedup,
            early: self.early,
            log_targetless: true,
        };
        let order = self.order();
        let order = order.as_ref();
        let mut refused = 0;
        self.encode_with(cb, order, |pass, guest| {
            let encoded = match pass {
                Pass::Structures(p) => {
                    let made =
                        structures::structure_calls(cb, *p, order, self.decoder.as_ref(), None);
                    if made.is_err() {
                        structures::lose_structures(*p);
                    }
                    made
                }
                pass => {
                    let planned = match pass {
                        Pass::Compute(dispatches) => Some(compute_hazards::plan_listed(
                            dispatches,
                            self.after.as_deref(),
                            shared.batch_gates || concurrent,
                            plans,
                        )),
                        _ => None,
                    };
                    encode_pass_worker(&shared, ctx, cb, pass, planned.as_ref(), guest, order)
                }
            };
            refused += u64::from(encoded.is_err());
            encoded
        });
        refused
    }

    /// Encodes the submission on the thread that has `player`.
    fn play(self, player: &mut Player<'_>, expected: Option<Expected>) {
        let _time = Timer::counted(Metric::FrozenMs, Metric::Frozen);
        let mut own = OWN.take().unwrap_or_else(|| Own {
            ctx: EncodeContext::new(self.ring),
            plans: PlanScratch::default(),
        });
        player.refused += match expected {
            None => self.encode(player.cb, &mut own),
            Some(expected) => self.compared(player, &mut own, expected),
        };
        own.ctx.retire_rings(self.mark);
        OWN.set(Some(own));
    }

    /// [`Self::encode`], and whether it made the calls that were `expected`.
    fn compared(&self, player: &mut Player<'_>, own: &mut Own, expected: Expected) -> u64 {
        let Some((notes, at)) = expected else {
            return self.encode(player.cb, own);
        };
        let (calls, made, refused) = self.noted_from(player.cb, own, at);
        calls.play(player);
        #[cfg(test)]
        tests::CHANGED.fetch_add(
            u64::from(notes != made),
            std::sync::atomic::Ordering::Relaxed,
        );
        let to = [Metric::FrozenChecked, Metric::FrozenChanged];
        compare(&notes, &made, self.passes, "passes in one submission", to);
        refused
    }

    /// The calls of [`Self::encode`] with its gates `at` these places of the other thread's rings, so
    /// that they are the same; what each was made with, and how many passes were refused.
    fn noted_from(
        &self,
        cb: &CommandBuffer,
        own: &mut Own,
        at: [Place; 2],
    ) -> (Calls, Vec<u64>, u64) {
        let options = [self.ring, MTLResourceOptions::StorageModeShared];
        let mut rings: [_; 2] =
            std::array::from_fn(|i| BufferRing::at(at[i].clone(), options[i], SLAB));
        let mut swap = |own: &mut Own| {
            std::mem::swap(&mut own.ctx.gate_ring, &mut rings[0]);
            std::mem::swap(&mut own.ctx.gate_table_ring, &mut rings[1]);
        };
        swap(own);
        let mut refused = 0;
        let (calls, notes) = noted(cb, |cb| refused = self.encode(cb, own));
        swap(own);
        for (ring, at) in rings.into_iter().zip(&at) {
            // It made a buffer the other thread did not need: the notes differ, and the GPU has yet
            // to use it.
            if !ring.stands_in(at) {
                std::mem::forget(ring);
            }
        }
        (calls, notes, refused)
    }
}

impl Metal {
    /// Whether the next submission, of `passes` passes, can go to the encode thread whole: not what
    /// is asked about a pass where it is encoded, nor one that is cut into command buffers.
    pub(in crate::gfx) fn can_hand_over(&self, passes: usize) -> bool {
        if mode() == Mode::Off {
            return false;
        }
        let per = self.passes_per_buffer(passes);
        let can = super::mode() != super::Mode::Off
            && self.residency_sets
            && !fence_on_barrier()
            && !self.trace_fails
            && self.pass_timing.is_none()
            && self.gate_stats.is_none()
            && indirect_trace().is_none()
            && check_early::mode() != check_early::Mode::Verify
            && !compute_barriers::reads_dispatch_ranges(self)
            && (per == 0 || passes <= per);
        frame_time::count(Metric::FrozenNot, u64::from(!can));
        can
    }

    /// `later` and `guests` for the encode thread, with what `cb` needs of them before it encodes.
    fn take_submission(
        &self,
        cb: &CommandBuffer,
        later: LaterPasses<'_, Metal>,
        guests: Vec<guest::Pending>,
        order: Ordering<'_>,
        attached: &mut Vec<*const Heap>,
    ) -> Result<Moved, String> {
        let fence = match order {
            Some(o) => Some(
                o.single
                    .as_ref()
                    .ok_or("no fence for the encoders")?
                    .0
                    .clone(),
            ),
            None => None,
        };
        let guests = if guests.is_empty() {
            None
        } else {
            let kernels = self.guest.kernels(self)?.clone();
            Some((kernels, guest::land_guests(cb, guests)))
        };
        for heap in later.heaps {
            self.use_heap_cb(heap, attached, |set| cb.useResidencySet(set));
        }
        // On an unordered queue they are refused, and count as lost once they are let go.
        if order.is_some() {
            for prepared in later.structures {
                structures::land_structures(cb, *prepared);
            }
        }
        let decoder = (!later.structures.is_empty()).then(|| self.decoder().as_deref().cloned());
        Ok(Moved {
            make: later.make,
            passes: later.passes,
            dev: self.dev.clone(),
            gate: self.gate_pipeline().ok().map(Message::retain),
            gates: self
                .gate_kernel(&self.gates, "gates")
                .ok()
                .map(Message::retain),
            default_depth: self.default_depth.clone(),
            ring: self.gate_ring.borrow().options,
            fence,
            set_on_queue: order.is_some(),
            dedup: encode_dedup(),
            early: check_early::mode(),
            after: compute_buffer_barriers(concurrent_compute())
                .then(|| self.barrier_after.borrow().clone()),
            guests,
            decoder: decoder.flatten(),
            mark: work_mark(),
        })
    }

    /// Has the encode thread make `later`'s passes and encode them into `cb`, behind `guests`.
    ///
    /// # Safety
    /// [`GraphicsBackend::submit_passes_later`]'s.
    pub(in crate::gfx) unsafe fn hand_over_submission(
        &self,
        cb: &CommandBuffer,
        later: LaterPasses<'_, Metal>,
        guests: Vec<guest::Pending>,
        order: Ordering<'_>,
    ) -> Result<(), String> {
        let mut attached = Vec::new();
        let moved = self.take_submission(cb, later, guests, order, &mut attached)?;
        let expected = (mode() == Mode::Verify).then(|| self.expect(cb, &moved, &mut attached));
        let play = move |player: &mut Player<'_>| moved.play(player, expected);
        match recorder_of(cb) {
            Some(recorder) => recorder.push(play),
            // The recording was turned off since it was asked.
            None => play(&mut Player {
                cb,
                on: Encoder::None,
                bytes: &[],
                refused: 0,
                freed: None,
            }),
        }
        Ok(())
    }

    /// What this thread would encode for `moved`, as without the switch.
    fn expect(
        &self,
        cb: &CommandBuffer,
        moved: &Moved,
        attached: &mut Vec<*const Heap>,
    ) -> Expected {
        let rings = [&self.gate_ring, &self.gate_table_ring];
        let at = rings.map(|ring| ring.borrow().active.clone());
        let order = moved.order();
        let order = order.as_ref();
        let (_, notes) = noted(cb, |cb: &CommandBuffer| {
            moved.encode_with(cb, order, |pass, guest| match pass {
                Pass::Compute(dispatches) => self.encode_compute(
                    cb,
                    dispatches,
                    None,
                    moved.set_on_queue,
                    order,
                    attached,
                    guest,
                ),
                Pass::Render(rp) => {
                    self.encode_render(cb, rp, None, moved.set_on_queue, order, attached)
                }
                Pass::Blit(ops) => self.encode_blit(cb, ops, order),
                Pass::Structures(p) => {
                    structures::structure_calls(cb, *p, order, moved.decoder.as_ref(), None)
                }
                _ => Err("only its own thread encodes this pass".into()),
            })
        });
        let stand = rings
            .iter()
            .zip(&at)
            .all(|(ring, at)| ring.borrow().stands_in(at));
        stand.then_some((notes, at))
    }
}

#[cfg(test)]
#[path = "encode_submission_tests.rs"]
pub(in crate::gfx) mod tests;

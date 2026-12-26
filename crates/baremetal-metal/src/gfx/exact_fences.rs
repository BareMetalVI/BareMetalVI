//! Passes that wait only for the passes whose memory they share (`BAREMETAL_EXACT_FENCES`). The
//! host says which passes of a submission each one waits for
//! (`GraphicsBackend::order_passes`); in every other submission one fence goes through all
//! encoders. The encoders of one pass still follow each other, as [`Order`]'s waves.
//!
//! A pass that encodes nothing raises no fence. What is to wait for it then waits for what the
//! pass itself would have waited for, so that nothing waits for a fence that nobody raises.

use super::*;

/// The passes that each pass of a submission waits for, by their places in it.
pub(crate) type Waits = Vec<Vec<usize>>;

pub(super) struct Exact {
    waits: Waits,
    /// The fences that say it has ended: of the work before the first pass, then of each pass.
    ends: RefCell<Vec<Vec<MtlFence>>>,
}

/// Whether the run was started with the switch.
pub(super) fn at_launch() -> bool {
    matches!(
        baremetal_core::switches::EXACT_FENCES.value().as_str(),
        "1" | "verify"
    )
}

/// Whether Metal is to track the title's memory and the checked records. The host orders all work
/// on them in a queue that has the pool's residency set. And as that memory is a few buffers, by
/// Metal's own order each pass that reads any of it would wait for every copy into any of it. So
/// Metal does not where the run was started with the switch.
pub(crate) fn tracking(pool_set: bool) -> MTLResourceOptions {
    if pool_set && at_launch() {
        MTLResourceOptions::HazardTrackingModeUntracked
    } else {
        MTLResourceOptions::empty()
    }
}

impl Order<'_> {
    pub(super) fn exact(mut self, waits: Option<Waits>) -> Self {
        self.exact = waits.map(|waits| Exact {
            waits,
            ends: RefCell::default(),
        });
        self
    }

    /// Pass `n` comes next.
    pub(super) fn start_pass(&self, n: usize) {
        let Some(exact) = &self.exact else { return };
        let mut ends = exact.ends.borrow_mut();
        let mut prev = self.prev_wave.borrow_mut();
        if n == 0 {
            ends.push(prev.clone());
        }
        prev.clear();
        match &exact.waits[n][..] {
            [] => prev.extend_from_slice(&ends[0]),
            waits => prev.extend(
                waits
                    .iter()
                    .flat_map(|&pass| ends[pass + 1].iter().cloned()),
            ),
        }
    }

    /// The pass is encoded. `first`: and with it the work before the first pass.
    pub(super) fn end_pass(&self, first: bool) {
        let Some(exact) = &self.exact else { return };
        let mut end = self.curr_wave.take();
        if end.is_empty() {
            end = self.prev_wave.borrow().clone();
        }
        let mut ends = exact.ends.borrow_mut();
        if first {
            ends[0].clone_from(&end);
        }
        ends.push(end);
    }

    /// What comes next waits for all that is encoded.
    pub(super) fn after_all(&self) {
        if let Some(exact) = &self.exact {
            self.prev_wave.replace(exact.ends.borrow().concat());
        }
    }

    /// The next command buffer starts once this one has ended.
    pub(super) fn forget_ends(&self) {
        if let Some(exact) = &self.exact {
            exact.ends.borrow_mut().iter_mut().for_each(Vec::clear);
        }
    }
}

impl Metal {
    /// Encodes the fills of refused passes again, after all passes so far.
    pub(super) fn encode_refused_fills(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        fills: &[BlitOp<'_, Metal>],
        order: Ordering<'_>,
    ) -> Result<(), String> {
        if let Some(order) = order {
            order.after_all();
        }
        self.encode_blit(cb, fills, order)
    }
}

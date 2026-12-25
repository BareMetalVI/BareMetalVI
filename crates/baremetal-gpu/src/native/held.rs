//! Submissions whose draws the backend still reads after `execute` has returned
//! (`GraphicsBackend::submit_passes_kept`, which `BAREMETAL_ENCODE_DRAWS` makes use of).
//!
//! A [`Draw`] owns its argument blocks and lists of buffers. It borrows pipelines and descriptor
//! heaps from the title's lists, and translated heaps and buffers from the [`PrepArena`]. All of
//! that is kept here, unused and unchanged, until every clone of `reader` is gone; `execute` looks
//! at its start and never waits. It is taken back on the thread that handed it over, so the `Rc`s
//! in it stay on one thread.

use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::sync::Arc;

use baremetal_backend::resources::{Draw, GraphicsBackend, Pass};

use super::NativeList;
use super::arena::{PrepArena, SubmitArena};

/// A `Vec<Draw>` in parts, without the lifetime of what it borrows.
struct Draws {
    at: *mut (),
    len: usize,
    capacity: usize,
}

impl Draws {
    fn take<B: GraphicsBackend>(draws: &mut Vec<Draw<'_, B>>) -> Self {
        let mut draws = ManuallyDrop::new(std::mem::take(draws));
        let at = draws.as_mut_ptr().cast();
        Self {
            at,
            len: draws.len(),
            capacity: draws.capacity(),
        }
    }

    /// # Safety
    /// They were a `Vec<Draw<B>>`, nobody reads it, and what it borrows still lives.
    unsafe fn back<'a, B: GraphicsBackend>(self) -> Vec<Draw<'a, B>> {
        // SAFETY: the parts `take` left, given back once.
        unsafe { Vec::from_raw_parts(self.at.cast(), self.len, self.capacity) }
    }
}

/// One submission. Made before the backend gets `reader`, so that a panic waits too.
pub(super) struct Held<B: GraphicsBackend> {
    pub(super) reader: Arc<()>,
    draws: Vec<Draws>,
    lists: Vec<Rc<NativeList<B>>>,
    prep: PrepArena<B>,
}

impl<B: GraphicsBackend> Default for Held<B> {
    fn default() -> Self {
        Self {
            reader: Arc::new(()),
            draws: Vec::new(),
            lists: Vec::new(),
            prep: PrepArena::default(),
        }
    }
}

impl<B: GraphicsBackend> Held<B> {
    fn read(&mut self) -> bool {
        Arc::get_mut(&mut self.reader).is_none()
    }

    /// With the draws of `passes`, which are taken out, and `lists`; none if nobody reads them.
    pub(super) fn take(
        mut self,
        passes: &mut [Pass<'_, B>],
        lists: &[Rc<NativeList<B>>],
    ) -> Option<Self> {
        if !self.read() {
            return None;
        }
        self.lists = lists.to_vec();
        for pass in passes {
            if let Pass::Render(render) = pass {
                self.draws.push(Draws::take(&mut render.draws));
            }
        }
        Some(self)
    }
}

impl<B: GraphicsBackend> Drop for Held<B> {
    /// The one place that waits, for a panic or the end of the host: what is read must not go.
    fn drop(&mut self) {
        while self.read() {
            std::thread::yield_now();
        }
        for draws in self.draws.drain(..) {
            // SAFETY: nobody reads them, and `lists` and `prep` are dropped after this.
            drop(unsafe { draws.back::<B>() });
        }
    }
}

pub(super) struct HeldSubmissions<B: GraphicsBackend> {
    held: VecDeque<Held<B>>,
    /// Emptied arenas, for the next to be held.
    spare: Vec<PrepArena<B>>,
}

impl<B: GraphicsBackend> Default for HeldSubmissions<B> {
    fn default() -> Self {
        Self {
            held: VecDeque::new(),
            spare: Vec::new(),
        }
    }
}

impl<B: GraphicsBackend> HeldSubmissions<B> {
    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.held.len()
    }

    /// Keeps `held` with `prep`, which is replaced by an empty one.
    pub(super) fn keep(&mut self, mut held: Held<B>, prep: &mut PrepArena<B>) {
        held.prep = std::mem::replace(prep, self.spare.pop().unwrap_or_default());
        self.held.push_back(held);
    }

    /// Takes back what nobody reads any more, oldest first.
    pub(super) fn let_go(&mut self, arena: &mut SubmitArena<B>) {
        if self.held.is_empty() {
            return;
        }
        #[cfg(target_os = "macos")]
        use baremetal_metal::frame_time::{Metric, Timer};
        let mut lists = Vec::new();
        #[cfg(target_os = "macos")]
        let back = Timer::new(Metric::EncodeDrawsBack);
        while self.held.front_mut().is_some_and(|held| !held.read()) {
            let mut held = self.held.pop_front().expect("looked at above");
            for draws in held.draws.drain(..) {
                // SAFETY: nobody reads them, and `held` still has what they borrow.
                arena.pass.recycle_draws::<B>(unsafe { draws.back() });
            }
            held.prep.clear(&mut arena.pass);
            lists.append(&mut held.lists);
            self.spare.push(std::mem::take(&mut held.prep));
        }
        // Timed apart: without the switch `execute`'s caller drops them, untimed.
        #[cfg(target_os = "macos")]
        drop(back);
        #[cfg(target_os = "macos")]
        let _time = Timer::new(Metric::EncodeDrawsLists);
        drop(lists);
    }
}

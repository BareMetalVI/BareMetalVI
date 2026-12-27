//! Submissions whose draws and dispatches the backend still reads after `execute` has returned
//! (`GraphicsBackend::submit_passes_kept`, which `BAREMETAL_ENCODE_DRAWS`, `BAREMETAL_ENCODE_DISPATCHES`
//! and `BAREMETAL_ENCODE_PASSES` make use of).
//!
//! A `Draw` or `Dispatch` owns nothing: pipelines and descriptor heaps it borrows from the title's
//! lists (a pass its targets too), the rest from the [`PrepArena`], in which they themselves lie too. Both are kept here, unused
//! and unchanged, until every clone of `reader` is gone; `execute` looks at its start and never waits.
//! They are taken back on the thread that handed them over, so the `Rc`s in them stay on one thread.

use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;

use baremetal_backend::resources::GraphicsBackend;

use super::NativeList;
use super::arena::PrepArena;
use super::frozen::{Away, Parts};

/// One submission. Made before the backend gets `reader`, so that a panic waits too.
pub(super) struct Held<B: GraphicsBackend> {
    pub(super) reader: Arc<()>,
    lists: Vec<Rc<NativeList<B>>>,
    prep: PrepArena<B>,
}

impl<B: GraphicsBackend> Default for Held<B> {
    fn default() -> Self {
        Self {
            reader: Arc::new(()),
            lists: Vec::new(),
            prep: PrepArena::default(),
        }
    }
}

impl<B: GraphicsBackend> Held<B> {
    fn read(&mut self) -> bool {
        Arc::get_mut(&mut self.reader).is_none()
    }

    /// With `lists`; none if nobody reads the submission's draws and dispatches.
    pub(super) fn with(mut self, lists: &[Rc<NativeList<B>>]) -> Option<Self> {
        if !self.read() {
            return None;
        }
        self.lists = lists.to_vec();
        Some(self)
    }
}

impl<B: GraphicsBackend> Drop for Held<B> {
    /// The one place that waits, for a panic or the end of the host: what is read must not go.
    fn drop(&mut self) {
        while self.read() {
            std::thread::yield_now();
        }
    }
}

pub(super) struct HeldSubmissions<B: GraphicsBackend> {
    held: VecDeque<Held<B>>,
    /// Those whose passes the encode thread makes ([`super::frozen`]).
    pub(super) away: VecDeque<Away<B>>,
    /// Emptied arenas, for the next to be held.
    spare: Vec<PrepArena<B>>,
}

impl<B: GraphicsBackend> Default for HeldSubmissions<B> {
    fn default() -> Self {
        Self {
            held: VecDeque::new(),
            away: VecDeque::new(),
            spare: Vec::new(),
        }
    }
}

impl<B: GraphicsBackend> HeldSubmissions<B> {
    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.held.len() + self.away.len()
    }

    /// An empty arena.
    pub(super) fn spare(&mut self) -> PrepArena<B> {
        self.spare.pop().unwrap_or_default()
    }

    /// Keeps `held` with `prep`, which is replaced by an empty one.
    pub(super) fn keep(&mut self, mut held: Held<B>, prep: &mut PrepArena<B>) {
        held.prep = std::mem::replace(prep, self.spare());
        self.held.push_back(held);
    }

    /// Empties the arena of a submission that came back.
    pub(super) fn empty(&mut self, parts: Parts<'_, B>) {
        let Parts { cmds, mut prep, .. } = parts;
        prep.cmds.put_from(cmds);
        prep.clear();
        self.spare.push(prep);
    }

    /// Takes back what nobody reads any more, oldest first.
    pub(super) fn let_go(&mut self) {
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
            held.prep.clear();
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

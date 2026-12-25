//! `BAREMETAL_COVERED_UNDER_WAY`: a covered copy stays while work the GPU has not finished names it.
//!
//! The GPU reads a table's entries when the work runs, a frame or more after its submission was
//! handed to its queue. [`Title::give_up_covered`] nulls the entries of a covered copy at once and
//! asks only the submission being made, so a copy the frame before still draws with is missing from
//! that one picture. The title places the texture again in its next frame and gets it back.
//!
//! `1` keeps the names of every submission until the backend reports its and the next one's work
//! done, and gives up no copy among them. `verify` gives them up as without the switch and logs one
//! `covered textures lost` line a present: the programs that had yet to read a texture given up,
//! and those whose tables named one already gone when their submission was made.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use baremetal_backend::resources::PresentBackend;
use baremetal_core::fast_hash::{HashMap, HashSet};
use baremetal_metal::frame_time::{Metric, count};
use baremetal_metal::metal::Metal;

use super::super::glue::{Lists, presents};
use super::super::host::DescriptorBackend;
use super::Title;
use super::names::Mode;

/// By placed texture, the programs that take it from a table.
pub(in crate::native) type Readers = HashMap<usize, BTreeSet<String>>;

/// What a submission names, and the backend's mark behind its work.
struct Submission {
    mark: u64,
    present: u64,
    names: HashSet<usize>,
    readers: Readers,
}

pub(super) struct UnderWay {
    pub(super) mode: Mode,
    /// Oldest first.
    submissions: VecDeque<Submission>,
    /// Of the submission being made.
    names: HashSet<usize>,
    readers: Readers,
    /// To verify: textures lost by program since the last line, and the present they belong to.
    present: u64,
    yet_to_read: BTreeMap<String, u32>,
    already_gone: BTreeMap<String, u32>,
}

impl Default for UnderWay {
    fn default() -> Self {
        Self {
            mode: Mode::of(&baremetal_core::switches::COVERED_UNDER_WAY.value()),
            submissions: VecDeque::new(),
            names: HashSet::default(),
            readers: Readers::default(),
            present: 0,
            yet_to_read: BTreeMap::new(),
            already_gone: BTreeMap::new(),
        }
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// The submission being made is with its queue; `mark`: the backend's, behind its work.
    pub(super) fn names_under_way(&mut self, mark: Option<u64>) {
        let under_way = &mut self.budget.frame_names.under_way;
        let (names, readers) = (std::mem::take(&mut under_way.names), std::mem::take(&mut under_way.readers));
        if let Some(mark) = mark && !names.is_empty() {
            under_way.submissions.push_back(Submission { mark, present: presents(), names, readers });
        }
    }

    /// Forgets the names of submissions that are `done`: only behind the next one's mark, since work
    /// held back for another queue gets its command buffers after its own submission's mark.
    pub(super) fn forget_done(&mut self, done: impl Fn(&Self, u64) -> bool) {
        while self.budget.frame_names.under_way.submissions.get(1).is_some_and(|s| done(self, s.mark)) {
            self.budget.frame_names.under_way.submissions.pop_front();
        }
    }

    /// Whether covered copy `key`, about to be given up, has to stay for work under way.
    pub(super) fn stays_for_work(&mut self, key: usize) -> bool {
        let under_way = &mut self.budget.frame_names.under_way;
        let mut by = under_way.submissions.iter().filter(|s| s.names.contains(&key)).peekable();
        if by.peek().is_none() {
            return false;
        }
        count(Metric::CoveredUnderWay, 1);
        if under_way.mode == Mode::On {
            return true;
        }
        let programs: BTreeSet<_> = by.flat_map(|s| {
            s.readers.get(&key).into_iter().flatten().map(|p| format!("{} {p}", s.present))
        }).collect();
        for program in programs {
            *under_way.yet_to_read.entry(program).or_default() += 1;
        }
        false
    }
}

impl Title<Metal> {
    /// `names`: all that the tables of `lists` and of the held work name.
    pub(super) fn note_names(&mut self, lists: &Lists, names: HashSet<usize>) {
        let readers = if self.budget.frame_names.under_way.mode == Mode::Verify { super::super::list_local::placed_readers(self, lists) } else { Readers::default() };
        let gone: Vec<_> = readers.iter().filter(|r| self.host.is_covered(*r.0)).flat_map(|r| r.1.iter().cloned()).collect();
        let under_way = &mut self.budget.frame_names.under_way;
        let present = presents();
        if std::mem::replace(&mut under_way.present, present) != present {
            let yet_to_read = std::mem::take(&mut under_way.yet_to_read);
            let already_gone = std::mem::take(&mut under_way.already_gone);
            if !yet_to_read.is_empty() || !already_gone.is_empty() {
                tracing::info!(before = present, ?yet_to_read, ?already_gone, "covered textures lost");
            }
        }
        for program in gone {
            *under_way.already_gone.entry(program).or_default() += 1;
        }
        (under_way.names, under_way.readers) = (names, readers);
    }
}

#[cfg(test)]
mod tests {
    use super::Mode;
    use crate::native::host::mirror_tests::CoveredCopies;

    /// A copy named by a submission the GPU has not finished keeps its entry until it has; without
    /// the switch, and to verify, it goes while the work is under way.
    #[test]
    fn a_covered_copy_stays_until_the_work_that_names_it_is_done() {
        for mode in [Mode::On, Mode::Verify] {
            let mut f = CoveredCopies::new();
            let old = f.place(0, 32);
            let heap = f.show(old);
            f.title.budget.frame_names.under_way.mode = mode;
            f.title.budget.frame_names.under_way.names = [old].into_iter().collect();
            f.title.names_under_way(Some(7));
            f.title.budget.frame_names.under_way.names = [usize::MAX].into_iter().collect();
            f.title.names_under_way(Some(8));
            f.place(0x800, 16);
            f.title.give_up_covered();
            assert_eq!(heap.shows_texture(old), mode == Mode::On);
            f.title.forget_done(|_, mark| mark <= 7);
            f.title.give_up_covered();
            assert_eq!(heap.shows_texture(old), mode == Mode::On, "work held back then may be under way");
            f.title.forget_done(|_, mark| mark <= 8);
            f.title.give_up_covered();
            assert!(!heap.shows_texture(old) && f.title.host.is_covered(old));
        }
    }
}

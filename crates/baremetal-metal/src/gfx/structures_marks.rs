//! Whether the title still has a level. Its frees are not seen, but its own builder runs beside
//! ours, and what it built stands at the level's address with a header that says how large it is
//! and more. Those words are read once the GPU has finished with the call that built it. Other
//! words there later mean that the title has given the memory to something else, and that no ray
//! will ask for the level again.
//!
//! With `BAREMETAL_BVH_SKIP=2` that builder writes nothing. What the title lays over a level tells
//! it then: how much room it gives one is known ([`room`]). `verify` goes by both.

use super::*;
use baremetal_backend::structures::{ALLOW_COMPACTION, MINIMIZE_MEMORY};
use baremetal_core::fast_hash::FxHashMap;
use baremetal_core::pretend::working_set;
use std::collections::BTreeMap;

/// Calls for which a structure stays after it was built or named, whatever is held: some tens of
/// frames.
pub(super) const KEEP: u64 = 128;
/// Calls within which a level was named that the GPU has still to read: less than a frame's.
const IN_USE: u64 = 4;
/// Levels a call looks at: it has seen all of them after some seconds.
const LOOKS: usize = 32;

#[derive(Clone, Copy)]
struct Mark {
    /// The call that built the level or copied it there.
    call: u64,
    words: Option<[u32; 4]>,
    /// The title has copied it elsewhere, so that its last use may be the copy's.
    copied: bool,
    /// Ours was let go though the title still has its own.
    gone: bool,
    /// The bytes the title gave it, 0 where that is not known.
    room: u64,
}

/// A level that a look found given up, and that nothing has named or built over since.
#[derive(Clone, Copy)]
struct Found {
    /// What goes with it ([`Structures::goes_with`]).
    bytes: u64,
    /// An earlier round had found it so already.
    again: bool,
}

/// A bottom level that a top level names though it was found given up: its number among those of
/// the top level, [`Found::again`] and its bytes.
pub(super) type Asked = (usize, bool, u64);

/// Those of the bottom levels, by title address.
#[derive(Default)]
pub(super) struct Marks {
    of: BTreeMap<u64, Mark>,
    /// Where one went as the title had given it up, and none was built since.
    given_up: FastSet<u64>,
    /// The builds the GPU has finished with since the last call, by address and call.
    pub(super) settled: Vec<(u64, u64)>,
    /// What the round under way has yet to look at.
    round: Vec<u64>,
    /// Whether what is laid over a level tells that it was given up.
    pub(super) by_room: bool,
    /// [`sooner`] on this Mac.
    pub(super) sooner: bool,
    /// The levels found given up that are still held, and the bytes of all of them.
    found: FxHashMap<u64, Found>,
    pub(super) stale: u64,
    /// The bytes of those that a top level named again (`Counts::asked_again`), all together.
    pub(super) asked: u64,
    /// The levels that stand at several addresses, and how many of these the round under way found
    /// given up.
    shared: FastMap<*const Built, usize>,
}

/// The bytes the title gives the level that `job` builds until it is compacted: what its builder
/// says that many triangles may need, by the count of its 64-byte nodes. `None` for updates and
/// loaded levels, which stand elsewhere, and for flags the title has not been seen to use.
pub(super) fn room(job: &Job) -> Option<u64> {
    let Level::Bottom(geometries) = &job.level else {
        return None;
    };
    let kind = job.flags & (ALLOW_COMPACTION | MINIMIZE_MEMORY | PERFORM_UPDATE);
    let n: u64 = geometries.iter().map(|g| u64::from(g.triangles())).sum();
    let nodes = n + 2 * n.saturating_sub(1).max(1) + 2;
    let bytes = 64 * nodes + (4 * nodes + 64).next_multiple_of(64);
    (kind == ALLOW_COMPACTION).then(|| bytes.next_multiple_of(1024))
}

/// Whether a Mac with this much memory lets go of levels found given up from where one of 16 GB does.
/// From 32 GB on, and where the memory cannot be read (0), they stay up to the Mac's own limit as
/// before: only Macs with 24 GB have been driven with less.
pub(super) fn sooner(memory: u64) -> bool {
    (1..32 << 30).contains(&memory)
}

/// Bytes of structures past which one goes that was found given up, where `most` may be held: three
/// quarters of that. With `sooner` no more than on a Mac of 16 GB, for one that an earlier round had
/// found so already and that nothing has named since. The first look alone is not always right: in
/// the log in #1191 three instances named a level after it had gone.
fn stale_most(most: u64, sooner: bool) -> u64 {
    let small = again::Again::most_of(held_most(working_set(16 << 30)));
    let most = if sooner { most.min(small) } else { most };
    most / 4 * 3
}

fn first_words(at: u64, resolve: &mut Resolve<'_>) -> Option<[u32; 4]> {
    let (_buffer, ptr) = resolve(at, 16)?;
    // SAFETY: 16 mapped bytes; the title or the GPU may be writing them, and any value will do.
    Some(unsafe { ptr.cast::<[u32; 4]>().read_unaligned() })
}

impl Marks {
    pub(super) fn new() -> Marks {
        let skip = baremetal_core::switches::BVH_SKIP.value();
        Marks {
            // Tests lay levels closer together than the title does, and set this themselves.
            by_room: !cfg!(test) && matches!(skip.trim(), "2" | "verify"),
            sooner: sooner(crate::metal::physical_memory()),
            ..Marks::default()
        }
    }

    /// The level at `at` is found given up from here on, or no more; what was known of it.
    fn find(&mut self, at: u64, now: Option<Found>) -> Option<Found> {
        let before = match now {
            Some(found) => self.found.insert(at, found),
            None => self.found.remove(&at),
        };
        let bytes = |found: Option<Found>| found.map_or(0, |found| found.bytes);
        self.stale = self.stale - bytes(before) + bytes(now);
        before
    }

    /// A top level names the level at `at`, its bottom level `k` of `bytes`: whether it was found
    /// given up.
    pub(super) fn named(&mut self, at: u64, k: usize, bytes: u64) -> Option<Asked> {
        self.find(at, None).map(|found| (k, found.again, bytes))
    }

    /// A level stands at `at` since `call`, or none any more.
    pub(super) fn put(&mut self, at: u64, call: Option<u64>) -> Option<Left> {
        self.find(at, None);
        let mark = call.map(|call| Mark {
            call,
            words: None,
            copied: false,
            gone: false,
            // One that is updated or built again has the room it had.
            room: self.of.get(&at).map_or(0, |mark| mark.room),
        });
        match mark {
            Some(mark) => self.of.insert(at, mark),
            None => self.of.remove(&at),
        };
        self.given_up.remove(&at);
        call.map(|call| Left::Mark(at, call))
    }

    pub(super) fn copied(&mut self, at: u64) {
        // The title still had it.
        self.find(at, None);
        if let Some(mark) = self.of.get_mut(&at) {
            mark.copied = true;
        }
    }

    /// Whether the level at `at` was let go and is still away, and whether that was because the
    /// title seemed to have given it up.
    pub(super) fn gone(&self, at: u64) -> (bool, bool) {
        let misread = self.given_up.contains(&at);
        (
            misread || self.of.get(&at).is_some_and(|mark| mark.gone),
            misread,
        )
    }

    /// Whether the title has something else at `at` by now.
    pub(super) fn given_up(&self, at: u64, resolve: &mut Resolve<'_>) -> bool {
        let words = self.of.get(&at).and_then(|mark| mark.words);
        words.is_some() && first_words(at, resolve) != words
    }
}

impl Structures {
    /// Whether the title has given up a few of the levels, which then go once more than
    /// [`stale_most`] is held.
    pub(super) fn look(&mut self, resolve: &mut Resolve<'_>) {
        let _cpu = Timer::new(Metric::RtAgainCpu);
        for (at, call) in std::mem::take(&mut self.marks.settled) {
            if let Some(mark) = self.marks.of.get_mut(&at).filter(|m| m.call == call) {
                mark.words = first_words(at, resolve);
            }
        }
        if self.marks.round.is_empty() {
            self.marks.round.extend(self.marks.of.keys());
            self.marks.shared.clear();
        }
        for _ in 0..LOOKS {
            let Some(at) = self.marks.round.pop() else {
                break;
            };
            let Some(&Mark { copied, .. }) = self.marks.of.get(&at) else {
                continue;
            };
            let rests = self.map.get(&at).map(|b| self.calls - b.used.get());
            let in_use = rests.is_some_and(|calls| calls < IN_USE) && !copied;
            let rests = rests.is_none_or(|calls| calls >= KEEP) || copied;
            let before = self.marks.find(at, None);
            if !in_use && !rests || !self.marks.given_up(at, resolve) {
                continue;
            }
            if in_use {
                // The title's own, whatever they are: its words can change while it has the level, or
                // an instance that no ray meets names one it has given up.
                self.counts.words_changed += 1;
                frame_time::count(Metric::RtWordsChanged, 1);
                let words = first_words(at, resolve);
                self.marks
                    .of
                    .entry(at)
                    .and_modify(|mark| mark.words = words);
            } else if self.held() > stale_most(self.most, self.marks.sooner && before.is_some())
                || !self.map.contains_key(&at)
            {
                self.give_up(at);
            } else {
                let found = Found {
                    bytes: self.goes_with(at),
                    again: before.is_some(),
                };
                self.marks.find(at, Some(found));
            }
        }
    }

    /// Counts the levels `asked` for by a top level, whose instances name the bottom levels `of`,
    /// each where a ray can meet it or not.
    pub(super) fn asked_for(&mut self, asked: &[Asked], of: &[(Option<usize>, bool)]) {
        for &(k, again, bytes) in asked {
            let met = of.contains(&(Some(k), true));
            self.counts.asked_again += 1;
            self.counts.asked_late += u64::from(again);
            self.counts.asked_met += u64::from(again && met);
            self.marks.asked += bytes;
        }
    }

    /// The bytes that would go with the level at `at`, which the title has given up: 0 while
    /// another address has the same level and this round has not found that one given up too.
    fn goes_with(&mut self, at: u64) -> u64 {
        let own = |b: &&Rc<Built>| !Rc::ptr_eq(&b.object, &self.stand_in);
        let Some(built) = self.map.get(&at).filter(own) else {
            return 0;
        };
        let addresses = Rc::strong_count(built);
        if addresses > 1 {
            let found = self.marks.shared.entry(Rc::as_ptr(built)).or_default();
            *found += 1;
            if *found < addresses {
                return 0;
            }
        }
        built.object.bytes
    }

    /// The title has laid a level of `room` bytes at `at`: those that had the memory go for good, as
    /// it frees that only once nothing asks for them any more.
    pub(super) fn laid(&mut self, at: u64, room: Option<u64>) {
        let Some(room) = room.filter(|_| self.marks.by_room) else {
            return;
        };
        let of = &mut self.marks.of;
        if let Some(mark) = of.get_mut(&at) {
            mark.room = room;
        }
        let reaches = |&(old, mark): &(&u64, &Mark)| old + mark.room > at;
        let below = of.range(..at).next_back().filter(reaches);
        let over: Vec<u64> = below
            .into_iter()
            .chain(of.range(at + 1..at + room))
            .map(|(&old, _)| old)
            .collect();
        for old in over {
            frame_time::count(Metric::RtLaidOver, 1);
            self.give_up(old);
        }
    }

    /// Bytes held that have not been let go yet.
    pub(super) fn held(&self) -> u64 {
        self.held.get().saturating_sub(self.going)
    }

    /// The level at `at` goes for good.
    pub(super) fn give_up(&mut self, at: u64) {
        // Another address may share it.
        let last = |b: &&Rc<Built>| Rc::strong_count(b) == 1;
        let bytes = self.map.get(&at).filter(last).map(|b| b.object.bytes);
        self.put(at, None);
        self.marks.given_up.insert(at);
        self.going += bytes.unwrap_or(0);
        self.leaving.extend(bytes.map(Left::Evicted));
        self.counts.given_up += 1;
        frame_time::count(Metric::RtGivenUp, 1);
    }

    /// The level at `at` goes, though the title still has its own.
    pub(super) fn lose(&mut self, at: u64) {
        let mark = self.marks.of.get(&at).copied();
        self.put(at, None);
        if let Some(mark) = mark {
            self.marks.of.insert(at, Mark { gone: true, ..mark });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{bottom, geometry};
    use super::*;

    /// By the GB of Macs and the MiB that Metal recommends to hold there, with
    /// `BAREMETAL_METAL_RT_LET_GO=1` and without it: the MiB that three quarters of a Mac's own
    /// limit are, and those past which one goes that two rounds have found given up.
    #[test]
    fn below_32_gb_no_mac_keeps_more_of_what_was_given_up_than_one_of_16_gb() {
        let of = |gb: u64, most| [false, sooner(gb << 30)].map(|s| stale_most(most, s) >> 20);
        let half = again::Again::most_of;
        let macs = [(16, 12_124), (24, 18_186), (36, 28_753), (48, 38_338)];
        let macs = macs.map(|(gb, mib)| (gb, held_most(mib << 20)));
        assert_eq!(
            macs.map(|(gb, most)| of(gb, half(most))),
            [[505, 505], [757, 505], [1198, 1198], [1536, 1536]]
        );
        assert_eq!(
            macs.map(|(gb, most)| of(gb, most)),
            [[1010, 505], [1515, 505], [2396, 2396], [3072, 3072]]
        );
        // One that may hold less keeps what it did.
        assert_eq!(of(8, half(held_most(working_set(8 << 30)))), [252, 252]);
        // A Mac whose memory cannot be read does as before.
        assert_eq!(
            [0, (32 << 30) - 1, 32 << 30].map(sooner),
            [false, true, false]
        );
    }

    /// As far apart as the title puts levels that it builds one after the other.
    #[test]
    fn the_room_of_a_level_is_what_the_title_gives_it() {
        let of = |flags, triangles: u32| {
            let part = |n: u32| geometry([0, 6], 0, 3 * n, 0, 0x1000, 16, 0);
            let StructureOp::Build(job) = bottom(0, flags, vec![part(1), part(triangles - 1)])
            else {
                panic!("a build");
            };
            room(&job)
        };
        let seen = [
            (42, 0x2400),
            (556, 0x1_BC00),
            (560, 0x1_C000),
            (576, 0x1_CC00),
            (686, 0x2_2400),
            (1736, 0x5_6800),
        ];
        for (triangles, bytes) in seen {
            assert_eq!(of(ALLOW_COMPACTION | 9, triangles), Some(bytes));
        }
        for flags in [0x14, 9, ALLOW_COMPACTION | PERFORM_UPDATE] {
            assert_eq!(of(flags, 42), None);
        }
    }
}

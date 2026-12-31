//! `BAREMETAL_METAL_RT_LET_GO=1`: bottom levels that no top level has named for long are let go, and
//! built again when one names them.
//!
//! What is held grows for as long as the title runs. What it has given up goes with the switch or
//! without (`structures_marks.rs`). Of the rest, the levels longest unused go once a limit is passed.
//! The title may write over what a level was built from, as it has a structure of its own, so a copy
//! of that stays behind: a fifth of what the level takes. It is made only while it still is what the
//! level was built from, which the sum of its words tells: the GPU adds them up right ahead of each
//! build, so also what the title's own passes had only just written. A level that comes too late for
//! a copy stays. Named again, a level is built ahead of the call's own levels, so that no ray misses
//! it.

use super::*;
use std::cell::OnceCell;
use std::ops::Range;
use std::rc::Weak;

/// Structures a call lets go of at most: an eighth of all in one call took milliseconds.
const STEP: usize = 16;
/// Words that take as long to copy as one more structure takes to let go.
const STEP_WORDS: usize = 1 << 14;
/// Levels a call asks at most whether they can go.
const ASKED: usize = 256;

/// Title addresses and counts of the words `geometries` are built from.
fn sources(geometries: &[Geometry]) -> Vec<(u64, u32)> {
    let mut sources: Vec<_> = geometries
        .iter()
        .filter(|g| g.triangles() > 0)
        .flat_map(|g| {
            let header = if g.vertex_format == 16 {
                QUANTISED_HEADER
            } else {
                0
            };
            [(g.ib, g.index_len), (g.vb - header, g.vertex_len + header)]
        })
        .filter(|&(_, len)| len > 0)
        .map(|(at, len)| (at & !3, (at % 4 + len).div_ceil(4) as u32))
        .collect();
    sources.sort_unstable();
    sources.dedup();
    sources
}

/// The words at `sources` as the CPU sees them now, and what `rt_sum` makes of them; `None` if a
/// source is no longer mapped.
fn read(sources: &[(u64, u32)], resolve: &mut Resolve<'_>) -> Option<(Vec<u32>, u32)> {
    let len = sources.iter().map(|&(_, words)| words as usize).sum();
    let (mut all, mut sum) = (Vec::<u32>::with_capacity(len), 0u32);
    for &(at, words) in sources {
        let (_buffer, ptr) = resolve(at, 4 * u64::from(words))?;
        let from = all.len();
        // SAFETY: the mapped bytes `resolve` found, into room made above; the GPU may be writing
        // them, and any value will do.
        unsafe {
            let to = all.as_mut_ptr().add(from).cast::<u8>();
            ptr.copy_to_nonoverlapping(to, 4 * words as usize);
            all.set_len(from + words as usize);
        }
        sum = all[from..].iter().zip(0u32..).fold(sum, |sum, (word, i)| {
            let h = (word ^ i.wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B);
            sum.wrapping_add((h ^ h >> 15).wrapping_mul(0xC2B2_AE35))
        });
    }
    Some((all, sum))
}

/// The words of a level's sources, one source behind the other.
struct Copied {
    words: Vec<u32>,
    /// Bytes that all of these take.
    held: Rc<Cell<u64>>,
}

impl Copied {
    fn new(words: Vec<u32>, held: &Rc<Cell<u64>>) -> Rc<Copied> {
        held.set(held.get() + 4 * words.len() as u64);
        let held = held.clone();
        Rc::new(Copied { words, held })
    }
}

impl Drop for Copied {
    fn drop(&mut self) {
        self.held.set(self.held.get() - 4 * self.words.len() as u64);
    }
}

/// What a level is built from again, in a buffer of its own in place of title memory.
pub(super) struct Upload {
    sources: Vec<(u64, u32)>,
    buffer: Rc<Buffer>,
}

impl Upload {
    /// As [`Resolve`].
    pub(super) fn find(&self, at: u64, len: u64) -> Option<(Rc<Buffer>, *const u8)> {
        let mut from = 0;
        for &(start, words) in &self.sources {
            let bytes = 4 * u64::from(words);
            if (start..=start + bytes).contains(&at) && at + len <= start + bytes {
                let ptr = self.buffer.base.wrapping_add((from + at - start) as usize);
                return Some((self.buffer.clone(), ptr));
            }
            from += bytes;
        }
        None
    }
}

/// What a bottom level was last built or refitted from.
pub(super) struct Recipe {
    flags: u32,
    geometries: Vec<Geometry>,
    /// Its call's, and the passes in it that added up its sources.
    report: refit::Report,
    passes: Range<usize>,
    /// Of its sources, from when it was first let go.
    copied: OnceCell<Rc<Copied>>,
    /// They were something else by then, so it cannot be built again.
    stays: Cell<bool>,
}

impl Recipe {
    /// What its sources added up to as it was built; `None` until the GPU has told, or if its
    /// command buffer failed.
    fn sum(&self) -> Option<u32> {
        if self.passes.is_empty() {
            return Some(0);
        }
        let words = self.report.get()?.get(self.passes.clone())?;
        Some(words.iter().fold(0, |sum, [n, _]| sum.wrapping_add(*n)))
    }

    /// Whether there is a copy of its sources, made now if they still are what it was built from
    /// and all copies then take `most` bytes; and the words read for that.
    fn copy(&self, held: &Rc<Cell<u64>>, most: u64, resolve: &mut Resolve<'_>) -> (bool, usize) {
        if self.copied.get().is_some() || self.stays.get() {
            return (!self.stays.get(), 0);
        }
        let sources = sources(&self.geometries);
        let len: usize = sources.iter().map(|&(_, words)| words as usize).sum();
        let room = held.get() + 4 * len as u64 <= most;
        let Some(sum) = self.sum().filter(|_| room) else {
            return (false, 0);
        };
        let words = read(&sources, resolve).filter(|(_, now)| *now == sum);
        self.stays.set(words.is_none());
        let copied = words.map(|(words, _)| self.copied.set(Copied::new(words, held)));
        (copied.is_some(), len)
    }
}

struct Gone {
    recipe: Rc<Recipe>,
    /// The level itself while the GPU still uses it.
    built: Weak<Built>,
}

/// A structure's last use, itself, its bytes and its address.
pub(super) type Oldest = (u64, *const Object, u64, u64);

pub(super) struct Again {
    /// The levels let go, by title address.
    gone: FastMap<u64, Gone>,
    /// Bytes that the copies of their sources take.
    pub(super) copied: Rc<Cell<u64>>,
    /// What the call being prepared has still to build again.
    due: Vec<(u64, Rc<Recipe>)>,
    /// The levels built again whose own sums the GPU has not told yet, and what they were at first.
    unproven: Vec<(Option<u32>, Rc<Recipe>)>,
    /// What the round of [`Structures::let_go`] under way has yet to look at, the longest unused
    /// last, and the call from which there may be another round.
    round: Vec<Oldest>,
    next_round: u64,
    /// Bytes of structures past which one goes that cannot be built again: a GPU asked for more
    /// than it can hold fails command buffers. The copies take half of that at most.
    limit: u64,
}

#[cfg(test)]
thread_local! {
    /// The switch, for the structures a test makes.
    static TEST_ON: Cell<bool> = const { Cell::new(false) };
}

impl Again {
    /// `verify` keeps what a Mac of 16 GB does, so that a short drive lets go of many.
    pub(super) fn new(working_set: u64) -> Option<Again> {
        let set = baremetal_core::switches::METAL_RT_LET_GO.value();
        let on = matches!(set.trim(), "1" | "verify");
        #[cfg(test)]
        let on = on || TEST_ON.get();
        let few = set.trim() == "verify";
        on.then(|| Again {
            gone: FastMap::default(),
            copied: Rc::default(),
            due: Vec::new(),
            unproven: Vec::new(),
            round: Vec::new(),
            next_round: 0,
            limit: held_most(working_set.min(if few { 11 << 30 } else { u64::MAX })),
        })
    }

    /// Bytes of structures kept while others can go: half of the limit, as what goes comes back.
    pub(super) fn most(&self) -> u64 {
        Again::most_of(self.limit)
    }

    /// The same for a Mac with this `limit`.
    pub(super) fn most_of(limit: u64) -> u64 {
        limit / 2
    }

    /// `at` names something else from here on.
    pub(super) fn forget(&mut self, at: u64) {
        self.gone.remove(&at);
    }

    /// Whether a level that no ray meets now could have been built again.
    pub(super) fn missed(&self, at: u64) -> bool {
        self.gone.contains_key(&at) || self.due.iter().any(|(due, _)| *due == at)
    }
}

impl Structures {
    /// The recipe of the level that `job` builds or refits, with passes that add up its sources.
    pub(super) fn recipe(
        &mut self,
        job: &Job,
        geometries: &[Geometry],
        prepared: &mut Prepared,
        resolve: &mut Resolve<'_>,
    ) -> Option<Rc<Recipe>> {
        let again = self.again.as_mut()?;
        let from = prepared.decodes.len();
        for (at, words) in sources(geometries) {
            let (b, ptr) = resolve(at, 4 * u64::from(words))?;
            self.leaving.push(Left::Title(b.buf.clone()));
            prepared.decodes.push(Decode {
                kernel: Kernel::Sum,
                source: b.buf.clone(),
                at: b.offset(ptr),
                out: 0,
                args: [words, 0, 0, 0, 0, 0],
            });
        }
        let recipe = Rc::new(Recipe {
            flags: job.flags,
            geometries: geometries.to_vec(),
            report: prepared.report.clone(),
            passes: from..prepared.decodes.len(),
            copied: OnceCell::new(),
            stays: Cell::new(false),
        });
        if let Some(k) = again.due.iter().position(|(at, _)| *at == job.dest) {
            let (_, first) = again.due.swap_remove(k);
            again.unproven.push((first.sum(), recipe.clone()));
            let copied = first.copied.get().cloned();
            copied.map(|copied| recipe.copied.set(copied));
            let triangles = geometries.iter().map(|g| u64::from(g.triangles())).sum();
            self.counts.again += 1;
            frame_time::count(Metric::RtAgain, 1);
            frame_time::count(Metric::RtAgainTriangles, triangles);
        }
        Some(recipe)
    }

    /// The builds that bring back what `ops` name and was let go, to be made ahead of them. What the
    /// GPU still uses stands again at once.
    pub(super) fn named_again(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        ops: &[StructureOp],
        resolve: &mut Resolve<'_>,
    ) -> Vec<(StructureOp, Upload)> {
        let Some(again) = &mut self.again else {
            return Vec::new();
        };
        let _cpu = Timer::new(Metric::RtAgainCpu);
        again.unproven.retain(|(first, recipe)| {
            if let sum @ Some(_) = recipe.sum() {
                let equal = sum == *first;
                self.counts.differs += u64::from(!equal);
                frame_time::count(Metric::RtAgainEqual, u64::from(equal));
                frame_time::count(Metric::RtAgainDiffers, u64::from(!equal));
                return false;
            }
            recipe.report.get().is_none()
        });
        again.due.clear();
        if again.gone.is_empty() {
            return Vec::new();
        }
        let (mut made, mut back) = (Vec::new(), Vec::new());
        for op in ops {
            let mut name = |at: u64| {
                // What the call itself puts there first is not wanted back.
                if again.gone.contains_key(&at) && !made.contains(&at) {
                    back.extend(again.gone.remove(&at).map(|gone| (at, gone)));
                }
            };
            match op {
                StructureOp::Build(Job {
                    level: Level::Top(instances),
                    ..
                }) => instances.iter().for_each(|d| name(named(d))),
                StructureOp::Copy { dest, source } => {
                    name(*source);
                    made.push(*dest);
                }
                StructureOp::Build(Job { dest, .. }) | StructureOp::End(dest) => made.push(*dest),
            }
        }
        let mut builds = Vec::new();
        for (at, Gone { recipe, built }) in back {
            if let Some(built) = built.upgrade().filter(|b| b.whole()) {
                built.used.set(self.calls);
                self.counts.back += 1;
                self.put(at, Some(built));
                continue;
            }
            let sources = sources(&recipe.geometries);
            // One that had to go without a copy may still be found where it was.
            let now = match recipe.copied.get() {
                Some(_) => None,
                None => read(&sources, resolve),
            };
            let found = now.as_ref().filter(|(_, sum)| recipe.sum() == Some(*sum));
            let copied = recipe.copied.get().map(|copied| &copied.words);
            let Some(words) = copied.or(found.map(|(words, _)| words)) else {
                self.counts.changed += 1;
                let why = match now {
                    Some(_) => Metric::RtAgainChanged,
                    None => Metric::RtAgainUnmapped,
                };
                frame_time::count(why, 1);
                continue;
            };
            let Ok(buffer) = self.side(dev, size_of_val(&words[..]).max(4)) else {
                refused(Refusal::Device);
                let again = self.again.as_mut().expect("it is on");
                again.gone.insert(at, Gone { recipe, built });
                continue;
            };
            let to = Memory::of(&buffer);
            assert!(size_of_val(&words[..]) <= to.len, "a copy past its buffer");
            // SAFETY: inside the shared buffer, checked above; nothing reads it until it is committed.
            unsafe {
                words
                    .as_ptr()
                    .copy_to_nonoverlapping(to.at.cast(), words.len())
            };
            self.leaving.push(Left::Side(buffer.clone()));
            let job = Job {
                dest: at,
                flags: recipe.flags,
                source: None,
                level: Level::Bottom(recipe.geometries.clone()),
            };
            let buffer = Rc::new(Buffer::shared(buffer));
            builds.push((StructureOp::Build(job), Upload { sources, buffer }));
            self.again
                .as_mut()
                .expect("it is on")
                .due
                .push((at, recipe));
        }
        builds
    }

    /// Lets go of the levels longest unused, a few a call, from when more than [`Again::most`] is
    /// held until an eighth of it is free. One that cannot be built again goes only past
    /// [`Again::limit`].
    pub(super) fn let_go(&mut self, resolve: &mut Resolve<'_>) {
        let held = self.held();
        let Some(again) = &mut self.again else {
            return;
        };
        let _cpu = Timer::new(Metric::RtAgainCpu);
        frame_time::maximum(Metric::RtCopiedMb, again.copied.get() >> 20);
        let (limit, all_copied) = (again.limit, again.copied.clone());
        let mut round = std::mem::take(&mut again.round);
        if round.is_empty() {
            if held <= self.most || self.calls < again.next_round {
                return;
            }
            again.next_round = self.calls + KEEP;
            round = self.oldest(KEEP);
            round.reverse();
        }
        let (mut went, mut left, mut last) = (0, STEP, std::ptr::null());
        for _ in 0..ASKED {
            let Some(&(used, object, bytes, at)) = round.last() else {
                break;
            };
            // Named or built since the round began, it stays.
            let same = |b: &&Rc<Built>| b.used.get() == used && Rc::as_ptr(&b.object) == object;
            let Some(built) = self.map.get(&at).filter(same).cloned() else {
                round.pop();
                continue;
            };
            let held = self.held().saturating_sub(went);
            // The addresses a structure was copied to share it and stand beside each other here.
            if object != last && (held <= self.most / 8 * 7 || left == 0) {
                break;
            }
            round.pop();
            if self.marks.given_up(at, resolve) {
                drop(built);
                self.give_up(at);
                continue;
            }
            let (can, words) = match &built.recipe {
                Some(recipe) => recipe.copy(&all_copied, limit / 2, resolve),
                None => (built.top.is_some(), 0),
            };
            left = left.saturating_sub(words / STEP_WORDS);
            if !can && held <= limit {
                continue;
            }
            self.counts.forced += u64::from(!can);
            frame_time::count(Metric::RtForced, u64::from(!can));
            if object != last {
                (left, last) = (left.saturating_sub(1), object);
                went += bytes;
                frame_time::count(Metric::RtLetGo, 1);
            }
            self.counts.evicted += 1;
            self.lose(at);
            if let (Some(recipe), Some(again)) = (&built.recipe, &mut self.again) {
                let gone = Gone {
                    recipe: recipe.clone(),
                    built: Rc::downgrade(&built),
                };
                again.gone.insert(at, gone);
            }
        }
        if went > 0 {
            self.going += went;
            self.leaving.push(Left::Evicted(went));
        }
        if self.held() > self.most / 8 * 7 {
            self.again.as_mut().expect("it is on").round = round;
        }
    }
}

#[cfg(test)]
#[path = "structures_again_tests.rs"]
mod tests;

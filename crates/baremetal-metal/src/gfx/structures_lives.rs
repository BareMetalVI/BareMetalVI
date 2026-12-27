//! `BAREMETAL_METAL_RT_LET_GO=count`: how long the title's top levels go on naming the bottom levels
//! held, whether what one was built from is still there when it is named again after a pause, and
//! what compacting would save. Nothing is let go.
//!
//! The log has a line for each call with news, for a script, its words made of a letter and numbers:
//! `b` a bottom level at `address, frame, bytes, triangles, flags, bytes it is built from`, `t` a top
//! level at a new `address, frame, instances`, `c` a copy to `address, frame, source`, `n` one named
//! for the first time or after [`PAUSE`] frames: `address, frame, last frame, inputs`, `q` one not
//! named for that long: `address, last frame`.

use super::*;
use std::fmt::Write;

/// Frames without its name in a top level after which a bottom level's pause is told.
const PAUSE: u32 = 30;
/// Frames after which it might be let go.
const AGES: [u32; 3] = [100, 300, 1000];

/// Bytes of the levels asked for their compacted size, and that: without and with
/// [`ALLOW_UPDATE`].
static SIZED: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// What became of a level's corners and indices by the time it is named again.
#[derive(Clone, Copy)]
enum Now {
    /// As the CPU saw them when the build was prepared.
    Same,
    /// As they were some frames after it: the GPU wrote them ahead of the build, or they were
    /// written over right after it.
    Late,
    Changed,
    Unmapped,
    /// The title updates it: it is built again whenever it moves.
    Updated,
}

/// The corners and indices of a build, shared with the addresses it is copied to.
struct Inputs {
    parts: Vec<(u64, u64)>,
    before: Option<u64>,
    after: Cell<Option<u64>>,
}

impl Inputs {
    fn of(geometries: &[Geometry]) -> Vec<(u64, u64)> {
        let mut parts: Vec<_> = geometries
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
            .collect();
        parts.sort_unstable();
        parts.dedup();
        parts
    }

    fn hash(parts: &[(u64, u64)], resolve: &mut Resolve<'_>) -> Option<u64> {
        parts
            .iter()
            .try_fold(0, |hash, &(at, len)| census::bytes(hash, at, len, resolve))
    }

    fn now(&self, resolve: &mut Resolve<'_>) -> Now {
        match Inputs::hash(&self.parts, resolve) {
            None => Now::Unmapped,
            now if now == self.before => Now::Same,
            now if now == self.after.get() => Now::Late,
            Some(_) => Now::Changed,
        }
    }
}

struct Life {
    object: *const Object,
    bytes: u64,
    /// `None` where the title updates it.
    inputs: Option<Rc<Inputs>>,
    built: u32,
    named: Option<u32>,
    quiet: bool,
}

#[derive(Default)]
pub(super) struct Lives {
    of: FastMap<u64, Life>,
    tops: FastMap<u64, ()>,
    news: String,
    /// Levels named again after so many frames ([`AGES`]), by what became of their inputs ([`Now`]).
    again: [[u64; 5]; 3],
}

impl Lives {
    pub(super) fn new() -> Option<Lives> {
        let set = baremetal_core::switches::METAL_RT_LET_GO.value();
        (set.trim() == "count").then(Lives::default)
    }

    /// After `ops` were prepared in `frame`: the levels built that have triangles, to be asked for
    /// their compacted size, and whether the title updates them.
    pub(super) fn note(
        &mut self,
        ops: &[StructureOp],
        map: &FastMap<u64, Rc<Built>>,
        frame: u32,
        resolve: &mut Resolve<'_>,
    ) -> Vec<(Rc<Object>, bool)> {
        let mut made = Vec::new();
        for op in ops {
            match op {
                StructureOp::Build(Job {
                    dest,
                    flags,
                    level: Level::Bottom(geometries),
                    ..
                }) => {
                    let Some(built) = map.get(dest) else { continue };
                    let (object, updated) = (Rc::as_ptr(&built.object), flags & ALLOW_UPDATE != 0);
                    if updated && self.of.get(dest).is_some_and(|l| l.object == object) {
                        continue;
                    }
                    let parts = Inputs::of(geometries);
                    let from: u64 = parts.iter().map(|p| p.1).sum();
                    let triangles: u32 = geometries.iter().map(Geometry::triangles).sum();
                    let inputs = (!updated).then(|| {
                        Rc::new(Inputs {
                            before: Inputs::hash(&parts, resolve),
                            after: Cell::new(None),
                            parts,
                        })
                    });
                    let bytes = built.object.bytes;
                    let _ = write!(
                        self.news,
                        " b{dest:x},{frame},{bytes},{triangles},{flags},{from}"
                    );
                    if triangles > 0 {
                        made.push((built.object.clone(), updated));
                    }
                    let life = Life {
                        object,
                        bytes,
                        inputs,
                        built: frame,
                        named: None,
                        quiet: false,
                    };
                    self.of.insert(*dest, life);
                }
                StructureOp::Build(Job {
                    dest,
                    level: Level::Top(instances),
                    ..
                }) => {
                    if self.tops.insert(*dest, ()).is_none() {
                        let _ = write!(self.news, " t{dest:x},{frame},{}", instances.len());
                    }
                    for d in instances {
                        self.name(u64::from(d[14]) | u64::from(d[15]) << 32, frame, resolve);
                    }
                }
                StructureOp::Copy { dest, source } => {
                    let Some(from) = self.of.get(source).filter(|_| dest != source) else {
                        continue;
                    };
                    let life = Life {
                        inputs: from.inputs.clone(),
                        built: frame,
                        named: None,
                        quiet: false,
                        ..*from
                    };
                    let _ = write!(self.news, " c{dest:x},{frame},{source:x}");
                    self.of.insert(*dest, life);
                }
                StructureOp::End(_) => {}
            }
        }
        if !self.news.is_empty() {
            tracing::info!("metal rt lives:{}", std::mem::take(&mut self.news));
        }
        made
    }

    fn name(&mut self, at: u64, frame: u32, resolve: &mut Resolve<'_>) {
        let Some(life) = self.of.get_mut(&at) else {
            return;
        };
        let last = life.named.unwrap_or(life.built);
        let pause = frame.wrapping_sub(last);
        if life.named.is_none() || pause >= PAUSE {
            let now = life
                .inputs
                .as_ref()
                .map_or(Now::Updated, |i| i.now(resolve));
            let _ = write!(self.news, " n{at:x},{frame},{last},{}", now as u8);
            if let Some(age) = AGES.iter().rposition(|&age| pause >= age) {
                self.again[age][now as usize] += 1;
            }
        }
        if let Some(inputs) = &life.inputs
            && inputs.after.get().is_none()
            && frame.wrapping_sub(life.built) >= 4
        {
            inputs.after.set(Inputs::hash(&inputs.parts, resolve));
        }
        (life.named, life.quiet) = (Some(frame), false);
    }

    /// Bytes of the levels held that a top level named in the last frames ([`AGES`]), of those named
    /// longer ago, and of those never named.
    fn ages(&self, map: &FastMap<u64, Rc<Built>>, frame: u32) -> [u64; 5] {
        // The addresses of one object: the one named last counts.
        let mut objects: FastMap<*const Object, (Option<u32>, u64)> = FastMap::default();
        for (at, life) in &self.of {
            if map
                .get(at)
                .is_some_and(|b| Rc::as_ptr(&b.object) == life.object)
            {
                let known = objects.entry(life.object).or_insert((None, life.bytes));
                let since = life.named.map(|n| frame.wrapping_sub(n));
                known.0 = known.0.into_iter().chain(since).min();
            }
        }
        let mut sums = [0; 5];
        for (since, bytes) in objects.into_values() {
            let age = since.map_or(4, |s| AGES.iter().position(|&age| s <= age).unwrap_or(3));
            sums[age] += bytes;
        }
        sums
    }

    pub(super) fn say(&mut self, map: &FastMap<u64, Rc<Built>>, frame: u32) {
        for (at, life) in &mut self.of {
            let last = life.named.filter(|n| frame.wrapping_sub(*n) >= PAUSE);
            if let (Some(last), false) = (last, life.quiet) {
                life.quiet = true;
                let _ = write!(self.news, " q{at:x},{last}");
            }
        }
        let ages = self.ages(map, frame).map(|bytes| bytes >> 20);
        let sized = SIZED
            .each_ref()
            .map(|s| s.each_ref().map(|n| n.load(Relaxed) >> 20));
        tracing::info!(
            frame,
            "metal rt let go: mb named in the last 100, 300, 1000 frames, before, never: {ages:?}; \
             named again after 100, 300, 1000 frames, inputs same, late, changed, unmapped, updated: \
             {:?}; mb built and compacted, static {:?}, updated {:?}",
            self.again,
            sized[0],
            sized[1],
        );
    }
}

/// From the completion handler: the GPU wrote the compacted sizes of `levels` to `sizes`.
pub(super) fn sized(levels: &[(u64, bool)], sizes: &RawBuffer) {
    for (i, &(bytes, updated)) in levels.iter().enumerate() {
        // SAFETY: a dword for each level, written by the command buffer that ended.
        let small = unsafe { sizes.contents().as_ptr().cast::<u32>().add(i).read() };
        let [from, to] = &SIZED[usize::from(updated)];
        from.fetch_add(bytes, Relaxed);
        to.fetch_add(small.into(), Relaxed);
    }
}

#[cfg(test)]
#[path = "structures_lives_tests.rs"]
mod tests;

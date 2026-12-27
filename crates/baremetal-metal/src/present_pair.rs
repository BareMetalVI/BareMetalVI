//! When to show a generated picture between two real ones (MetalFX frame interpolation at
//! present, #153): pure pacing and state, no Metal calls.
//!
//! Each real frame the title presents is fed in with the time it is presented and what its
//! picture is ([`PresentPair::real_frame`]). The answer ([`Step`]) says whether to keep the
//! picture only (the first one, or one of a new size or format: there is nothing to interpolate
//! from), or to encode the interpolation, with or without dropping MetalFX's history, and whether
//! the result is a real midpoint that can be shown.
//!
//! [`Spacing`] says when the two pictures go on screen, so that they come at an even pace. The GPU
//! may finish them a whole frame or more after the title's present call, so the times count from
//! the moment it finished them: the generated picture then, the real one half an interval later;
//! an interval is the median of the last few gaps between those moments. With several generated
//! pictures ([`per_real`]) they and the real one are spread evenly over it. [`Evenness`] sums up how
//! well that worked.
//!
//! The history is dropped after a gap over [`STALL`] (loading, a pause), on a change of size or
//! format, and when the caller says so ([`PresentPair::reset`]: a camera cut). After a drop the
//! first [`WARM_UP`] encodes return the current picture unchanged (measured in
//! `metalfx_interpolate_tests`), so they are encoded but not ready.

use std::time::{Duration, Instant};

/// A gap between real frames longer than this is a stall, not a frame time: it is not halved and
/// the history is dropped.
pub const STALL: Duration = Duration::from_millis(250);

/// Encodes after a reset that return the current picture rather than a midpoint.
pub const WARM_UP: u32 = 2;

/// The mean luminance difference (0 to 1, on a 32 by 18 grid, [`crate::present_cut`]) above
/// which two pictures are a hard cut: no midpoint is shown between them. On high-contrast blobs a
/// pan of 48 pixels at 1080p measured 0.05 and one of 96 pixels 0.10; another scene 0.35
/// (`present_cut_tests`). In the title's intro, frames 0.12 to 0.14 apart showed double images
/// at about 8 real fps; in the world the difference stays near 0.02 (#153). Along the title's motion
/// ([`crate::present_cut::CutDetector::along`]) turns of a fifth of the picture a frame measured 0.06, of two fifths
/// 0.07, other scenes and other views of the same one 0.12 to 0.23.
pub const CUT: f32 = 0.10;

/// Whether a difference of the cut metric is a hard cut; an unknown (NaN) one is not.
pub fn is_cut(diff: f32) -> bool {
    diff > CUT
}

/// How many of the last gaps the pace looks at.
const GAPS: usize = 4;

/// `BAREMETAL_PRESENT_INTERPOLATION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Present as before.
    Off,
    /// Encode the interpolation each frame, present as before, and count.
    Check,
    /// Show the generated picture, then the real one.
    On,
    /// As `On`, but the title's picture without its interface is interpolated, by the title's own
    /// depth and motion, and the interface goes over both pictures.
    Scene,
}

impl Mode {
    /// Whether generated pictures are shown.
    pub fn shows(self) -> bool {
        matches!(self, Self::On | Self::Scene)
    }

    /// Unset, empty, `off` or `0` is off; `check`; `on` or `1`; `scene`.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "off" | "0") => Ok(Self::Off),
            Some("check") => Ok(Self::Check),
            Some("on" | "1") => Ok(Self::On),
            Some("scene") => Ok(Self::Scene),
            Some(other) => Err(format!("{other:?} is not off, check, on or scene")),
        }
    }
}

/// What a real frame shows, as far as the interpolator cares: a change drops the history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture {
    pub size: [usize; 2],
    /// The pixel format, as a number (Metal's).
    pub format: usize,
    /// The size and the formats of the title's depth and motion, if they are used.
    pub input: Option<([usize; 2], [usize; 2])>,
}

/// The gaps between the last pairs the GPU finished.
#[derive(Default)]
struct Pace {
    last: Option<Instant>,
    /// Oldest first, at most [`GAPS`], none over [`STALL`].
    gaps: Vec<Duration>,
}

impl Pace {
    /// A pair was finished at `now`. A gap over [`STALL`] is not kept, and the kept ones are dropped.
    fn note(&mut self, now: Instant) {
        let Some(last) = self.last.replace(now) else { return };
        let gap = now.saturating_duration_since(last);
        if gap > STALL {
            self.gaps.clear();
        } else {
            if self.gaps.len() == GAPS {
                self.gaps.remove(0);
            }
            self.gaps.push(gap);
        }
    }

    /// The median of the kept gaps, once there are two.
    fn interval(&self) -> Option<Duration> {
        if self.gaps.len() < 2 {
            return None;
        }
        let mut sorted = self.gaps.clone();
        sorted.sort_unstable();
        let n = sorted.len();
        Some(if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        })
    }
}

/// `BAREMETAL_PRESENT_INTERPOLATION_FACTOR`: how many pictures there are for each real one, itself
/// counted. Unset, empty or a value it does not take is 2.
pub fn parse_factor(value: &str) -> Result<usize, String> {
    match value.trim() {
        "" | "2" => Ok(2),
        "3" => Ok(3),
        "4" => Ok(4),
        other => Err(format!("{other:?} is not 2, 3 or 4")),
    }
}

/// `BAREMETAL_PRESENT_MADE_SIZE`: percent of the real pictures' width and height.
pub fn parse_made_size(value: &str) -> Result<usize, String> {
    match value.trim() {
        "" => Ok(100),
        value => value.parse().ok().filter(|n| (50..=100).contains(n)).ok_or_else(|| format!("{value:?} is not 50 to 100")),
    }
}

/// How many of the `factor` pictures for each real one a screen of this `refresh` (seconds; `None`: no
/// window) can show in an `interval` between real ones: more are not made. At least 2, as without a factor.
pub fn per_real(factor: usize, interval: Option<Duration>, refresh: Option<f64>) -> usize {
    let Some(interval) = interval else { return 2 };
    // A tenth, for a pace a little above a whole number of refreshes.
    let fits = refresh.map_or(factor, |refresh| (interval.as_secs_f64() / refresh + 0.1) as usize);
    factor.min(fits).max(2)
}

/// When the pictures of the pairs the GPU finished go on screen; `P` stands for a pair.
///
/// The first generated picture goes on screen as soon as its pair is finished, the others and the real
/// one in even steps after it, the real one alone half an interval later. A real one that still waits when
/// the next pair is finished goes on screen then, and the generated ones before it are left out: never more
/// than one pair waits, and no delay builds up, however slow or uneven the frames are.
pub struct Spacing<P> {
    pace: Pace,
    /// The pair whose real picture is not on screen yet.
    waiting: Option<Waiting<P>>,
    /// When the last real picture went on screen.
    real: Option<Instant>,
    /// Generated pictures that were not shown.
    pub left_out: u64,
}

struct Waiting<P> {
    pair: P,
    /// When its picture `next` is due, and how long each stands.
    at: Instant,
    step: Duration,
    /// `made` is the real one.
    next: usize,
    made: usize,
}

impl<P> Default for Spacing<P> {
    fn default() -> Self {
        Self {
            pace: Pace::default(),
            waiting: None,
            real: None,
            left_out: 0,
        }
    }
}

impl<P: Clone> Spacing<P> {
    /// When the next waiting picture is due.
    pub fn due(&self) -> Option<Instant> {
        self.waiting.as_ref().map(|w| w.at)
    }

    /// The waiting picture that is due goes on screen `now`: its pair, and for a generated one its place
    /// among them and how long it is to stand. One whose successor is due too is left out.
    pub fn next(&mut self, now: Instant) -> Option<(P, Option<(usize, Duration)>)> {
        let w = self.waiting.as_mut()?;
        while w.next < w.made && w.at + w.step <= now {
            w.at += w.step;
            w.next += 1;
            self.left_out += 1;
        }
        if w.next == w.made {
            return self.real(now).map(|pair| (pair, None));
        }
        let shown = (w.pair.clone(), Some((w.next, w.step)));
        w.at += w.step;
        w.next += 1;
        Some(shown)
    }

    /// The pair whose real picture waits: it goes on screen `now`.
    pub fn real(&mut self, now: Instant) -> Option<P> {
        let w = self.waiting.take()?;
        self.left_out += (w.made - w.next) as u64;
        self.real = Some(now);
        Some(w.pair)
    }

    /// The GPU finished `pair` with `made` generated pictures at `done`, and it is `now`. Returns what goes
    /// on screen now, in this order: the pair whose real picture still waited, and `pair`'s first generated
    /// picture, if it is given how long it is to stand. A generated one is left out when there is no
    /// pace yet, and when it or the real picture before it would stand less than half that long.
    pub fn finished(
        &mut self,
        pair: P,
        done: Instant,
        now: Instant,
        made: usize,
    ) -> (Option<P>, Option<Duration>) {
        let before = self.real(now);
        self.pace.note(done);
        let step = self.pace.interval().map(|all| all / (made + 1).max(2) as u32);
        let due = |n: usize| done + step.unwrap_or_default() * n as u32;
        // The first that is not over yet and leaves the real picture before it its time.
        let first = step.map_or(made, |step| {
            let stands = |n: &usize| {
                let on = if *n == 0 { now } else { due(*n) };
                now.saturating_duration_since(due(*n)) <= step / 2
                    && self.real.is_none_or(|real| on.saturating_duration_since(real) >= step / 2)
            };
            (0..made).find(stands).unwrap_or(made)
        });
        self.left_out += first as u64;
        let stands = step.filter(|_| first == 0 && made > 0);
        let (at, next) = match stands {
            Some(step) => (now + step, 1),
            // Without one the real picture waits as long as after one.
            None => (now.max(due(first.max(1))), first),
        };
        self.waiting = Some(Waiting { pair, at, step: step.unwrap_or_default(), next, made });
        (before, stands)
    }
}

/// A generated picture that was shown at `at`.
#[derive(Clone, Copy)]
struct Generated {
    /// The time of the title's present call.
    called: f64,
    at: f64,
    /// From the call to the first one of its pair.
    lag: f64,
    /// How long it was to stand.
    stands: f64,
}

/// How evenly the pictures of the pairs follow each other, summed for the log line. Times are
/// seconds of the host clock.
#[derive(Default)]
pub struct Evenness {
    /// The last generated picture, until its real one is shown.
    generated: Option<Generated>,
    /// From the title's present calls to the first generated pictures.
    lag: f64,
    /// From the generated pictures to the next ones of their pairs.
    gap: f64,
    gaps: u32,
    pairs: u32,
    /// Pairs whose gap was more than half off what it was to be.
    late: u32,
    /// Pictures that never were on screen.
    unseen: u32,
}

impl Evenness {
    /// A picture was shown at `at` (0: it never was): the real one of its pair, or a generated
    /// one with the time of the title's present call and how long it was to stand.
    pub fn shown(&mut self, at: f64, generated: Option<(f64, f64)>) {
        // A later one of the same pair has the same call.
        let before = self.generated.take();
        if at <= 0.0 {
            self.unseen += 1;
            return;
        }
        let same = before.filter(|b| generated.is_none_or(|(called, _)| called == b.called));
        if let Some(b) = same {
            let gap = at - b.at;
            self.gap += gap;
            self.gaps += 1;
            self.late += u32::from((gap - b.stands).abs() > b.stands / 2.0);
        }
        if let Some((called, stands)) = generated {
            let lag = same.map_or(at - called, |first| first.lag);
            self.generated = Some(Generated { called, at, lag, stands });
        } else if let Some(b) = same {
            self.lag += b.lag;
            self.pairs += 1;
        }
    }

    /// The sums since the last call; `None` without a pair.
    pub fn take(&mut self) -> Option<Means> {
        let generated = self.generated;
        let e = std::mem::replace(self, Self { generated, ..Self::default() });
        let mean = |sum: f64, n: u32| sum * 1e3 / f64::from(n);
        (e.pairs > 0).then(|| Means {
            lag_ms: mean(e.lag, e.pairs),
            gap_ms: mean(e.gap, e.gaps),
            late: e.late,
            unseen: e.unseen,
        })
    }
}

/// What [`Evenness`] summed up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Means {
    pub lag_ms: f64,
    pub gap_ms: f64,
    pub late: u32,
    pub unseen: u32,
}

/// What to do with a real frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The mode is off: present as before.
    Off,
    /// Keep this picture as the previous one; encode nothing.
    Keep,
    /// Encode the picture between the previous one and this one, then keep this one.
    Encode {
        /// Drop MetalFX's history first.
        reset: bool,
        /// The time between the two pictures (for MetalFX), at most [`STALL`].
        delta: Duration,
        /// A real midpoint, to be shown before the real picture; not in the warm-up.
        ready: bool,
    },
}

/// What happened so far, for the periodic log line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Real frames fed in (mode not off).
    pub real: u64,
    pub encodes: u64,
    /// Encodes that were real midpoints.
    pub ready: u64,
    /// Generated pictures made beside those midpoints ([`per_real`]).
    pub more: u64,
    /// Generated pictures put on screen.
    pub shown: u64,
    /// History drops: first picture, size or format change, stall, cut.
    pub resets: u64,
    /// Hard cuts found in the pictures ([`PresentPair::cut`]).
    pub cuts: u64,
    pub stalls: u64,
    /// Encodes in the warm-up after a reset.
    pub warm_up: u64,
    /// Ready pictures left out because they came too late or too soon ([`Spacing`]).
    pub skipped_pace: u64,
    /// Presents that had to wait because every pair of textures was in use.
    pub no_pair: u64,
    /// Frames with no generated picture because the title drew them another way than the one
    /// `scene` knows ([`PresentPair::skip`]): a menu, a loading screen.
    pub no_inputs: u64,
    /// Frames the interpolator could not be made or encoded for.
    pub failed: u64,
}

/// The history state of one surface.
pub struct PresentPair {
    mode: Mode,
    /// When the last real frame was presented.
    last: Option<Instant>,
    pace: Pace,
    picture: Option<Picture>,
    /// Encodes since the last reset (the reset one is 1).
    since_reset: u32,
    reset_next: bool,
    pub counters: Counters,
}

impl PresentPair {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            last: None,
            pace: Pace::default(),
            picture: None,
            since_reset: 0,
            reset_next: true,
            counters: Counters::default(),
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The time between two real frames lately.
    pub fn interval(&self) -> Option<Duration> {
        self.pace.interval()
    }

    /// A real frame showing `picture` is presented at `now`.
    pub fn real_frame(&mut self, now: Instant, picture: Picture) -> Step {
        if self.mode == Mode::Off {
            return Step::Off;
        }
        self.pace.note(now);
        let c = &mut self.counters;
        c.real += 1;
        let gap = self
            .last
            .replace(now)
            .map_or(Duration::ZERO, |last| now.saturating_duration_since(last));
        if self.picture.replace(picture) != Some(picture) {
            c.resets += 1;
            self.reset_next = true;
            return Step::Keep;
        }
        if gap > STALL {
            c.stalls += 1;
            c.resets += 1;
            self.reset_next = true;
        }
        let reset = std::mem::take(&mut self.reset_next);
        self.since_reset = if reset {
            1
        } else {
            self.since_reset.saturating_add(1)
        };
        c.encodes += 1;
        let ready = self.since_reset > WARM_UP;
        if ready {
            c.ready += 1;
        } else {
            c.warm_up += 1;
        }
        Step::Encode {
            reset,
            delta: gap.min(STALL),
            ready,
        }
    }

    /// A real frame is presented at `now` that `scene` has no depth and motion for. It is not kept,
    /// so the next one starts anew. Returns the time since the last one, at most [`STALL`].
    pub fn skip(&mut self, now: Instant) -> Duration {
        self.counters.real += 1;
        self.counters.no_inputs += 1;
        self.picture = None;
        let last = self.last.replace(now).unwrap_or(now);
        now.saturating_duration_since(last).min(STALL)
    }

    /// Drop the history at the next frame (a camera cut, a menu, a refused encode).
    pub fn reset(&mut self) {
        if !self.reset_next {
            self.counters.resets += 1;
        }
        self.reset_next = true;
    }

    /// The last two pictures were a hard cut (found by the GPU a frame late; that frame showed
    /// the real picture twice): drop the history at the next frame.
    pub fn cut(&mut self) {
        self.counters.cuts += 1;
        self.reset();
    }

    /// The interpolator could not be made, or refused the frame.
    pub fn failed(&mut self) {
        self.counters.failed += 1;
    }
}

#[cfg(test)]
#[path = "present_pair_tests.rs"]
mod tests;

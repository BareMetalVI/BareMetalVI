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
//! half an interval is half the median of the last few gaps between those moments. [`Evenness`]
//! sums up how well that worked.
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
/// at about 8 real fps; in the world the difference stays near 0.02 (#153).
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

    /// Half the median of the kept gaps, once there are two.
    fn half_interval(&self) -> Option<Duration> {
        if self.gaps.len() < 2 {
            return None;
        }
        let mut sorted = self.gaps.clone();
        sorted.sort_unstable();
        let n = sorted.len();
        let median = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        };
        Some(median / 2)
    }
}

/// When the pictures of the pairs the GPU finished go on screen; `P` stands for a pair.
///
/// The generated picture goes on screen as soon as its pair is finished, the real one half an
/// interval later. A real one that still waits when the next pair is finished goes on screen then:
/// never more than one waits, and no delay builds up, however slow or uneven the frames are.
pub struct Spacing<P> {
    pace: Pace,
    /// The pair whose real picture is not on screen yet, and when that is due.
    waiting: Option<(Instant, P)>,
    /// When the last real picture went on screen.
    real: Option<Instant>,
}

impl<P> Default for Spacing<P> {
    fn default() -> Self {
        Self {
            pace: Pace::default(),
            waiting: None,
            real: None,
        }
    }
}

impl<P> Spacing<P> {
    /// When the waiting real picture is due.
    pub fn due(&self) -> Option<Instant> {
        self.waiting.as_ref().map(|(at, _)| *at)
    }

    /// The pair whose real picture waits: it goes on screen `now`.
    pub fn real(&mut self, now: Instant) -> Option<P> {
        let (_, pair) = self.waiting.take()?;
        self.real = Some(now);
        Some(pair)
    }

    /// The GPU finished `pair` at `done`, and it is `now`. Returns what goes on screen now, in this
    /// order: the pair whose real picture still waited, and `pair`'s generated picture, if it is
    /// given how long it is to stand. That one is left out when there is none (`generated`) or no
    /// pace yet, and when it or the real picture before it would stand less than half that long.
    pub fn finished(
        &mut self,
        pair: P,
        done: Instant,
        now: Instant,
        generated: bool,
    ) -> (Option<P>, Option<Duration>) {
        let before = self.real(now);
        self.pace.note(done);
        let half = self.pace.half_interval();
        let since = |then: Instant| now.saturating_duration_since(then);
        let stands = half.filter(|half| {
            generated
                && since(done) <= *half / 2
                && self.real.is_none_or(|at| since(at) >= *half / 2)
        });
        let at = match stands {
            Some(half) => now + half,
            None => now.max(done + half.unwrap_or_default()),
        };
        self.waiting = Some((at, pair));
        (before, stands)
    }
}

/// How evenly the pictures of the pairs follow each other, summed for the log line. Times are
/// seconds of the host clock.
#[derive(Default)]
pub struct Evenness {
    /// When the last generated picture was shown, its lag, and how long it was to stand, until
    /// its real one is shown.
    generated: Option<(f64, f64, f64)>,
    /// From the title's present calls to the generated pictures.
    lag: f64,
    /// From the generated pictures to their real ones.
    gap: f64,
    pairs: u32,
    /// Pairs whose gap was more than half off what it was to be.
    late: u32,
    /// Pictures that never were on screen.
    unseen: u32,
}

impl Evenness {
    /// A picture was shown at `at` (0: it never was): the real one of its pair, or the generated
    /// one with the time of the title's present call and how long it was to stand.
    pub fn shown(&mut self, at: f64, generated: Option<(f64, f64)>) {
        let before = self.generated.take();
        if at <= 0.0 {
            self.unseen += 1;
        } else if let Some((called, stands)) = generated {
            self.generated = Some((at, at - called, stands));
        } else if let Some((since, lag, stands)) = before {
            let gap = at - since;
            self.lag += lag;
            self.gap += gap;
            self.pairs += 1;
            self.late += u32::from((gap - stands).abs() > stands / 2.0);
        }
    }

    /// The sums since the last call; `None` without a pair.
    pub fn take(&mut self) -> Option<Means> {
        let generated = self.generated;
        let e = std::mem::replace(self, Self { generated, ..Self::default() });
        let mean = |sum: f64| sum * 1e3 / f64::from(e.pairs);
        (e.pairs > 0).then(|| Means {
            lag_ms: mean(e.lag),
            gap_ms: mean(e.gap),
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
            picture: None,
            since_reset: 0,
            reset_next: true,
            counters: Counters::default(),
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// A real frame showing `picture` is presented at `now`.
    pub fn real_frame(&mut self, now: Instant, picture: Picture) -> Step {
        if self.mode == Mode::Off {
            return Step::Off;
        }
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

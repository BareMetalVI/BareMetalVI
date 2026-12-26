//! `BAREMETAL_TRACE_GPU_FAILS=encoders`: which encoder a command buffer was in that the GPU failed,
//! never ended or took long over.
//!
//! The GPU writes the time at the start and the end of every encoder ([`Samples`]): one with a start
//! and no end is where a command buffer failed. The times can be read only when the command buffer
//! has ended (M5 Pro, macOS 27.2), so of one that never ends the line names the buffer, not the
//! encoder. A `gpu watch` line is written for
//! - a command buffer Metal fails, with Metal's own report on each encoder;
//! - one that ran for [`SLOW`] or longer;
//! - the first one Metal has not reported on, when the host finds its work stuck ([`stuck`]).
//!
//! `=times` leaves Metal's report out: asking for it changes how the GPU runs the work, and may hide
//! a hang (docs/hang-notes.md). Both keep recording for the encode thread on and add nothing up. With
//! `=encoders/2` or `=times/2` every second frame is watched, so one run shows the cost; that needs
//! `BAREMETAL_TRACE_FRAME_TIME`, which ends the frames. With `BAREMETAL_PASS_TIMING=summary` the
//! watch reads the frames the summary samples; with `BAREMETAL_PASS_TIMING=1` there is none.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::{Class, Facts, Filed, NAMES, Programs, Samples};
use crate::frame_time::host_clock;

/// How many seconds on the GPU make a command buffer slow. In play the longest take 0.01 to 0.02.
const SLOW: f64 = 0.06;
/// How many command buffers that ended a run tells of.
const MOST: u32 = 200;

/// What the switch asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Asked {
    /// One frame in this many is watched.
    pub(crate) every: u64,
    /// Metal reports on each encoder too.
    pub(crate) status: bool,
}

/// The watch the switch asks for, if any.
pub(crate) fn asked() -> Option<Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    *ASKED.get_or_init(|| parse(&std::env::var("BAREMETAL_TRACE_GPU_FAILS").ok()?))
}

fn parse(v: &str) -> Option<Asked> {
    let (name, every) = v.trim().split_once('/').unwrap_or((v.trim(), "1"));
    let status = match name {
        "encoders" => true,
        "times" => false,
        _ => return None,
    };
    let every = every.parse().ok().filter(|&n| n > 0).unwrap_or(1);
    Some(Asked { every, status })
}

/// A command buffer that is about to be committed.
#[derive(Clone)]
pub(super) struct Watched {
    serial: u64,
    /// When that was, in the samples' clock.
    since: u64,
    samples: Arc<Samples>,
}

/// Those that Metal has not reported on, oldest first.
static FLYING: Mutex<Vec<Watched>> = Mutex::new(Vec::new());

fn flying() -> MutexGuard<'static, Vec<Watched>> {
    FLYING.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Watched {
    pub(super) fn new(serial: u64, samples: Arc<Samples>) -> Self {
        let watched = Self {
            serial,
            since: host_clock(),
            samples,
        };
        flying().push(watched.clone());
        watched
    }

    /// Whether an encoder has begun and not ended, and how far the GPU has come.
    fn told(&self) -> (bool, String) {
        let Filed::Classed { passes, missed, .. } = &self.samples.filed else {
            return (false, String::new());
        };
        let ticks = self.samples.ticks(4 * passes.len());
        told(
            passes,
            *missed,
            (self.since, &ticks),
            &NAMES.lock().unwrap_or_else(PoisonError::into_inner),
        )
    }

    /// Metal reported on it, as `done`.
    pub(super) fn landed(&self, done: &ProtocolObject<dyn MTLCommandBuffer>) {
        flying().retain(|f| f.serial != self.serial);
        let (ran, error) = (done.GPUEndTime() - done.GPUStartTime(), done.error());
        let how = match &error {
            Some(e) => format!("failed ({})", e.localizedDescription()),
            None if ran >= SLOW => "was slow".to_string(),
            None => return,
        };
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < MOST {
            let states = error.map_or_else(Vec::new, |e| crate::gfx::encoder_states(&e));
            let states = states.iter().map(|s| s.0).collect::<Vec<_>>();
            tracing::warn!(
                "gpu watch: command buffer #{} {how}, {:.1} ms on the GPU; {}{}",
                self.serial,
                ran * 1e3,
                self.told().1,
                reported(&states)
            );
        }
    }
}

/// The host's work is stuck: tells where the GPU stands, again only once it has moved.
pub(crate) fn stuck() {
    let Some((serial, text)) = standing(Duration::from_secs(1)) else {
        return;
    };
    static TOLD: Mutex<(u64, String)> = Mutex::new((0, String::new()));
    let mut told = TOLD.lock().unwrap_or_else(PoisonError::into_inner);
    if *told != (serial, text.clone()) {
        tracing::warn!("gpu watch: command buffer #{serial} has not ended; {text}");
        *told = (serial, text);
    }
}

/// The first command buffer in flight for `age` or longer with an encoder that has not ended, or
/// the first of all if none has one: its serial, and how far the GPU has come in it.
fn standing(age: Duration) -> Option<(u64, String)> {
    let made_by = host_clock().saturating_sub(age.as_nanos() as u64);
    let waiting: Vec<_> = flying()
        .iter()
        .filter(|f| f.since <= made_by)
        .cloned()
        .collect();
    let mut told = waiting.iter().map(|f| (f.serial, f.told()));
    let first = told.next()?;
    let at = if first.1.0 {
        first
    } else {
        told.find(|t| t.1.0).unwrap_or(first)
    };
    Some((at.0, at.1.1))
}

/// Each encoder, in ms from the first start: when a stage began, `+` how long it ran, `+?` if it has
/// not ended. A render pass has its vertex stage first, then its fragment stage. A time before `since`
/// is another command buffer's, left in the memory.
fn told(
    passes: &[(Class, Facts, Programs)],
    missed: usize,
    (since, ticks): (u64, &[u64]),
    names: &BTreeMap<usize, String>,
) -> (bool, String) {
    let at = |i: usize| {
        ticks
            .get(i)
            .copied()
            .filter(|&t| t >= since && t != u64::MAX)
    };
    let first = (0..4 * passes.len()).filter_map(at).min().unwrap_or(0);
    let ms = |from: u64, to: u64| to.saturating_sub(from) as f64 / 1e6;
    let (mut all, mut running, mut ended) = (Vec::new(), Vec::new(), 0);
    for (i, (class, facts, programs)) in passes.iter().enumerate() {
        let stages: Vec<_> = [4 * i, 4 * i + 2]
            .into_iter()
            .filter_map(|s| Some((at(s)?, at(s + 1))))
            .collect();
        if stages.is_empty() {
            continue;
        }
        let mut line = format!("#{i} {class}, {}", facts.jobs);
        let _ = match facts.refits {
            Some(refits) => write!(line, " builds, {refits} of them refits"),
            None => write!(line, " jobs"),
        };
        for (n, (program, _)) in programs.iter().enumerate() {
            let sep = if n == 0 { "" } else { " .." };
            let _ = match names.get(program) {
                Some(name) => write!(line, "{sep} {name}"),
                None => write!(line, "{sep} {program:#x}"),
            };
        }
        for &(start, end) in &stages {
            let _ = match end {
                Some(end) => write!(line, " {:.2}+{:.2}", ms(first, start), ms(start, end)),
                None => write!(line, " {:.2}+?", ms(first, start)),
            };
        }
        if stages.iter().all(|s| s.1.is_some()) {
            ended += 1;
        } else {
            running.push(line.clone());
        }
        all.push(line);
    }
    let text = format!(
        "encoders {}, begun {}, ended {ended}, without times {missed}; running [{}]; all [{}]",
        passes.len(),
        all.len(),
        running.join(" | "),
        all.join(" | ")
    );
    (!running.is_empty(), text)
}

/// Metal's report on the encoders of a failed command buffer, in their order.
fn reported(states: &[&str]) -> String {
    let mut text = String::new();
    let mut from = 0;
    for run in states.chunk_by(|a, b| a == b) {
        let sep = if from == 0 { "; Metal says:" } else { "," };
        let _ = write!(text, "{sep} #{from}-{} {}", from + run.len() - 1, run[0]);
        from += run.len();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_asks_for_the_watch_by_two_names() {
        let asked = |every, status| Some(Asked { every, status });
        let values = [
            "encoders",
            " times ",
            "encoders/2",
            "times/0",
            "times/x",
            "names",
            "1",
            "",
        ]
        .map(parse);
        assert_eq!(
            values,
            [
                asked(1, true),
                asked(1, false),
                asked(2, true),
                asked(1, false),
                asked(1, false),
                None,
                None,
                None
            ]
        );
    }

    #[test]
    fn the_line_names_what_has_begun_and_not_ended() {
        let names = BTreeMap::from([(1, "cull".to_string()), (2, "skin".to_string())]);
        let render = Class::Render {
            size: (8, 8),
            colors: 1,
            depth: true,
            samples: 1,
            draws: true,
        };
        let passes = [
            (Class::compute(3), Facts::jobs(3), vec![(1, 1), (2, 1)]),
            (
                Class::Bottoms,
                Facts {
                    refits: Some(62),
                    ..Facts::jobs(67)
                },
                vec![],
            ),
            (render, Facts::jobs(5), vec![(9, 1)]),
            (Class::Gates, Facts::jobs(1), vec![]),
        ];
        let mut ticks = [0; 16];
        ticks[..2].copy_from_slice(&[7_000_000, 8_500_000]);
        ticks[4..6].copy_from_slice(&[9_000_000, u64::MAX]);
        ticks[12..14].copy_from_slice(&[5_000_000, 5_500_000]);
        let (stands, text) = told(&passes, 0, (6_000_000, &ticks), &names);
        assert!(stands);
        let builds = "#1 structure bottoms, 67 builds, 62 of them refits 2.00+?";
        assert_eq!(
            text,
            format!(
                "encoders 4, begun 2, ended 1, without times 0; running [{builds}]; all [#0 compute 2-9, 3 jobs cull .. skin 0.00+1.50 | {builds}]"
            )
        );
        ticks[5] = 9_250_000;
        ticks[8..12].copy_from_slice(&[9_500_000, 9_750_000, 9_600_000, 11_000_000]);
        let (stands, text) = told(&passes, 1, (6_000_000, &ticks), &names);
        assert!(!stands, "the last encoder has not begun: {text}");
        assert!(
            text.starts_with("encoders 4, begun 3, ended 3, without times 1; running []; "),
            "{text}"
        );
        assert!(
            text.ends_with("| #2 render 8x8 1c+d, 5 jobs 0x9 2.50+0.25 2.60+1.40]"),
            "{text}"
        );
    }

    #[test]
    fn metals_report_is_told_in_runs() {
        assert_eq!(reported(&[]), "");
        let states = ["Completed", "Completed", "Faulted", "Pending", "Pending"];
        assert_eq!(
            reported(&states),
            "; Metal says: #0-1 Completed, #2-2 Faulted, #3-4 Pending"
        );
    }
}

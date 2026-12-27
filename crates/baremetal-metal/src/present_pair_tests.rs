//! The decision table of [`PresentPair`], one test per row, on made-up present times.

use super::*;

const PICTURE: Picture = Picture {
    size: [1920, 1080],
    format: 70,
    input: None,
};

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// A pair in `mode` fed real frames at the given milliseconds; returns each step.
fn feed(pair: &mut PresentPair, start: Instant, times: &[u64]) -> Vec<Step> {
    times
        .iter()
        .map(|t| pair.real_frame(start + ms(*t), PICTURE))
        .collect()
}

#[test]
fn the_switch_values_parse_and_others_are_refused() {
    assert_eq!(Mode::parse(None), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("")), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("off")), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("0")), Ok(Mode::Off));
    assert_eq!(Mode::parse(Some("check")), Ok(Mode::Check));
    assert_eq!(Mode::parse(Some("on")), Ok(Mode::On));
    assert_eq!(Mode::parse(Some("1")), Ok(Mode::On));
    assert_eq!(Mode::parse(Some("scene")), Ok(Mode::Scene));
    let err = Mode::parse(Some("yes")).unwrap_err();
    assert!(err.contains("yes") && err.contains("check"), "{err}");
}

#[test]
fn off_does_nothing_and_counts_nothing() {
    let mut pair = PresentPair::new(Mode::Off);
    let steps = feed(&mut pair, Instant::now(), &[0, 100, 200, 300]);
    assert!(steps.iter().all(|s| *s == Step::Off), "{steps:?}");
    assert_eq!(pair.counters, Counters::default());
}

#[test]
fn the_first_frame_is_only_kept() {
    let mut pair = PresentPair::new(Mode::On);
    assert_eq!(pair.real_frame(Instant::now(), PICTURE), Step::Keep);
    assert_eq!(pair.counters.real, 1);
    assert_eq!(pair.counters.encodes, 0);
    assert_eq!(pair.counters.resets, 1);
}

#[test]
fn the_second_frame_encodes_with_a_reset() {
    let mut pair = PresentPair::new(Mode::On);
    let steps = feed(&mut pair, Instant::now(), &[0, 100]);
    assert_eq!(
        steps[1],
        Step::Encode {
            reset: true,
            delta: ms(100),
            ready: false
        }
    );
    assert_eq!(pair.counters.encodes, 1);
    assert_eq!(pair.counters.warm_up, 1);
}

/// MetalFX returns the current picture for the reset encode and the one after it (measured in
/// `metalfx_interpolate_tests`): only the third encode is a real midpoint.
#[test]
fn two_warm_up_encodes_are_not_ready_and_the_third_is() {
    let mut pair = PresentPair::new(Mode::On);
    let steps = feed(&mut pair, Instant::now(), &[0, 100, 200, 300, 400]);
    let ready: Vec<_> = steps
        .iter()
        .map(|s| match s {
            Step::Encode { ready, .. } => *ready,
            _ => false,
        })
        .collect();
    assert_eq!(ready, vec![false, false, false, true, true]);
    assert_eq!(pair.counters.encodes, 4);
    assert_eq!(pair.counters.warm_up, 2);
    assert_eq!(pair.counters.ready, 2);
}

#[test]
fn the_half_interval_is_half_the_median_of_the_last_four_gaps() {
    let mut pace = Pace::default();
    let t = Instant::now();
    // Gaps 100, 60, 140, 100.
    for at in [0, 100, 160, 300, 400] {
        pace.note(t + ms(at));
    }
    // Last four gaps: 100, 60, 140, 100 -> sorted 60, 100, 100, 140, median 100.
    assert_eq!(pace.interval().map(|all| all / 2), Some(ms(50)));
    // Two more gaps of 40 push out the oldest two (100, 60): 140, 100, 40, 40 -> median 70.
    pace.note(t + ms(440));
    pace.note(t + ms(480));
    assert_eq!(pace.interval().map(|all| all / 2), Some(ms(35)));
}

#[test]
fn there_is_no_pace_until_two_gaps() {
    let mut pace = Pace::default();
    let t = Instant::now();
    assert_eq!(pace.interval().map(|all| all / 2), None);
    pace.note(t);
    assert_eq!(pace.interval().map(|all| all / 2), None);
    pace.note(t + ms(100));
    assert_eq!(pace.interval().map(|all| all / 2), None);
    pace.note(t + ms(200));
    assert_eq!(pace.interval().map(|all| all / 2), Some(ms(50)));
}

/// A gap over [`STALL`] (loading, a pause): the history is dropped and the warm-up starts again.
#[test]
fn a_long_stall_resets() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let steps = feed(&mut pair, t, &[700, 800, 900, 1000, 1100]);
    assert_eq!(
        steps[0],
        Step::Encode {
            reset: true,
            delta: STALL,
            ready: false
        }
    );
    assert!(
        matches!(
            steps[1],
            Step::Encode {
                reset: false,
                ready: false,
                ..
            }
        ),
        "{:?}",
        steps[1]
    );
    // The third encode after the reset: ready again.
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: false,
            delta: ms(100),
            ready: true
        }
    );
    assert_eq!(steps[3], steps[2]);
    assert_eq!(pair.counters.resets, 2);
    assert_eq!(pair.counters.stalls, 1);
}

#[test]
fn a_size_change_drops_the_previous_picture() {
    let mut pair = PresentPair::new(Mode::Check);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let small = Picture {
        size: [1280, 720],
        ..PICTURE
    };
    assert_eq!(pair.real_frame(t + ms(400), small), Step::Keep);
    assert_eq!(
        pair.real_frame(t + ms(500), small),
        Step::Encode {
            reset: true,
            delta: ms(100),
            ready: false
        }
    );
    assert_eq!(pair.counters.resets, 2);
}

#[test]
fn a_format_change_drops_the_previous_picture() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let hdr = Picture {
        format: 90,
        ..PICTURE
    };
    assert_eq!(pair.real_frame(t + ms(400), hdr), Step::Keep);
    assert!(matches!(
        pair.real_frame(t + ms(500), hdr),
        Step::Encode { reset: true, .. }
    ));
}

/// A cut the caller knows of (a camera cut, a menu): the next encode resets.
#[test]
fn a_scene_cut_resets_the_next_encode() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    pair.reset();
    let steps = feed(&mut pair, t, &[400, 500, 600]);
    assert_eq!(
        steps[0],
        Step::Encode {
            reset: true,
            delta: ms(100),
            ready: false
        }
    );
    assert!(matches!(steps[1], Step::Encode { ready: false, .. }));
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: false,
            delta: ms(100),
            ready: true
        }
    );
}

/// A frame `scene` does not know the parts of is counted and not kept: the next ones start anew.
#[test]
fn a_frame_without_inputs_drops_the_history() {
    let mut pair = PresentPair::new(Mode::Scene);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    assert_eq!(pair.skip(t + ms(400)), ms(100));
    let steps = feed(&mut pair, t, &[500, 600, 700, 800]);
    assert_eq!(steps[0], Step::Keep);
    let ready = |s: &Step| matches!(s, Step::Encode { ready: true, .. });
    assert_eq!(steps[1..].iter().map(ready).collect::<Vec<_>>(), [false, false, true]);
    let c = pair.counters;
    assert_eq!((c.real, c.no_inputs, c.encodes, c.stalls), (9, 1, 6, 0));
}

/// `check` decides as `on` does (so its counters say what `on` would show) but never shows.
#[test]
fn check_is_ready_as_on() {
    let t = Instant::now();
    let mut check = PresentPair::new(Mode::Check);
    let mut on = PresentPair::new(Mode::On);
    let times = [0, 100, 200, 300, 400];
    assert_eq!(feed(&mut check, t, &times), feed(&mut on, t, &times));
    assert_eq!(check.counters, on.counters);
}

/// MetalFX takes the seconds between the two pictures; after a stall that is capped.
#[test]
fn the_delta_is_the_gap_capped_at_the_stall() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    let steps = feed(&mut pair, t, &[0, 33, 5033]);
    assert_eq!(
        steps[1],
        Step::Encode {
            reset: true,
            delta: ms(33),
            ready: false
        }
    );
    assert_eq!(
        steps[2],
        Step::Encode {
            reset: true,
            delta: STALL,
            ready: false
        }
    );
}

/// A hard cut found in the pictures (the GPU's difference, read a frame later): counted, and the
/// next encode resets and warms up again, as for a cut the caller knows of.
#[test]
fn a_detected_cut_is_counted_and_resets_the_next_encode() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let before = pair.counters.resets;
    pair.cut();
    let steps = feed(&mut pair, t, &[400, 500, 600]);
    assert!(matches!(steps[0], Step::Encode { reset: true, ready: false, .. }), "{steps:?}");
    assert!(matches!(steps[1], Step::Encode { ready: false, .. }));
    assert!(matches!(steps[2], Step::Encode { ready: true, .. }));
    assert_eq!((pair.counters.cuts, pair.counters.resets), (1, before + 1));
}

/// A cut in the frame after a stall is one reset, two reasons.
#[test]
fn a_cut_after_a_stall_is_one_reset() {
    let mut pair = PresentPair::new(Mode::On);
    let t = Instant::now();
    feed(&mut pair, t, &[0, 100, 200, 300]);
    let before = pair.counters.resets;
    feed(&mut pair, t, &[1000]);
    pair.cut();
    pair.cut();
    feed(&mut pair, t, &[1100]);
    assert_eq!((pair.counters.cuts, pair.counters.stalls), (2, 1));
    assert_eq!(pair.counters.resets, before + 2, "the stall's, and one for the cuts");
}

#[test]
fn a_difference_above_the_threshold_is_a_cut() {
    assert!(!is_cut(0.0));
    assert!(!is_cut(CUT));
    assert!(is_cut(CUT + 0.01));
    assert!(is_cut(1.0));
    assert!(!is_cut(f32::NAN), "an unknown difference is no cut");
}

/// What goes on screen, in ms from the start: the generated picture of a pair or its real one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shown {
    Generated(usize, u64),
    Real(usize, u64),
}
use Shown::{Generated, Real};

impl Shown {
    fn at(self) -> u64 {
        let (Generated(_, at) | Real(_, at)) = self;
        at
    }
}

/// What the drawable worker does with pairs the GPU finished at `done` (ms), told 1 ms later.
fn play(done: &[u64]) -> Vec<Shown> {
    let start = Instant::now();
    let since = |t: Instant| (t - start).as_millis() as u64;
    let (mut spacing, mut shown) = (Spacing::default(), Vec::new());
    for (n, at) in done.iter().enumerate() {
        let now = start + ms(at + 1);
        if let Some(due) = spacing.due().filter(|due| *due <= now) {
            shown.push(Real(spacing.real(due).unwrap(), since(due)));
        }
        let (before, stands) = spacing.finished(n, start + ms(*at), now, 1);
        shown.extend(before.map(|n| Real(n, at + 1)));
        shown.extend(stands.map(|_| Generated(n, at + 1)));
        // Half an interval at most, and it was told 1 ms late.
        assert!(spacing.due().unwrap() <= now + STALL / 2);
    }
    let due = spacing.due().unwrap();
    shown.push(Real(spacing.real(due).unwrap(), since(due)));
    // Whatever the times: each real picture once, in order, none before the GPU finished it, and
    // no later than the next pair is finished: at most one waits.
    let real: Vec<_> = shown.iter().filter(|s| matches!(s, Real(..))).collect();
    assert_eq!(real.len(), done.len());
    for (n, r) in real.iter().enumerate() {
        assert!(matches!(r, Real(m, _) if *m == n), "{shown:?}");
        assert!(r.at() > done[n] && done.get(n + 1).is_none_or(|next| r.at() <= next + 1), "{shown:?}");
    }
    assert!(shown.is_sorted_by_key(|s| s.at()), "{shown:?}");
    shown
}

/// The times from each generated picture to its real one.
fn gaps(shown: &[Shown]) -> Vec<u64> {
    let pairs = shown.windows(2).filter(|w| matches!(w, [Generated(a, _), Real(b, _)] if a == b));
    pairs.map(|w| w[1].at() - w[0].at()).collect()
}

/// Finish times with these gaps between them, from 47 ms on.
fn finished(gaps: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut at = 47;
    std::iter::once(at).chain(gaps.into_iter().map(|gap| { at += gap; at })).collect()
}

/// A GPU that finishes each pair 47 ms after the title's present call, at 40 ms a frame: a whole
/// frame behind. Timed from the call, the real picture is due before the generated one exists;
/// timed from the finish it follows half a frame later, and the next one half a frame after it.
#[test]
fn a_gpu_one_frame_behind_still_gives_even_pictures() {
    let calls: Vec<u64> = (0..20).map(|n| 40 * n).collect();
    let done: Vec<u64> = calls.iter().map(|at| at + 47).collect();
    assert!(calls.iter().zip(&done).all(|(call, done)| call + 40 / 2 < *done));
    let shown = play(&done);
    assert_eq!(gaps(&shown), [20; 18], "all but the first two, which have no pace yet");
    // From the third pair's generated picture on, 20 ms between any two pictures.
    let steady: Vec<_> = shown[2..].windows(2).map(|w| w[1].at() - w[0].at()).collect();
    assert_eq!(steady, vec![20; steady.len()], "{shown:?}");
}

/// Frames of 30 and 50 ms in turn, and frames that get slower and faster again: a generated
/// picture stands as long as meant or is left out, and no delay builds up (see [`play`]).
#[test]
fn uneven_frames_keep_the_gap_and_build_up_no_delay() {
    let shown = play(&finished((0..40).map(|n| if n % 2 == 0 { 30 } else { 50 })));
    let even = gaps(&shown);
    assert!(even.len() >= 38 && even.iter().skip(3).all(|gap| *gap == 20), "{even:?}");
    let slope = (0..80u64).map(|n| 20 + if n < 40 { n } else { 80 - n });
    let even = gaps(&play(&finished(slope)));
    assert!(even.len() >= 75 && even.iter().all(|gap| (10..=30).contains(gap)), "{even:?}");
}

/// One frame of 200 ms among those of 40: its own pair and the next are spaced as before it.
#[test]
fn one_hitch_changes_no_other_pair() {
    let shown = play(&finished((0..20).map(|n| if n == 9 { 200 } else { 40 })));
    assert_eq!(gaps(&shown), [20; 19], "{shown:?}");
}

/// After a pause over [`STALL`] the pace is learned anew; a pause is never halved.
#[test]
fn a_pause_starts_the_pace_anew() {
    let shown = play(&finished((0..12).map(|n| if n == 5 { 3000 } else { 40 })));
    assert_eq!(gaps(&shown), [20; 9], "13 pairs without the first two and the two after the pause: {shown:?}");
}

/// Three pairs at nearly the same time, as after a hitch: their real pictures are shown at once,
/// without generated ones between them, and the next pair is spaced as usual.
#[test]
fn a_burst_shows_the_real_pictures_and_catches_up() {
    let shown = play(&finished([40, 40, 40, 40, 2, 2, 40, 40, 40]));
    let burst: Vec<_> = shown.iter().filter(|s| (208..240).contains(&s.at())).collect();
    assert!(burst.iter().filter(|s| matches!(s, Generated(..))).count() <= 1, "{shown:?}");
    let last = shown.last().unwrap();
    assert!(matches!(last, Real(9, at) if at - finished([40, 40, 40, 40, 2, 2, 40, 40, 40])[9] <= 21), "{shown:?}");
}

/// A pair the worker hears of too late for its generated picture shows the real one in time.
#[test]
fn a_pair_handled_late_shows_only_the_real_picture() {
    let start = Instant::now();
    let mut spacing = Spacing::default();
    for n in 0..4 {
        spacing.finished(n, start + ms(40 * n), start + ms(40 * n), 1);
    }
    let (before, stands) = spacing.finished(4, start + ms(160), start + ms(171), 1);
    assert_eq!((before, stands), (Some(3), None));
    assert_eq!(spacing.due(), Some(start + ms(180)));
    // One without a generated picture (the warm-up) is due as any other.
    spacing.real(start + ms(180));
    assert_eq!(spacing.finished(5, start + ms(200), start + ms(200), 0), (None, None));
    assert_eq!(spacing.due(), Some(start + ms(220)));
}

/// The gap runs from the generated picture to its real one; one more than half off is late. A real
/// picture alone is no pair, and one the screen never showed spoils its pair.
#[test]
fn the_evenness_is_that_of_whole_pairs() {
    let mut even = Evenness::default();
    assert_eq!(even.take(), None);
    even.shown(1.0, None);
    // Called at 1.0, shown at 1.048 and 1.068; called at 1.04, shown back to back.
    for (at, called) in [(1.048, 1.0), (1.088, 1.04)] {
        even.shown(at, Some((called, 0.02)));
        even.shown(if called == 1.0 { 1.068 } else { 1.088 }, None);
    }
    even.shown(1.128, Some((1.08, 0.02)));
    even.shown(0.0, None);
    let m = even.take().unwrap();
    assert!((m.lag_ms - 48.0).abs() < 0.01 && (m.gap_ms - 10.0).abs() < 0.01, "{m:?}");
    assert_eq!((m.late, m.unseen), (1, 1));
    assert_eq!(even.take(), None, "nothing shown since");
}

/// What the worker shows of pairs with `made` generated pictures, finished at `done` (ms) and told 1 ms
/// later: the pair, its picture (`made`: the real one) and when. And how many were left out.
fn play_many(done: &[u64], made: usize) -> (Vec<(usize, usize, f64)>, u64) {
    let start = Instant::now();
    let since = |t: Instant| (t - start).as_secs_f64() * 1e3;
    let (mut spacing, mut shown) = (Spacing::default(), Vec::new());
    let wait = |spacing: &mut Spacing<usize>, until: Option<Instant>, shown: &mut Vec<_>| {
        while let Some(due) = spacing.due().filter(|due| until.is_none_or(|until| *due <= until)) {
            let (n, which) = spacing.next(due).unwrap();
            shown.push((n, which.map_or(made, |(k, _)| k), since(due)));
        }
    };
    for (n, at) in done.iter().enumerate() {
        let now = start + ms(at + 1);
        wait(&mut spacing, Some(now), &mut shown);
        let (before, stands) = spacing.finished(n, start + ms(*at), now, made);
        shown.extend(before.map(|n| (n, made, since(now))));
        shown.extend(stands.map(|_| (n, 0, since(now))));
    }
    wait(&mut spacing, None, &mut shown);
    let real: Vec<_> = shown.iter().filter(|s| s.1 == made).map(|s| s.0).collect();
    assert_eq!(real, (0..done.len()).collect::<Vec<_>>(), "each real picture once, in order");
    assert!(shown.is_sorted_by(|a, b| (a.0, a.1) < (b.0, b.1) && a.2 <= b.2), "{shown:?}");
    assert_eq!(shown.len() - done.len() + spacing.left_out as usize, made * done.len(), "{shown:?}");
    (shown, spacing.left_out)
}

/// 3 and 4 pictures a real frame of 48 ms: each stands 16 or 12 ms, across the real ones too.
#[test]
fn three_and_four_pictures_are_spread_evenly() {
    let done = finished([48; 20]);
    for made in [2, 3] {
        let (shown, left_out) = play_many(&done, made);
        assert_eq!(left_out, 2 * made as u64, "the first two pairs have no pace yet");
        let step = 48.0 / (made + 1) as f64;
        for w in shown[2..].windows(2) {
            assert!((w[1].2 - w[0].2 - step).abs() < 0.01, "{made}: {w:?}");
        }
    }
}

/// Real frames of 40 and 56 ms in turn, one of 200, and three at once: no picture stands for less than half
/// its time but a real one that the next pair pushes on, and the real one is never held back.
#[test]
fn uneven_frames_leave_generated_pictures_out_but_no_real_one() {
    let (shown, left_out) = play_many(&finished((0..40).map(|n| if n % 2 == 0 { 40 } else { 56 })), 3);
    assert!(left_out <= 6 + 40, "{left_out}: {shown:?}");
    for w in shown[2..].windows(2).filter(|w| w[0].0 == w[1].0) {
        assert!((5.9..=18.1).contains(&(w[1].2 - w[0].2)), "{w:?}");
    }
    let done = finished([48, 48, 48, 48, 200, 2, 2, 48, 48, 48]);
    let (shown, _) = play_many(&done, 3);
    let last = shown.last().unwrap();
    assert!(last.2 - done[10] as f64 <= 37.1, "no delay is left: {shown:?}");
}

/// A worker that comes late shows the picture that is due now, not all it missed.
#[test]
fn pictures_whose_time_is_over_are_left_out() {
    let start = Instant::now();
    let mut spacing = Spacing::default();
    for n in 0..4 {
        spacing.finished(n, start + ms(48 * n), start + ms(48 * n), 3);
    }
    spacing.left_out = 0;
    // Pair 3 at 144: due at 156, 168 and the real one at 180.
    assert_eq!(spacing.next(start + ms(169)), Some((3, Some((2, ms(12))))));
    assert_eq!((spacing.left_out, spacing.due()), (1, Some(start + ms(180))));
    assert_eq!(spacing.next(start + ms(180)), Some((3, None)));
    assert_eq!((spacing.left_out, spacing.due()), (1, None));
}

#[test]
fn no_more_pictures_are_made_than_the_screen_shows() {
    let at = |factor, interval, hz: f64| per_real(factor, Some(ms(interval)), Some(1.0 / hz));
    // 20 real pictures a second: six refreshes of 120, three of 60.
    assert_eq!([3, 4].map(|f| at(f, 50, 120.0)), [3, 4]);
    assert_eq!([3, 4].map(|f| at(f, 50, 60.0)), [3, 3]);
    // 30 a second: four of 120, two of 60. 50 a second: 2.4 of 120.
    assert_eq!([3, 4].map(|f| at(f, 33, 120.0)), [3, 4]);
    assert_eq!([3, 4].map(|f| at(f, 33, 60.0)), [2, 2]);
    assert_eq!([3, 4].map(|f| at(f, 20, 120.0)), [2, 2]);
    // Never fewer than without the factor; all of them without a window; two before there is a pace.
    assert_eq!(at(2, 10, 60.0), 2);
    assert_eq!((per_real(4, Some(ms(50)), None), per_real(4, None, Some(0.01))), (4, 2));
    assert_eq!([" 2", "", "3", "4"].map(parse_factor), [Ok(2), Ok(2), Ok(3), Ok(4)]);
    assert!(parse_factor("5").unwrap_err().contains('5'));
    assert_eq!(["", "75", " 100"].map(parse_made_size), [Ok(100), Ok(75), Ok(100)]);
    assert!(["49", "101", "x"].iter().all(|v| parse_made_size(v).is_err()));
}

/// With several generated pictures the gaps between all of them count, the lag to the first.
#[test]
fn the_evenness_counts_every_step_of_a_pair() {
    let mut even = Evenness::default();
    for (at, made) in [(1.050, true), (1.062, true), (1.086, true), (1.098, false)] {
        even.shown(at, made.then_some((1.0, 0.012)));
    }
    let m = even.take().unwrap();
    assert!((m.lag_ms - 50.0).abs() < 0.01 && (m.gap_ms - 16.0).abs() < 0.01, "{m:?}");
    assert_eq!(m.late, 1);
}

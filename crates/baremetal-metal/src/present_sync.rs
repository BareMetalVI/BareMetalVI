//! `BAREMETAL_DISPLAY_SYNC`: whether a picture waits for the screen's next refresh, and the log
//! line that shows what came of it.
//!
//! In full screen macOS puts the layer's pictures straight on the display, and most of the time a
//! window's too: there 43 of 53 stretches without the wait had pictures come up at any time. Without
//! the wait one takes the other's place in the middle of a refresh, and the screen shows the upper
//! part of the old picture over the lower part of the new one. The compositor, which has a window in
//! the other stretches, takes whole pictures at a refresh either way.

use objc2::msg_send;
use objc2_quartz_core::CAMetalLayer;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether an A/B phase turned the wait off. It cannot turn it on: on is what the run was started
/// with.
static OFF: AtomicBool = AtomicBool::new(false);

pub fn set_display_sync(on: Option<bool>) {
    OFF.store(on == Some(false), Relaxed);
}

/// Whether the run was started with the wait. Only then are the pictures' times on screen logged.
pub(crate) fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::DISPLAY_SYNC.on())
}

/// Whether pictures wait now.
pub(crate) fn wanted() -> bool {
    launched() && !OFF.load(Relaxed)
}

/// Has the layer wait or not, and logs it. By the thread that takes its drawables, between two.
pub(crate) fn set(layer: &CAMetalLayer, on: bool) {
    // SAFETY: a plain BOOL property of CAMetalLayer.
    let _: () = unsafe { msg_send![layer, setDisplaySyncEnabled: on] };
    // SAFETY: as above.
    let on: bool = unsafe { msg_send![layer, displaySyncEnabled] };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    // Those counted so far came up the other way.
    seen.log();
    seen.waits = on;
    tracing::info!(on, "present: waiting for the screen's refresh");
}

/// The window's screen, as its event loop says.
#[derive(Clone, Copy, Default, PartialEq)]
struct Screen {
    /// Whether the window fills it as a full-screen space.
    full: bool,
    /// Its shortest refresh, in seconds.
    refresh: f64,
    /// Its refreshes come at multiples of this. Shorter than one where the rate varies.
    step: f64,
}

/// Tells the presents whether the window is in full screen, and how its screen refreshes
/// (`minimumRefreshInterval` and `displayUpdateGranularity` of its `NSScreen`).
pub fn set_window_screen(full: bool, refresh: f64, step: f64) {
    let screen = Screen {
        full,
        refresh,
        step,
    };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.screen != Some(screen) {
        seen.log();
        seen.screen = Some(screen);
        tracing::info!(
            full_screen = full,
            hz = format_args!("{:.1}", 1.0 / refresh),
            step_ms = format_args!("{:.2}", step * 1e3),
            "present: the window's screen"
        );
    }
}

/// The shortest refresh of the window's screen, in seconds; `None` without a window.
pub(crate) fn refresh() -> Option<f64> {
    let screen = SEEN.lock().unwrap_or_else(|e| e.into_inner()).screen;
    screen.map(|s| s.refresh).filter(|refresh| *refresh > 0.0)
}

/// Pictures per log line.
const LOG_EVERY: u32 = 128;

static SEEN: Mutex<Seen> = Mutex::new(Seen::new());

/// A picture came on screen at `at` (`presentedTime`; 0: it never did). The title asked for it at
/// `called`; `None` for a generated one.
pub(crate) fn seen(at: f64, called: Option<f64>) {
    if launched() {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        seen.note(at, called);
        if seen.pictures + seen.unseen >= LOG_EVERY {
            seen.log();
        }
    }
}

/// The pictures that came on screen since the last log line. Times are seconds of the host clock.
struct Seen {
    screen: Option<Screen>,
    /// Whether the layer waits.
    waits: bool,
    /// When the last one came up; 0 before the first.
    last: f64,
    pictures: u32,
    /// How many of them stood for one refresh, two, three, and more.
    stood: [u32; 4],
    /// How far the times between them were off whole steps of the screen, summed.
    off: f64,
    /// Those that never came up.
    unseen: u32,
    /// The title's own among them, and the time from its present calls to them, summed.
    real: u32,
    lag: f64,
}

impl Seen {
    const fn new() -> Self {
        Self {
            screen: None,
            waits: false,
            last: 0.0,
            pictures: 0,
            stood: [0; 4],
            off: 0.0,
            unseen: 0,
            real: 0,
            lag: 0.0,
        }
    }

    fn note(&mut self, at: f64, called: Option<f64>) {
        if at <= 0.0 {
            self.unseen += 1;
            return;
        }
        if let Some(called) = called {
            self.real += 1;
            self.lag += at - called;
        }
        let gap = at - std::mem::replace(&mut self.last, at);
        // Not the first one, nor one after a pause.
        if let Some(screen) = self.screen.filter(|s| s.step > 0.0 && gap < 0.25) {
            self.pictures += 1;
            let refreshes = (gap / screen.refresh).round() as usize;
            self.stood[refreshes.clamp(1, 4) - 1] += 1;
            self.off += (gap - (gap / screen.step).round() * screen.step).abs();
        }
    }

    /// Off whole steps by a quarter of one on average: pictures come up at any time. By next to
    /// nothing: each at a refresh.
    fn line(&self) -> Option<String> {
        let screen = self.screen.filter(|_| self.pictures > 0)?;
        let mean = |sum: f64, n: u32| sum * 1e3 / f64::from(n.max(1));
        let [one, two, three, more] = self.stood;
        Some(format!(
            "display sync: on={} full_screen={} hz={:.0} pictures={} stood=1:{one},2:{two},3:{three},more:{more} \
             off_ms={:.2} step_ms={:.2} unseen={} real={} real_lag_ms={:.1}",
            self.waits,
            screen.full,
            1.0 / screen.refresh,
            self.pictures,
            mean(self.off, self.pictures),
            screen.step * 1e3,
            self.unseen,
            self.real,
            mean(self.lag, self.real),
        ))
    }

    /// Logs the line and starts the next.
    fn log(&mut self) {
        if let Some(line) = self.line() {
            tracing::info!("{line}");
        }
        *self = Self {
            screen: self.screen,
            waits: self.waits,
            last: self.last,
            ..Self::new()
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on_screen(times: &[f64], step: f64) -> String {
        let mut seen = Seen::new();
        seen.screen = Some(Screen {
            full: true,
            refresh: 1.0 / 60.0,
            step,
        });
        for &at in times {
            seen.note(at, None);
        }
        seen.line().unwrap()
    }

    /// 48 pictures a second at 60 refreshes: three stand for one and the fourth for two. All of
    /// them come up at a refresh, whatever the time of the first.
    #[test]
    fn pictures_at_refreshes_are_told_from_pictures_at_any_time() {
        let refresh = 1.0 / 60.0;
        let mut at = 1000.0037;
        let mut times = vec![at];
        for n in 0..40 {
            at += if n % 4 == 3 { 2.0 * refresh } else { refresh };
            times.push(at);
        }
        let line = on_screen(&times, refresh);
        assert!(
            line.contains("pictures=40 stood=1:30,2:10,3:0,more:0 off_ms=0.00 "),
            "{line}"
        );
        // The same pace without the wait: 20.83 ms each, 4.17 off a whole refresh.
        let times: Vec<f64> = (0..=40).map(|n| 1000.0 + f64::from(n) / 48.0).collect();
        let line = on_screen(&times, refresh);
        assert!(
            line.contains("pictures=40 stood=1:40,2:0,3:0,more:0 off_ms=4.17 "),
            "{line}"
        );
    }

    #[test]
    fn unseen_pictures_pauses_and_the_titles_own_are_counted_apart() {
        let mut seen = Seen::new();
        seen.note(5.0, None);
        assert!(seen.line().is_none(), "no window yet");
        seen.screen = Some(Screen {
            full: false,
            refresh: 0.01,
            step: 0.005,
        });
        seen.note(9.0, Some(8.95)); // after a pause
        seen.note(9.015, None); // on a step, between two refreshes
        seen.note(0.0, Some(9.0));
        seen.note(9.025, Some(8.955));
        let line = seen.line().unwrap();
        assert!(line.contains("full_screen=false hz=100 pictures=2 stood=1:1,2:1,3:0,more:0 off_ms=0.00 step_ms=5.00 "), "{line}");
        assert!(line.ends_with("unseen=1 real=2 real_lag_ms=60.0"), "{line}");
    }

    /// No drawable is taken, so this needs no GPU.
    #[test]
    fn the_layer_takes_the_wait_and_drops_it_again() {
        let layer = CAMetalLayer::new();
        for on in [false, true, false] {
            set(&layer, on);
            // SAFETY: a plain BOOL property of CAMetalLayer.
            let is: bool = unsafe { msg_send![&*layer, displaySyncEnabled] };
            assert_eq!(is, on);
        }
    }
}

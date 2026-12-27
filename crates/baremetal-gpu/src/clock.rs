//! The guest clock shared by the GPU and HLE.
//! On the native host, `BAREMETAL_CLOCK_SLOW=0.25` advances guest time at quarter speed;
//! `BAREMETAL_CLOCK_SLOW_AFTER=<seconds>` keeps real speed until that many seconds have passed.
//! A line `Clock:<rate>` in `BAREMETAL_KEYS_FILE` changes the rate while the title runs ([`set_rate`]).

use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// How far ahead a change of the rate lies, in real nanoseconds: every thread knows of it when it comes.
const LEAD: u64 = 1_000_000;

/// The rate before and after a moment, given in real and in guest nanoseconds since the start.
#[derive(Clone, Copy)]
struct Rate {
    at: u64,
    guest: u64,
    before: f64,
    after: f64,
}

impl Rate {
    /// Guest nanoseconds after `elapsed` real ones.
    /// shortcut: debug scaling rounds to f64 precision, use fixed-point scaling if long runs need nanosecond precision.
    fn guest_at(self, elapsed: u64) -> u64 {
        if elapsed < self.at {
            self.guest - ((self.at - elapsed) as f64 * self.before) as u64
        } else {
            self.guest + ((elapsed - self.at) as f64 * self.after) as u64
        }
    }
}

struct Clock {
    start: Instant,
    utc_at_start: Duration,
    /// The newest [`Rate`]. An old one is never freed, a thread may be reading it; a run has a handful.
    rate: AtomicPtr<Rate>,
    changing: Mutex<()>,
}

impl Clock {
    /// Real speed for the first `delay` nanoseconds, then `rate`.
    fn new(rate: f64, delay: u64) -> Clock {
        let rate = Rate { at: delay, guest: delay, before: 1.0, after: rate };
        Clock {
            start: Instant::now(),
            utc_at_start: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default(),
            rate: AtomicPtr::new(Box::into_raw(Box::new(rate))),
            changing: Mutex::new(()),
        }
    }

    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }

    fn guest(&self) -> u64 {
        loop {
            let rate = self.rate.load(Ordering::Acquire);
            let elapsed = self.elapsed();
            // Held up between the two, this thread would give a time by the old rate after others gave later ones by the new.
            if self.rate.load(Ordering::Acquire) == rate {
                // SAFETY: it came from `Box::into_raw` and is never freed.
                return unsafe { *rate }.guest_at(elapsed);
            }
        }
    }

    fn set(&self, rate: f64) {
        let _one = self.changing.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as in `guest`.
        let old = unsafe { *self.rate.load(Ordering::Acquire) };
        let now = self.elapsed();
        let at = if now < old.at { old.at.min(now + LEAD) } else { now + LEAD };
        let before = if at <= old.at { old.before } else { old.after };
        let new = Rate { at, guest: old.guest_at(at), before, after: rate };
        self.rate.store(Box::into_raw(Box::new(new)), Ordering::Release);
    }
}

static CLOCK: LazyLock<Clock> = LazyLock::new(|| {
    let setting = |name| std::env::var(name).ok().and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0);
    let rate = setting("BAREMETAL_CLOCK_SLOW").unwrap_or(1.0);
    Clock::new(rate, setting("BAREMETAL_CLOCK_SLOW_AFTER").map_or(0, |s| (s * 1e9) as u64))
});

/// Capture the origin before starting the native title.
pub fn initialize() {
    LazyLock::force(&CLOCK);
}

/// Lets guest time go on at `rate` from now on; it never jumps and never goes back. The run scripts look for the line it logs.
pub fn set_rate(rate: f64) {
    CLOCK.set(rate);
    tracing::warn!("title clock: rate {rate} from {} s of its time on", counter() / NANOS_PER_SECOND);
}

pub fn counter_frequency() -> u64 {
    NANOS_PER_SECOND
}

pub fn counter() -> u64 {
    CLOCK.guest()
}

/// Guest time as an `Instant`: `Instant::now()` while the rate is 1.
pub fn now() -> Instant {
    CLOCK.start + Duration::from_nanos(counter())
}

#[cfg(test)]
#[test]
fn the_slow_clock_starts_after_its_delay() {
    let slow = |at, after| Rate { at, guest: at, before: 1.0, after };
    assert_eq!(slow(10_000, 0.1).guest_at(5_000), 5_000);
    assert_eq!(slow(10_000, 0.1).guest_at(20_000), 11_000);
    assert_eq!(slow(0, 0.5).guest_at(10_000), 5_000);
    assert_eq!(slow(0, 1.0).guest_at(987_654_321_012_345), 987_654_321_012_345);
}

/// Six threads read while the rate goes up and down: none sees a time before one that any of them saw.
#[cfg(test)]
#[test]
fn a_change_of_the_rate_never_takes_time_back() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
    let clock = Clock::new(1.0, 3_000_000);
    let (latest, over) = (AtomicU64::new(0), AtomicBool::new(false));
    std::thread::scope(|threads| {
        for _ in 0..6 {
            threads.spawn(|| {
                while !over.load(SeqCst) {
                    let seen = latest.load(SeqCst);
                    let now = clock.guest();
                    assert!(now >= seen, "{now} after {seen}");
                    latest.fetch_max(now, SeqCst);
                }
            });
        }
        for rate in [2.0, 1.0, 8.0, 0.25, 1.5, 1.0].repeat(20) {
            clock.set(rate);
            std::thread::sleep(Duration::from_micros(700));
        }
        clock.set(8.0);
        std::thread::sleep(Duration::from_millis(2));
        let (real, guest) = (clock.elapsed(), clock.guest());
        std::thread::sleep(Duration::from_millis(20));
        let (real, guest) = (clock.elapsed() - real, clock.guest() - guest);
        assert!((7.9..8.1).contains(&(guest as f64 / real as f64)), "{guest} in {real}");
        over.store(true, SeqCst);
    });
}

/// Native UTC, projected from the same origin as QPC.
pub fn unix_time() -> Duration {
    CLOCK.utc_at_start + Duration::from_nanos(counter())
}

// shortcut: Windows HLE passes time APIs through, virtualize those APIs before enabling clock scaling on Windows.

pub(crate) fn ticks_from_counter(count: u64, frequency: u64) -> u64 {
    let ticks = u128::from(count) * u128::from(frequency) / u128::from(counter_frequency());
    ticks.min(u128::from(u64::MAX)) as u64
}

pub fn ticks(frequency: u64) -> u64 {
    ticks_from_counter(counter(), frequency)
}

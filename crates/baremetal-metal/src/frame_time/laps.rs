//! `BAREMETAL_TRACE_PLACED=1`: what a placement of a texture costs the submit thread, step by step, on the
//! frame line (`placed_*`, together about `drain_deferred`), and once a second which threads waited
//! for the title lock, and for what. Off, a step is one look at a thread local.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{FIELDS, Metric, count, enabled, nanos};

pub(super) fn on() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TRACE_PLACED) && enabled()
}

thread_local! {
    /// The end of the last step; `None` outside [`laps`], where [`lap`] does nothing.
    static LAST: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Until this drops, [`lap`] times this thread's steps.
pub struct Laps(());

pub fn laps() -> Laps {
    if on() {
        LAST.set(Some(Instant::now()));
    }
    Laps(())
}

/// Nested costs. Leave the enclosing lap's start alone.
#[inline]
pub fn placed_timer(metric: Metric) -> Option<super::Timer> {
    LAST.get().map(|_| super::Timer::new(metric))
}

impl Drop for Laps {
    fn drop(&mut self) {
        LAST.set(None);
    }
}

/// The time since the last step goes to `into`.
#[inline]
pub fn lap(into: Metric) {
    if let Some(last) = LAST.get() {
        let now = Instant::now();
        count(into, nanos(now.duration_since(last)));
        LAST.set(Some(now));
    }
}

/// A shorter wait is what an uncontended lock takes.
const WAITED: Duration = Duration::from_micros(1);

#[derive(Default)]
struct Waits {
    thread: String,
    took: Duration,
    most: Duration,
    times: u32,
}

/// By thread, and what it wanted the lock for.
static WAITS: Mutex<Option<HashMap<(u32, usize), Waits>>> = Mutex::new(None);

pub(super) fn waited(took: Duration, kind: Metric) {
    if took < WAITED || !on() {
        return;
    }
    let mut waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let waits = waits
        .get_or_insert_default()
        .entry((baremetal_platform::thread::current_id(), kind as usize))
        .or_default();
    if waits.times == 0 {
        waits.thread = std::thread::current().name().unwrap_or("?").to_owned();
    }
    waits.took += took;
    waits.most = waits.most.max(took);
    waits.times += 1;
}

/// At a present: once a second, the ten longest sums since the last line.
pub(super) fn report(now: Instant) {
    static SINCE: Mutex<Option<(Instant, u32)>> = Mutex::new(None);
    if !on() {
        return;
    }
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let (began, pictures) = since.get_or_insert((now, 0));
    *pictures += 1;
    let took = now.saturating_duration_since(*began);
    if took < Duration::from_secs(1) {
        return;
    }
    let waits = WAITS.lock().unwrap_or_else(|e| e.into_inner()).take();
    tracing::info!(
        "title lock waits: seconds={:.1} pictures={pictures}{}",
        took.as_secs_f32(),
        line(waits.unwrap_or_default())
    );
    *since = Some((now, 0));
}

fn line(waits: HashMap<(u32, usize), Waits>) -> String {
    let mut waits: Vec<_> = waits.into_iter().collect();
    waits.sort_by_key(|(_, w)| std::cmp::Reverse(w.took));
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    waits
        .iter()
        .take(10)
        .map(|((id, kind), w)| {
            format!(
                "; {} {id} {} ms={:.2} times={} most={:.2}",
                w.thread,
                FIELDS[*kind].0,
                ms(w.took),
                w.times,
                ms(w.most)
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_timed_only_inside_and_the_longest_waits_come_first() {
        lap(Metric::PlacedEntry);
        assert!(LAST.get().is_none());
        assert!(placed_timer(Metric::PlacedAlloc).is_none());
        let inside = Laps(());
        let began = Instant::now();
        LAST.set(Some(began));
        assert!(placed_timer(Metric::PlacedAlloc).is_some());
        assert_eq!(LAST.get(), Some(began));
        lap(Metric::PlacedEntry);
        assert!(LAST.get().is_some_and(|last| last >= began));
        drop(inside);
        assert!(LAST.get().is_none());

        let wait = |ms, times| Waits {
            thread: "t".into(),
            took: Duration::from_millis(ms),
            most: Duration::from_millis(ms),
            times,
        };
        let waits = HashMap::from([
            ((1, Metric::HoldList as usize), wait(2, 3)),
            ((2, Metric::HoldSubmit as usize), wait(5, 1)),
        ]);
        assert_eq!(
            line(waits),
            "; t 2 hold_submit ms=5.00 times=1 most=5.00; t 1 hold_list ms=2.00 times=3 most=2.00"
        );
    }
}

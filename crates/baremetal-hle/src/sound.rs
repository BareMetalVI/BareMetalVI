//! Where sound can go wrong between the title and the device, counted once a second for the log line of
//! `host_posix/wasapi.rs`, and `BAREMETAL_SOUND_THREADS`: the threads that make sound go first when cores are short.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use baremetal_platform::thread;

/// The threads of the title that get the priority at most: it uses three.
const MOST_THREADS: usize = 4;

pub struct Count(AtomicU64);

impl Count {
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Relaxed);
    }
    fn take(&self) -> u64 {
        self.0.swap(0, Relaxed)
    }
}

/// How often, how long together, and the longest, in microseconds.
pub struct Times {
    count: Count,
    sum: Count,
    most: AtomicU64,
}

impl Times {
    const fn none() -> Times {
        Times {
            count: Count(AtomicU64::new(0)),
            sum: Count(AtomicU64::new(0)),
            most: AtomicU64::new(0),
        }
    }

    pub fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.count.add(1);
        self.sum.add(us);
        self.most.fetch_max(us, Relaxed);
    }
    fn take(&self) -> [u64; 3] {
        [
            self.count.take(),
            self.sum.take(),
            self.most.swap(0, Relaxed),
        ]
    }
}

/// How late the clock of the title's sound event woke.
pub static CLOCK_LATE: Times = Times::none();
/// Passes of the title thrown away because the queue was full.
pub static DROPPED: Count = Count(AtomicU64::new(0));
/// Opus packets decoded, and those that gave the title an error.
pub static OPUS: Times = Times::none();
pub static OPUS_FAILED: Count = Count(AtomicU64::new(0));
/// Blocks of the audio DSP, and those that had sound going in and only silence coming out.
pub static DSP: Times = Times::none();
pub static DSP_SILENCED: Count = Count(AtomicU64::new(0));
/// Passes of the XMA decoder, and rings that a pass found empty although their voice goes on.
pub static XMA: Times = Times::none();
pub static XMA_DRY: Count = Count(AtomicU64::new(0));

/// Moves of sound threads between the levels of `BAREMETAL_SOUND_THREADS`, and those that macOS did not make as asked.
static MOVES: Count = Count(AtomicU64::new(0));
static MOVES_REFUSED: Count = Count(AtomicU64::new(0));

/// The level of `BAREMETAL_SOUND_THREADS` now: 0 off, 1 sound first, 2 sound just after submit and encode.
fn level() -> u8 {
    static LAUNCH: OnceLock<u8> = OnceLock::new();
    thread::sound_level(*LAUNCH.get_or_init(|| {
        baremetal_core::switches::SOUND_THREADS
            .value()
            .trim()
            .parse()
            .unwrap_or(0)
    }))
}

/// Keeps the calling thread, a sound thread or the sound `clock`, where the level wants it: in each round of its work.
pub fn keep_priority(clock: bool) {
    if let Some((asked, got)) = thread::keep_sound_priority(level(), clock) {
        MOVES.add(1);
        MOVES_REFUSED.add(u64::from(asked.map_or(got <= 63, |asked| asked != got)));
    }
}

/// The processor time of a title thread that makes sound, since the last log line.
struct Worker {
    does: &'static str,
    /// Microseconds on the fastest cores, and on the others.
    used: [u64; 2],
    /// The kernel's, when last looked at.
    priority: i32,
}

static WORKERS: Mutex<Vec<Worker>> = Mutex::new(Vec::new());

/// For the calls that only a title's sound threads make, each time: `does` names the first one seen.
pub fn title_thread(does: &'static str) {
    #[derive(Clone, Copy)]
    struct Me {
        at: usize,
        read: Instant,
        used: [u64; 2],
    }
    thread_local! {
        static ME: Cell<Option<Me>> = const { Cell::new(None) };
    }
    let used = || thread::self_counts().map_or([0; 2], |cores| cores.map(|c| (c[2] + c[3]) / 1000));
    let me = ME.get();
    if me.is_some_and(|me| me.at < MOST_THREADS) {
        keep_priority(false);
    }
    if me.is_some_and(|me| me.read.elapsed() < Duration::from_secs(1)) {
        return;
    }
    let mut workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    let now = used();
    let at = match me {
        Some(me) => {
            for (sum, (now, then)) in workers[me.at]
                .used
                .iter_mut()
                .zip(now.into_iter().zip(me.used))
            {
                *sum += now - then;
            }
            workers[me.at].priority = thread::current_priority();
            me.at
        }
        None => {
            let at = workers.len();
            if at < MOST_THREADS {
                keep_priority(false);
            }
            let priority = thread::current_priority();
            workers.push(Worker {
                does,
                used: [0; 2],
                priority,
            });
            tracing::info!(
                at,
                does,
                priority,
                level = level(),
                "a sound thread of the title (BAREMETAL_SOUND_THREADS)"
            );
            at
        }
    };
    drop(workers);
    ME.set(Some(Me {
        at,
        read: Instant::now(),
        used: now,
    }));
}

/// The counters for the log line, which starts them again.
pub fn said() -> String {
    let mut out = format!(" sound_level={}", level());
    for (name, times) in [
        ("clock_late", &CLOCK_LATE),
        ("opus", &OPUS),
        ("dsp", &DSP),
        ("xma", &XMA),
    ] {
        let [count, sum, most] = times.take();
        let _ = write!(out, " {name}={count} {name}_us={sum} {name}_most_us={most}");
    }
    for (name, count) in [
        ("dropped", &DROPPED),
        ("opus_failed", &OPUS_FAILED),
        ("dsp_silenced", &DSP_SILENCED),
        ("xma_dry", &XMA_DRY),
        ("sound_moves", &MOVES),
        ("sound_moves_refused", &MOVES_REFUSED),
    ] {
        let _ = write!(out, " {name}={}", count.take());
    }
    for (at, worker) in WORKERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter_mut()
        .enumerate()
    {
        let [fast, others] = std::mem::take(&mut worker.used);
        if fast + others > 0 {
            let _ = write!(
                out,
                " {0}{at}_us={fast}+{others} {0}{at}_at={1}",
                worker.does, worker.priority
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_start_again_once_they_are_read() {
        let times = Times::none();
        times.add(Duration::from_micros(30));
        times.add(Duration::from_micros(12));
        assert_eq!(times.take(), [2, 42, 30]);
        assert_eq!(times.take(), [0; 3]);
    }
}

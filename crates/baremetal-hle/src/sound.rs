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

/// Full scale is 1. A block over this, or one with a NaN, is no sound and must not reach the title's mix. The number is a
/// guess (issue #26) between the two: Opus decoders go up to 1.5 and the reverb to 0.02 (`opus_peak` and `dsp_peak` in the
/// log), so even an explosion has room.
const SANE: f32 = 4.0;

/// What one kind of source gave: names the source of a noise in the log.
pub struct Source {
    /// The bits of the loudest sample's size above the number of its stream. A NaN counts as louder than all others.
    peak: AtomicU64,
    /// Blocks over `SANE` or with a NaN.
    wild: Count,
}

impl Source {
    const fn new() -> Source {
        Source {
            peak: AtomicU64::new(0),
            wild: Count(AtomicU64::new(0)),
        }
    }

    /// Notes a block of `stream` and returns its peak.
    pub fn heard(&self, stream: u32, block: &[f32]) -> f32 {
        let bits = block
            .iter()
            .map(|s| s.to_bits() & 0x7FFF_FFFF)
            .max()
            .unwrap_or(0);
        self.peak
            .fetch_max(u64::from(bits) << 32 | u64::from(stream), Relaxed);
        let most = f32::from_bits(bits);
        self.wild.add(u64::from(most.is_nan() || most > SANE));
        most
    }

    /// As `heard`, for a block on its way to the title. One that is no sound becomes silence, and this is true: the
    /// caller then forgets the history that made it.
    pub fn guard(&self, stream: u32, block: &mut [f32]) -> bool {
        let sound = self.heard(stream, block) <= SANE;
        if !sound {
            block.fill(0.0);
        }
        !sound
    }

    fn say(&self, name: &str, out: &mut String) {
        let peak = self.peak.swap(0, Relaxed);
        let (most, stream) = (f32::from_bits((peak >> 32) as u32), peak as u32);
        let _ = write!(
            out,
            " {name}_peak={most:.3e} {name}_loudest={stream} {name}_wild={}",
            self.wild.take()
        );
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
/// By number of the decoder.
pub static OPUS_OUT: Source = Source::new();
/// Blocks of the audio DSP, and those that had sound going in and only silence coming out.
pub static DSP: Times = Times::none();
pub static DSP_SILENCED: Count = Count(AtomicU64::new(0));
/// What goes into the audio DSP and comes out of it, by length of the stream's impulse response.
pub static DSP_IN: Source = Source::new();
pub static DSP_OUT: Source = Source::new();
/// The strongest impulse response read (the bits of the root of its energy), those read only after activation, and those
/// refused.
pub static DSP_RESPONSE: AtomicU64 = AtomicU64::new(0);
pub static DSP_LATE: Count = Count(AtomicU64::new(0));
pub static DSP_REFUSED: Count = Count(AtomicU64::new(0));
/// Responses whose memory held something else at the first command than at activation, and the strongest of those then
/// (NaN: no response at all).
pub static DSP_FREED: Count = Count(AtomicU64::new(0));
pub static DSP_FREED_RESPONSE: AtomicU64 = AtomicU64::new(0);
/// Passes of the XMA decoder, and rings that a pass found empty although their voice goes on.
pub static XMA: Times = Times::none();
pub static XMA_DRY: Count = Count(AtomicU64::new(0));
/// XMA frames that did not decode (they are silence), and samples at full scale, which wrong decoding is full of.
/// Its samples are 16-bit: they need no guard. By number of the context.
pub static XMA_OUT: Source = Source::new();
pub static XMA_BAD: Count = Count(AtomicU64::new(0));
pub static XMA_FULL: Count = Count(AtomicU64::new(0));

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
        ("dsp_late", &DSP_LATE),
        ("dsp_refused", &DSP_REFUSED),
        ("dsp_freed", &DSP_FREED),
        ("xma_dry", &XMA_DRY),
        ("xma_bad", &XMA_BAD),
        ("xma_full", &XMA_FULL),
        ("sound_moves", &MOVES),
        ("sound_moves_refused", &MOVES_REFUSED),
    ] {
        let _ = write!(out, " {name}={}", count.take());
    }
    for (name, source) in [
        ("opus", &OPUS_OUT),
        ("xma", &XMA_OUT),
        ("dsp_in", &DSP_IN),
        ("dsp", &DSP_OUT),
    ] {
        source.say(name, &mut out);
    }
    for (name, strongest) in [
        ("dsp_response", &DSP_RESPONSE),
        ("dsp_freed_response", &DSP_FREED_RESPONSE),
    ] {
        let _ = write!(
            out,
            " {name}={:.3e}",
            f32::from_bits(strongest.swap(0, Relaxed) as u32)
        );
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

    #[test]
    fn a_source_lets_sound_through_and_silences_what_is_none() {
        let source = Source::new();
        let mut loud = [0.5, -2.0];
        assert!(!source.guard(7, &mut loud));
        assert_eq!(loud, [0.5, -2.0]);
        let mut said = String::new();
        source.say("x", &mut said);
        assert_eq!(said, " x_peak=2.000e0 x_loudest=7 x_wild=0");
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, -5.0] {
            let mut block = [0.5, bad, 0.25];
            assert!(source.guard(3, &mut block));
            assert_eq!(block, [0.0; 3]);
        }
        said.clear();
        source.say("x", &mut said);
        assert_eq!(said, " x_peak=NaN x_loudest=3 x_wild=4");
    }
}

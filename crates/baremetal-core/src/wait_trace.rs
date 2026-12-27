//! `BAREMETAL_TRACE_WAITS=<file>`: which thread waits when, for what, and who ends the wait.
//!
//! The frame line only has sums per frame. This writes the steps themselves in 16 of every 64 frames,
//! one record ([`Event::put`]) each: the waits and wake-ups the title's calls are built on, its list
//! and queue calls, and the timed steps of the frame line, with the thread, its core and its callers.
//! `<file>.txt` says what the numbers mean: threads, names, program images. The frames in between
//! show what the trace itself costs. Off, a hook is one relaxed load.

use std::ffi::{CStr, c_char, c_void};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TRACED: u64 = 16;
const EVERY: u64 = 64;
/// A shorter wait did not stop the thread.
const WAITED: Duration = Duration::from_micros(3);
/// Steps from here on are written, and the thread's CPU time is read (a system call).
const LONG: Duration = Duration::from_micros(20);
const CALLERS: usize = 10;
/// The file ends here.
const MOST: u64 = 2 << 30;

/// Within the traced frames.
static ON: AtomicBool = AtomicBool::new(false);
static FULL: AtomicBool = AtomicBool::new(false);
/// Events left out because the writer had the thread's list just then.
static LOST: AtomicU64 = AtomicU64::new(0);
/// When the trace began, `None` without the switch. Set at the first present.
static ORIGIN: OnceLock<Option<Instant>> = OnceLock::new();

type Events = Arc<Mutex<Vec<Event>>>;
/// Every thread that recorded something, by its number.
static THREADS: Mutex<Vec<(String, Events)>> = Mutex::new(Vec::new());

unsafe extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
    fn pthread_self() -> usize;
    fn pthread_get_stackaddr_np(thread: usize) -> *const c_void;
    fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_header(image: u32) -> *const c_void;
    fn _dyld_get_image_name(image: u32) -> *const c_char;
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> i32;
}

#[repr(C)]
struct DlInfo {
    file: *const c_char,
    base: *const c_void,
    symbol: *const c_char,
    address: *const c_void,
}
const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
const QOS_CLASS_UTILITY: u32 = 0x11;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Event {
    name: &'static str,
    /// What was waited for, woken or called, or a number.
    object: usize,
    /// Nanoseconds since [`ORIGIN`], and how long it took.
    start: u64,
    took: u32,
    /// CPU time the thread had used at the end, in microseconds; 0 for a short step.
    cpu: u32,
    core: u16,
    callers: [usize; CALLERS],
}

impl Event {
    /// 112 little-endian bytes: start, object (u64), took, cpu (u32), name, thread, core, 0 (u16), callers (u64).
    fn put(&self, name: u16, thread: u16, out: &mut Vec<u8>) {
        out.extend(self.start.to_le_bytes());
        out.extend((self.object as u64).to_le_bytes());
        out.extend(self.took.to_le_bytes());
        out.extend(self.cpu.to_le_bytes());
        for n in [name, thread, self.core, 0] {
            out.extend(n.to_le_bytes());
        }
        for at in self.callers {
            out.extend((at as u64).to_le_bytes());
        }
    }
}

struct Thread {
    stack_top: usize,
    events: Events,
}

thread_local! {
    static THREAD: Thread = {
        let events = Events::default();
        let name = std::thread::current().name().unwrap_or("?").to_owned();
        lock(&THREADS).push((name, events.clone()));
        // SAFETY: the calling thread's own handle.
        Thread { stack_top: unsafe { pthread_get_stackaddr_np(pthread_self()) } as usize, events }
    };
}

/// The return addresses of the calling frames, innermost first.
fn callers<const N: usize>(stack_top: usize) -> [usize; N] {
    let mut out = [0; N];
    let mut frame: usize;
    // SAFETY: only reads the frame pointer.
    unsafe { std::arch::asm!("mov {}, x29", out(reg) frame, options(nomem, nostack, preserves_flags)) };
    for at in &mut out {
        if frame == 0 || !frame.is_multiple_of(8) || frame + 16 > stack_top {
            break;
        }
        // SAFETY: a frame record of this thread's stack: the ABI keeps x29 on one, and each next one
        // is checked to lie above the last and below the stack's top.
        let [next, returns] = unsafe { *(frame as *const [usize; 2]) };
        *at = returns;
        if next <= frame {
            break;
        }
        frame = next;
    }
    out
}

/// The title's lifted functions (`f_<place>`) among the calling frames, innermost first.
#[inline(never)] // inlined into such a function, as in its optimised test, it would not see that one
pub fn title_callers() -> Vec<String> {
    // SAFETY: the calling thread's own handle.
    let top = unsafe { pthread_get_stackaddr_np(pthread_self()) } as usize;
    let name = |at: usize| {
        let mut info = DlInfo { file: std::ptr::null(), base: std::ptr::null(), symbol: std::ptr::null(), address: std::ptr::null() };
        // SAFETY: a local out-pointer; the name is a string dyld keeps.
        unsafe {
            (dladdr(at as *const _, &mut info) != 0 && !info.symbol.is_null())
                .then(|| CStr::from_ptr(info.symbol).to_string_lossy().into_owned())
        }
    };
    let ours = |n: &String| n.starts_with("f_") || n.starts_with("fb_");
    callers::<40>(top).into_iter().filter(|&at| at != 0).filter_map(name).filter(ours).collect()
}

fn record(name: &'static str, object: usize, started: Instant, took: Duration) {
    let Some(origin) = ORIGIN.get().copied().flatten() else { return };
    // A thread that is ending has no list any more.
    let _ = THREAD.try_with(|thread| {
        let Ok(mut events) = thread.events.try_lock() else {
            LOST.fetch_add(1, Relaxed);
            return;
        };
        let mut core = 0;
        // SAFETY: a local out-pointer; the clock only names the calling thread.
        let cpu = unsafe {
            pthread_cpu_number_np(&mut core);
            if took < LONG { 0 } else { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) / 1000 }
        };
        events.push(Event {
            name,
            object,
            start: started.saturating_duration_since(origin).as_nanos() as u64,
            took: took.as_nanos().min(u128::from(u32::MAX)) as u32,
            cpu: cpu as u32,
            core: core as u16,
            callers: callers(thread.stack_top),
        });
    });
}

/// Writes one record when dropped.
pub struct Span {
    name: &'static str,
    object: usize,
    started: Instant,
    least: Duration,
}

impl Drop for Span {
    fn drop(&mut self) {
        let took = self.started.elapsed();
        if took >= self.least {
            record(self.name, self.object, self.started, took);
        }
    }
}

#[inline]
fn span(name: &'static str, object: usize, least: Duration) -> Option<Span> {
    ON.load(Relaxed).then(|| Span { name, object, started: Instant::now(), least })
}

/// A wait for `object`, until dropped.
#[inline]
pub fn wait<T: ?Sized>(name: &'static str, object: *const T) -> Option<Span> {
    span(name, object.cast::<()>() as usize, WAITED)
}

/// A call that may wake or hold others, until dropped: written however short it is.
#[inline]
pub fn call<T: ?Sized>(name: &'static str, object: *const T) -> Option<Span> {
    span(name, object.cast::<()>() as usize, Duration::ZERO)
}

/// A step that was timed already; a short one only if `always`.
#[inline]
pub fn step(name: &'static str, started: Instant, took: Duration, always: bool) {
    if ON.load(Relaxed) && (always || took >= LONG) {
        record(name, 0, started, took);
    }
}

/// A moment to follow through the whole run: written in every frame.
#[inline]
pub fn mark(name: &'static str, number: impl FnOnce() -> u64) {
    if ORIGIN.get().is_some_and(Option::is_some) {
        record(name, number() as usize, Instant::now(), Duration::ZERO);
    }
}

/// A present has run: the next frame begins. `phase` is the A/B phase of the one that ended.
pub fn frame(phase: u64) {
    static FRAME: AtomicU64 = AtomicU64::new(0);
    if ORIGIN.get_or_init(start).is_some() {
        let frame = FRAME.fetch_add(1, Relaxed);
        mark("frame", || phase << 32 | frame);
        ON.store(frame % EVERY < TRACED && !FULL.load(Relaxed), Relaxed);
    }
}

fn start() -> Option<Instant> {
    let path = crate::switches::TRACE_WAITS.var().ok().filter(|p| !p.trim().is_empty())?;
    let files = File::create(&path).and_then(|out| Ok((out, File::create(format!("{path}.txt"))?)));
    let started = files.and_then(|(out, mut notes)| {
        let unix = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let origin = Instant::now();
        writeln!(notes, "origin {}", unix.as_nanos())?;
        let name = "baremetal wait trace".into();
        std::thread::Builder::new().name(name).spawn(move || write_out(out, notes))?;
        Ok(origin)
    });
    started.inspect_err(|e| eprintln!("baremetal: BAREMETAL_TRACE_WAITS={path}: {e}")).ok()
}

/// The writer thread. Ends at [`MOST`] bytes or when the disk refuses.
fn write_out(mut out: File, mut notes: File) {
    // SAFETY: the calling thread; it must not take a core from the threads it watches.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
    let mut known = Known::default();
    let mut written = 0;
    while written < MOST {
        std::thread::sleep(Duration::from_millis(50));
        let (bytes, news) = known.take_all();
        if out.write_all(&bytes).and_then(|()| notes.write_all(news.as_bytes())).is_err() {
            break;
        }
        written += bytes.len() as u64;
    }
    FULL.store(true, Relaxed);
    ON.store(false, Relaxed);
}

/// What the notes hold so far.
#[derive(Default)]
struct Known {
    names: Vec<&'static str>,
    threads: usize,
    images: u32,
    lost: u64,
    /// Emptied, for the room it has.
    spare: Vec<Event>,
}

impl Known {
    /// Every thread's events since the last time as records, and the notes they need.
    fn take_all(&mut self) -> (Vec<u8>, String) {
        let (mut bytes, mut news) = (Vec::new(), String::new());
        let threads = lock(&THREADS).clone();
        for (thread, (name, _)) in threads.iter().enumerate().skip(self.threads) {
            news += &format!("thread {thread} {name}\n");
        }
        self.threads = threads.len();
        for (thread, (_, events)) in threads.iter().enumerate() {
            std::mem::swap(&mut self.spare, &mut *lock(events));
            for e in self.spare.drain(..) {
                let name = self.names.iter().position(|&n| std::ptr::eq(n, e.name)).unwrap_or_else(|| {
                    news += &format!("name {} {}\n", self.names.len(), e.name);
                    self.names.push(e.name);
                    self.names.len() - 1
                });
                e.put(name as u16, thread as u16, &mut bytes);
            }
        }
        let lost = LOST.load(Relaxed);
        if lost != self.lost {
            news += &format!("lost {lost}\n");
            self.lost = lost;
        }
        // SAFETY: dyld answers null for an image that went meanwhile; a name lives as long as its image.
        unsafe {
            let images = _dyld_image_count();
            for i in self.images..images {
                let (at, path) = (_dyld_get_image_header(i), _dyld_get_image_name(i));
                if !path.is_null() {
                    news += &format!("image {:x} {}\n", at as usize, CStr::from_ptr(path).to_string_lossy());
                }
            }
            self.images = images;
        }
        (bytes, news)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wait on another thread and the wake that ends it are written with their object, times,
    /// thread and callers, and nothing is written outside the traced frames.
    #[test]
    fn the_title_functions_that_called_are_named_innermost_first() {
        #[unsafe(no_mangle)]
        #[inline(never)]
        extern "C" fn f_7e570(out: &mut Vec<String>) {
            *out = std::hint::black_box(title_callers());
        }
        #[unsafe(no_mangle)]
        #[inline(never)]
        extern "C" fn f_7e571(out: &mut Vec<String>) {
            f_7e570(std::hint::black_box(out));
            out.push("back".into());
        }
        let mut names = Vec::new();
        f_7e571(&mut names);
        assert_eq!(names, ["f_7e570", "f_7e571", "back"]);
    }

    #[test]
    fn a_wait_and_its_wake_are_written_with_their_object_and_callers() {
        let object = 7u32;
        drop(call("outside", &object));
        ORIGIN.set(Some(Instant::now())).expect("no other test traces");
        ON.store(true, Relaxed);
        std::thread::scope(|s| {
            let waiter = std::thread::Builder::new().name("waiter".into());
            let waits = || {
                let _wait = wait("test_wait", &object);
                std::thread::sleep(Duration::from_millis(5));
            };
            waiter.spawn_scoped(s, waits).unwrap().join().unwrap();
            drop(call("test_wake", &object));
        });
        ON.store(false, Relaxed);
        drop(call("outside", &object));
        mark("test_mark", || 9);

        let (bytes, news) = Known::default().take_all();
        assert_eq!(bytes.len() % 112, 0);
        let u64_at = |r: &[u8], at: usize| u64::from_le_bytes(r[at..at + 8].try_into().unwrap());
        let u16_at = |r: &[u8], at: usize| usize::from(u16::from_le_bytes([r[at], r[at + 1]]));
        let note = |kind: &str, n: usize| {
            let start = format!("{kind} {n} ");
            news.lines().find_map(|l| l.strip_prefix(&start)).expect("noted").to_owned()
        };
        let mut seen: Vec<_> = bytes
            .chunks(112)
            .map(|r| (u64_at(r, 0), note("name", u16_at(r, 24)), note("thread", u16_at(r, 26)), r))
            .collect();
        seen.sort_by_key(|r| r.0);
        let names: Vec<_> = seen.iter().map(|r| r.1.as_str()).collect();
        assert_eq!(names, ["test_wait", "test_wake", "test_mark"]);
        let (wait, wake) = (&seen[0], &seen[1]);
        assert_eq!(wait.2, "waiter");
        assert_ne!(wake.2, "waiter");
        assert_eq!([u64_at(wait.3, 8), u64_at(wake.3, 8)], [&raw const object as u64; 2]);
        assert_eq!(u64_at(seen[2].3, 8), 9);
        let took = u32::from_le_bytes(wait.3[16..20].try_into().unwrap());
        assert!(took >= 5_000_000, "{took} ns");
        assert!(wait.0 + u64::from(took) <= wake.0, "the wake came after the wait");
        // At least the test's own frames, in the program's image.
        assert!(u64_at(wake.3, 32) != 0 && u64_at(wake.3, 40) != 0);
        assert!(news.contains("image "));
    }
}

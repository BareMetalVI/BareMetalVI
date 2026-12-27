//! pthread implementation of `thread` (through `std::thread`, which wraps
//! them and takes the stack size).

use std::ffi::{c_char, c_void};
use std::io;
use std::os::unix::thread::JoinHandleExt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

unsafe extern "C" {
    fn pthread_threadid_np(thread: usize, id: *mut u64) -> i32;
    fn pthread_self() -> usize;
    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
    fn pthread_get_qos_class_np(thread: usize, qos: *mut u32, relative_priority: *mut i32) -> i32;
    // `struct sched_param` in `<pthread/sched.h>`: the priority and 4 bytes of its own.
    fn pthread_setschedparam(thread: usize, policy: i32, param: *const [i32; 2]) -> i32;
    fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut [i32; 28], size: i32) -> i32;
    fn getpriority(which: i32, who: u32) -> i32;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn mach_timebase_info(info: *mut [u32; 2]) -> i32;
    fn pthread_mach_thread_np(thread: usize) -> u32;
    fn thread_policy_set(thread: u32, flavor: u32, policy: *const [u32; 4], count: u32) -> i32;
}

/// `QOS_CLASS_USER_INTERACTIVE` in `<sys/qos.h>`.
pub const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
/// `QOS_CLASS_DEFAULT` in `<sys/qos.h>`.
pub const QOS_CLASS_DEFAULT: u32 = 0x15;
/// `QOS_CLASS_UTILITY` in `<sys/qos.h>`.
pub const QOS_CLASS_UTILITY: u32 = 0x11;

/// A thread started by [`spawn`].
#[derive(Debug)]
pub struct Thread {
    handle: std::thread::JoinHandle<u32>,
    id: u32,
}

/// Starts a thread named `name` with a stack of `stack_size` bytes that
/// runs `f`; `f`'s result is the thread's exit code.
pub fn spawn(
    name: &str,
    stack_size: usize,
    f: impl FnOnce() -> u32 + Send + 'static,
) -> io::Result<Thread> {
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(stack_size)
        .spawn(f)?;
    let mut id = 0;
    // SAFETY: a live thread's pthread_t and a local out-pointer.
    unsafe { pthread_threadid_np(handle.as_pthread_t(), &mut id) };
    Ok(Thread {
        handle,
        id: id as u32,
    })
}

impl Thread {
    /// The OS thread id, as `current_id` returns on that thread.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Waits for the thread and returns its exit code (`u32::MAX` if it panicked).
    pub fn join(self) -> u32 {
        self.handle.join().unwrap_or(u32::MAX)
    }
}

/// The calling thread's OS id (cached per thread since OS thread IDs are invariant for a thread's lifetime).
pub fn current_id() -> u32 {
    thread_local! {
        static TID: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    TID.with(|cached| {
        let tid = cached.get();
        if tid != 0 {
            return tid;
        }
        let mut id = 0;
        // SAFETY: 0 names the calling thread; local out-pointer.
        unsafe { pthread_threadid_np(0, &mut id) };
        let tid = id as u32;
        if tid != 0 {
            cached.set(tid);
        }
        tid
    })
}

pub fn sleep(time: Duration) {
    std::thread::sleep(time);
}

/// Schedules the calling thread at `QOS_CLASS_USER_INTERACTIVE` so macOS treats
/// frame-driving title threads as interactive work (#29).
pub fn set_user_interactive() {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // SAFETY: documented libSystem call for the calling thread only.
    let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    if rc != 0 && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "baremetal: pthread_set_qos_class_self_np({QOS_CLASS_USER_INTERACTIVE:#x}) returned {rc}"
        );
    }
}

/// Makes the calling thread a real-time one, for waits that must end on time. macOS ends the timed
/// waits of every other thread late, to wake the CPU less often, in the interactive class too: one
/// of 20 ms by 5 ms on average and up to 10. In a real-time thread it was 0.01 ms (measured on an
/// M5 Pro, macOS 27.2.1). Only for a thread that works for a moment and waits again.
pub fn set_real_time() {
    const THREAD_TIME_CONSTRAINT_POLICY: u32 = 2;
    let mut timebase = [0; 2];
    // SAFETY: documented calls for the calling thread only, with a policy of the four words told.
    let rc = unsafe {
        mach_timebase_info(&mut timebase);
        let [numer, denom] = timebase.map(u64::from);
        let ticks = |us: u64| (us * 1000 * denom / numer) as u32;
        // No period, half a millisecond of work within five, and others may go in between.
        let policy = [0, ticks(500), ticks(5000), 1];
        thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY, &policy, 4)
    };
    if rc != 0 {
        eprintln!("baremetal: thread_policy_set returned {rc}: this thread's timed waits end late");
    }
}

/// The calling thread's macOS QoS class (`<sys/qos.h>`).
pub fn current_qos_class() -> u32 {
    current_qos().0
}

/// The calling thread's macOS QoS class and its relative priority (0 to -15).
pub fn current_qos() -> (u32, i32) {
    let (mut qos, mut rel) = (0u32, 0i32);
    // SAFETY: `pthread_self()` names the calling thread; local out-pointers.
    unsafe {
        pthread_get_qos_class_np(pthread_self(), &mut qos, &mut rel);
    }
    (qos, rel)
}

/// Runs the calling thread at the lowest priority of the default QoS class: below the title's
/// threads, so its frame work goes first when cores are short. Not the utility class, which
/// keeps a thread on the efficiency cores: there a pool of 16 shader prewarm threads translated each shader about twice
/// as slowly as six at the default (220 against 100 ms in a run), with the title's thread waiting
/// on the shaders it needed.
pub fn lower_priority() {
    // -15 is the lowest relative priority the class allows.
    // SAFETY: libSystem's documented call, for the calling thread only.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, -15) };
}

/// Runs the calling thread in the utility class, which keeps it on the efficiency cores: for work
/// no frame will wait for, unlike [`lower_priority`].
pub fn background() {
    // SAFETY: libSystem's documented call, for the calling thread only.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
}

/// The priority the kernel schedules the calling thread by, whatever was asked for.
pub fn current_priority() -> i32 {
    const PROC_PIDTHREADID64INFO: i32 = 15;
    // `struct proc_threadinfo` in `<sys/proc_info.h>`: 112 bytes, `pth_priority` at 40.
    let (mut info, mut id) = ([0; 28], 0);
    // SAFETY: libproc's documented call for this process, with a buffer of the size it is told.
    unsafe {
        pthread_threadid_np(0, &mut id);
        proc_pidinfo(std::process::id() as i32, PROC_PIDTHREADID64INFO, id, &mut info, 112);
    }
    info[10]
}

/// What the calling thread has used so far on the fastest cores, then on the others: instructions,
/// cycles, user and system time in nanoseconds. `None` where the system does not say.
pub fn self_counts() -> Option<[[u64; 4]; 2]> {
    type Counts = [[u64; 4]; 2];
    type Call = unsafe extern "C" fn(kind: u32, counts: *mut Counts, size: usize) -> i32;
    const TIME_CPI_PER_PERF_LEVEL: u32 = 4;
    static CALL: OnceLock<Option<(Call, [u32; 2])>> = OnceLock::new();
    let (call, [numer, denom]) = (*CALL.get_or_init(|| {
        let mut timebase = [0; 2];
        // By name: libsystem_kernel exports it without a public header, so a macOS may lack it.
        // SAFETY: a lookup in the libraries already loaded, and a documented call.
        let call = unsafe {
            mach_timebase_info(&mut timebase);
            dlsym(-2isize as *mut c_void, c"thread_selfcounts".as_ptr())
        };
        // SAFETY: the symbol has this shape (`thread_selfcounts` in Apple's open xnu source).
        (!call.is_null()).then(|| (unsafe { std::mem::transmute::<*mut c_void, Call>(call) }, timebase))
    }))?;
    let mut counts = Counts::default();
    // SAFETY: it fills at most the size it is told, for the calling thread.
    if unsafe { call(TIME_CPI_PER_PERF_LEVEL, &mut counts, size_of::<Counts>()) } != 0 {
        return None;
    }
    for ticks in counts.iter_mut().flat_map(|c| &mut c[2..]) {
        *ticks = *ticks * u64::from(numer) / u64::from(denom);
    }
    Some(counts)
}

/// Of `BAREMETAL_TITLE_QOS=fixed`: above the title's threads, below what the system's own
/// interface needs (macOS gives the interactive class 47 in the app in front).
const FIXED_PRIORITY: i32 = 45;
/// By level of `BAREMETAL_SOUND_THREADS`: as any thread, above the submit thread, or just below it.
const SOUND_PRIORITY: [i32; 3] = [DEFAULT_PRIORITY, FIXED_PRIORITY + 1, FIXED_PRIORITY - 1];
/// The level that a run has switched to, or [`AS_LAUNCHED`].
static SOUND_LEVEL: AtomicU8 = AtomicU8::new(AS_LAUNCHED);
const AS_LAUNCHED: u8 = u8::MAX;
/// Where macOS starts a thread, and keeps one of any class in an app without a window.
const DEFAULT_PRIORITY: i32 = 31;
static FIXED: AtomicBool = AtomicBool::new(true);

/// Turns the priority of `BAREMETAL_TITLE_QOS=fixed` off and on inside a run.
pub fn set_fixed_priority(on: bool) {
    FIXED.store(on, Ordering::Relaxed);
}

/// Keeps the calling host thread at the priority of `BAREMETAL_TITLE_QOS=fixed` (#50) and says in
/// the log what the kernel made of it. For the start of each of its jobs: a run can switch it.
pub fn keep_fixed_priority() {
    let on = FIXED.load(Ordering::Relaxed);
    if let Some(got) = keep_priority_for(super::TitleQos::configured(), on) {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or_default();
        eprintln!("baremetal: thread {name:?} has priority {got} (BAREMETAL_TITLE_QOS=fixed, #50)");
    }
}

/// Moves the calling thread between the fixed priority and the default one as `on` says; the
/// kernel's priority after a move. The first move takes the thread out of its QoS class for good.
pub fn keep_priority_for(mode: super::TitleQos, on: bool) -> Option<i32> {
    thread_local! {
        static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if mode != super::TitleQos::Fixed || ON.replace(on) == on {
        return None;
    }
    set_priority(if on { FIXED_PRIORITY } else { DEFAULT_PRIORITY });
    Some(current_priority())
}

/// `SCHED_RR` keeps its priority under load, `SCHED_OTHER` (for the default one) sinks as every other thread does.
fn set_priority(priority: i32) {
    let policy = if priority == DEFAULT_PRIORITY { 1 } else { 2 };
    // SAFETY: libSystem's documented calls, for this process and the calling thread only.
    unsafe {
        // The kernel takes the niceness off, which the title's threads do not feel: they are in a
        // QoS class. Asked for 63 or more it gives 63, so niceness 18 to 20 ends up to 3 lower.
        let asked = (priority + getpriority(0, 0)).min(62);
        pthread_setschedparam(pthread_self(), policy, &[asked, 0]);
    }
}

/// Changes the level of `BAREMETAL_SOUND_THREADS` inside a run; `None` is that of the launch.
pub fn set_sound_level(level: Option<u8>) {
    SOUND_LEVEL.store(level.unwrap_or(AS_LAUNCHED), Ordering::Relaxed);
}

/// The level of `BAREMETAL_SOUND_THREADS` now, in a run started with `launch`: 0 to 2.
pub fn sound_level(launch: u8) -> u8 {
    let level = SOUND_LEVEL.load(Ordering::Relaxed);
    (if level == AS_LAUNCHED { launch } else { level }).min(2)
}

/// Keeps the calling thread where `level` wants a sound thread, or the sound `clock`, which is a real-time thread in
/// every level but 0. For each round of its work, as a run can switch. After a move: the priority asked for (`None`:
/// real time) and the kernel's.
pub fn keep_sound_priority(level: u8, clock: bool) -> Option<(Option<i32>, i32)> {
    thread_local! {
        static AT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    let level = if clock { level.min(1) } else { level };
    if AT.replace(level) == level {
        return None;
    }
    let asked = (!clock || level == 0).then_some(SOUND_PRIORITY[usize::from(level)]);
    match asked {
        Some(priority) => {
            if clock {
                // Only this ends real time: pthread_setschedparam returns 0 and leaves it. `THREAD_STANDARD_POLICY`, of no words.
                // SAFETY: a documented call for the calling thread only.
                unsafe { thread_policy_set(pthread_mach_thread_np(pthread_self()), 1, &[0; 4], 0) };
            }
            set_priority(priority);
        }
        None => set_real_time(),
    }
    Some((asked, current_priority()))
}

/// Applies `mode` to a frame-driving thread (`title-main` or the presenting thread).
pub fn apply_frame_thread_qos_for(mode: super::TitleQos) {
    if matches!(mode, super::TitleQos::Frame | super::TitleQos::All) {
        set_user_interactive();
    }
}

/// Promotes the calling frame-driving thread (`title-main` or the presenting thread) once
/// according to `BAREMETAL_TITLE_QOS` (#29).
pub fn promote_frame_thread() {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    DONE.with(|done| {
        if !done.replace(true) {
            apply_frame_thread_qos_for(super::TitleQos::configured());
        }
    });
}

/// Applies `mode` to a general `CreateThread` worker.
pub fn apply_worker_thread_qos_for(mode: super::TitleQos) {
    if mode == super::TitleQos::All {
        set_user_interactive();
    }
}

/// Promotes the calling `CreateThread` worker when `BAREMETAL_TITLE_QOS=all` (#29).
pub fn promote_worker_thread() {
    apply_worker_thread_qos_for(super::TitleQos::configured());
}

/// Applies `mode` to the host's "baremetal submit" thread: only `submit` promotes it (#50).
pub fn apply_submit_thread_qos_for(mode: super::TitleQos) -> bool {
    let promote = mode == super::TitleQos::Submit;
    if promote {
        set_user_interactive();
    }
    promote
}

/// Promotes the calling submit thread once when `BAREMETAL_TITLE_QOS=submit` (#50), and says so
/// in the log with the class the thread reads back; keeps its priority with `fixed`.
pub fn promote_submit_thread() {
    keep_fixed_priority();
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    DONE.with(|done| {
        if !done.replace(true) && apply_submit_thread_qos_for(super::TitleQos::configured()) {
            eprintln!(
                "baremetal: submit thread QoS {:#x} (BAREMETAL_TITLE_QOS=submit, #50)",
                current_qos_class()
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The middle one of 15 waits, as another real-time thread may hold one up.
    #[test]
    fn a_real_time_threads_waits_end_on_time() {
        let late = std::thread::spawn(|| {
            set_real_time();
            let (_open, never) = std::sync::mpsc::channel::<()>();
            let wait = Duration::from_millis(20);
            let mut late = [(); 15].map(|()| {
                let start = std::time::Instant::now();
                never.recv_timeout(wait).unwrap_err();
                start.elapsed() - wait
            });
            late.sort();
            late[7]
        })
        .join()
        .unwrap();
        assert!(late < Duration::from_millis(1), "{late:?} late");
    }

    #[test]
    fn a_sound_thread_goes_to_each_level_and_back() {
        let moves = |clock| std::thread::spawn(move || [1, 1, 2, 0, 2, 1, 0].map(|level| keep_sound_priority(level, clock))).join().unwrap();
        // Niceness (the build gate's) can take a few off: the kernel stops at 63.
        let near = |got: i32, asked: i32| (asked - 4..=asked).contains(&got);
        let threads = moves(false);
        // A process held at utility or below (taskpolicy -c) gets 20 at most, whatever it asks for.
        if threads[0].is_some_and(|(_, got)| got <= 20) {
            eprintln!("the whole process is held down: no level to look at");
            return;
        }
        for (got, asked) in threads.iter().zip([Some(46), None, Some(44), Some(31), Some(44), Some(46), Some(31)]) {
            assert_eq!(got.and_then(|(asked, _)| asked), asked, "{threads:?}");
            assert!(got.is_none_or(|(asked, got)| near(got, asked.unwrap())), "{threads:?}");
        }
        let clock = moves(true);
        for (got, real_time) in clock.iter().zip([Some(true), None, None, Some(false), Some(true), None, Some(false)]) {
            assert_eq!(got.map(|(asked, got)| asked.is_none() && got > 63), real_time, "{clock:?}");
            assert!(got.is_none_or(|(asked, got)| asked.is_none_or(|asked| near(got, asked))), "{clock:?}");
        }
    }

    #[test]
    fn self_counts_grow_with_the_work_of_the_thread_that_asks() {
        // The clock starts before the first count and stops after the second.
        let started = std::time::Instant::now();
        let Some(before) = self_counts() else { return };
        while started.elapsed() < Duration::from_millis(5) {
            std::hint::spin_loop();
        }
        let after = self_counts().expect("it answered before");
        let grown = |i: usize| after.iter().map(|c| c[i]).sum::<u64>() - before.iter().map(|c| c[i]).sum::<u64>();
        assert!(grown(0) > 0 && grown(1) > 0);
        assert!(grown(2) + grown(3) <= started.elapsed().as_nanos() as u64);
    }

    #[test]
    fn current_id_caches_distinct_nonzero_thread_ids() {
        let main1 = current_id();
        let main2 = current_id();
        assert_ne!(main1, 0);
        assert_eq!(main1, main2);
        let child = std::thread::spawn(|| {
            let a = current_id();
            let b = current_id();
            assert_ne!(a, 0);
            assert_eq!(a, b);
            a
        })
        .join()
        .unwrap();
        assert_ne!(child, main1);
    }
}

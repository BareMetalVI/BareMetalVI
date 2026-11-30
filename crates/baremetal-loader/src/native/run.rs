//! Running title code: TLS callbacks, the entry point, and threads that
//! start in title code.

use std::sync::Mutex;

use anyhow::{Context, Result};
use baremetal_platform::thread::{self, Thread};

#[cfg(target_arch = "x86_64")]
use super::bridge::call_thread_entry;
use super::call_win64;
#[cfg(target_arch = "aarch64")]
use super::guest::call_thread_entry;
use super::image::NativeImage;
use super::teb;
use crate::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, DLL_THREAD_ATTACH, DLL_THREAD_DETACH};

/// The host thread stack under title code. Recompiled code (the arm64 host) keeps its own guest stack, but
/// every guest call is also a C frame of the host thread, and lifted frames are large.
fn host_stack(size: usize) -> usize {
    if cfg!(target_arch = "aarch64") {
        size.saturating_mul(16).max(64 << 20)
    } else {
        size
    }
}

/// Calls the image's TLS callbacks with `reason` (`DLL_PROCESS_ATTACH`...)
/// on the calling thread.
///
/// # Safety
/// Runs title code. Imports must be bound, and the image finalized.
pub unsafe fn attach(image: &NativeImage, reason: u32) {
    let Some(tls) = &image.info().tls else { return };
    for &rva in &tls.callback_rvas {
        // SAFETY: forwarded from the caller; the RVA came from the image.
        unsafe {
            call_win64(
                image.base() + rva as usize,
                &[image.base() as u64, u64::from(reason), 0],
            )
        };
    }
}

const STATUS_DLL_INIT_FAILED: u32 = 0xC000_0142;

/// What an image hears of threads starting and ending
/// (`DLL_THREAD_ATTACH`, `DLL_THREAD_DETACH`).
struct Notice {
    base: usize,
    tls_callbacks: Vec<u32>,
    /// A DLL's `DllMain`, unless it called `DisableThreadLibraryCalls`.
    dll_main: Option<u32>,
}

static THREAD_NOTICES: Mutex<Vec<Notice>> = Mutex::new(Vec::new());
/// Mapped image bases that called `DisableThreadLibraryCalls` (including during
/// `DllMain(DLL_PROCESS_ATTACH)` before [`register_dll_thread_notices`] runs).
static DISABLED_THREAD_CALLS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn notices() -> std::sync::MutexGuard<'static, Vec<Notice>> {
    THREAD_NOTICES.lock().unwrap_or_else(|e| e.into_inner())
}

fn disabled_set() -> std::sync::MutexGuard<'static, Vec<usize>> {
    DISABLED_THREAD_CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(target_arch = "x86_64")]
pub(super) fn forget_image(base: usize) {
    disabled_set().retain(|&b| b != base);
    notices().retain(|n| n.base != base);
}

/// Has `image`'s TLS callbacks told of every title thread from now on.
/// (`run_entry` does it for the main image.)
pub fn register_thread_callbacks(image: &NativeImage) {
    register(image, false);
}

/// As [`register_thread_callbacks`] for a DLL: its `DllMain` hears of threads
/// too (until `DisableThreadLibraryCalls`).
pub fn register_dll_thread_notices(image: &NativeImage) {
    register(image, true);
}

fn register(image: &NativeImage, dll_main: bool) {
    let tls_callbacks = image
        .info()
        .tls
        .as_ref()
        .map(|t| t.callback_rvas.clone())
        .unwrap_or_default();
    let quiet = disabled_set().contains(&image.base());
    let dll_main = (dll_main && !quiet)
        .then(|| image.info().entry_rva)
        .filter(|&rva| rva != 0);
    if tls_callbacks.is_empty() && dll_main.is_none() {
        return;
    }
    notices().push(Notice {
        base: image.base(),
        tls_callbacks,
        dll_main,
    });
}

/// `DisableThreadLibraryCalls` for a mapped [`NativeImage`]: `None` if `base`
/// is not one; `Some(false)` if the image has static TLS (as Windows refuses);
/// `Some(true)` once its `DllMain` is silenced for future thread notices.
pub fn disable_thread_calls(base: usize) -> Option<bool> {
    if super::image::has_tls(base)? {
        return Some(false);
    }
    {
        let mut set = disabled_set();
        if !set.contains(&base) {
            set.push(base);
        }
    }
    let mut notices = notices();
    for n in notices.iter_mut().filter(|n| n.base == base) {
        n.dll_main = None;
    }
    Some(true)
}

/// Calls every registered callback with `reason`, on the calling thread:
/// load order (TLS callbacks, then `DllMain`) for `DLL_THREAD_ATTACH`, and
/// reverse load order (`DllMain`, then TLS callbacks) for `DLL_THREAD_DETACH`.
fn notify_threads(reason: u32) {
    let detach = reason == DLL_THREAD_DETACH;
    let calls: Vec<(usize, Vec<u32>)> = {
        let guard = notices();
        if detach {
            guard
                .iter()
                .rev()
                .map(|n| {
                    let rvas = n.dll_main.iter().chain(&n.tls_callbacks).copied();
                    (n.base, rvas.collect())
                })
                .collect()
        } else {
            guard
                .iter()
                .map(|n| {
                    let rvas = n.tls_callbacks.iter().chain(&n.dll_main).copied();
                    (n.base, rvas.collect())
                })
                .collect()
        }
    };
    for (base, rvas) in calls {
        for rva in rvas {
            // SAFETY: a callback of an image registered by its owner.
            unsafe { call_win64(base + rva as usize, &[base as u64, u64::from(reason), 0]) };
        }
    }
}

/// Calls a DLL's TLS callbacks and its `DllMain` with `reason`, on the
/// calling thread: callbacks first, except for `DLL_PROCESS_DETACH`.
/// `reserved` is `DllMain`'s third argument (non-zero for a DLL the
/// executable imports). False if `DllMain` returned `FALSE`.
///
/// # Safety
/// Runs title code. The DLL's imports must be bound, and the DLL finalized.
pub unsafe fn attach_dll(image: &NativeImage, reason: u32, reserved: u64) -> bool {
    let base = image.base();
    let main = |reason| match image.entry() {
        // The Windows `BOOL` is the low 32 bits of `rax`.
        Some(entry) => {
            // SAFETY: forwarded from the caller; `DllMain`'s signature.
            let result = unsafe { call_win64(entry, &[base as u64, u64::from(reason), reserved]) };
            result as u32 != 0
        }
        None => true,
    };
    if reason == DLL_PROCESS_DETACH {
        let ok = main(reason);
        // SAFETY: forwarded from the caller.
        unsafe { attach(image, reason) };
        ok
    } else {
        // SAFETY: forwarded from the caller.
        unsafe { attach(image, reason) };
        main(reason)
    }
}

/// Starts a thread that runs the Windows-ABI function `start(param)` and
/// ends with its return value, which is passed to `on_exit` first. The
/// thread has its own TEB and static TLS, and its images hear of it
/// (`DLL_THREAD_ATTACH` before `start`, `DLL_THREAD_DETACH` after).
///
/// # Safety
/// `start` must be a Windows x64 function of one pointer argument in a
/// bound, finalized image.
pub unsafe fn spawn_title_thread(
    name: &str,
    stack_size: usize,
    start: usize,
    param: usize,
    on_exit: impl FnOnce(u32) + Send + 'static,
) -> std::io::Result<Thread> {
    // SAFETY: forwarded from the caller.
    unsafe { spawn_title_thread_with(name, stack_size, start, param, || {}, on_exit) }
}

/// [`spawn_title_thread`] with `on_start`, which runs on the new thread
/// before any title code (and may hold it there, as `CREATE_SUSPENDED` does).
///
/// # Safety
/// As for [`spawn_title_thread`].
pub unsafe fn spawn_title_thread_with(
    name: &str,
    stack_size: usize,
    start: usize,
    param: usize,
    on_start: impl FnOnce() + Send + 'static,
    on_exit: impl FnOnce(u32) + Send + 'static,
) -> std::io::Result<Thread> {
    // SAFETY: forwarded from the caller.
    unsafe {
        spawn_title_thread_with_qos(
            name,
            stack_size,
            start,
            param,
            thread::TitleQos::configured(),
            on_start,
            on_exit,
        )
    }
}

unsafe fn spawn_title_thread_with_qos(
    name: &str,
    stack_size: usize,
    start: usize,
    param: usize,
    qos: thread::TitleQos,
    on_start: impl FnOnce() + Send + 'static,
    on_exit: impl FnOnce(u32) + Send + 'static,
) -> std::io::Result<Thread> {
    thread::spawn(name, host_stack(stack_size), move || {
        thread::apply_worker_thread_qos_for(qos);
        on_start();
        notify_threads(DLL_THREAD_ATTACH);
        // SAFETY: forwarded from the caller.
        let code = unsafe { call_thread_entry(start, param) };
        notify_threads(DLL_THREAD_DETACH);
        on_exit(code);
        code
    })
}

/// Starts the title: on a thread with the stack size from the image header,
/// runs the image's TLS callbacks (`DLL_PROCESS_ATTACH`), then its entry
/// point, and returns what the entry point returned. Also records the image
/// as the PEB's `ImageBaseAddress`.
///
/// # Safety
/// Runs title code. Imports must be bound and the image finalized; the
/// image must be registered with [`teb::register_tls`] if it has TLS.
pub unsafe fn run_entry(image: &'static NativeImage) -> Result<u32> {
    // SAFETY: forwarded from the caller.
    unsafe { run_entry_with(image, &[]) }
}

/// [`run_entry`] after starting the title's DLLs (`dlls`, dependencies
/// first, as `map_title_dlls` returns them) on the same thread: each hears
/// `DLL_PROCESS_ATTACH` (TLS callbacks, then `DllMain`) and then every
/// thread start and end. A `DllMain` that returns `FALSE` stops the title
/// with an error, with the DLLs started before it detached.
///
/// # Safety
/// As for [`run_entry`], and the DLLs' imports must be bound and the DLLs
/// finalized.
pub unsafe fn run_entry_with(
    image: &'static NativeImage,
    dlls: &[&'static super::dll::TitleDll],
) -> Result<u32> {
    // SAFETY: forwarded from the caller.
    unsafe { run_entry_with_qos(image, dlls, thread::TitleQos::configured()) }
}

unsafe fn run_entry_with_qos(
    image: &'static NativeImage,
    dlls: &[&'static super::dll::TitleDll],
    qos: thread::TitleQos,
) -> Result<u32> {
    let entry = image.entry().context("image has no entry point")?;
    let stack = usize::try_from(image.info().stack_reserve)
        .unwrap_or(usize::MAX)
        .max(1 << 20);
    teb::set_image_base(image.base());
    baremetal_platform::watch::set_image(image.base(), image.len());
    #[cfg(target_arch = "x86_64")]
    {
        super::dump::start();
        super::dump::start_mem_watch();
        super::dump::start_hold_byte();
        super::dump::start_write_trap();
        super::dump::start_spin_trace();
        super::pool_watch::start(image.base());
        super::pool_trace::start(image.base());
        super::bridge::start_profile();
    }
    let dlls = dlls.to_vec();
    let failure = std::sync::Arc::new(Mutex::new(None::<String>));
    let failed = failure.clone();
    let thread = thread::spawn("title-main", host_stack(stack), move || {
        thread::apply_frame_thread_qos_for(qos);
        // SAFETY: forwarded from the caller.
        unsafe {
            for (i, dll) in dlls.iter().enumerate() {
                if !attach_dll(&dll.image, DLL_PROCESS_ATTACH, 1) {
                    for done in dlls[..i].iter().rev() {
                        attach_dll(&done.image, DLL_PROCESS_DETACH, 1);
                    }
                    *failed.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(format!("DllMain of {} returned FALSE", dll.name));
                    return STATUS_DLL_INIT_FAILED;
                }
                register_dll_thread_notices(&dll.image);
            }
            register_thread_callbacks(image);
            attach(image, DLL_PROCESS_ATTACH);
            let code = call_thread_entry(entry, 0);
            attach(image, DLL_PROCESS_DETACH);
            for dll in dlls.iter().rev() {
                attach_dll(&dll.image, DLL_PROCESS_DETACH, 1);
            }
            code
        }
    })
    .context("spawning title main thread")?;
    let code = thread.join();
    match failure.lock().unwrap_or_else(|e| e.into_inner()).take() {
        Some(message) => Err(anyhow::anyhow!(message)),
        None => Ok(code),
    }
}

// These tests map and run an x86-64 entry stub, so they need the x86-64 host.
#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static MAIN_QOS: AtomicU32 = AtomicU32::new(0);

    extern "C" fn record_main_qos() -> u32 {
        MAIN_QOS.store(thread::current_qos_class(), Ordering::SeqCst);
        11
    }

    extern "win64" fn noop_entry(arg: usize) -> u32 {
        arg as u32
    }

    fn entry_probe_pe(target: u64) -> Vec<u8> {
        let mut pe = vec![0u8; 0x400];
        let put16 = |d: &mut [u8], at: usize, v: u16| d[at..at + 2].copy_from_slice(&v.to_le_bytes());
        let put32 = |d: &mut [u8], at: usize, v: u32| d[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let put64 = |d: &mut [u8], at: usize, v: u64| d[at..at + 8].copy_from_slice(&v.to_le_bytes());
        pe[0..2].copy_from_slice(b"MZ");
        put32(&mut pe, 0x3C, 0x40);
        pe[0x40..0x44].copy_from_slice(b"PE\0\0");
        put16(&mut pe, 0x44, baremetal_pe::MACHINE_AMD64);
        put16(&mut pe, 0x46, 1);
        put16(&mut pe, 0x54, 240);
        put16(&mut pe, 0x56, 0x0022);
        let opt = 0x58;
        put16(&mut pe, opt, 0x20B);
        put32(&mut pe, opt + 16, 0x1000); // AddressOfEntryPoint = 0x1000
        put64(&mut pe, opt + 24, 0x6200_0000_0000);
        put32(&mut pe, opt + 32, 0x1000);
        put32(&mut pe, opt + 36, 0x200);
        put32(&mut pe, opt + 56, 0x2000);
        put32(&mut pe, opt + 60, 0x200);
        put32(&mut pe, opt + 72, 1 << 20); // SizeOfStackReserve
        put32(&mut pe, opt + 108, 16);
        put32(&mut pe, opt + 112 + baremetal_pe::layout::dir::BASERELOC * 8, 0x1040);
        put32(&mut pe, opt + 112 + baremetal_pe::layout::dir::BASERELOC * 8 + 4, 8);
        let sec = opt + 240;
        pe[sec..sec + 5].copy_from_slice(b".text");
        put32(&mut pe, sec + 8, 0x200);
        put32(&mut pe, sec + 12, 0x1000);
        put32(&mut pe, sec + 16, 0x200);
        put32(&mut pe, sec + 20, 0x200);
        put32(&mut pe, sec + 36, 0x6000_0020);
        // RVA 0x1000: `mov rax, target; jmp rax` (tail-calls bridged `record_main_qos`).
        pe[0x200..0x202].copy_from_slice(&[0x48, 0xB8]);
        pe[0x202..0x20A].copy_from_slice(&target.to_le_bytes());
        pe[0x20A..0x20C].copy_from_slice(&[0xFF, 0xE0]);
        // Empty reloc block at RVA 0x1040 (file 0x240) so `map` can relocate anywhere.
        put32(&mut pe, 0x240, 0x1000);
        put32(&mut pe, 0x244, 8);
        pe
    }

    #[test]
    fn run_entry_and_spawn_title_thread_apply_each_qos_mode() {
        // Its title threads call other tests' thread callbacks, and it sets the watch's image.
        let _turn = crate::native::title_state_lock();
        let stub = super::super::bridge::host_callbacks(&[(
            record_main_qos as *const () as usize,
            false,
        )])
        .unwrap()[0] as u64;
        let image: &'static NativeImage =
            Box::leak(Box::new(NativeImage::map(&entry_probe_pe(stub), None).unwrap()));
        image.finalize().unwrap();

        let cases = [
            (thread::TitleQos::Off, false, false),
            (thread::TitleQos::Frame, true, false),
            (thread::TitleQos::All, true, true),
        ];
        for (mode, want_main, want_worker) in cases {
            MAIN_QOS.store(0, Ordering::SeqCst);
            // SAFETY: `image` is finalized and its entry tail-calls a bridged host callback.
            let rc = unsafe { run_entry_with_qos(image, &[], mode) }.unwrap();
            assert_eq!(rc, 11);
            let main_qos = MAIN_QOS.load(Ordering::SeqCst);
            assert_eq!(
                main_qos == thread::QOS_CLASS_USER_INTERACTIVE,
                want_main,
                "mode={mode:?} main_qos={main_qos:#x}"
            );

            let worker_qos = std::sync::Arc::new(AtomicU32::new(0));
            let worker_qos_start = worker_qos.clone();
            // SAFETY: `noop_entry` is a pure `extern "win64"` function of one `usize` argument.
            let handle = unsafe {
                spawn_title_thread_with_qos(
                    "qos-worker-probe",
                    1 << 20,
                    noop_entry as *const () as usize,
                    7,
                    mode,
                    move || {
                        worker_qos_start.store(thread::current_qos_class(), Ordering::SeqCst);
                    },
                    |_| {},
                )
                .unwrap()
            };
            assert_eq!(handle.join(), 7);
            let seen_worker = worker_qos.load(Ordering::SeqCst);
            assert_eq!(
                seen_worker == thread::QOS_CLASS_USER_INTERACTIVE,
                want_worker,
                "mode={mode:?} worker_qos={seen_worker:#x}"
            );
        }
        baremetal_platform::watch::set_image(0, 0);
    }
}

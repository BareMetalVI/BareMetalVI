//! The native macOS path: map a title's PE image into a macOS process with
//! no Windows loader and no Wine, bind its imports against `baremetal-hle`,
//! and run it.
//!
//! * [`image`] maps, relocates and protects an image;
//! * [`teb`], [`guest`] and [`run`] run the title's recompiled code (`baremetal-recomp`,
//!   loaded through `baremetal-rt`) in the arm64 process: the TEB, static TLS, and
//!   calls into guest code;
//! * [`dll`] loads the title's own DLLs.
//!
//! `docs/native-host.md` explains the design and the interfaces other
//! components (the Metal backend, the recompiler) code against.

#[cfg(not(target_arch = "aarch64"))]
compile_error!(
    "the macOS host is a native arm64 build only: build without --target x86_64-apple-darwin (Rosetta support was removed, #196)"
);

pub mod dll;
mod image;
pub mod seh;

pub use image::{NativeImage, TlsTemplate};

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
pub mod descriptor_sites;

mod run;
pub mod guest;
pub mod teb;
pub mod threadctl;

pub use guest::{call_win64, exit_title_thread, is_title_code};

/// The arm64 host has no bridge frames to walk: callers of title code are not known.
pub mod dump {
    pub(crate) use super::read_checked;

    pub fn caller_chain() -> Vec<usize> {
        Vec::new()
    }
}

/// A qword at `at`, if the kernel says it can be read.
pub(crate) fn read_checked(at: usize) -> Option<usize> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, out: *mut u64) -> i32;
    }
    let (mut v, mut got) = (0usize, 0u64);
    // SAFETY: `v` is 8 writable bytes; the kernel checks the source.
    let r = unsafe { mach_vm_read_overwrite(mach_task_self_, at as u64, 8, &raw mut v as u64, &mut got) };
    (r == 0 && got == 8).then_some(v)
}

pub use run::{
    attach, attach_dll, disable_thread_calls, register_dll_thread_notices,
    register_thread_callbacks, run_entry, run_entry_with, spawn_title_thread,
    spawn_title_thread_with,
};

/// Tests that use process-wide title state take turns under this lock (#148). Every title thread
/// a test starts calls the thread callbacks of every image another test registered, and that test
/// may unmap the image or free what its callbacks write to. `run_entry` sets the write watch's
/// image range, which decides what the watch's tests count as a site.
#[cfg(test)]
pub(crate) fn title_state_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

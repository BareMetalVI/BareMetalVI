//! The host's global allocator on macOS: the system allocator, or mimalloc's per-thread heaps with
//! `BAREMETAL_MIMALLOC=1` (#1083). Only the host's Rust allocations move: the title's memory, Metal
//! and the system frameworks keep their own allocators.
//!
//! The choice is made once, at the first allocation, and holds for the whole process, so every block
//! is freed and resized by the allocator that made it. It reads the environment with `getenv`, not
//! through the switch registry: the registry's parser allocates, and nothing may allocate while the
//! allocator is still choosing. `main` logs the choice next to the registry's reading of the switch.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicU8, Ordering};

const UNDECIDED: u8 = 0;
const SYSTEM: u8 = 1;
const MIMALLOC: u8 = 2;

static CHOICE: AtomicU8 = AtomicU8::new(UNDECIDED);

unsafe extern "C" {
    fn getenv(name: *const c_char) -> *const c_char;
}

/// Mimalloc only when the switch is exactly `1`, as the registry reads an "only one" switch.
fn wants_mimalloc(value: Option<&[u8]>) -> bool {
    value == Some(b"1".as_slice())
}

#[inline]
fn mimalloc_on() -> bool {
    match CHOICE.load(Ordering::Relaxed) {
        SYSTEM => false,
        MIMALLOC => true,
        _ => choose(),
    }
}

#[cold]
fn choose() -> bool {
    // SAFETY: `getenv` takes a NUL-terminated name and returns null or a NUL-terminated string that
    // stays valid while we read it; it allocates nothing.
    let value = unsafe {
        let p = getenv(c"BAREMETAL_MIMALLOC".as_ptr());
        (!p.is_null()).then(|| CStr::from_ptr(p).to_bytes())
    };
    let want = if wants_mimalloc(value) {
        MIMALLOC
    } else {
        SYSTEM
    };
    // The first thread to choose wins; another one that chose at the same time reads the same
    // environment and takes the winner's choice either way.
    match CHOICE.compare_exchange(UNDECIDED, want, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => want == MIMALLOC,
        Err(chosen) => chosen == MIMALLOC,
    }
}

/// Whether the host's Rust allocations go to mimalloc (for the start-up log line).
pub(crate) fn uses_mimalloc() -> bool {
    mimalloc_on()
}

/// The global allocator, installed in `main.rs`.
pub(crate) struct HostAlloc;

// SAFETY: every call goes to the one allocator chosen before the first block and never changed, so
// each block is freed and resized by the allocator that made it; both allocators meet the contract.
unsafe impl GlobalAlloc for HostAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on unchanged.
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.alloc(layout)
            } else {
                System.alloc(layout)
            }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on unchanged.
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.alloc_zeroed(layout)
            } else {
                System.alloc_zeroed(layout)
            }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from the same allocator (the choice never changes).
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.dealloc(ptr, layout)
            } else {
                System.dealloc(ptr, layout)
            }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr` came from the same allocator (the choice never changes).
        unsafe {
            if mimalloc_on() {
                mimalloc::MiMalloc.realloc(ptr, layout, new_size)
            } else {
                System.realloc(ptr, layout, new_size)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::wants_mimalloc;

    #[test]
    fn only_exactly_one_turns_mimalloc_on() {
        assert!(wants_mimalloc(Some(b"1")));
        for value in [
            None,
            Some(&b""[..]),
            Some(b"0"),
            Some(b"on"),
            Some(b"true"),
            Some(b"11"),
            Some(b" 1"),
        ] {
            assert!(!wants_mimalloc(value), "{value:?}");
        }
    }
}

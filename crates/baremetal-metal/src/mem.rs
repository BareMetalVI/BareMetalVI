//! Page-aligned host reservations, standing in for what the native host will hand us.

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Apple Silicon pages are 16 KiB; `bytesNoCopy` wants this alignment and a multiple of it in length.
pub fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// An anonymous mapping, zero-filled, optionally at a requested fixed address.
pub struct Region {
    pub ptr: *mut u8,
    pub len: usize,
}

impl Region {
    /// `fixed` maps at exactly that address (how the title sees its own memory).
    pub fn new(len: usize, fixed: Option<usize>) -> Option<Region> {
        let mut flags = libc::MAP_ANON | libc::MAP_PRIVATE;
        if fixed.is_some() {
            flags |= libc::MAP_FIXED;
        }
        let want = fixed.unwrap_or(0) as *mut c_void;
        // SAFETY: anonymous mapping; a fixed address is the caller's chosen free range.
        let p = unsafe { libc::mmap(want, len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        (p != libc::MAP_FAILED).then(|| Region { ptr: p.cast(), len })
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: ptr/len came from mmap in `new`.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

/// A file's bytes, mapped to be read: pages macOS drops when memory is short and reads again when they are asked
/// for, so no memory of this program (#8). Only for files that are never written in place.
pub struct FileMap {
    ptr: *const u8,
    len: usize,
}

/// The files mapped now, and their bytes (`BAREMETAL_TRACE_MEMORY`).
pub static FILES_MAPPED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

// SAFETY: bytes that are only read, and stay until the last owner drops them.
unsafe impl Send for FileMap {}
// SAFETY: as above.
unsafe impl Sync for FileMap {}

impl FileMap {
    pub fn open(path: &std::path::Path) -> std::io::Result<FileMap> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        // SAFETY: a new mapping of an open file; it stays when the file is closed or deleted.
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        FILES_MAPPED[0].fetch_add(1, Relaxed);
        FILES_MAPPED[1].fetch_add(len, Relaxed);
        Ok(FileMap { ptr: ptr.cast(), len })
    }
}

impl AsRef<[u8]> for FileMap {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: ptr/len came from mmap in `open`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for FileMap {
    fn drop(&mut self) {
        FILES_MAPPED[0].fetch_sub(1, Relaxed);
        FILES_MAPPED[1].fetch_sub(self.len, Relaxed);
        // SAFETY: ptr/len came from mmap in `open`.
        unsafe { libc::munmap(self.ptr.cast_mut().cast(), self.len) };
    }
}

/// `BAREMETAL_MALLOC_FLUSH_S=<n>`: every n seconds macOS takes back the memory of the blocks this program has
/// freed (#8). malloc keeps them for the next blocks of their size, and macOS takes back only a part by itself.
pub fn flush_malloc() {
    use crate::frame_time::{Metric, count};
    use baremetal_platform::mem::footprint;
    let Some(seconds @ 1..) = baremetal_core::switches::MALLOC_FLUSH_S.var().ok().and_then(|s| s.parse().ok()) else { return };
    let run = move || {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(seconds));
            let (before, started) = (footprint(), std::time::Instant::now());
            if !flush_freed(RECLAIM) {
                return tracing::warn!("BAREMETAL_MALLOC_FLUSH_S: this macOS does not offer it, nothing is flushed");
            }
            count(Metric::MallocFlushUs, started.elapsed().as_micros() as u64);
            count(Metric::MallocFlushedMb, (before.saturating_sub(footprint()) >> 20) as u64);
        }
    };
    if let Err(error) = std::thread::Builder::new().name("malloc flush".into()).spawn(run) {
        tracing::warn!(%error, "BAREMETAL_MALLOC_FLUSH_S: no thread");
    }
}

/// Two functions of libsystem_kernel that no header has, so a macOS may come without them: where the list of
/// freed blocks lies that malloc shares with the kernel, and to have the kernel empty it.
const RECLAIM: [&CStr; 2] = [c"mach_vm_reclaim_get_rings_for_task", c"mach_vm_reclaim_ring_flush"];

/// Has the kernel empty the list of freed blocks. It may do so at any time by itself, so malloc expects it.
/// False, and nothing done, if this macOS has no such functions or no such list.
fn flush_freed(functions: [&CStr; 2]) -> bool {
    type Rings = unsafe extern "C" fn(task: u32, address_and_size: *mut [u64; 2], count: *mut u32) -> i32;
    type Flush = unsafe extern "C" fn(ring: u64, entries: u32) -> i32;
    // SAFETY: looks up two functions by name.
    let [rings, flush] = functions.map(|name| unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) });
    if rings.is_null() || flush.is_null() {
        return false;
    }
    let (mut ring, mut count) = ([[0u64; 2]; 8], 8);
    // SAFETY: the types of the two functions (xnu, libsyscall/mach/vm_reclaim.c), this task's own port, and room
    // for `count` rings.
    unsafe {
        let (rings, flush) = (std::mem::transmute::<*mut c_void, Rings>(rings), std::mem::transmute::<*mut c_void, Flush>(flush));
        if rings(mach_task_self(), ring.as_mut_ptr(), &mut count) != 0 {
            return false;
        }
        ring.iter().take(count as usize).for_each(|&[address, _]| _ = flush(address, u32::MAX));
    }
    true
}

unsafe extern "C" {
    fn mach_task_self() -> u32;
    fn mach_vm_allocate(task: u32, addr: *mut u64, size: u64, flags: i32) -> i32;
    fn mach_vm_deallocate(task: u32, addr: u64, size: u64) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn mach_vm_remap(
        target: u32,
        addr: *mut u64,
        size: u64,
        mask: u64,
        flags: i32,
        src_task: u32,
        src_addr: u64,
        copy: i32,
        cur: *mut i32,
        max: *mut i32,
        inherit: u32,
    ) -> i32;
}

const VM_FLAGS_ANYWHERE: i32 = 1;
const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_OVERWRITE: i32 = 0x4000;
const VM_INHERIT_SHARE: u32 = 0;

/// Two virtual aliases of the same physical pages (the shape of "one mach VM object, mapped twice").
pub struct Alias {
    pub primary: *mut u8,
    pub alias: *mut u8,
    pub len: usize,
}

impl Alias {
    pub fn new(len: usize) -> Result<Alias, i32> {
        let mut a = 0u64;
        // SAFETY: plain Mach VM calls on our own task with local out-parameters.
        unsafe {
            let t = mach_task_self();
            let r = mach_vm_allocate(t, &mut a, len as u64, VM_FLAGS_ANYWHERE);
            if r != 0 {
                return Err(r);
            }
            let (mut b, mut cur, mut max) = (0u64, 0i32, 0i32);
            let r = mach_vm_remap(
                t,
                &mut b,
                len as u64,
                0,
                VM_FLAGS_ANYWHERE,
                t,
                a,
                0,
                &mut cur,
                &mut max,
                VM_INHERIT_SHARE,
            );
            if r != 0 {
                mach_vm_deallocate(t, a, len as u64);
                return Err(r);
            }
            Ok(Alias {
                primary: a as *mut u8,
                alias: b as *mut u8,
                len,
            })
        }
    }
}

impl Drop for Alias {
    fn drop(&mut self) {
        // SAFETY: both ranges came from the Mach calls in `new`.
        unsafe {
            let t = mach_task_self();
            mach_vm_deallocate(t, self.primary as u64, self.len as u64);
            mach_vm_deallocate(t, self.alias as u64, self.len as u64);
        }
    }
}

/// One range of this task's address space showing pages of other mappings side by side: what a
/// title's buffer view over 64 KiB pages of several pools is, as memory one `MTLBuffer` can wrap.
pub struct Stitch {
    pub ptr: *mut u8,
    pub len: usize,
}

impl Stitch {
    /// `len` zero-filled bytes in which each piece `(at, src, n)` shows the `n` bytes mapped at
    /// `src` (shared, not copied) at offset `at`. Offsets, sources and lengths are multiples of
    /// the kernel's page size (16 KiB on Apple Silicon, also for a translated process).
    pub fn new(len: usize, pieces: &[(usize, *mut u8, usize)]) -> Result<Stitch, String> {
        let mut base = 0u64;
        // SAFETY: plain Mach VM calls on our own task; every range written is inside the
        // allocation made here, and a failure frees it.
        unsafe {
            let t = mach_task_self();
            let r = mach_vm_allocate(t, &mut base, len as u64, VM_FLAGS_ANYWHERE);
            if r != 0 {
                return Err(format!("mach_vm_allocate of {len:#x} bytes: {r}"));
            }
            for &(at, src, n) in pieces {
                if at.checked_add(n).is_none_or(|end| end > len) {
                    mach_vm_deallocate(t, base, len as u64);
                    return Err(format!("a piece at {at:#x}+{n:#x} outside {len:#x} bytes"));
                }
                let (mut to, mut cur, mut max) = (base + at as u64, 0i32, 0i32);
                let r = mach_vm_remap(
                    t,
                    &mut to,
                    n as u64,
                    0,
                    VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                    t,
                    src as u64,
                    0,
                    &mut cur,
                    &mut max,
                    VM_INHERIT_SHARE,
                );
                if r != 0 || to != base + at as u64 {
                    mach_vm_deallocate(t, base, len as u64);
                    return Err(format!("mach_vm_remap of {n:#x} bytes from {src:p}: {r}"));
                }
            }
        }
        Ok(Stitch { ptr: base as *mut u8, len })
    }

    /// Unmaps a range [`Stitch::new`] made, given up with [`Stitch::into_raw`].
    ///
    /// # Safety
    /// `ptr` and `len` are a stitch's own, and nothing uses the range any more.
    pub unsafe fn free(ptr: *mut u8, len: usize) {
        // SAFETY: the caller's contract.
        unsafe { mach_vm_deallocate(mach_task_self(), ptr as u64, len as u64) };
    }

    /// The range, no longer unmapped when this is dropped ([`Stitch::free`] does it).
    pub fn into_raw(self) -> (*mut u8, usize) {
        let r = (self.ptr, self.len);
        std::mem::forget(self);
        r
    }
}

impl Drop for Stitch {
    fn drop(&mut self) {
        // SAFETY: the range came from `new`.
        unsafe { mach_vm_deallocate(mach_task_self(), self.ptr as u64, self.len as u64) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_platform::mem::footprint;

    #[test]
    fn macos_takes_back_what_was_freed() {
        if !flush_freed(RECLAIM) {
            return;
        }
        // Other tests take and free memory at the same time: the best of four.
        let given_back = (0..4).map(|_| {
            let blocks: Vec<Vec<u8>> = (0..8).map(|_| vec![1; 8 << 20]).collect();
            let held = footprint();
            drop(blocks);
            flush_freed(RECLAIM);
            held.saturating_sub(footprint())
        });
        let most = given_back.max();
        assert!(most >= Some(48 << 20), "{most:?} of 64 MiB");
    }

    #[test]
    fn a_macos_without_the_functions_flushes_nothing() {
        assert!(!flush_freed([c"no_such_function", RECLAIM[1]]));
        assert!(!flush_freed([RECLAIM[0], c"no_such_function"]));
    }
}

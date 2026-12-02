//! Page-aligned host reservations, standing in for what the native host will hand us.

use std::ffi::c_void;

/// The process VM page size. Rosetta can report 4 KiB on Apple Silicon.
pub fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// The kernel page alignment required by Metal's no-copy buffers.
pub fn kernel_page_size() -> usize {
    page_size().max(16 * 1024)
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

unsafe extern "C" {
    fn mach_task_self() -> u32;
    #[allow(clippy::too_many_arguments)]
    fn mach_vm_map(
        task: u32,
        addr: *mut u64,
        size: u64,
        mask: u64,
        flags: i32,
        object: u32,
        offset: u64,
        copy: u32,
        cur: i32,
        max: i32,
        inherit: u32,
    ) -> i32;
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
const VM_INHERIT_COPY: u32 = 1;
const VM_PROT_READ_WRITE: i32 = 3;

fn kernel_page_mask() -> u64 {
    kernel_page_size() as u64 - 1
}

fn reserve_kernel_aligned(len: usize) -> Result<u64, i32> {
    let mut addr = 0;
    // SAFETY: request a fresh anonymous mapping anywhere in our task. The mask aligns the
    // address to a kernel page even if the process uses smaller VM pages.
    let result = unsafe {
        mach_vm_map(
            mach_task_self(),
            &mut addr,
            len as u64,
            kernel_page_mask(),
            VM_FLAGS_ANYWHERE,
            0,
            0,
            0,
            VM_PROT_READ_WRITE,
            VM_PROT_READ_WRITE,
            VM_INHERIT_COPY,
        )
    };
    if result == 0 { Ok(addr) } else { Err(result) }
}

/// Two virtual aliases of the same physical pages (the shape of "one mach VM object, mapped twice").
pub struct Alias {
    pub primary: *mut u8,
    pub alias: *mut u8,
    pub len: usize,
}

impl Alias {
    pub fn new(len: usize) -> Result<Alias, i32> {
        let a = reserve_kernel_aligned(len)?;
        // SAFETY: remap our own allocation into a fresh range with local out-parameters.
        unsafe {
            let t = mach_task_self();
            let (mut b, mut cur, mut max) = (0u64, 0i32, 0i32);
            let r = mach_vm_remap(
                t,
                &mut b,
                len as u64,
                kernel_page_mask(),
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
        let base = reserve_kernel_aligned(len)
            .map_err(|err| format!("mach_vm_map of {len:#x} stitched bytes: {err}"))?;
        // SAFETY: every range replaced is inside our new mapping. A failure frees it.
        unsafe {
            let t = mach_task_self();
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
        Ok(Stitch {
            ptr: base as *mut u8,
            len,
        })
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

    #[test]
    fn aliases_and_stitches_keep_kernel_alignment_in_fragmented_process_vm() {
        let page = kernel_page_size();
        let mut live = Vec::new();
        for _ in 0..16 {
            // Hold a process-sized mapping so later allocations cannot reuse the same address.
            let separator = Region::new(page_size(), None).unwrap();
            let pages = Alias::new(2 * page).unwrap();
            assert_eq!(pages.primary as usize % page, 0, "pool backing");
            assert_eq!(pages.alias as usize % page, 0, "pool alias");
            // SAFETY: both pages belong to the live alias.
            let second_page = unsafe { pages.primary.add(page) };
            let stitched = Stitch::new(page, &[(0, second_page, page)]).unwrap();
            assert_eq!(stitched.ptr as usize % page, 0, "Metal span");

            // SAFETY: the mappings are live, in bounds and never used by other threads.
            unsafe {
                pages.alias.add(page).write_volatile(73);
                assert_eq!(stitched.ptr.read_volatile(), 73);
                stitched.ptr.write_volatile(37);
                assert_eq!(second_page.read_volatile(), 37);
            }
            live.push((stitched, pages, separator));
        }
    }
}

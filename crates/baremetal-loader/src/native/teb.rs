//! The thread environment block title code expects at `gs:`.
//!
//! Title code reads `gs:[0x30]` (TEB self), `gs:[0x58]` (the thread's static
//! TLS array), `gs:[0x60]` (the PEB), `gs:[0x10]` (stack limit) and so on.
//! Recompiled code (`baremetal-rt`) keeps the guest GS base per thread and
//! points it at this TEB; the host's own thread state is untouched.
//! `docs/native-host.md` has the layout.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::image::TlsTemplate;

pub const TEB_SIZE: usize = 0x2000;
pub const OFF_STACK_BASE: usize = 0x08;
pub const OFF_STACK_LIMIT: usize = 0x10;
pub const OFF_SELF: usize = 0x30;
pub const OFF_PROCESS_ID: usize = 0x40;
pub const OFF_THREAD_ID: usize = 0x48;
pub const OFF_TLS_ARRAY: usize = 0x58;
pub const OFF_PEB: usize = 0x60;
pub const OFF_LAST_ERROR: usize = 0x68;
pub const OFF_TLS_SLOTS: usize = 0x1480;
pub const TLS_SLOT_COUNT: usize = 64;
/// Modules with static TLS one thread can hold (the array's length).
pub const MAX_TLS_MODULES: usize = 64;
const PEB_SIZE: usize = 0x800;
const OFF_PEB_IMAGE_BASE: usize = 0x10;

struct LiveThread {
    teb: usize,
    tls_array: usize,
    /// TLS blocks allocated after this thread started (for late-loaded DLLs),
    /// freed when its TEB is dropped.
    late_blocks: Vec<(usize, Layout)>,
}

/// Every live thread with a TEB. Lock order with `TLS_MODULES`: always lock
/// `TLS_MODULES` before `LIVE`.
static LIVE: Mutex<Vec<LiveThread>> = Mutex::new(Vec::new());

static TLS_MODULES: Mutex<Vec<TlsTemplate>> = Mutex::new(Vec::new());
static PEB: AtomicUsize = AtomicUsize::new(0);

fn alloc_tls_block(t: &TlsTemplate) -> (*mut u8, Layout) {
    let layout = Layout::from_size_align(t.block_len().max(1), 64).expect("layout");
    // SAFETY: a non-zero layout; the template is in a mapped image.
    let block = unsafe { alloc_zeroed(layout) };
    assert!(!block.is_null(), "out of memory for a TLS block");
    let init = t.end.saturating_sub(t.start);
    if init > 0 {
        // SAFETY: the template's initial data is `init` readable bytes.
        unsafe { std::ptr::copy_nonoverlapping(t.start as *const u8, block, init) };
    }
    (block, layout)
}

/// Gives a mapped image its TLS index, writes it where the image reads
/// `_tls_index`, populates a block in every already-live thread's TLS array,
/// and arranges for every thread started from now on to get a block. Call
/// before [`super::NativeImage::finalize`] makes that word read-only.
pub fn register_tls(template: TlsTemplate) -> u32 {
    let mut modules = TLS_MODULES.lock().unwrap_or_else(|e| e.into_inner());
    let index = modules.len();
    assert!(index < MAX_TLS_MODULES, "too many modules with static TLS");
    modules.push(template);
    // SAFETY: the template's index word is in the image the caller mapped.
    unsafe { (template.index_at as *mut u32).write(index as u32) };
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    for thread in live.iter_mut() {
        let (block, layout) = alloc_tls_block(&template);
        // SAFETY: `tls_array` has `MAX_TLS_MODULES` entries and stays alive until
        // `ThreadTeb::drop` removes this entry under `LIVE`.
        unsafe {
            let slot = (thread.tls_array as *const AtomicUsize).add(index);
            (*slot).store(block as usize, Ordering::Release);
        }
        thread.late_blocks.push((block as usize, layout));
    }
    index as u32
}

fn peb() -> usize {
    let p = PEB.load(Ordering::Acquire);
    if p != 0 {
        return p;
    }
    let layout = Layout::from_size_align(PEB_SIZE, 0x1000).expect("layout");
    // SAFETY: a non-zero layout.
    let fresh = unsafe { alloc_zeroed(layout) } as usize;
    match PEB.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => fresh,
        Err(winner) => {
            // SAFETY: ours, never shared.
            unsafe { dealloc(fresh as *mut u8, layout) };
            winner
        }
    }
}

/// Records the title's main image in the PEB (`ImageBaseAddress`).
pub fn set_image_base(base: usize) {
    // SAFETY: inside our PEB block.
    unsafe { ((peb() + OFF_PEB_IMAGE_BASE) as *mut usize).write(base) };
}

struct ThreadTeb {
    teb: *mut u8,
    tls_array: Box<[AtomicUsize; MAX_TLS_MODULES]>,
    /// Initial TLS blocks and, on the lifted path, the guest stack unless `_fresh_stack` is it.
    blocks: Vec<(*mut u8, Layout)>,
    /// With `BAREMETAL_FRESH_PAGES` the guest stack, only held to be freed with the rest.
    #[cfg(target_os = "macos")]
    _fresh_stack: Option<FreshStack>,
}

impl ThreadTeb {
    /// Builds the calling thread's TEB. Must run with the host GS base.
    fn new() -> ThreadTeb {
        let layout = Layout::from_size_align(TEB_SIZE, 0x1000).expect("layout");
        // SAFETY: a non-zero layout.
        let teb = unsafe { alloc_zeroed(layout) };
        assert!(!teb.is_null(), "out of memory for a TEB");
        let tls_array: Box<[AtomicUsize; MAX_TLS_MODULES]> =
            Box::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        let mut blocks = Vec::new();
        let modules = TLS_MODULES.lock().unwrap_or_else(|e| e.into_inner());
        for (i, t) in modules.iter().enumerate() {
            let (block, layout) = alloc_tls_block(t);
            tls_array[i].store(block as usize, Ordering::Relaxed);
            blocks.push((block, layout));
        }
        #[cfg(target_os = "macos")]
        let fresh_stack = baremetal_core::switch_on!(baremetal_core::switches::FRESH_PAGES).then(FreshStack::new);
        #[cfg(target_os = "macos")]
        let fresh_top = fresh_stack.as_ref().map(|s| (s.0 as usize + GUEST_STACK, GUEST_STACK));
        #[cfg(not(target_os = "macos"))]
        let fresh_top = None;
        let (top, size) = fresh_top.unwrap_or_else(|| alloc_guest_stack(&mut blocks));
        let put = |off: usize, v: usize| {
            // SAFETY: inside the TEB block.
            unsafe { teb.add(off).cast::<usize>().write(v) }
        };
        put(OFF_STACK_BASE, top);
        put(OFF_STACK_LIMIT, top - size);
        put(OFF_SELF, teb as usize);
        put(OFF_PROCESS_ID, std::process::id() as usize);
        put(
            OFF_THREAD_ID,
            baremetal_platform::thread::current_id() as usize,
        );
        put(OFF_TLS_ARRAY, tls_array.as_ptr() as usize);
        put(OFF_PEB, peb());
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(LiveThread {
                teb: teb as usize,
                tls_array: tls_array.as_ptr() as usize,
                late_blocks: Vec::new(),
            });
        drop(modules);
        ThreadTeb {
            teb,
            tls_array,
            blocks,
            #[cfg(target_os = "macos")]
            _fresh_stack: fresh_stack,
        }
    }
}

impl Drop for ThreadTeb {
    fn drop(&mut self) {
        let _ = CURRENT_PTR.try_with(|p| {
            if p.get() == self.teb {
                p.set(std::ptr::null_mut());
            }
        });
        let _ = &self.tls_array;
        let late_blocks = {
            let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = live.iter().position(|t| t.teb == self.teb as usize) {
                live.swap_remove(pos).late_blocks
            } else {
                Vec::new()
            }
        };
        for (block, layout) in late_blocks {
            // SAFETY: allocated by `alloc_tls_block` in `register_tls`.
            unsafe { dealloc(block as *mut u8, layout) };
        }
        for (block, layout) in self.blocks.drain(..) {
            // SAFETY: allocated in `new` with this layout.
            unsafe { dealloc(block, layout) };
        }
        let layout = Layout::from_size_align(TEB_SIZE, 0x1000).expect("layout");
        // SAFETY: allocated in `new`.
        unsafe { dealloc(self.teb, layout) };
    }
}

thread_local! {
    static CURRENT: RefCell<Option<ThreadTeb>> = const { RefCell::new(None) };
    static CURRENT_PTR: std::cell::Cell<*mut u8> = const { std::cell::Cell::new(std::ptr::null_mut()) };
}

/// The calling thread's TEB, made on first use. Call it from host code
/// (the host GS base).
#[inline]
pub fn current() -> *mut u8 {
    let cached = CURRENT_PTR.with(std::cell::Cell::get);
    if !cached.is_null() {
        return cached;
    }
    current_slow()
}

#[cold]
fn current_slow() -> *mut u8 {
    CURRENT.with(|c| {
        let teb = c.borrow_mut().get_or_insert_with(ThreadTeb::new).teb;
        CURRENT_PTR.with(|p| p.set(teb));
        teb
    })
}

/// `GetLastError`'s variable for the calling thread.
pub fn last_error_slot() -> *mut u32 {
    // SAFETY: inside the TEB block.
    unsafe { current().add(OFF_LAST_ERROR).cast() }
}

/// Zeroes TLS slot `index` (of the 64 `TlsAlloc` hands out) in every live thread, as `TlsFree`
/// does on Windows: a slot handed out again reads 0 everywhere.
pub fn clear_tls_slot(index: usize) {
    assert!(index < TLS_SLOT_COUNT);
    for thread in LIVE.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let slot = (thread.teb + OFF_TLS_SLOTS + index * 8) as *const AtomicUsize;
        // SAFETY: inside a TEB that stays alive while it is in `LIVE`, which is locked.
        unsafe { (*slot).store(0, Ordering::Relaxed) };
    }
}

/// The 64 slots `TlsAlloc` hands out, for the calling thread.
pub fn tls_slots() -> *mut usize {
    // SAFETY: inside the TEB block.
    unsafe { current().add(OFF_TLS_SLOTS).cast() }
}

const GUEST_STACK: usize = 16 << 20;

/// A guest stack in pages of its own (`BAREMETAL_FRESH_PAGES`): malloc hands the stack of a thread that has ended to
/// the next one and zeroes all of it by hand, 16 MB written for the few pages a thread uses (#8).
#[cfg(target_os = "macos")]
struct FreshStack(*mut u8);

#[cfg(target_os = "macos")]
impl FreshStack {
    fn new() -> Self {
        use baremetal_platform::mem::{FreshTag, fresh};
        Self(fresh(GUEST_STACK, FreshTag::Stack).expect("out of memory for a guest stack"))
    }
}

#[cfg(target_os = "macos")]
impl Drop for FreshStack {
    fn drop(&mut self) {
        // SAFETY: `new` made it; ThreadTeb::drop has taken the thread from LIVE.
        let released = unsafe { baremetal_platform::mem::release_fresh(self.0, GUEST_STACK) };
        if let Err(error) = released {
            tracing::warn!(%error, "a guest stack was not given back");
        }
    }
}

/// Lifted code uses a separate stack, owned by the thread along with its TEB.
fn alloc_guest_stack(blocks: &mut Vec<(*mut u8, Layout)>) -> (usize, usize) {
    // Over the allocator's own alignment Rust zeroes the pages itself, and so touches all of them.
    let layout = Layout::from_size_align(GUEST_STACK, 16).expect("layout");
    // SAFETY: a nonzero layout. ThreadTeb::drop frees it after removing the thread from LIVE.
    let lo = unsafe { alloc_zeroed(layout) };
    assert!(!lo.is_null(), "out of memory for a guest stack");
    assert!(lo.addr().is_multiple_of(0x4000), "a guest stack off its page");
    blocks.push((lo, layout));
    (lo as usize + GUEST_STACK, GUEST_STACK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_register_tls_populates_already_live_threads() {
        // A registration lasts as long as the process: every thread that makes its TEB later
        // copies `INIT`, in this test binary too. So the template's data must outlive this test
        // (#148: on this test's stack, other tests' new threads read a freed stack and crashed).
        static INIT: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let teb = current();
        let template = TlsTemplate {
            start: INIT.as_ptr() as usize,
            end: INIT.as_ptr() as usize + INIT.len(),
            zero_fill: 8,
            index_at: Box::leak(Box::new(u32::MAX)) as *mut u32 as usize,
        };
        let index = register_tls(template);
        // SAFETY: `register_tls` wrote the index through `index_at`.
        assert_eq!(unsafe { (template.index_at as *const u32).read() }, index);

        // SAFETY: `teb` is this thread's live TEB and `OFF_TLS_ARRAY` points to its TLS array.
        let block = unsafe {
            let array = *(teb.add(OFF_TLS_ARRAY) as *const *const AtomicUsize);
            (*array.add(index as usize)).load(Ordering::Acquire) as *const u8
        };
        assert!(!block.is_null(), "live thread must receive a TLS block for late-loaded DLL");
        // SAFETY: `block` has `INIT.len() + zero_fill` bytes allocated by `alloc_tls_block`.
        let bytes = unsafe { std::slice::from_raw_parts(block, 16) };
        assert_eq!(&bytes[..8], &INIT);
        assert_eq!(&bytes[8..16], &[0u8; 8]);
    }

    #[test]
    fn a_guest_stack_takes_memory_only_where_it_is_used() {
        unsafe extern "C" {
            fn mincore(addr: *const std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
        }
        let mut blocks = Vec::new();
        // The best of four: a block that another test's thread has just freed is zeroed by hand.
        let held = (0..4).map(|_| {
            let (top, size) = alloc_guest_stack(&mut blocks);
            let mut pages = vec![0; size / 0x4000];
            // SAFETY: the stack's own pages, and a byte for each.
            assert_eq!(unsafe { mincore((top - size) as *const _, size, pages.as_mut_ptr()) }, 0);
            // SAFETY: inside the stack, which is zeroed and still allocated.
            assert_eq!(unsafe { ((top - 8) as *const u64).read() }, 0);
            pages.iter().filter(|p| **p & 1 != 0).count()
        });
        let held = held.min().expect("four stacks");
        assert!(held <= 1, "{held} of 1024 pages");
        // SAFETY: allocated with this layout above, and not used again.
        blocks.into_iter().for_each(|(at, layout)| unsafe { dealloc(at, layout) });
    }

    /// Also the stack that takes the place of one just freed, which malloc zeroes by hand.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_fresh_stack_holds_only_the_pages_written_every_time() {
        unsafe extern "C" {
            fn mincore(addr: *const std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
        }
        for _ in 0..8 {
            let stack = FreshStack::new();
            // SAFETY: the last 8 bytes of a live stack.
            let last = unsafe { stack.0.add(GUEST_STACK - 8) }.cast::<u64>();
            // SAFETY: as above.
            unsafe {
                assert_eq!(last.read(), 0);
                last.write(1);
            }
            let mut pages = vec![0; GUEST_STACK / 0x4000];
            // SAFETY: the stack's own pages, and a byte for each.
            assert_eq!(unsafe { mincore(stack.0 as *const _, GUEST_STACK, pages.as_mut_ptr()) }, 0);
            assert_eq!(pages.iter().filter(|p| **p & 1 != 0).count(), 1);
        }
    }

    #[test]
    fn alloc_tls_block_accepts_zero_init_template_with_null_start() {
        let template = TlsTemplate {
            start: 0,
            end: 0,
            zero_fill: 16,
            index_at: 0,
        };
        let (block, layout) = alloc_tls_block(&template);
        assert!(!block.is_null());
        // SAFETY: `alloc_tls_block` allocated and zeroed `layout.size() >= 16` bytes.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(block, 16), &[0u8; 16]);
            dealloc(block, layout);
        }
    }

    #[test]
    fn current_returns_cached_non_null_teb_without_reborrowing() {
        let p1 = current();
        assert!(!p1.is_null());
        CURRENT.with(|c| {
            let _guard = c.borrow();
            // Even while `CURRENT` is borrowed, `current()` succeeds via `CURRENT_PTR`.
            assert_eq!(current(), p1);
        });
    }
}

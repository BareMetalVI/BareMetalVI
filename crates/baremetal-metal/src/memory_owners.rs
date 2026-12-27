//! `BAREMETAL_TRACE_MEMORY`: who holds malloc's memory and Metal's, by the function of ours that asked for it
//! (#8). malloc tells of its blocks through `malloc_logger`, the hook macOS's own stack logging uses; one block
//! in 256 is remembered and every large one, so a run pays a few nanoseconds a call. Metal's buffers, textures,
//! heaps and ray structures are remembered as they are made. With the switch off nothing here runs.

use objc2::rc::Weak;
use objc2::runtime::{AnyObject, Imp, Sel};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// How many frames of this program are kept of a call.
const OWN: usize = 8;
type Frames = [usize; OWN];

/// This program's code, `[start, end)`.
static CODE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

fn find_code() {
    unsafe extern "C" {
        fn _dyld_get_image_header(image: u32) -> *const c_void;
        fn getsegmentdata(
            header: *const c_void,
            name: *const c_char,
            size: *mut usize,
        ) -> *const u8;
    }
    let mut size = 0;
    // SAFETY: image 0 is the program itself; a local out-pointer.
    let start = unsafe { getsegmentdata(_dyld_get_image_header(0), c"__TEXT".as_ptr(), &mut size) }
        as usize;
    CODE[1].store(start + size, Relaxed);
    CODE[0].store(start, Relaxed);
}

/// The return addresses of the calling frames that lie in this program, innermost first. Allocates nothing.
#[inline(never)]
fn own_frames() -> Frames {
    unsafe extern "C" {
        fn pthread_self() -> *mut c_void;
        fn pthread_get_stackaddr_np(thread: *mut c_void) -> *mut c_void;
        fn pthread_get_stacksize_np(thread: *mut c_void) -> usize;
    }
    let [start, end] = [0, 1].map(|n| CODE[n].load(Relaxed));
    let (mut out, mut n) = ([0; OWN], 0);
    let mut frame: usize;
    // SAFETY: the calling thread's own handle, and its frame pointer read.
    let (top, bottom) = unsafe {
        std::arch::asm!("mov {}, x29", out(reg) frame, options(nomem, nostack, preserves_flags));
        let top = pthread_get_stackaddr_np(pthread_self()) as usize;
        (top, top - pthread_get_stacksize_np(pthread_self()))
    };
    for _ in 0..64 {
        if frame < bottom || !frame.is_multiple_of(8) || frame + 16 > top {
            break;
        }
        // SAFETY: a frame record of this thread's stack: the ABI keeps x29 on one, and each next one is checked
        // to lie above the last and below the stack's top.
        let [next, back] = unsafe { *(frame as *const [usize; 2]) };
        if (start..end).contains(&back) {
            out[n] = back;
            n += 1;
        }
        if n == OWN || next <= frame {
            break;
        }
        frame = next;
    }
    out
}

/// A block of malloc's that is remembered. An address of 0 is a free place.
struct Block {
    address: AtomicUsize,
    /// Its bytes times how many blocks it stands for, with [`HUGE`].
    bytes: AtomicU64,
    frames: [AtomicUsize; OWN],
}

const PLACES: usize = 1 << 16;
/// A block lies in one of this many places after the one its address names.
const WINDOW: usize = 16;
static BLOCKS: [Block; PLACES] = [const {
    Block {
        address: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
        frames: [const { AtomicUsize::new(0) }; OWN],
    }
}; PLACES];
/// Bytes that found no place.
static LOST: AtomicU64 = AtomicU64::new(0);

const LARGE: usize = 256 << 10;
/// Marks the bytes of a block that malloc gives a region of its own (VM tag 3).
const HUGE: u64 = 1 << 63;

fn spread(address: usize) -> usize {
    (address >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32
}

/// How many blocks the one of `bytes` at `address` stands for; 0 if it is not remembered. `None` for the bytes:
/// whether one there may have been.
fn stands_for(address: usize, bytes: Option<usize>) -> u64 {
    let hash = spread(address);
    match (address.is_multiple_of(16 << 10), bytes) {
        (true, None) => 1,
        (true, Some(LARGE..)) => 1,
        (true, _) if hash.is_multiple_of(16) => 16,
        (false, _) if hash.is_multiple_of(256) => 256,
        _ => 0,
    }
}

fn places(address: usize) -> impl Iterator<Item = &'static Block> {
    (0..WINDOW).map(move |n| &BLOCKS[(spread(address) / 256 + n) % PLACES])
}

/// `malloc_logger_t` of macOS's malloc (`stack_logging.h`): `kind` 2 a block was made, 4 one goes, 6 both.
/// Must not allocate, nor wait.
extern "C" fn on_malloc(
    kind: u32,
    _zone: usize,
    first: usize,
    second: usize,
    made: usize,
    _skip: u32,
) {
    let (new, gone) = (kind & 2 != 0, kind & 4 != 0);
    if gone && stands_for(first, None) != 0 {
        for place in places(first) {
            if place.address.load(Relaxed) == first {
                place.address.store(0, Relaxed);
                break;
            }
        }
    }
    let bytes = if gone { second } else { first };
    let blocks = if new && made != 0 {
        stands_for(made, Some(bytes))
    } else {
        0
    };
    if blocks == 0 {
        return;
    }
    let free = |p: &&Block| p.address.compare_exchange(0, 1, Relaxed, Relaxed).is_ok();
    let Some(place) = places(made).find(free) else {
        LOST.fetch_add(bytes as u64 * blocks, Relaxed);
        return;
    };
    place.bytes.store(
        bytes as u64 * blocks | if bytes > 2 << 20 { HUGE } else { 0 },
        Relaxed,
    );
    for (to, from) in place.frames.iter().zip(own_frames()) {
        to.store(from, Relaxed);
    }
    place.address.store(made, Relaxed);
}

/// Follows malloc from here on, with `BAREMETAL_TRACE_MEMORY`. Call it before the program holds much.
pub fn follow_malloc() {
    type Logger = extern "C" fn(u32, usize, usize, usize, usize, u32);
    if std::env::var_os("BAREMETAL_TRACE_MEMORY").is_none() {
        return;
    }
    find_code();
    // SAFETY: the hook is a pointer-sized variable of libsystem_malloc that every malloc reads; it stays null
    // unless malloc's own stack logging is on, which is then left alone.
    unsafe {
        let hook = libc::dlsym(libc::RTLD_DEFAULT, c"malloc_logger".as_ptr()).cast::<AtomicUsize>();
        if let Some(hook) = hook.as_ref() {
            let _ = hook.compare_exchange(0, on_malloc as Logger as usize, Relaxed, Relaxed);
        }
    }
}

/// What Metal made: the object, whether it is a heap, and who asked.
struct Made(Weak<AnyObject>, bool, Frames);
// SAFETY: Metal's resources may be used from any thread; only their size is read.
unsafe impl Send for Made {}

static MADE: Mutex<Option<HashMap<usize, Made>>> = Mutex::new(None);

/// The device's methods that make something with memory of its own, or over the title's.
const MAKERS: [&CStr; 7] = [
    c"newHeapWithDescriptor:",
    c"newBufferWithLength:options:",
    c"newBufferWithBytes:length:options:",
    c"newBufferWithBytesNoCopy:length:options:deallocator:",
    c"newTextureWithDescriptor:",
    c"newAccelerationStructureWithSize:",
    c"newAccelerationStructureWithDescriptor:",
];
static MAKER: [AtomicUsize; MAKERS.len()] = [const { AtomicUsize::new(0) }; MAKERS.len()];

type Maker =
    unsafe extern "C-unwind" fn(*mut AnyObject, Sel, usize, usize, usize, usize) -> *mut AnyObject;

/// Stands in for maker `N`: the same call, and the object remembered. All arguments are pointers or integers in
/// registers, and passing on a register the method does not read changes nothing.
unsafe extern "C-unwind" fn make<const N: usize>(
    this: *mut AnyObject,
    sel: Sel,
    a: usize,
    b: usize,
    c: usize,
    d: usize,
) -> *mut AnyObject {
    // SAFETY: the method this one replaced, stored before the exchange.
    let maker = unsafe { std::mem::transmute::<usize, Maker>(MAKER[N].load(Relaxed)) };
    // SAFETY: the caller's own arguments.
    let object = unsafe { maker(this, sel, a, b, c, d) };
    // SAFETY: a live object or null; it is only borrowed here.
    if let Some(live) = unsafe { object.as_ref() } {
        let made = Made(Weak::new(live), N == 0, own_frames());
        MADE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_default()
            .insert(object as usize, made);
    }
    object
}

/// Follows what `device` makes from here on, with `BAREMETAL_TRACE_MEMORY`.
pub(crate) fn follow_device(device: &AnyObject) {
    if std::env::var_os("BAREMETAL_TRACE_MEMORY").is_some() {
        follow(device);
    }
}

fn follow(device: &AnyObject) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        find_code();
        let stand_ins: [Maker; MAKERS.len()] = [
            make::<0>, make::<1>, make::<2>, make::<3>, make::<4>, make::<5>, make::<6>,
        ];
        for ((name, stand_in), slot) in MAKERS.iter().zip(stand_ins).zip(&MAKER) {
            let Some(method) = device.class().instance_method(Sel::register(name)) else {
                continue;
            };
            slot.store(method.implementation() as usize, Relaxed);
            // SAFETY: the stand-in takes what the method takes and gives back what it gives.
            unsafe { method.set_implementation(std::mem::transmute::<Maker, Imp>(stand_in)) };
        }
    });
}

/// The function a return address lies in, without its crate: `native::textures::Title::trace_memory`. `None`
/// for one that is not of our crates (the standard library's, compiled into the program).
fn function(address: usize) -> Option<String> {
    #[repr(C)]
    struct DlInfo([*const c_char; 4]);
    unsafe extern "C" {
        fn dladdr(address: *const c_void, info: *mut DlInfo) -> i32;
    }
    let mut info = DlInfo([std::ptr::null(); 4]);
    // SAFETY: a local out-pointer; the name is a string of dyld's that stays.
    unsafe {
        if dladdr((address - 1) as *const c_void, &mut info) == 0 || info.0[2].is_null() {
            return None;
        }
        path(CStr::from_ptr(info.0[2]).to_str().ok()?)
    }
}

/// The names in a mangled path (v0) after its first crate, if that one is ours: a function's path, a method's
/// module and its own name. A closure's own name is empty, and its function's stands before it.
fn path(symbol: &str) -> Option<String> {
    let mut rest = symbol.trim_start_matches('_').strip_prefix('R')?;
    let method = rest
        .trim_start_matches(['I', 'N', 'C', 'S'])
        .trim_start_matches(char::is_lowercase)
        .starts_with(['M', 'X', 'Y']);
    rest = &rest[rest.find("Cs")?..];
    let mut names: Vec<&str> = Vec::new();
    while let Some(tag) = rest.chars().next() {
        if tag.is_ascii_digit() {
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            let length: usize = rest[..digits].parse().ok()?;
            rest = rest[digits..].strip_prefix('_').unwrap_or(&rest[digits..]);
            names.push(rest.get(..length)?);
            rest = &rest[length..];
        } else if tag == 's' || names.is_empty() || method && (tag == 'B' || rest.starts_with("Cs"))
        {
            rest = &rest[rest.find('_')? + 1..];
        } else if method {
            rest = &rest[1..];
        } else {
            break;
        }
    }
    let (first, names) = names.split_first()?;
    if !first.starts_with("baremetal") || names.is_empty() {
        return None;
    }
    let names: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| !n.is_empty() && !n.starts_with("baremetal"))
        .collect();
    let kept = if names.len() > 4 {
        [&names[..3], &names[names.len() - 1..]].concat()
    } else {
        names
    };
    Some(kept.join("::"))
}

/// The functions of ours in `frames`, the innermost two: who asked, and for whom.
fn owner(frames: &Frames, known: &mut HashMap<usize, Option<String>>) -> String {
    let mut names: Vec<String> = Vec::new();
    for &at in frames.iter().take_while(|&&at| at != 0) {
        if let Some(name) = known.entry(at).or_insert_with(|| function(at)).clone()
            && !name.starts_with("memory_owners")
            && names.last() != Some(&name)
        {
            names.push(name);
        }
        if names.len() == 2 {
            break;
        }
    }
    if names.is_empty() {
        "macOS or a library".into()
    } else {
        names.join(" < ")
    }
}

/// Where in the program `frames` lie, ` @1a2b/3c4d`, innermost first: `atos -i -offset` gives each one's line and
/// the functions inlined there. A return address is the place after its call, so 1 less.
fn places_in_program(frames: &Frames) -> String {
    let at: Vec<String> = frames
        .iter()
        .take_while(|&&at| at != 0)
        .map(|at| format!("{:x}", at - 1 - CODE[0].load(Relaxed)))
        .collect();
    if at.is_empty() {
        String::new()
    } else {
        format!(" @{}", at.join("/"))
    }
}

/// Sums of bytes by owner, the largest first, and the sum of all.
type Owners = (Vec<(String, u64, u64)>, u64);

fn sum(held: impl Iterator<Item = (Frames, u64)>) -> Owners {
    static KNOWN: Mutex<Option<HashMap<usize, Option<String>>>> = Mutex::new(None);
    let mut calls: HashMap<Frames, (u64, u64)> = HashMap::new();
    for (frames, bytes) in held {
        let call = calls.entry(frames).or_default();
        call.0 += 1;
        call.1 += bytes;
    }
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_default();
    let mut owners: HashMap<String, (u64, u64, (u64, &Frames))> = HashMap::new();
    for (frames, (count, bytes)) in &calls {
        let of = owners
            .entry(owner(frames, known))
            .or_insert((0, 0, (0, frames)));
        of.0 += count;
        of.1 += bytes;
        of.2 = of.2.max((*bytes, frames));
    }
    let all = owners.values().map(|o| o.1).sum();
    let mut owners: Vec<_> = owners
        .into_iter()
        .map(|(name, (count, bytes, (_, call)))| (name + &places_in_program(call), count, bytes))
        .collect();
    owners.sort_by_key(|o| std::cmp::Reverse(o.2));
    (owners, all)
}

/// malloc's memory by owner, the bytes that found no place in the table, and the bytes and number of the blocks over 2 MiB.
pub(crate) fn of_malloc() -> (Owners, u64, [u64; 2]) {
    let mut huge = [0; 2];
    let held = BLOCKS.iter().filter_map(|b| {
        let at = b.address.load(Relaxed);
        let (frames, bytes) = (
            b.frames.each_ref().map(|f| f.load(Relaxed)),
            b.bytes.load(Relaxed),
        );
        if at <= 1 || b.address.load(Relaxed) != at {
            return None;
        }
        if bytes & HUGE != 0 {
            huge = [huge[0] + (bytes & !HUGE), huge[1] + 1];
        }
        Some((frames, bytes & !HUGE))
    });
    let owners = sum(held);
    (owners, LOST.load(Relaxed), huge)
}

/// Metal's memory by owner.
pub(crate) fn of_metal() -> Owners {
    let lock = || MADE.lock().unwrap_or_else(|e| e.into_inner());
    // Read without the lock, which whoever makes something waits for.
    let mut made = lock().take().unwrap_or_default();
    let mut held: Vec<(Frames, u64)> = Vec::new();
    made.retain(|_, Made(object, heap, frames)| {
        let Some(object) = object.load() else {
            return false;
        };
        // SAFETY: both give the bytes the object has allocated.
        let bytes: usize = unsafe {
            if *heap {
                objc2::msg_send![&*object, currentAllocatedSize]
            } else {
                objc2::msg_send![&*object, allocatedSize]
            }
        };
        held.push((*frames, bytes as u64));
        true
    });
    // One made meanwhile at the address of one that has gone is the one that counts.
    made.extend(lock().take().unwrap_or_default());
    // What was made since then stays: only an address that is not there yet comes back.
    let mut now = lock();
    let now = now.get_or_insert_default();
    for (at, was) in made {
        now.entry(at).or_insert(was);
    }
    sum(held.into_iter())
}

/// `owners` in words: name, MiB and how many, the first `most` of them and the rest in one.
pub(crate) fn say((owners, all): &Owners, most: usize) -> String {
    let mib = |b: u64| b >> 20;
    let first: Vec<String> = owners
        .iter()
        .take(most)
        .map(|(name, count, bytes)| format!("{name} {} ({count})", mib(*bytes)))
        .collect();
    let rest: u64 = owners.iter().skip(most).map(|o| o.2).sum();
    format!(
        "{} MiB: {}; {} others {}",
        mib(*all),
        first.join(", "),
        owners.len().saturating_sub(most),
        mib(rest)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_symbol_gives_the_function_and_a_library_s_gives_none() {
        assert_eq!(
            path("_RNvNtNtCsk3P6ijkY8Wm_13baremetal_gpu6native4bake5names").as_deref(),
            Some("native::bake::names")
        );
        // A method of a generic type, with the type's arguments; and a closure in it.
        let method = "RNvMs0_NtNtCs1a_13baremetal_gpu6native8texturesINtNtB5_5title5TitleNtNtCs2b_15baremetal_metal5metal5MetalE12trace_memory";
        assert_eq!(
            path(method).as_deref(),
            Some("native::textures::title::trace_memory")
        );
        assert_eq!(
            path("_RNCNvNtCs1a_15baremetal_metal3gfx14create_texture0B5_").as_deref(),
            Some("gfx::create_texture")
        );
        // The standard library's functions made for a type of ours.
        assert_eq!(
            path("_RINvNtNtCs8Mbv00yxnRz_4core5slice4sortNtNtCs1a_13baremetal_gpu6native5TitleE"),
            None
        );
        assert_eq!(path("malloc"), None);
    }

    #[test]
    fn an_address_gives_its_function() {
        assert_eq!(
            function(crate::memory_trace::report as fn() as usize + 4).as_deref(),
            Some("memory_trace::report")
        );
        assert_eq!(function(libc::free as *const c_void as usize + 4), None);
    }

    /// No work runs on the GPU: a buffer is made and goes.
    #[test]
    fn what_metal_makes_is_counted_while_it_lives() {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};
        const BYTES: usize = 64 << 20;
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        follow((*device).as_ref());
        let before = of_metal().1;
        let buffer = device
            .newBufferWithLength_options(BYTES, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let held = of_metal();
        assert_eq!(held.1 - before, BYTES as u64, "{}", say(&held, 5));
        let place = held.0[0]
            .0
            .rsplit(['@', '/'])
            .next()
            .and_then(|at| usize::from_str_radix(at, 16).ok());
        assert!(
            place.is_some_and(|at| at < CODE[1].load(Relaxed) - CODE[0].load(Relaxed)),
            "{}",
            held.0[0].0
        );
        assert_eq!(of_metal().1, held.1, "it stays after it was counted");
        drop(buffer);
        assert_eq!(of_metal().1, before);
    }

    /// Blocks made and let go of as malloc tells it: a large one counts as itself, small ones by samples.
    #[test]
    fn malloc_s_blocks_are_counted_while_they_live() {
        find_code();
        let before = of_malloc().0.1;
        let held = |bytes: u64| of_malloc().0.1.abs_diff(before + bytes);
        let at = |n: usize| 0x7000_0000_0000 + n;
        on_malloc(10, 0, 40 << 20, 0, at(0), 0);
        assert_eq!(held(40 << 20), 0);
        on_malloc(14, 0, at(0), 90 << 20, at(1 << 30), 0);
        assert_eq!(held(90 << 20), 0, "moved and grown");
        assert!(of_malloc().2[0] >= 90 << 20, "in a region of its own");
        on_malloc(12, 0, at(1 << 30), 0, 0, 0);
        assert_eq!(held(0), 0);
        let small = |n: usize| at((n + 1) * 1040);
        (0..100_000).for_each(|n| on_malloc(10, 0, 1000, 0, small(n), 0));
        assert!(
            held(100_000_000) < 15_000_000,
            "one in 256 stands for all: {}",
            held(100_000_000)
        );
        (0..100_000).for_each(|n| on_malloc(12, 0, small(n), 0, 0, 0));
        assert_eq!(held(0), 0);
    }
}

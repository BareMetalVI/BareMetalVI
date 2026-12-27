//! A guard for the title's start (image offsets, title 1.0.2.1). The title draws its loading overlay as soon as one start-up
//! job has made it, and sets up the memory pools of its draws in a later job. The first overlay draw fills a set of
//! bindings. If a loading thread has marked the constants of all draws as changed since the frame began, the set gets
//! a copy of them from such a pool: before the set-up that is an `int3`, which ended 1 to 4 of 100 starts.
//!
//! The title calls what begins the fill through a table, and this puts a host function there. Until the pools are set up it
//! completes the set as the title does when the constants are not marked, as in all the other starts: no copy, no request.
//! The first fill after that puts the title's own function back. No code is changed, so it works with every lift. The
//! title's functions this relies on are compared by a check sum first; with any that differs the title starts as it is,
//! said so.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering::*};

use anyhow::Result;
use baremetal_core::switches::START_POOL_GUARD;
use baremetal_loader::resolution::{Patched, Place, matches};
use baremetal_rt::{Binding, Cpu, reg};

const FILL: usize = 0x12_3b70;
const SET: usize = 0x4fd_29c0;
const UNBIND: usize = 0x4d9_dcb0;
const SEND: usize = 0x4e3_1500;
const COPY: usize = 0x4fd_29e0;

const CODE: [Place; 8] = [
    Place {
        at: 0x4d_5880,
        what: "a set filled and bound",
        len: 0x23a,
        sum: 0x7e23_85a3_39c1_a5e9,
    },
    Place {
        at: FILL,
        what: "the overlay's set",
        len: 0x12,
        sum: 0x59ff_4d7c_f108_d1aa,
    },
    Place {
        at: SET,
        what: "the set of a number",
        len: 0x1b,
        sum: 0xffc3_ffb8_70b5_d7af,
    },
    Place {
        at: UNBIND,
        what: "a register changed",
        len: 0xe,
        sum: 0xb176_f63e_f5d8_07e8,
    },
    Place {
        at: SEND,
        what: "the marked state sent",
        len: 0x4bb,
        sum: 0x5bc4_1172_0dcc_34f4,
    },
    Place {
        at: COPY,
        what: "the bindings copied to a set",
        len: 0x146,
        sum: 0x065c_d735_8c14_60e4,
    },
    Place {
        at: 0x4e3_10f0,
        what: "the constants copied to a pool",
        len: 0x40f,
        sum: 0x3df5_c706_50eb_918e,
    },
    Place {
        at: 0xcc_8170,
        what: "the pools' set-up",
        len: 0x84c,
        sum: 0xd851_18bd_a0c4_508f,
    },
];

/// The overlay's set, and its entry in the table of what begins a fill.
const NUMBER: u64 = 16;
const ENTRY: usize = 0x620_2af0 + 8 * NUMBER as usize;
/// The title's own flag for its pools, set after the size, the ends and the address of each.
const SET_UP: usize = 0x77a_e1c0;
/// The register of the constants of all draws (two bytes).
const CONSTANTS: usize = 0x765_1170;
/// What is marked as changed of the state of all draws, four bytes for each recording thread; 8: the constants.
const MARKS: usize = 0x8fc_f880;
/// In the title's data of each thread: its context, and the two bytes whose sum is its number in [`MARKS`].
const CONTEXT: usize = 4776;
const THREAD: [usize; 2] = [4368, 4756];

/// The draws before the pools are set up, and those of them that would have asked a pool.
static EARLY: AtomicU32 = AtomicU32::new(0);
static LEFT_OUT: AtomicU32 = AtomicU32::new(0);

/// Puts the guard into the main image of `size` bytes at `base`. Prints what was refused.
///
/// # Safety
/// The image is mapped and writable, and no thread runs its code yet.
pub unsafe fn install(base: usize, size: usize) -> Result<()> {
    if !START_POOL_GUARD.on() {
        return Ok(());
    }
    // SAFETY: the caller's mapped image; `matches` checks the bounds.
    if let Some(place) = CODE
        .iter()
        .find(|&&place| unsafe { matches(base, size, place) } != Patched::Done)
    {
        eprintln!(
            "baremetal: {}: the code for {} at title+{:#x} is not the one expected (another build?); left at the title's own",
            START_POOL_GUARD.name, place.what, place.at
        );
        return Ok(());
    }
    let guard = baremetal_rt::import_thunk("loading overlay's set", Binding::Raw(stand_in))?;
    // SAFETY: in the image, whose code is the known one.
    unsafe { AtomicUsize::from_ptr((base + ENTRY) as *mut usize) }.store(guard as usize, Release);
    Ok(())
}

unsafe extern "C" fn stand_in(c: *mut Cpu) {
    let base = baremetal_rt::image_base();
    // SAFETY: the runtime's Cpu for the title's call. The thread's block names its data of the main image, which is the
    // first of all, and the title has made the context there before it fills a set.
    unsafe {
        let own = **(((*c).gs_base + 0x58) as *const *const usize);
        (*c).r[reg::RAX] = fill(base, own, &mut |at, args| {
            baremetal_rt::call_guest((base + at) as u64, args, 0).0
        });
    }
}

/// One fill of the overlay's set; `call` runs a function of the title. Returns whether the title completes the set, for which
/// it may ask a pool.
///
/// # Safety
/// `base` is an image that [`install`] accepts, and `own` the title's data of the calling thread.
unsafe fn fill(base: usize, own: usize, call: &mut dyn FnMut(usize, &[u64]) -> u64) -> u64 {
    let completes = call(FILL, &[]);
    // SAFETY: the places are in the image, and the title's functions named above use them and the context the same way.
    unsafe {
        if AtomicU8::from_ptr((base + SET_UP) as *mut u8).load(Acquire) != 0 {
            AtomicUsize::from_ptr((base + ENTRY) as *mut usize).store(base + FILL, Release);
            tracing::warn!(
                "loading overlay: pools set up; {} draws came before, {} pool requests left out",
                EARLY.load(Relaxed),
                LEFT_OUT.load(Relaxed)
            );
            return completes;
        }
        EARLY.fetch_add(1, Relaxed);
        let context = *((own + CONTEXT) as *const usize);
        *((context + 74252) as *mut u8) = 1;
        let register = *((base + CONSTANTS) as *const u16) as usize;
        let bound = (context + 64 + register / 4 * 8) as *mut u64;
        if register != 0 && *bound != 0 {
            *bound = 0;
            *((context + 32) as *mut u64) |= 1 << (register % 4);
            call(UNBIND, &[context as u64, register as u64, 0]);
            *((context + 25088 + register / 4 * 2) as *mut u16) = 0;
        }
        call(SEND, &[context as u64]);
        let set = call(SET, &[NUMBER]);
        call(COPY, &[context as u64, set]);
        // The title looks at the mark here, and asks a pool.
        let thread: usize = THREAD
            .iter()
            .map(|at| *((own + at) as *const u8) as usize)
            .sum();
        let marks = AtomicU32::from_ptr((base + MARKS + 4 * thread) as *mut u32);
        if marks.load(Relaxed) & 8 != 0 {
            LEFT_OUT.fetch_add(1, Relaxed);
            tracing::warn!(
                "loading overlay: pool request left out before the set-up; the start would end here"
            );
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_before_the_pools_are_set_up_makes_no_request() {
        // Zeroed, so only the pages written to take memory.
        let mut image = vec![0u8; MARKS + 8];
        image[CONSTANTS] = 9;
        image[MARKS + 4] = 8;
        let base = image.as_mut_ptr() as usize;
        let mut context = vec![0u64; 0x2_0000 / 8];
        context[8 + 2] = 0xabc0;
        let mut own = vec![0u64; 0x2000 / 8];
        own[CONTEXT / 8] = context.as_mut_ptr() as u64;
        own[THREAD[0] / 8] = 1;
        let thread = own.as_mut_ptr() as usize;
        let mut ran = Vec::new();
        let mut call = |at: usize, args: &[u64]| {
            ran.push((at, args.to_vec()));
            if at == SET { 0x5e7 } else { 1 }
        };

        // SAFETY: the vectors hold every place that is used.
        assert_eq!(unsafe { fill(base, thread, &mut call) }, 0);
        // SAFETY: as above.
        unsafe { AtomicU8::from_ptr((base + SET_UP) as *mut u8) }.store(1, Release);
        // SAFETY: as above.
        assert_eq!(unsafe { fill(base, thread, &mut call) }, 1);

        assert_eq!([&EARLY, &LEFT_OUT].map(|n| n.load(Relaxed)), [1, 1]);
        let own = own[CONTEXT / 8];
        assert_eq!(
            ran,
            [
                (FILL, vec![]),
                (UNBIND, vec![own, 9, 0]),
                (SEND, vec![own]),
                (SET, vec![16]),
                (COPY, vec![own, 0x5e7]),
                (FILL, vec![]),
            ]
        );
        assert_eq!(
            (context[8 + 2], context[4]),
            (0, 2),
            "the constants' register is free"
        );
        let entry = image[ENTRY..].first_chunk().unwrap();
        assert_eq!(
            usize::from_le_bytes(*entry),
            base + FILL,
            "the title's own again"
        );
    }

    #[test]
    fn another_image_is_left_alone() {
        let image = vec![0u8; MARKS];
        // SAFETY: the vector, whole.
        unsafe { install(image.as_ptr() as usize, image.len()) }.unwrap();
        assert_eq!(image[ENTRY..][..8], [0; 8]);
    }

    /// The title's own functions, on its own image with the data made by hand. With `BAREMETAL_START_POOL_GUARD=0` the
    /// first binding ends in the trap that ended starts.
    #[test]
    #[ignore = "needs the lifted title: BAREMETAL_LIFT_DIR, with the file it was lifted from in input/"]
    fn the_title_binds_the_overlays_set_with_and_without_its_pools() {
        const LEN: usize = 1 << 20;
        let dir = baremetal_core::switches::LIFT_DIR.var_os().unwrap();
        let exe = std::fs::read_dir(std::path::Path::new(&dir).join("input"))
            .unwrap()
            .map(|file| file.unwrap().path())
            .find(|file| file.extension().is_some_and(|e| e == "exe"))
            .unwrap();
        crate::native_arch::start().unwrap();
        let bytes = std::fs::read(&exe).unwrap();
        let image = baremetal_loader::native::NativeImage::map(&bytes, None).unwrap();
        crate::native_arch::attach(&exe.file_name().unwrap().to_string_lossy(), &image).unwrap();
        let base = image.base();
        // SAFETY: mapped, writable, and nothing has run yet.
        unsafe { install(base, image.info().size_of_image as usize) }.unwrap();
        let resolver = baremetal_hle::HleResolver::new(baremetal_hle::HostPolicy::default());
        let zero = baremetal_loader::UnimplementedPolicy::ReturnZero;
        crate::native_arch::bind(&image, &resolver, zero).unwrap();

        let [teb, stack, own, context, pool, rest] =
            std::array::from_fn(|_| vec![0u64; LEN / 8].leak().as_mut_ptr() as usize);
        let at: [usize; 9] = std::array::from_fn(|i| rest + i * 0x1000);
        let [threads, set, layout, mask, zero, bound, other, empty, table] = at;
        // SAFETY: every address below is in the image or in one of the blocks.
        let put = |at: usize, value: usize| unsafe { (at as *mut usize).write(value) };
        let byte = |at: usize| unsafe { &*((base + at) as *const AtomicU8) };
        let word = |at: usize| unsafe { &*((base + at) as *const AtomicU32) };
        put(teb + 0x30, teb);
        put(teb + 0x58, threads);
        (0..512).for_each(|i| put(threads + 8 * i, own));
        put(own + 8, 1);
        put(own + CONTEXT, context);
        // A set of two registers: the constants' and another, each bound to what names a description of 32 bytes.
        put(base + 0x765_0d90 + 16 * NUMBER as usize, set);
        put(set + 8, layout);
        put(set + 16, table);
        put(layout + 8, 2 << 16);
        put(layout + 24, 2 | (3 | 1 << 16) << 32);
        for (i, of) in [bound, other, empty].into_iter().enumerate() {
            put(of + 24, of + 64);
            (0..4).for_each(|k| put(of + 64 + 8 * k, 0x1111 * (i + 1)));
        }
        (0..5).for_each(|kind| put(base + 0x75e_7540 + 8 * kind, empty + 64));
        word(0x75e_7000).store(32, Relaxed);
        put(base + 0x875_9d00, zero);
        put(base + 0xa95_8670, zero);
        put(base + 0x765_1178, mask);
        put(mask, 1 << NUMBER);
        byte(CONSTANTS).store(9, Relaxed);
        // SAFETY: both blocks live on.
        unsafe {
            baremetal_rt::thread_init(teb as *mut u8, stack as *mut u8, (stack + LEN) as *mut u8)
        };

        let (done, end) = (byte(0x765_1190 + NUMBER as usize), word(0x77a_e34c));
        // What a draw leaves in the context and in the set.
        let bind = |marks: u32| {
            done.store(0, Relaxed);
            word(MARKS).store(marks, Relaxed);
            // SAFETY: both blocks, whole; no other thread knows them.
            let [context_now, table_now] = [(context, LEN), (table, 0x1000)]
                .map(|(at, len)| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) });
            context_now.fill(0);
            table_now.fill(0);
            put(context + 64 + 2 * 8, bound);
            put(context + 64 + 3 * 8, other);
            baremetal_rt::call_guest((base + 0x4d_5880) as u64, &[context as u64, NUMBER], 0);
            assert_eq!((done.load(Relaxed), word(MARKS).load(Relaxed)), (1, 0));
            (context_now.to_vec(), table_now.to_vec())
        };
        let counts = || [&EARLY, &LEFT_OUT, end].map(|n| n.load(Relaxed));
        let entry = unsafe { &*((base + ENTRY) as *const AtomicUsize) };
        let guard = entry.load(Relaxed);

        let marked = bind(8);
        assert_eq!(counts(), [1, 1, 0]);
        assert_eq!(
            (marked.1[0], marked.1[32]),
            (0x33, 0x22),
            "the constants are not bound"
        );
        entry.store(base + FILL, Relaxed);
        assert!(
            marked == bind(0),
            "the same as the title's own draw with nothing marked"
        );
        entry.store(guard, Relaxed);
        assert!(marked == bind(0));
        assert_eq!(counts(), [2, 1, 0]);

        word(0x77a_e264).store(0x1_0000, Relaxed);
        end.store(0x1_0000, Relaxed);
        put(base + 0x77a_e318, pool);
        byte(SET_UP).store(1, Release);
        bind(8);
        assert_eq!(counts(), [2, 1, 0xf800], "2044 bytes, in lines of 128");
        assert_eq!(entry.load(Relaxed), base + FILL);
        bind(8);
        assert_eq!(counts(), [2, 1, 0xf000]);
    }
}

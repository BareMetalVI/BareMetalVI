//! `BAREMETAL_UPSCALE_TO_OUTPUT=1`: with console Series X the title's own upscaler goes straight to the output size, as
//! the title has it do on Series S (image offsets, title 1.0.2.1).
//!
//! The upscaler has two scales: the size the world is drawn at (+0x90, the `OWN_SCALE` of `resolution.rs`) and the size
//! it upscales to (+0x94). For the second +0x28f1e70 takes at least 1.0 on Series S and at least 2/3 on Series X, which
//! at its usual scale is no upscaling: the picture is smoothed over time at the small size and stretched afterwards. That
//! is softer, and another program, so `frame_inputs` finds no inputs for `BAREMETAL_PRESENT_INTERPOLATION=scene`.
//!
//! The title calls that method through a table, and this puts a host function there, which calls the title's own and then
//! sets the second scale to 1.0. No code is changed, so it works with every lift. On Series S it changes nothing.

use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering::*};

use anyhow::Result;
use baremetal_core::switches::UPSCALE_TO_OUTPUT;
use baremetal_loader::resolution::{Patched, Place, matches};
use baremetal_rt::{Binding, Cpu, reg};

/// The method that sets both scales, as it is before `BAREMETAL_RENDER_SCALE` changes the first.
const SCALES: Place = Place {
    at: 0x28f_1e70,
    what: "the title's own upscaler's scales",
    len: 0x2d,
    sum: 0xaf5d_10ac_d280_ae1d,
};
/// Its entry in the upscaler's method table.
const ENTRY: usize = 0x630_0c38;
const TARGET_SCALE: usize = 0x94;

/// Puts the host function into the main image of `size` bytes at `base`, if the switch asks. Prints what was refused.
///
/// # Safety
/// The image is mapped and writable, no thread runs its code yet, and `resolution` has not changed it.
pub unsafe fn install(base: usize, size: usize) -> Result<()> {
    if !UPSCALE_TO_OUTPUT.on() {
        return Ok(());
    }
    // SAFETY: the caller's mapped image.
    if !unsafe { known(base, size) } {
        eprintln!(
            "baremetal: {}: {} at title+{:#x} are not the ones expected (another build?); left at the title's own",
            UPSCALE_TO_OUTPUT.name, SCALES.what, SCALES.at
        );
        return Ok(());
    }
    let host = baremetal_rt::import_thunk("own upscaler's scales", Binding::Raw(stand_in))?;
    // SAFETY: in the image, whose code is the known one.
    unsafe { AtomicUsize::from_ptr((base + ENTRY) as *mut usize) }.store(host as usize, Release);
    Ok(())
}

/// Whether the method and its entry in the table are the ones expected.
///
/// # Safety
/// The image is mapped.
unsafe fn known(base: usize, size: usize) -> bool {
    // SAFETY: the caller's mapped image; `matches` checks the bounds, and so does this for the entry.
    unsafe {
        matches(base, size, SCALES) == Patched::Done
            && ENTRY + 8 <= size
            && *((base + ENTRY) as *const usize) == base + SCALES.at
    }
}

unsafe extern "C" fn stand_in(c: *mut Cpu) {
    let own = (baremetal_rt::image_base() + SCALES.at) as u64;
    // SAFETY: the runtime's Cpu for the title's call, whose first argument is the upscaler.
    let was = unsafe {
        let upscaler = (*c).r[reg::RCX];
        set_scales(upscaler as usize, || {
            baremetal_rt::call_guest(own, &[upscaler], 0);
        })
    };
    static SAID: Once = Once::new();
    SAID.call_once(|| tracing::info!(was, "own upscaler: straight to the output size"));
}

/// Lets `own` set both scales, then the second to 1.0. Returns what the title had set.
///
/// # Safety
/// `upscaler` is the title's own upscaler, which no other thread changes meanwhile.
unsafe fn set_scales(upscaler: usize, own: impl FnOnce()) -> f32 {
    own();
    // SAFETY: the caller's promise.
    unsafe { ((upscaler + TARGET_SCALE) as *mut f32).replace(1.0) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_size_it_upscales_to_changes() {
        let mut upscaler = [0f32; 64];
        let at = upscaler.as_mut_ptr();
        // SAFETY: the array holds both scales.
        let was = unsafe {
            set_scales(at as usize, || {
                at.add(0x90 / 4).write(0.6667);
                at.add(TARGET_SCALE / 4).write(0.6668);
            })
        };
        assert_eq!(
            (was, upscaler[0x90 / 4], upscaler[TARGET_SCALE / 4]),
            (0.6668, 0.6667, 1.0)
        );
        assert_eq!(upscaler.iter().filter(|&&x| x != 0.0).count(), 2);
    }

    #[test]
    fn another_image_is_not_known() {
        // Zeroed, so it takes no memory.
        let image = vec![0u8; ENTRY + 8];
        // SAFETY: the vector, whole and in part.
        unsafe {
            assert!(!known(image.as_ptr() as usize, image.len()));
            assert!(!known(image.as_ptr() as usize, SCALES.at));
        }
    }

    /// The title's own method through its table, on its own image, for both consoles, with the switch as it is set.
    #[test]
    #[ignore = "needs the lifted title: BAREMETAL_LIFT_DIR, and BAREMETAL_GAME_DIR with the file it was lifted from"]
    fn the_title_upscales_to_the_output_size() {
        const LEN: usize = 1 << 20;
        /// Whether the title runs on a Series S. The number after it, 0 here, says that this is known already.
        const SERIES_S: usize = 0x71b_63b0;
        let exe = std::fs::read_dir(baremetal_core::switches::GAME_DIR.var_os().unwrap())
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

        let [teb, stack, threads, own] =
            std::array::from_fn(|_| vec![0u64; LEN / 8].leak().as_mut_ptr() as usize);
        // SAFETY: every address below is in the image or in one of the blocks, which live on.
        unsafe {
            *((teb + 0x30) as *mut usize) = teb;
            *((teb + 0x58) as *mut usize) = threads;
            (0..512).for_each(|i| *((threads + 8 * i) as *mut usize) = own);
            baremetal_rt::thread_init(teb as *mut u8, stack as *mut u8, (stack + LEN) as *mut u8);
        }
        let scales = |series_s: u8| {
            let mut upscaler = [0f32; 64];
            // SAFETY: as above.
            unsafe {
                *((base + SERIES_S) as *mut u8) = series_s;
                let method = *((base + ENTRY) as *const u64);
                baremetal_rt::call_guest(method, &[upscaler.as_mut_ptr() as u64], 0);
            }
            [0x90, TARGET_SCALE].map(|at| upscaler[at / 4])
        };
        let [x, s] = [scales(0), scales(1)];
        println!("Series X {x:?}, Series S {s:?}");
        assert_eq!(x[0], s[0], "the size the world is drawn at stays");
        assert_eq!(s[1], 1.0);
        assert_eq!(x[1] == 1.0, UPSCALE_TO_OUTPUT.on());
    }
}

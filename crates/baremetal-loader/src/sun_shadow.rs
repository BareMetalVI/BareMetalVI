//! Where the title keeps its settings for the sun's shadow, for `BAREMETAL_SUN_SHADOW_CHECKER`:
//! `baremetal_gpu::native::title_knobs` sets one of them while the title runs. No code is changed, so it
//! works with every lift.
//!
//! Found from code that uses them (image offsets, title 1.0.2.1), compared byte for byte first. With any
//! place that differs the switch does nothing, said so.

use crate::resolution::{Patched, Site, matches};
use crate::world_detail::number;
use baremetal_core::switches::SUN_SHADOW_CHECKER;

static SITES: [Site; 5] = [
    Site {
        at: 0xcc2468,
        what: "the settings' address",
        bytes: &[0x48, 0x89, 0x0d, 0x31, 0x56, 0x86, 0x07],
    },
    Site {
        at: 0xcc244b,
        what: "the settings' size, 0x130",
        bytes: &[0xb9, 0x30, 0x01, 0x00, 0x00],
    },
    // The two bytes become one bit of the flags the shadow's programs read: on, and off after all.
    Site {
        at: 0x688c9d,
        what: "every second pixel",
        bytes: &[0x80, 0xbe, 0x09, 0x01, 0x00, 0x00, 0x00],
    },
    Site {
        at: 0x688c3b,
        what: "every pixel after all",
        bytes: &[0x8a, 0x96, 0x0a, 0x01, 0x00, 0x00],
    },
    Site {
        at: 0x688c83,
        what: "their bit",
        bytes: &[0x41, 0xc1, 0xe2, 0x08],
    },
];

/// The byte's offset in the settings.
const CHECKER: usize = 0x109;

/// With the switch on, the address of the pointer to the settings in the title's image of `size` bytes at
/// `base`, and the byte's offset in them. Prints what was found or refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn asked(base: usize, size: usize) -> Option<(usize, usize)> {
    if !SUN_SHADOW_CHECKER.on() {
        return None;
    }
    // SAFETY: the caller's mapped image.
    match unsafe { find(base, size) } {
        Ok(pointer) => {
            println!("sun shadow     every second pixel, by the title's own programs");
            Some((pointer, CHECKER))
        }
        Err(site) => {
            eprintln!(
                "baremetal: {}: the code for {} at title+{:#x} is not the one expected (another build?); left at the title's own",
                SUN_SHADOW_CHECKER.name, site.what, site.at
            );
            None
        }
    }
}

/// # Safety
/// The image is mapped.
unsafe fn find(base: usize, size: usize) -> Result<usize, &'static Site> {
    for site in &SITES {
        // SAFETY: the caller's mapped image; `matches` checks the bounds.
        let Patched::Done = (unsafe { matches(base, size, site) }) else {
            return Err(site);
        };
    }
    Ok(base + number(&SITES[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settings_are_found_from_the_code() {
        // Zeroed, so only the pages written to take memory.
        let mut image = vec![0u8; 0x100_0000];
        let base = image.as_ptr() as usize;
        for site in &SITES {
            // SAFETY: a byte array of that length.
            let refused = unsafe { find(base, image.len()) }.unwrap_err();
            assert_eq!(refused.at, site.at, "one place that differs refuses all");
            image[site.at..][..site.bytes.len()].copy_from_slice(site.bytes);
        }
        // SAFETY: as above.
        let found = unsafe { find(base, image.len()) }.map_err(|site| site.at);
        assert_eq!(found, Ok(base + 0x8527aa0));
    }
}

//! Where the title keeps the byte that turns its async compute on, for `BAREMETAL_TITLE_ASYNC=0`: with it off, what the
//! title records for its second GPU queue goes to the first. `baremetal_gpu::native::title_async` changes it
//! while the title runs. No code is changed, so it works with every lift.
//!
//! The places are found from code that uses them (image offsets, title 1.0.2.1), compared byte for byte
//! first. With any that differs the switch does nothing, said so.
// Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later): crates/winmac-game/src/subrender.rs, which has the
// title store a 0 there as it starts (+0x19f4f78).

use crate::resolution::{Patched, Site, matches};
use crate::world_detail::number;
use baremetal_core::switches::TITLE_ASYNC;

/// Each with how far behind the address its code names the place lies.
static SITES: [(Site, usize); 4] = [
    (
        Site {
            at: 0x522ddf7,
            what: "the async compute byte",
            bytes: &[0x8a, 0x05, 0x5c, 0x5b, 0x71, 0x05],
        },
        0,
    ),
    // The main thread waits on it for the render thread to have recorded a frame.
    (
        Site {
            at: 0x23ceeb0,
            what: "the end of a recorded frame",
            bytes: &[0x48, 0x8b, 0x0d, 0x41, 0x1e, 0xe4, 0x07],
        },
        0,
    ),
    // Made as the title starts.
    (
        Site {
            at: 0x25c4d94,
            what: "a fence of the second queue",
            bytes: &[0x48, 0x8b, 0x0d, 0xcd, 0xf1, 0x0e, 0x05],
        },
        0,
    ),
    // Made with the first frame recorded: the first thread's context for async compute.
    (
        Site {
            at: 0x43c38c0,
            what: "the recording threads",
            bytes: &[0x4c, 0x8d, 0x2d, 0xa9, 0x9d, 0x87, 0x05],
        },
        0x30,
    ),
];

/// With the switch at 0, the addresses of the byte, of the semaphore's handle, and of the pointers to the
/// fence and the context, in the title's image of `size` bytes at `base`. Prints what was found or refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn asked(base: usize, size: usize) -> Option<[usize; 4]> {
    if TITLE_ASYNC.on() {
        return None;
    }
    // SAFETY: the caller's mapped image.
    match unsafe { find(base, size) } {
        Ok(places) => {
            println!("async compute  off once the title runs");
            Some(places)
        }
        Err(site) => {
            eprintln!(
                "baremetal: {}: the code for {} at title+{:#x} is not the one expected (another build?); left at the title's own",
                TITLE_ASYNC.name, site.what, site.at
            );
            None
        }
    }
}

/// # Safety
/// The image is mapped.
unsafe fn find(base: usize, size: usize) -> Result<[usize; 4], &'static Site> {
    let mut places = [0; 4];
    for (place, (site, behind)) in places.iter_mut().zip(&SITES) {
        // SAFETY: the caller's mapped image; `matches` checks the bounds.
        let Patched::Done = (unsafe { matches(base, size, site) }) else {
            return Err(site);
        };
        *place = base + number(site) + behind;
    }
    Ok(places)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_places_are_found_from_the_code() {
        // Zeroed, so only the pages written to take memory.
        let mut image = vec![0u8; 0xb00_0000];
        let base = image.as_ptr() as usize;
        for (site, _) in &SITES {
            // SAFETY: a byte array of that length.
            let refused = unsafe { find(base, image.len()) }.unwrap_err();
            assert_eq!(refused.at, site.at, "one place that differs refuses all");
            image[site.at..][..site.bytes.len()].copy_from_slice(site.bytes);
        }
        // SAFETY: as above.
        let found = unsafe { find(base, image.len()) }.map_err(|site| site.at);
        assert_eq!(
            found,
            Ok([0xa943959, 0xa210cf8, 0x76b3f68, 0x9c3d6a0].map(|at| base + at))
        );
    }
}

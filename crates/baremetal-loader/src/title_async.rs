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

/// Each with what its code names: a place, so far behind the address there, or an offset in an object (`None`).
static SITES: [(Site, Option<usize>); 9] = [
    (
        Site {
            at: 0x522ddf7,
            what: "the async compute byte",
            bytes: &[0x8a, 0x05, 0x5c, 0x5b, 0x71, 0x05],
        },
        Some(0),
    ),
    // The main thread waits on it for the render thread to have recorded a frame.
    (
        Site {
            at: 0x23ceeb0,
            what: "the end of a recorded frame",
            bytes: &[0x48, 0x8b, 0x0d, 0x41, 0x1e, 0xe4, 0x07],
        },
        Some(0),
    ),
    // Made as the title starts.
    (
        Site {
            at: 0x25c4d94,
            what: "a fence of the second queue",
            bytes: &[0x48, 0x8b, 0x0d, 0xcd, 0xf1, 0x0e, 0x05],
        },
        Some(0),
    ),
    // Made with the first frame recorded: the first thread's context for async compute.
    (
        Site {
            at: 0x43c38c0,
            what: "the recording threads",
            bytes: &[0x4c, 0x8d, 0x2d, 0xa9, 0x9d, 0x87, 0x05],
        },
        Some(0x30),
    ),
    // The render thread waits on a semaphore in there for a frame's draw lists.
    (
        Site {
            at: 0x23cf4c6,
            what: "the draw lists",
            bytes: &[0x48, 0x8b, 0x05, 0x73, 0xc2, 0x86, 0x07],
        },
        Some(0),
    ),
    (
        Site {
            at: 0x23cf4d0,
            what: "the wait for the draw lists",
            bytes: &[0x48, 0x8b, 0x88, 0xc0, 0x04, 0x00, 0x00],
        },
        None,
    ),
    (
        Site {
            at: 0x3d97315,
            what: "the render graph",
            bytes: &[0x48, 0x8b, 0x0d, 0x0c, 0xc3, 0x65, 0x05],
        },
        Some(0),
    ),
    // Releases that semaphore, then sets the count of its first node back to 1.
    (
        Site {
            at: 0x3d973c1,
            what: "the render graph's end",
            bytes: &[
                0xe8, 0x7a, 0xa6, 0x77, 0xfc, 0x66, 0xb8, 0x01, 0x00, 0x66, 0x89, 0x86, 0xe0, 0x0f,
                0x00, 0x00,
            ],
        },
        None,
    ),
    // Flushing a context flushes the async one linked to it too, if this byte in there is 1 (#1190).
    (
        Site {
            at: 0x57005,
            what: "a context's mark for work",
            bytes: &[0x80, 0xb9, 0xa4, 0x21, 0x01, 0x00],
        },
        None,
    ),
];

/// With the switch at 0, what the sites name in the title's image of `size` bytes at `base`, in their order.
/// Prints what was found or refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn asked(base: usize, size: usize) -> Option<[usize; 9]> {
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
unsafe fn find(base: usize, size: usize) -> Result<[usize; 9], &'static Site> {
    let mut places = [0; 9];
    for (place, (site, behind)) in places.iter_mut().zip(&SITES) {
        // SAFETY: the caller's mapped image; `matches` checks the bounds.
        let Patched::Done = (unsafe { matches(base, size, site) }) else {
            return Err(site);
        };
        *place = match behind {
            Some(behind) => base + number(site) + behind,
            None => u32::from_le_bytes(*site.bytes.last_chunk().expect("an offset")) as usize,
        };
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
        let [byte, recorded, fence, context, lists, graph] = [
            0xa943959, 0xa210cf8, 0x76b3f68, 0x9c3d6a0, 0x9c3b740, 0x93f3628,
        ]
        .map(|at| base + at);
        assert_eq!(
            found,
            Ok([
                byte, recorded, fence, context, lists, 0x4c0, graph, 0xfe0, 0x121a4
            ])
        );
    }
}

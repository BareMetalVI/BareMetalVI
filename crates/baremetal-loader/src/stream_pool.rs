//! Where the title keeps the books of its streaming pool, for `BAREMETAL_STREAM_POOL_MB`: one allocation of physical
//! pages for texture levels and geometry, a budget for all of it and one for each of ten categories, and a list of
//! its free pages. The title sets the sizes by the console alone: 3,977 MiB on Series S, 6,236 on Series X.
//! `baremetal_hle::modules::xmem_physical` makes the pool smaller and then shortens the books.
//!
//! No code is changed, so it works with every lift. The places are in the title's writable data (image offsets,
//! title 1.0.2.1); the functions that name them are compared by a check sum first. With any that differs the switch
//! does nothing, said so.
// Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later): crates/winmac-loader/src/stream_budget.rs and
// crates/winmac-game/src/pager.rs, which name the budgets and the pager's own data.

use crate::resolution::{Patched, Place, matches};
use baremetal_core::switches::STREAM_POOL_MB;

/// The title's functions that name the places in [`Books`].
const CODE: [Place; 7] = [
    Place {
        at: 0x247_9690,
        what: "the streaming budgets",
        len: 0xc2,
        sum: 0x4c23_474b_ad9d_1b04,
    },
    Place {
        at: 0x1e6_c110,
        what: "the start of the streaming pool",
        len: 0x3b7,
        sum: 0x0611_0661_6c61_7582,
    },
    Place {
        at: 0xf2_c470,
        what: "the pool's pages taken and given back",
        len: 0x8a8,
        sum: 0xe534_d049_f5f5_3fe6,
    },
    Place {
        at: 0x14_c640,
        what: "the pool's budget kept",
        len: 0x23a,
        sum: 0x0a9a_367a_0f41_9d4e,
    },
    Place {
        at: LOCK,
        what: "the pool's lock taken",
        len: 0xc9,
        sum: 0xdd1c_3b03_90c7_d61b,
    },
    Place {
        at: UNLOCK,
        what: "the pool's lock given back",
        len: 0x33,
        sum: 0xc910_8c79_d650_a1d2,
    },
    Place {
        at: 0x4fd_51b0,
        what: "what a category has in the pool",
        len: 0xe,
        sum: 0x06f4_e1b7_0df1_ea9f,
    },
];
const LOCK: usize = 0x4b40;
const UNLOCK: usize = 0x4d9_dab0;

/// Addresses in the title's image, of its own functions and of data it writes.
#[derive(Clone, Copy, Debug)]
pub struct Books {
    /// Bytes the pool may hand out, bytes in use and the most there ever were.
    pub budget: usize,
    pub used: usize,
    pub peak: usize,
    /// Not 0 since a request did not fit in (one byte; the title clears it).
    pub refused: usize,
    /// The budget of each of [`CATEGORIES`], eight bytes each, and what each has in the pool.
    pub categories: usize,
    pub held: usize,
    /// The free pages: a pointer to each page's next (21 bits, three to eight bytes), then the first, the last and
    /// their number, four bytes each.
    pub links: usize,
    pub free: [usize; 3],
    /// A pointer the title sets last as the pool starts.
    pub ready: usize,
    /// What guards all this, and the functions that take and give it back.
    pub guard: usize,
    pub lock: usize,
    pub unlock: usize,
}

/// The title's categories of streamed things, each with a budget.
pub const CATEGORIES: usize = 10;

const fn at(base: usize) -> Books {
    Books {
        budget: base + 0x9c3_e060,
        used: base + 0x98d_26d8,
        peak: base + 0x75d_db98,
        refused: base + 0x98d_26d0,
        categories: base + 0x98d_26e0,
        held: base + 0x9c3_e120,
        links: base + 0x71b_fcd0,
        free: [base + 0x71b_fcd8, base + 0x71b_fcdc, base + 0x71b_fce0],
        ready: base + 0x71b_fab0,
        guard: base + 0x71b_fad8,
        lock: base + LOCK,
        unlock: base + UNLOCK,
    }
}

/// The MB asked for, at first and at most, and the books in the title's image of `size` bytes at `base`; `None` with
/// the switch unset. Prints what was refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn asked(base: usize, size: usize) -> Option<([usize; 2], Books)> {
    let value = STREAM_POOL_MB.var().ok()?;
    // SAFETY: the caller's mapped image.
    let found = megabytes(&value)
        .ok_or_else(|| format!("{value:?} is no size in MB, nor two with a - between"))
        .and_then(|mb| Ok((mb, unsafe { find(base, size) }?)));
    found
        .inspect_err(|why| {
            eprintln!(
                "baremetal: {}: {why}; the title's streaming pool stays as it is",
                STREAM_POOL_MB.name
            )
        })
        .ok()
}

/// `<MB>`, or `<MB>-<MB>` for a pool that may grow.
fn megabytes(value: &str) -> Option<[usize; 2]> {
    let (first, most) = value.split_once('-').unwrap_or((value, value));
    let [first, most] = [first, most].map(|mb| {
        mb.trim()
            .parse()
            .ok()
            .filter(|mb| (1..=1 << 20).contains(mb))
    });
    Some([first?, most?]).filter(|[first, most]| first <= most)
}

/// # Safety
/// The image is mapped.
unsafe fn find(base: usize, size: usize) -> Result<Books, String> {
    // SAFETY: the caller's mapped image; `matches` checks the bounds.
    match CODE
        .iter()
        .find(|&&place| unsafe { matches(base, size, place) } != Patched::Done)
    {
        None => Ok(at(base)),
        Some(place) => Err(format!(
            "the code for {} at title+{:#x} is not the one expected (another build?)",
            place.what, place.at
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_is_a_number_of_megabytes() {
        assert_eq!(megabytes(" 2000 "), Some([2000, 2000]));
        assert_eq!(megabytes("2000-3500"), Some([2000, 3500]));
        for not in [
            "",
            "0",
            "-1",
            "2.5",
            "all",
            "2000000",
            "2000-",
            "3500-2000",
            "1-2-3",
        ] {
            assert_eq!(megabytes(not), None, "{not:?}");
        }
    }

    #[test]
    fn another_image_is_refused() {
        let image = vec![0u8; CODE[4].at + CODE[4].len];
        // SAFETY: the vector, whole.
        assert!(unsafe { find(image.as_ptr() as usize, image.len()) }.is_err());
        // SAFETY: as above.
        assert_eq!(
            unsafe { matches(image.as_ptr() as usize, image.len(), CODE[4]) },
            Patched::Differs
        );
    }
}

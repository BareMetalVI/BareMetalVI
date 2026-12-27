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
use baremetal_core::switches::STREAM_POOL_GO_ON;
use baremetal_core::switches::STREAM_POOL_MB;
use baremetal_core::switches::STREAM_SQUEEZE_FLOOR_MB;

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

/// What the title's streaming regulator stops the program by. Once a pass it throws out what matters least, if a request
/// did not fit. When it has found nothing to throw out for [`Stop::PASSES`] passes, a pass may end in an `int3`: if the
/// title holds its world until things have come, and those neither get fewer nor load.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    /// A pointer to the regulator, null while there is none.
    pub regulator: usize,
    /// Why the title holds its world (one byte): from 2 on for things that must come first.
    pub held: usize,
    /// Not 0 while the title loads and waits for it on the spot (one byte).
    pub forced: usize,
}

const HELD: usize = 0x744_6278;
const FORCED: usize = 0xab7_31e0;

impl Stop {
    /// In the regulator, four bytes: the passes in which it found nothing to throw out.
    pub const VAIN: usize = 0xdf0;
    pub const PASSES: u32 = 3;
}

/// The two functions the title calls by pointer that run a pass of the regulator, as image offsets.
pub const REGULATOR_PASSES: [u32; 2] = [0xca_3370, 0x110_c740];

/// The functions that name what is in [`Stop`].
const STOP_CODE: [Place; 5] = [
    Place {
        at: 0x227_9a30,
        what: "the streaming regulator's stop",
        len: 0x37d,
        sum: 0x2d4f_42f3_ea5d_0fe9,
    },
    Place {
        at: 0x227_9e50,
        what: "what the streaming regulator throws out",
        len: 0x4cf,
        sum: 0xbd49_8663_0e85_673d,
    },
    Place {
        at: 0x48_ebc0,
        what: "why the world is held",
        len: 7,
        sum: 0x4c2d_7ed6_9bc6_a7f0,
    },
    Place {
        at: REGULATOR_PASSES[0] as usize,
        what: "a pass of the streaming regulator",
        len: 0x25,
        sum: 0x30d8_49a7_9eaf_be7d,
    },
    Place {
        at: REGULATOR_PASSES[1] as usize,
        what: "a pass of the streaming regulator while the title waits",
        len: 0x21,
        sum: 0xb690_7890_ff5b_954a,
    },
];

/// [`Stop`] in the title's image of `size` bytes at `base`; `None` with STREAM_POOL_GO_ON or the smaller pool off. Prints
/// what was refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn stop(base: usize, size: usize) -> Option<Stop> {
    if !STREAM_POOL_GO_ON.on() || STREAM_POOL_MB.var().is_err() {
        return None;
    }
    // SAFETY: the caller's mapped image.
    unsafe { known(base, size, &STOP_CODE) }
        .inspect_err(|why| {
            eprintln!(
                "baremetal: {}: {why}; the title may stop itself in a full streaming pool",
                STREAM_POOL_GO_ON.name
            )
        })
        .ok()?;
    Some(Stop {
        regulator: base + 0x745_5e68,
        held: base + HELD,
        forced: base + FORCED,
    })
}

/// How the title takes texture levels away while its pool is full: from the first refused pass of its regulator to the
/// next one without a refusal, all levels together may grow by `room` minus the bytes in use, which is far below 0, as
/// the title leaves `room` at 0.
#[derive(Clone, Copy, Debug)]
pub struct Squeeze {
    /// Not 0 while it does (one byte).
    pub on: usize,
    /// Eight bytes behind the budgets of [`CATEGORIES`] that nothing else reads.
    pub room: usize,
    /// As in [`Stop`].
    pub held: usize,
    pub forced: usize,
}

const SQUEEZE_CODE: [Place; 3] = [
    Place {
        at: 0x3e4_46e0,
        what: "how far texture levels give way",
        len: 0x11e,
        sum: 0xad48_d535_62d8_73d0,
    },
    Place {
        at: 0x3e4_4840,
        what: "the texture levels chosen",
        len: 0x176,
        sum: 0x298c_aa98_bfdf_49ce,
    },
    Place {
        at: 0x509_7550,
        what: "a category's budget",
        len: 0xe,
        sum: 0x7f8c_9802_1fab_04fd,
    },
];

/// [`Squeeze`] in the title's image of `size` bytes at `base`; `None` with the smaller pool off. Prints what was refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn squeeze(base: usize, size: usize) -> Option<Squeeze> {
    STREAM_POOL_MB.var().ok()?;
    // SAFETY: the caller's mapped image.
    unsafe { known(base, size, &STOP_CODE).and_then(|()| known(base, size, &SQUEEZE_CODE)) }
        .inspect_err(|why| {
            eprintln!(
                "baremetal: {}: {why}; texture levels give way in a full streaming pool as the title says",
                STREAM_SQUEEZE_FLOOR_MB.name
            )
        })
        .ok()?;
    Some(Squeeze {
        on: base + 0x98c_c2a6,
        room: base + 0x98d_2730,
        held: base + HELD,
        forced: base + FORCED,
    })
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
    // SAFETY: the caller's mapped image.
    unsafe { known(base, size, &CODE) }.map(|()| at(base))
}

/// Whether the image has all of `code`, or the first place that differs.
///
/// # Safety
/// The image is mapped.
unsafe fn known(base: usize, size: usize, code: &[Place]) -> Result<(), String> {
    // SAFETY: the caller's mapped image; `matches` checks the bounds.
    match code
        .iter()
        .find(|&&place| unsafe { matches(base, size, place) } != Patched::Done)
    {
        None => Ok(()),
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
        assert!(unsafe { known(image.as_ptr() as usize, image.len(), &STOP_CODE) }.is_err());
        // SAFETY: as above.
        assert_eq!(
            unsafe { matches(image.as_ptr() as usize, image.len(), CODE[4]) },
            Patched::Differs
        );
    }
}

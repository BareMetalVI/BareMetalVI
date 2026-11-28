//! How the title asked the CPU to map each range of its graphics memory, kept while
//! `BAREMETAL_TEXTURE_BACK` is set and not `0` (#22). The console gives the CPU cached memory where a title
//! means to read what the GPU writes, and write-combined memory (uncached, slow to read) for the
//! GPU's own data (the GDK reference, features/graphics/graphics-memory-overview.md). So a
//! GPU-written texture in cached memory looked like one the title may read on the CPU. The copy-back
//! names the kind of each texture it copies; it does not tell them apart: the ocean's displacement
//! maps the title reads (#83) are write-combined, as were all 302 an interior run copied.
//!
//! Ranges come from `XMemVirtualAlloc` (its protection: `PAGE_NOCACHE` 0x200, `PAGE_WRITECOMBINE`
//! 0x400, as in the Windows SDK) and from `XMemAlloc`'s graphics allocator (the attributes' memory
//! type, bits 29-32). Physical pages take the kind of the reservation they are mapped into.
//! shortcut: ranges are never forgotten, only replaced by a later one at the same start; a range
//! freed and reused by a later, smaller one can name an old kind. Fine for a diagnostic.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// The CPU's mapping of a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cached,
    WriteCombined,
    Uncached,
}

impl Kind {
    /// From the protection `XMemVirtualAlloc` was given.
    pub fn from_protect(protect: u32) -> Kind {
        if protect & 0x400 != 0 {
            Kind::WriteCombined
        } else if protect & 0x200 != 0 {
            Kind::Uncached
        } else {
            Kind::Cached
        }
    }

    /// From the memory type in `XMemAlloc`'s attributes (bits 29-32): the write-combined types
    /// are 1, 2, 5, 8 and 12, the uncached one 9 (the GDK reference's `XALLOC_MEMTYPE_*`).
    pub fn from_attributes(attributes: u64) -> Kind {
        match attributes >> 29 & 0xf {
            1 | 2 | 5 | 8 | 12 => Kind::WriteCombined,
            9 => Kind::Uncached,
            _ => Kind::Cached,
        }
    }
}

/// `start -> (length, kind)`.
static RANGES: Mutex<BTreeMap<u64, (u64, Kind)>> = Mutex::new(BTreeMap::new());

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Any copy-back mode (`1`, and `all` where the water selection #83 lands), not `0`.
    *ON.get_or_init(|| std::env::var("BAREMETAL_TEXTURE_BACK").is_ok_and(|v| v != "0"))
}

/// The title mapped `[addr, addr + len)` for the CPU as `kind`.
pub fn record(addr: u64, len: u64, kind: Kind) {
    if len != 0 && on() {
        RANGES.lock().unwrap_or_else(|e| e.into_inner()).insert(addr, (len, kind));
    }
}

/// The kind of the nearest range that holds `addr`, if one does.
pub fn of(addr: u64) -> Option<Kind> {
    lookup(&RANGES.lock().unwrap_or_else(|e| e.into_inner()), addr)
}

fn lookup(ranges: &BTreeMap<u64, (u64, Kind)>, addr: u64) -> Option<Kind> {
    // A commit inside a reservation starts at or after it, so the nearest start that holds the
    // address is the most specific range.
    ranges.range(..=addr).rev().find(|(start, (len, _))| addr - **start < *len).map(|(_, (_, k))| *k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_from_the_titles_flags() {
        assert_eq!(Kind::from_protect(0x04), Kind::Cached);
        assert_eq!(Kind::from_protect(0x04 | 0x400 | 0x2000), Kind::WriteCombined);
        assert_eq!(Kind::from_protect(0x04 | 0x20000 | 0x2000), Kind::Cached);
        assert_eq!(Kind::from_protect(0x04 | 0x200), Kind::Uncached);
        assert_eq!(Kind::from_attributes(1 << 29 | 128 << 16), Kind::WriteCombined);
        assert_eq!(Kind::from_attributes(3 << 29 | 128 << 16), Kind::Cached);
        assert_eq!(Kind::from_attributes(9 << 29), Kind::Uncached);
    }

    #[test]
    fn the_nearest_range_that_holds_an_address_names_it() {
        let mut r = BTreeMap::new();
        r.insert(0x1000_0000, (0x100_0000, Kind::WriteCombined));
        r.insert(0x1040_0000, (0x1_0000, Kind::Cached));
        r.insert(0x2000_0000, (0x1000, Kind::Cached));
        assert_eq!(lookup(&r, 0x1000_0000), Some(Kind::WriteCombined));
        assert_eq!(lookup(&r, 0x1040_8000), Some(Kind::Cached));
        assert_eq!(lookup(&r, 0x1041_0000), Some(Kind::WriteCombined));
        assert_eq!(lookup(&r, 0x10ff_ffff), Some(Kind::WriteCombined));
        assert_eq!(lookup(&r, 0x1100_0000), None);
        assert_eq!(lookup(&r, 0xfff), None);
    }
}

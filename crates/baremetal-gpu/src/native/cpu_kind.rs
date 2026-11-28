//! How the title asked the CPU to map each range of its graphics memory, kept unless
//! `BAREMETAL_TEXTURE_BACK=0` (#22). The console gives the CPU cached memory where a title
//! means to read what the GPU writes, and write-combined memory (uncached, slow to read) for the
//! GPU's own data (the GDK reference, features/graphics/graphics-memory-overview.md). So a
//! GPU-written texture in cached memory is one the title may well read on the CPU, and by default
//! the copy-back copies only those ([`Back::Cached`]). In the interior of a world run all 302
//! textures a copy of everything copied were in write-combined memory (#22).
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

/// What the copy-back copies (`BAREMETAL_TEXTURE_BACK`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Back {
    /// `0`: nothing.
    Off,
    /// Unset (the default): textures in memory the title asked to be CPU-cached.
    Cached,
    /// `1`: every GPU-written texture it sees.
    All,
}

/// The copy-back mode, read once.
pub fn back() -> Back {
    static MODE: std::sync::OnceLock<Back> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| Back::from_switch(std::env::var("BAREMETAL_TEXTURE_BACK").ok().as_deref()))
}

impl Back {
    fn from_switch(v: Option<&str>) -> Back {
        match v {
            Some("0") => Back::Off,
            Some("1") => Back::All,
            _ => Back::Cached,
        }
    }

    /// Whether a texture whose memory is of `kind` is copied back.
    pub fn copies(self, kind: Option<Kind>) -> bool {
        match self {
            Back::Off => false,
            Back::Cached => kind == Some(Kind::Cached),
            Back::All => true,
        }
    }
}

fn on() -> bool {
    back() != Back::Off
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
    fn by_default_only_cached_memory_is_copied_back() {
        let (unset, all, off) = (Back::from_switch(None), Back::from_switch(Some("1")), Back::from_switch(Some("0")));
        assert_eq!((unset, all, off), (Back::Cached, Back::All, Back::Off));
        assert!(unset.copies(Some(Kind::Cached)));
        for k in [Some(Kind::WriteCombined), Some(Kind::Uncached), None] {
            assert!(!unset.copies(k));
            assert!(all.copies(k));
        }
        assert!(!off.copies(Some(Kind::Cached)));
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

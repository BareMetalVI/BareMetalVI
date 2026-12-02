//! `BAREMETAL_DESC_SITES` (#536): the title's own descriptor-record copies
//! announce themselves, at record time, instead of the host discovering them
//! by rescanning the tables at submission time.
//!
//! The descriptor-site map (the static scan credited on #280; per-build data in
//! `baremetal-game`) names the title's record-copying stores and the bulk-copy
//! imports they go through. The lift compiles the notes in ahead of time — `examples/lift_input` verifies the map and writes
//! it for `lift-split --desc-sites`, whose lifted stores call the runtime's
//! note hook (`rt_desc_note`) right after themselves. The host registers each
//! descriptor heap in `baremetal_core::desc_writes` (the gpu side, unchanged)
//! and the notes bump the same lock-free range table.
//!
//! The bulk imports (`memcpy`, `memmove`, `memset` of `VCRUNTIME140.dll`)
//! resolve to host wrappers ([`interposed`]) that copy and announce the range.
//! Nothing is announced until the map has been verified against the image
//! ([`verify`]), so another build of the title keeps the whole feature off and
//! its imports bind as before. Notes go bytes first, generation second: a
//! consumer that reads the generation before the records cannot miss a write
//! whose bump it has seen.
// The bulk-copy wrappers are the C ABI (memcpy/memmove/memset): the title calls them through its
// import table, so their pointer arguments are as safe as libc's, which this lint cannot see.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use baremetal_pe::{ImageInfo, ImportSymbol};

use crate::resolution::{self, Patched, Site};
use crate::resolve::Resolution;

/// The bulk-copy import kind, mirroring the site map's (`baremetal-game`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BulkKind {
    Memcpy,
    Memmove,
    Memset,
}

/// One record-copying store of the site map: its RVA, its verified bytes, and
/// its destination's base and index registers (x86 numbers, `0..16`) and
/// displacement.
#[derive(Clone, Copy, Debug)]
pub struct Store {
    pub rva: u32,
    pub original: &'static [u8],
    pub base: u8,
    pub index: u8,
    pub disp: u8,
}

/// One bulk-copy import of the site map: the kind (which wrapper answers), the
/// import thunk's RVA and verified bytes, and the IAT slot the thunk jumps
/// through (checked against the import table, so the by-name interposition
/// below only happens on the build whose layout was mapped).
#[derive(Clone, Copy, Debug)]
pub struct Bulk {
    pub kind: BulkKind,
    pub thunk: u32,
    pub thunk_original: &'static [u8],
    pub iat: u32,
}

/// Whether the store sites are installed and the bulk imports resolve to the
/// announcing wrappers.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Whether the instrument is in: the import resolver consults it
/// ([`interposed`]), so nothing announces on a build whose sites differ.
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Relaxed)
}

/// Marks the instrument installed: the arm64 host calls it after it has
/// installed the runtime's note hook, since the lifted code carries the notes
/// the lift emitted (`--desc-sites`, #536).
pub fn set_installed() {
    INSTALLED.store(true, Ordering::Release);
}

/// Whether the import table of `info` binds `symbol` of `VCRUNTIME140.dll`
/// through the IAT slot `iat`.
fn import_slot_is(info: &ImageInfo, symbol: &str, iat: u32) -> bool {
    info.imports.iter().any(|m| {
        m.dll.eq_ignore_ascii_case("VCRUNTIME140.dll")
            && m.entries.iter().any(|e| {
                matches!(&e.symbol, ImportSymbol::Name { name, .. } if name == symbol)
                    && e.iat_slot_rva == iat
            })
    })
}

/// Verifies the site map against an image laid out at `base` (the mapped image,
/// or the lift input's own buffer of it): every store's and every bulk thunk's
/// bytes, and every bulk import's IAT slot, must match before the map is used,
/// all or nothing. `Err` names the check that refused. `examples/lift_input`
/// runs it before writing the map for the lift (#536).
///
/// # Safety
/// `base..base + size` holds the image's bytes at their RVAs, and nothing else
/// writes them.
pub unsafe fn verify(
    base: usize,
    size: usize,
    info: &ImageInfo,
    stores: &[Store],
    bulk: &[Bulk],
) -> Result<(), &'static str> {
    for s in stores {
        let site = Site {
            at: s.rva as usize,
            what: "the descriptor record store",
            bytes: s.original,
        };
        // SAFETY: the caller's promise.
        if unsafe { resolution::matches(base, size, &site) } != Patched::Done {
            return Err("a store site's bytes differ");
        }
    }
    for b in bulk {
        let site = Site {
            at: b.thunk as usize,
            what: "the bulk import's thunk",
            bytes: b.thunk_original,
        };
        // SAFETY: the caller's promise.
        if unsafe { resolution::matches(base, size, &site) } != Patched::Done {
            return Err("a bulk import's thunk differs");
        }
        let name = match b.kind {
            BulkKind::Memcpy => "memcpy",
            BulkKind::Memmove => "memmove",
            BulkKind::Memset => "memset",
        };
        if !import_slot_is(info, name, b.iat) {
            return Err("a bulk import's slot differs");
        }
    }
    Ok(())
}

#[cfg(test)]
mod interposed_tests {
    use super::*;
    use crate::resolve::Provenance;

    /// The bulk-copy imports resolve to the announcing wrappers only when the instrument is
    /// installed and the import is a title DLL's export (#536): the arm64 host's bind path,
    /// whose failure mode was the thunk's signature, not the resolution.
    #[test]
    fn the_bulk_imports_resolve_to_the_wrappers_when_installed() {
        let name = |n: &str| ImportSymbol::Name {
            hint: 0,
            name: n.to_owned(),
        };
        let found = |a: usize| Resolution::Found {
            address: a,
            provenance: Provenance::Title,
        };
        let wrapped = |f: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8| f as usize;
        set_installed();
        for (symbol, address) in [
            ("memcpy", wrapped(memcpy_wrapped)),
            ("memmove", wrapped(memmove_wrapped)),
        ] {
            assert_eq!(
                interposed("VCRUNTIME140.dll", &name(symbol), found(0x1000)),
                Resolution::Found {
                    address,
                    provenance: Provenance::Hle
                }
            );
        }
        assert_eq!(
            interposed(
                "VCRUNTIME140.dll",
                &name("memset"),
                Resolution::Found {
                    address: 0x1000,
                    provenance: Provenance::Title
                }
            ),
            Resolution::Found {
                address: memset_wrapped as *const () as usize,
                provenance: Provenance::Hle
            }
        );
        // Everything else passes through: another DLL, another symbol, another provenance,
        // an ordinal, and the whole gate when nothing is installed.
        assert_eq!(
            interposed("ucrtbase.dll", &name("memcpy"), found(0x1000)),
            found(0x1000)
        );
        assert_eq!(
            interposed("VCRUNTIME140.dll", &name("strcpy"), found(0x1000)),
            found(0x1000)
        );
        assert_eq!(
            interposed(
                "VCRUNTIME140.dll",
                &name("memcpy"),
                Resolution::Found {
                    address: 0x1000,
                    provenance: Provenance::Hle
                }
            ),
            Resolution::Found {
                address: 0x1000,
                provenance: Provenance::Hle
            }
        );
        assert_eq!(
            interposed("VCRUNTIME140.dll", &ImportSymbol::Ordinal(7), found(0x1000)),
            found(0x1000)
        );
        INSTALLED.store(false, Ordering::Release);
        assert_eq!(
            interposed("VCRUNTIME140.dll", &name("memcpy"), found(0x1000)),
            found(0x1000)
        );
    }
}

#[cfg(test)]
mod verify_tests {
    use super::*;

    /// `ImageInfo` with one named import in one module, at `iat`.
    fn info_with_import(dll: &str, name: &str, iat: u32) -> ImageInfo {
        ImageInfo {
            machine: 0,
            characteristics: 0,
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: 0,
            size_of_image: 0,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![],
            imports: vec![baremetal_pe::ImportModule {
                dll: dll.to_owned(),
                entries: vec![baremetal_pe::ImportEntry {
                    symbol: baremetal_pe::ImportSymbol::Name {
                        hint: 0,
                        name: name.to_owned(),
                    },
                    iat_slot_rva: iat,
                }],
            }],
            delay_imports: vec![],
            exports: vec![],
            tls: None,
            has_relocations: false,
            has_exception_table: false,
            has_load_config: false,
            codeview: None,
        }
    }

    const THUNK: &[u8] = &[0xff, 0x25, 0xf2, 0x3d, 0x85, 0x00]; // jmp [rip + 0x853df2]
    const STORE: &[u8] = &[0xc5, 0xfc, 0x11, 0x04, 0x0a]; // vmovups [rdx+rcx], ymm0

    #[test]
    fn verify_accepts_a_matching_map_and_refuses_the_first_difference() {
        // One image: the store at 0x1000, the import thunk at 0x2000.
        let mut image = vec![0u8; 0x4000];
        image[0x1000..0x1000 + STORE.len()].copy_from_slice(STORE);
        image[0x2000..0x2000 + THUNK.len()].copy_from_slice(THUNK);
        let (base, size) = (image.as_ptr() as usize, image.len());
        let info = |iat: u32, dll: &str, name: &str| info_with_import(dll, name, iat);
        // SAFETY: the buffer is ours and holds an image at its RVAs.
        unsafe {
            assert!(
                verify(
                    base,
                    size,
                    &info(0x3000, "VCRUNTIME140.dll", "memcpy"),
                    &[Store {
                        rva: 0x1000,
                        original: STORE,
                        base: 2,
                        index: 1,
                        disp: 0
                    }],
                    &[Bulk {
                        kind: BulkKind::Memcpy,
                        thunk: 0x2000,
                        thunk_original: THUNK,
                        iat: 0x3000
                    }]
                )
                .is_ok()
            );
            // A store whose bytes differ (an address outside the map's layout).
            assert_eq!(
                verify(
                    base,
                    size,
                    &info(0x3000, "VCRUNTIME140.dll", "memcpy"),
                    &[Store {
                        rva: 0x1000,
                        original: THUNK,
                        base: 2,
                        index: 1,
                        disp: 0
                    }],
                    &[]
                ),
                Err("a store site's bytes differ")
            );
            // A thunk whose bytes differ.
            assert_eq!(
                verify(
                    base,
                    size,
                    &info(0x3000, "VCRUNTIME140.dll", "memcpy"),
                    &[],
                    &[Bulk {
                        kind: BulkKind::Memcpy,
                        thunk: 0x2000,
                        thunk_original: STORE,
                        iat: 0x3000
                    }]
                ),
                Err("a bulk import's thunk differs")
            );
            // An IAT slot the import table does not hold for this name.
            assert_eq!(
                verify(
                    base,
                    size,
                    &info(0x3000, "VCRUNTIME140.dll", "memcpy"),
                    &[],
                    &[Bulk {
                        kind: BulkKind::Memcpy,
                        thunk: 0x2000,
                        thunk_original: THUNK,
                        iat: 0x4000
                    }]
                ),
                Err("a bulk import's slot differs")
            );
            // The right name under another DLL is not the slot either.
            assert_eq!(
                verify(
                    base,
                    size,
                    &info(0x3000, "ucrtbase.dll", "memcpy"),
                    &[],
                    &[Bulk {
                        kind: BulkKind::Memcpy,
                        thunk: 0x2000,
                        thunk_original: THUNK,
                        iat: 0x3000
                    }]
                ),
                Err("a bulk import's slot differs")
            );
            // The wrong kind (name) against the slot.
            assert_eq!(
                verify(
                    base,
                    size,
                    &info(0x3000, "VCRUNTIME140.dll", "memcpy"),
                    &[],
                    &[Bulk {
                        kind: BulkKind::Memset,
                        thunk: 0x2000,
                        thunk_original: THUNK,
                        iat: 0x3000
                    }]
                ),
                Err("a bulk import's slot differs")
            );
        }
    }
}

/// Whether a title DLL's bulk-copy import resolves to the announcing wrapper:
/// the import resolver calls this with what it found (`WithTitleDlls`), and
/// only when the store sites are installed ([`install`] under Rosetta,
/// [`set_installed`] on the arm64 host, whose lift carries the notes) does a
/// `VCRUNTIME140.dll` title-DLL `memcpy`/`memmove`/`memset` become the host
/// wrapper that copies and announces. Everything else passes through.
pub fn interposed(dll: &str, symbol: &ImportSymbol, found: Resolution) -> Resolution {
    if !installed() || !dll.eq_ignore_ascii_case("VCRUNTIME140.dll") {
        return found;
    }
    let Resolution::Found {
        address: _,
        provenance: crate::resolve::Provenance::Title,
    } = found
    else {
        return found;
    };
    let ImportSymbol::Name { name, .. } = symbol else {
        return found;
    };
    let wrapped: usize = match name.as_str() {
        "memcpy" => memcpy_wrapped as extern "C" fn(*mut u8, *const u8, usize) -> *mut u8 as usize,
        "memmove" => {
            memmove_wrapped as extern "C" fn(*mut u8, *const u8, usize) -> *mut u8 as usize
        }
        "memset" => memset_wrapped as extern "C" fn(*mut u8, i32, usize) -> *mut u8 as usize,
        _ => return found,
    };
    Resolution::Found {
        address: wrapped as usize,
        provenance: crate::resolve::Provenance::Hle,
    }
}

pub extern "C" fn memcpy_wrapped(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    // SAFETY: the title called memcpy: `src` and `dst` name `len` bytes that do
    // not overlap.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    baremetal_core::desc_writes::note_range(dst as usize, len);
    dst
}

pub extern "C" fn memmove_wrapped(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    // SAFETY: the title called memmove: `src` and `dst` name `len` bytes that
    // may overlap.
    unsafe { std::ptr::copy(src, dst, len) };
    baremetal_core::desc_writes::note_range(dst as usize, len);
    dst
}

pub extern "C" fn memset_wrapped(dst: *mut u8, value: i32, len: usize) -> *mut u8 {
    // SAFETY: the title called memset: `dst` names `len` writable bytes; the
    // ABI fills with the value's low byte.
    unsafe { std::ptr::write_bytes(dst, value as u8, len) };
    baremetal_core::desc_writes::note_range(dst as usize, len);
    dst
}

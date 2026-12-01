//! Optional Rosetta instrumentation for reg+reg 32-byte descriptor stores.
//! The six exact image signatures come from a local profile.
//! The notification strategy follows 0xjohnnydev's GPL-3.0 Halfwave fork.

use super::{NativeImage, SCN_MEM_EXECUTE, alloc_stubs_near};
use anyhow::{Context, Result, ensure};
use baremetal_platform::mem::{self, Protect};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::Ordering;

const SITE_COUNT: usize = 6;

struct Site {
    window: usize,
    store: usize,
    length: usize,
    expected: Vec<u8>,
}

fn profile(text: &str) -> Result<Vec<Site>> {
    let mut sites = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.split_whitespace();
        let window = usize::from_str_radix(fields.next().context("missing window")?, 16)?;
        let store = fields.next().context("missing store offset")?.parse()?;
        let length = fields.next().context("missing store length")?.parse()?;
        let expected = fields
            .map(|byte| u8::from_str_radix(byte, 16))
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(expected.len() <= 64, "descriptor store window is too long");
        let site = Site {
            window,
            store,
            length,
            expected,
        };
        site.store_bytes()
            .context("store is outside its verification window")?;
        sites.push(site);
    }
    ensure!(
        sites.len() == SITE_COUNT,
        "expected six descriptor store windows"
    );
    sites.sort_by_key(|site| site.window);
    let mut after = 0;
    for site in &sites {
        ensure!(site.window >= after, "descriptor store windows overlap");
        after = site
            .window
            .checked_add(site.expected.len())
            .context("window overflow")?;
    }
    Ok(sites)
}

impl Site {
    fn verify(&self, actual: &[u8]) -> Result<()> {
        ensure!(
            actual == self.expected,
            "descriptor store bytes differ at +{:#x}",
            self.window
        );
        ensure!(
            self.store_bytes().and_then(destination).is_some(),
            "unsupported descriptor store form"
        );
        Ok(())
    }

    fn store_bytes(&self) -> Option<&[u8]> {
        self.expected
            .get(self.store..self.store.checked_add(self.length)?)
    }
}

/// Decode only VMOVUPS [base+index*scale], ymm0, without a displacement.
fn destination(store: &[u8]) -> Option<[u8; 4]> {
    let (x, b, sib) = match *store {
        [0xc5, 0xfc, 0x11, 0x04, sib] => (0, 0, sib),
        [0xc4, map, vex, 0x11, 0x04, sib] if map & 0x9f == 0x81 && vex & 0x7f == 0x7c => {
            (u8::from(map & 0x40 == 0), u8::from(map & 0x20 == 0), sib)
        }
        _ => return None,
    };
    // Exclude displacement-only and RSP addressing, whose value changes in the stub.
    if sib & 7 == 5 || (sib & 7 == 4 && b == 0) || (sib >> 3 & 7 == 4 && x == 0) {
        return None;
    }
    Some([0x48 | (x << 1) | b, 0x8d, 0x04, sib])
}

fn jump(out: &mut Vec<u8>, base: usize, to: usize) -> Result<()> {
    let next = base
        .checked_add(out.len() + 5)
        .context("jump address overflow")?;
    let delta = i32::try_from(i64::try_from(to)? - i64::try_from(next)?)?;
    out.push(0xe9);
    out.extend(delta.to_le_bytes());
    Ok(())
}

/// The map cell points to an immutable header: start, byte length, slot map, chunk map.
/// The GPU host retains old headers through any guest store still loading from them.
fn trampoline(store: &[u8], at: usize, base: usize, cell: usize) -> Result<Vec<u8>> {
    let address = destination(store).context("unsupported descriptor store instruction")?;
    let mut code = store.to_vec();
    code.extend([0x9c, 0x50]); // pushfq; push rax
    code.extend(address); // lea rax, [base+index*scale]
    code.extend([0x52, 0x51, 0x48, 0xba]); // push rdx; push rcx; mov rdx, cell
    code.extend(cell.to_le_bytes());
    code.extend([0x48, 0x8b, 0x12, 0x48, 0x85, 0xd2, 0x74, 0]); // load/test header; jz
    let no_header = code.len() - 1;
    code.extend([0x48, 0x2b, 0x02, 0x48, 0x3b, 0x42, 0x08, 0x73, 0]); // subtract start; cmp length; jae
    let outside = code.len() - 1;
    code.extend([0xa8, 31, 0x75, 0]); // offset must be slot aligned
    let misaligned = code.len() - 1;
    code.extend([0x48, 0xc1, 0xe8, 5]); // divide by the record stride
    code.extend([0x48, 0x8b, 0x4a, 16, 0xc6, 0x04, 0x01, 1]); // publish slot
    code.extend([0x48, 0xc1, 0xe8, 7]); // 128 slots per chunk
    code.extend([0x48, 0x8b, 0x4a, 24, 0xc6, 0x04, 0x01, 1]); // publish chunk
    for at in [no_header, outside, misaligned] {
        code[at] = u8::try_from(code.len() - at - 1)?;
    }
    code.extend([0x59, 0x5a, 0x58, 0x9d]); // pop rcx; pop rdx; pop rax; popfq
    jump(&mut code, base, at + store.len())?;
    Ok(code)
}

impl NativeImage {
    /// Installs descriptor notifications only after verifying every window.
    ///
    /// # Safety
    /// The image must be writable and no guest thread may be executing it.
    /// The cell and every published header must live as long as the patched image.
    pub unsafe fn patch_descriptor_stores(&self, path: &Path, cell: usize) -> Result<()> {
        let mut installed = self
            .descriptor_stubs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ensure!(
            !self.patched.load(Ordering::Acquire) && installed.is_none(),
            "image already patched"
        );
        let mut text = String::new();
        std::fs::File::open(path)?
            .take(4097)
            .read_to_string(&mut text)?;
        ensure!(text.len() <= 4096, "descriptor store profile is too long");
        let sites = profile(&text)?;
        for site in &sites {
            let end = site.window + site.expected.len();
            ensure!(
                end <= self.len
                    && self.info.sections.iter().any(|section| {
                        let start = section.rva as usize;
                        section.characteristics & SCN_MEM_EXECUTE != 0
                            && start <= site.window
                            && end <= start + section.file_size as usize
                    }),
                "descriptor store is outside executable image data"
            );
            // SAFETY: the image range is mapped and still in its initial writable state.
            let actual = unsafe {
                std::slice::from_raw_parts(
                    (self.base + site.window) as *const u8,
                    site.expected.len(),
                )
            };
            site.verify(actual)?;
        }

        let size = mem::page_size();
        let pool = alloc_stubs_near(self.base, self.len, size)
            .context("no nearby descriptor stub memory")?;
        let result = (|| -> Result<_> {
            let mut code = Vec::new();
            let mut patches = Vec::with_capacity(sites.len());
            for site in &sites {
                let at = self.base + site.window + site.store;
                let base = pool + code.len();
                let store = site.store_bytes().expect("verified store range");
                code.extend(trampoline(store, at, base, cell)?);
                let mut patch = Vec::new();
                jump(&mut patch, at, base)?;
                patch.resize(store.len(), 0x90);
                patches.push((at, patch));
            }
            ensure!(code.len() <= size, "descriptor stubs exceed one page");
            // SAFETY: this new page belongs to this image and stays writable until protected.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), pool as *mut u8, code.len());
                mem::protect(pool as *mut u8, size, Protect::READ_EXECUTE)?;
                mem::flush_icache(pool as *mut u8, size);
            }
            Ok(patches)
        })();
        let patches = match result {
            Ok(patches) => patches,
            Err(error) => {
                // SAFETY: no source instruction points into the stub page yet.
                let _ = unsafe { mem::release(pool as *mut u8, size) };
                return Err(error);
            }
        };
        // SAFETY: every window was verified and the caller excludes guest execution.
        for (at, patch) in patches {
            unsafe { std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len()) };
        }
        *installed = Some((pool, size));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_a_disjoint_six_site_profile_and_rejects_an_overlap() {
        let line = |at| format!("{at:x} 0 5 c5 fc 11 04 07\n");
        let valid: String = (0..6).map(|index| line(index * 8 + 16)).collect();
        assert_eq!(profile(&valid).unwrap().len(), 6);
        assert!(profile(&valid.replace("18 0", "12 0")).is_err());
        assert!(profile(&valid.replace("0 5", "1 5")).is_err());
    }

    #[test]
    fn rejects_an_edited_byte_outside_the_store() {
        let site = Site {
            window: 16,
            store: 1,
            length: 5,
            expected: vec![0x90, 0xc5, 0xfc, 0x11, 0x04, 0x07],
        };
        let mut actual = site.expected.clone();
        assert!(site.verify(&actual).is_ok());
        actual[0] = 0xcc;
        assert!(site.verify(&actual).is_err());
    }

    #[test]
    fn emitted_stub_preserves_store_bytes_flags_and_marks_only_the_named_slot() {
        use std::sync::atomic::{AtomicU8, AtomicUsize};

        let mut translated: libc::c_int = 0;
        let mut size = std::mem::size_of_val(&translated);
        // SAFETY: the C name is terminated and the output length matches the output buffer.
        let status = unsafe {
            libc::sysctlbyname(
                c"sysctl.proc_translated".as_ptr(),
                std::ptr::from_mut(&mut translated).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        let rosetta = status == 0 && translated == 1;
        if !rosetta && !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let mut dest = [0_u8; 96];
        let source = [0x41_u8; 32];
        let slots = [const { AtomicU8::new(0) }; 3];
        let chunks = [AtomicU8::new(0)];
        let header = [
            dest.as_mut_ptr() as usize,
            dest.len(),
            slots.as_ptr() as usize,
            chunks.as_ptr() as usize,
        ];
        let cell = AtomicUsize::new(header.as_ptr() as usize);
        let size = mem::page_size();
        // SAFETY: one private test page, writable until all code is assembled.
        let page = unsafe { mem::alloc(None, size, Protect::READ_WRITE) }.unwrap();
        let base = page as usize;
        let mut entry = vec![0x31, 0xc0, 0xf9, 0xc5, 0xfc, 0x10, 0x06]; // xor eax; stc; load ymm0
        let at = base + entry.len();
        let stub_at = base + 128;
        let store = [0xc5, 0xfc, 0x11, 0x04, 0x07]; // store to [rdi+rax]
        let stub = trampoline(&store, at, stub_at, &cell as *const _ as usize).unwrap();
        jump(&mut entry, base, stub_at).unwrap();
        entry.extend([0x0f, 0x92, 0xc0, 0xc5, 0xf8, 0x77, 0xc3]); // setc al; vzeroupper; ret
        // SAFETY: both code bodies fit the page. The fixture jumps between them and
        // returns with the C ABI. All referenced buffers and the map are live.
        let carry = unsafe {
            std::ptr::copy_nonoverlapping(entry.as_ptr(), page, entry.len());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), page.add(128), stub.len());
            mem::protect(page, size, Protect::READ_EXECUTE).unwrap();
            mem::flush_icache(page, size);
            let call: unsafe extern "C" fn(*mut u8, *const u8) -> u8 = std::mem::transmute(page);
            let carry = call(dest.as_mut_ptr().add(32), source.as_ptr());
            mem::release(page, size).unwrap();
            carry
        };
        assert_eq!(carry, 1);
        assert_eq!(dest[32..64], source);
        assert_eq!(slots.map(|slot| slot.into_inner()), [0, 1, 0]);
        assert_eq!(chunks.map(|chunk| chunk.into_inner()), [1]);
    }

    #[test]
    fn preserves_the_original_store_and_jumps_to_the_next_instruction() {
        let store = [0xc5, 0xfc, 0x11, 0x04, 0x07];
        let stub = trampoline(&store, 0x2000, 0x3000, 0x4100).unwrap();
        assert_eq!(&stub[..store.len()], &store);
        assert_eq!(stub[stub.len() - 5], 0xe9);
        let back = i32::from_le_bytes(stub[stub.len() - 4..].try_into().unwrap());
        assert_eq!(
            0x3000 + stub.len() as i32 + back,
            0x2000 + store.len() as i32
        );
        assert!(destination(&[0xc5, 0xf8, 0x11, 0x04, 0x07]).is_none());
        assert!(destination(&[0xc5, 0xfc, 0x11, 0x04, 0x04]).is_none());
    }
}

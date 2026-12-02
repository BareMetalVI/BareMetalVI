//! Load-time rewriting of SSE4a `insertq` / `extrq` into plain x86 (SSE2 and SSE4.1 only).
//!
//! Ported from 0xjohnnydev/VIctory-macOS-halfwave50 (GPL-3.0), crates/victory-loader/src/insertq.rs.
//!
//! Zen 2 has SSE4a; Rosetta does not, so each `insertq` / `extrq` faults out of the JIT into
//! `seh::signal::sse4a`. Each site found in an executable section becomes a `jmp rel32` to a
//! per-site stub beside the image that does the same work and jumps back. All four register
//! forms are handled (`f2 [rex] 0f 78 /r ib ib` insertq, `f2 [rex] 0f 79 /r` insertq with its
//! fields in `src[64..80]`, `66 [rex] 0f 78 /0 ib ib` extrq, `66 [rex] 0f 79 /r` extrq with its
//! fields in `src[0..16]`), but a site needs room for the 5-byte jump: the 4-byte register forms
//! with no REX byte stay on the trap handler, as does any site that does not decode.
//!
//! The stub saves `rax`, `rcx`, `rdx`, `rbx` and RFLAGS on the stack (below `rsp`, without
//! touching flags to do it), works on the low quadword of the destination in them, and writes it
//! back with `pinsrq`, so the high quadword is left as it was, as the trap handler does (the
//! instruction leaves it undefined). A field length of 0 means 64, indices and lengths are taken
//! modulo 64, and bits shifted past bit 63 are lost, exactly as `seh::signal::sse4a`.
//!
//! Only sites the trap handler has really executed are rewritten. A byte scan over a 100 MB
//! `.text` also matches inside immediates, displacements and data, and patching one of those
//! corrupts live code, so [`scan`] is a log-only census. Instead the handler [`record`]s each
//! distinct trapped `rip` (image offset and instruction bytes) to a per-image list file
//! ([`use_list`]); the next run rewrites exactly those sites, after checking the image still
//! holds the same bytes there. The first run traps as before.
//!
//! Assumption: no branch targets the bytes after a site's first (they become nops behind the
//! jump), which holds for an instruction that really executed.

use std::sync::atomic::AtomicU64;

/// Bytes of room for each site's stub.
pub const SLOT: usize = 192;
/// A `jmp rel32`.
pub const JUMP_LEN: usize = 5;

/// Sites rewritten so far, for the log and the thread dump.
pub static PATCHED: AtomicU64 = AtomicU64::new(0);

/// `BAREMETAL_NATIVE_SSE4A`: on by default; `0` stops recording and rewriting.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::NATIVE_SSE4A.on())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `insertq dst, src, len, at`
    InsertImm,
    /// `insertq dst, src`: len and at in `src[64..80]`.
    InsertReg,
    /// `extrq dst, len, at`
    ExtractImm,
    /// `extrq dst, src`: len and at in `src[0..16]`.
    ExtractReg,
}

/// An `insertq` or `extrq` and where its operands are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    pub kind: Kind,
    /// Instruction length in bytes.
    pub len: usize,
    pub dst: u8,
    /// Meaningless for `ExtractImm`.
    pub src: u8,
    /// Length field of the immediate forms (0 means 64).
    pub bits: u8,
    /// Index field of the immediate forms.
    pub at: u8,
}

/// The `insertq` or `extrq` that starts `code`, if one does (register operands only; a REX byte
/// may carry R and B, not W or X).
pub fn decode(code: &[u8]) -> Option<Site> {
    let insert = match *code.first()? {
        0xF2 => true,
        0x66 => false,
        _ => return None,
    };
    let (rex, at) = match *code.get(1)? {
        b @ 0x40..=0x4F => (b, 2),
        _ => (0, 1),
    };
    if rex & 0x0A != 0 {
        return None;
    }
    let &[0x0F, op @ (0x78 | 0x79), modrm] = code.get(at..at + 3)? else {
        return None;
    };
    if modrm >> 6 != 3 {
        return None;
    }
    let reg = modrm >> 3 & 7 | (rex & 4) << 1;
    let rm = modrm & 7 | (rex & 1) << 3;
    let imm = op == 0x78;
    let (bits, index) = if imm {
        let &[a, b] = code.get(at + 3..at + 5)? else {
            return None;
        };
        (a & 63, b & 63)
    } else {
        (0, 0)
    };
    let (kind, dst, src) = match (insert, imm) {
        (true, true) => (Kind::InsertImm, reg, rm),
        (true, false) => (Kind::InsertReg, reg, rm),
        (false, true) if reg & 7 == 0 => (Kind::ExtractImm, rm, rm),
        (false, true) => return None,
        (false, false) => (Kind::ExtractReg, reg, rm),
    };
    Some(Site {
        kind,
        len: at + if imm { 5 } else { 3 },
        dst,
        src,
        bits,
        at: index,
    })
}

/// Offsets of the sites in `code` that a jump fits over. A census for the log only: it matches
/// non-instructions too, so nothing is patched from it.
pub fn scan(code: &[u8]) -> (Vec<usize>, usize) {
    let (mut sites, mut short) = (Vec::new(), 0);
    let mut i = 0;
    while i < code.len() {
        if matches!(code[i], 0xF2 | 0x66)
            && let Some(s) = decode(&code[i..])
        {
            if s.len >= JUMP_LEN {
                sites.push(i);
            } else {
                short += 1;
            }
            i += s.len;
        } else {
            i += 1;
        }
    }
    (sites, short)
}

#[cfg(unix)]
mod list {
    use super::{JUMP_LEN, decode};
    use std::io::Write;
    use std::os::fd::{FromRawFd, IntoRawFd};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::Relaxed};

    /// A recorded site: image offset and instruction bytes.
    type Site = (usize, Vec<u8>);
    /// The recorded sites of the image at the base.
    static LOADED: OnceLock<(usize, Vec<Site>)> = OnceLock::new();
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static LEN: AtomicUsize = AtomicUsize::new(0);
    static FD: AtomicI32 = AtomicI32::new(-1);
    const SLOTS: usize = 4096;
    /// Offsets known so far plus one (0 is empty); open addressing, so the signal handler needs
    /// no lock.
    static SEEN: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

    /// Claims `key` in `SEEN`; true if this call added it.
    fn insert(key: u64) -> bool {
        let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % SLOTS;
        for _ in 0..SLOTS {
            match SEEN[i].compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => return true,
                Err(k) if k == key => return false,
                Err(_) => i = (i + 1) % SLOTS,
            }
        }
        false
    }

    /// Reads the list at `path` for the image mapped at `base..base + len` and appends to it from
    /// now on. Call once, before the image is finalized.
    pub fn use_list(base: usize, len: usize, path: &std::path::Path) {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let mut sites = Vec::new();
        for line in text.lines() {
            let mut w = line.split_whitespace();
            let (Some(at), Some(hex)) = (w.next(), w.next()) else {
                continue;
            };
            let Ok(at) = usize::from_str_radix(at, 16) else {
                continue;
            };
            let bytes: Option<Vec<u8>> = (0..hex.len() / 2)
                .map(|i| {
                    hex.get(2 * i..2 * i + 2)
                        .and_then(|b| u8::from_str_radix(b, 16).ok())
                })
                .collect();
            if let Some(bytes) = bytes.filter(|b| !b.is_empty() && insert(at as u64 + 1)) {
                sites.push((at, bytes));
            }
        }
        tracing::info!(path = %path.display(), sites = sites.len(), "SSE4a site list");
        let _ = LOADED.set((base, sites));
        BASE.store(base, Relaxed);
        LEN.store(len, Relaxed);
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            Ok(f) => FD.store(f.into_raw_fd(), Relaxed),
            Err(e) => tracing::warn!(error = %e, "SSE4a sites will not be recorded"),
        }
    }

    /// The sites recorded for the image mapped at `base`.
    pub fn listed(base: usize) -> &'static [Site] {
        LOADED.get().filter(|l| l.0 == base).map_or(&[], |l| &l.1)
    }

    /// Notes that the instruction `code` at `rip` was emulated by the trap handler. Runs in the
    /// signal handler: no allocation, no locks, one `write`.
    pub fn record(rip: u64, code: &[u8]) {
        let fd = FD.load(Relaxed);
        let (base, len) = (BASE.load(Relaxed) as u64, LEN.load(Relaxed) as u64);
        if fd < 0
            || code.len() < JUMP_LEN
            || rip < base
            || rip - base >= len
            || decode(code).is_none()
        {
            return;
        }
        let at = rip - base;
        if !insert(at + 1) {
            return;
        }
        let mut line = [0u8; 48];
        let mut n = 0;
        let mut put = |b: u8| {
            line[n] = b;
            n += 1;
        };
        let digits = (64 - at.leading_zeros()).div_ceil(4).max(1);
        for d in (0..digits).rev() {
            put(b"0123456789abcdef"[(at >> (4 * d) & 15) as usize]);
        }
        put(b' ');
        for &b in code {
            put(b"0123456789abcdef"[usize::from(b >> 4)]);
            put(b"0123456789abcdef"[usize::from(b & 15)]);
        }
        put(b'\n');
        // SAFETY: `fd` is the list's own descriptor, kept open for the process; `ManuallyDrop`
        // keeps this handle from closing it.
        let mut f = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(fd) });
        let _ = f.write_all(&line[..n]);
    }
}
#[cfg(unix)]
pub use list::{listed, record, use_list};

/// `jmp rel32` from `from` to `to`, then nops up to `len` bytes.
pub fn jump(from: u64, len: usize, to: u64) -> Option<Vec<u8>> {
    let rel = i32::try_from(to as i64 - (from as i64 + JUMP_LEN as i64)).ok()?;
    let mut b = vec![0xE9];
    b.extend(rel.to_le_bytes());
    b.resize(len.max(JUMP_LEN), 0x90);
    Some(b)
}

/// `66 [REX.W|R] 0f 7e /r`: `movq r64, xmm`, or with `0x6e` `movq xmm, r64`.
fn movq(code: &mut Vec<u8>, xmm: u8, gpr: u8, to_gpr: bool) {
    code.extend([
        0x66,
        0x48 | (xmm >> 3) << 2,
        0x0F,
        if to_gpr { 0x7E } else { 0x6E },
        0xC0 | (xmm & 7) << 3 | gpr,
    ]);
}

/// The stub for `s`, placed at `slot` and returning to `resume`.
pub fn emit(s: Site, slot: u64, resume: u64) -> Option<Vec<u8>> {
    // The registers the stub works in.
    const RAX: u8 = 0;
    const RDX: u8 = 2;
    let mut c = Vec::with_capacity(SLOT);
    c.extend([0x48, 0x8D, 0x64, 0x24, 0xE0]); // lea rsp, [rsp - 32]
    c.extend([0x48, 0x89, 0x04, 0x24]); // mov [rsp], rax
    c.extend([0x48, 0x89, 0x4C, 0x24, 0x08]); // mov [rsp + 8], rcx
    c.extend([0x48, 0x89, 0x54, 0x24, 0x10]); // mov [rsp + 16], rdx
    c.extend([0x48, 0x89, 0x5C, 0x24, 0x18]); // mov [rsp + 24], rbx
    c.push(0x9C); // pushfq
    // Fields from `src` into ecx: cl = length, ch = index.
    let fields = |c: &mut Vec<u8>, word: u8| {
        c.push(0x66);
        if s.src >= 8 {
            c.push(0x41);
        }
        c.extend([0x0F, 0xC5, 0xC8 | (s.src & 7), word]); // pextrw ecx, xmmS, word
    };
    let field_mask = |c: &mut Vec<u8>| {
        c.extend([0x89, 0xCA, 0xC1, 0xEA, 0x08]); // mov edx, ecx; shr edx, 8
        c.extend([0x48, 0xC7, 0xC3, 0xFF, 0xFF, 0xFF, 0xFF]); // mov rbx, -1
        c.extend([0xF7, 0xD9]); // neg ecx
        c.extend([0x48, 0xD3, 0xEB]); // shr rbx, cl: -1 >> (-len & 63), the length mask
        c.extend([0x89, 0xD1]); // mov ecx, edx: cl = index
    };
    let imm_mask = u64::MAX >> (64 - if s.bits == 0 { 64 } else { u32::from(s.bits) });
    match s.kind {
        Kind::InsertImm => {
            movq(&mut c, s.src, RAX, true); // rax = src.low
            c.extend([0x48, 0xC1, 0xE0, s.at]); // shl rax, at
            c.extend([0x48, 0xBB]); // mov rbx, imm64
            c.extend((imm_mask << s.at).to_le_bytes());
            c.extend([0x48, 0x21, 0xD8]); // and rax, rbx
            movq(&mut c, s.dst, RDX, true); // rdx = dst.low
            c.extend([0x48, 0xF7, 0xD3, 0x48, 0x21, 0xDA, 0x48, 0x09, 0xC2]); // not rbx; and rdx, rbx; or rdx, rax
        }
        Kind::InsertReg => {
            movq(&mut c, s.src, RAX, true);
            fields(&mut c, 4);
            field_mask(&mut c);
            c.extend([0x48, 0x21, 0xD8]); // and rax, rbx
            c.extend([0x48, 0xD3, 0xE0, 0x48, 0xD3, 0xE3]); // shl rax, cl; shl rbx, cl
            movq(&mut c, s.dst, RDX, true);
            c.extend([0x48, 0xF7, 0xD3, 0x48, 0x21, 0xDA, 0x48, 0x09, 0xC2]);
        }
        Kind::ExtractImm => {
            movq(&mut c, s.dst, RDX, true);
            c.extend([0x48, 0xC1, 0xEA, s.at]); // shr rdx, at
            c.extend([0x48, 0xBB]); // mov rbx, imm64
            c.extend(imm_mask.to_le_bytes());
            c.extend([0x48, 0x21, 0xDA]); // and rdx, rbx
        }
        Kind::ExtractReg => {
            fields(&mut c, 0);
            field_mask(&mut c);
            movq(&mut c, s.dst, RDX, true);
            c.extend([0x48, 0xD3, 0xEA, 0x48, 0x21, 0xDA]); // shr rdx, cl; and rdx, rbx
        }
    }
    // pinsrq dst, rdx, 0: the high quadword stays.
    c.extend([
        0x66,
        0x48 | (s.dst >> 3) << 2,
        0x0F,
        0x3A,
        0x22,
        0xC0 | (s.dst & 7) << 3 | RDX,
        0x00,
    ]);
    c.push(0x9D); // popfq
    c.extend([0x48, 0x8B, 0x04, 0x24]); // mov rax, [rsp]
    c.extend([0x48, 0x8B, 0x4C, 0x24, 0x08]); // mov rcx, [rsp + 8]
    c.extend([0x48, 0x8B, 0x54, 0x24, 0x10]); // mov rdx, [rsp + 16]
    c.extend([0x48, 0x8B, 0x5C, 0x24, 0x18]); // mov rbx, [rsp + 24]
    c.extend([0x48, 0x8D, 0x64, 0x24, 0x20]); // lea rsp, [rsp + 32]
    c.extend(jump(slot + c.len() as u64, JUMP_LEN, resume)?);
    (c.len() <= SLOT).then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_every_form() {
        let d = |b: &[u8]| decode(&[b, &[0; 8]].concat());
        let s = d(&[0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10]).unwrap();
        assert_eq!(
            s,
            Site {
                kind: Kind::InsertImm,
                len: 6,
                dst: 0,
                src: 1,
                bits: 16,
                at: 16
            }
        );
        let s = d(&[0xF2, 0x45, 0x0F, 0x78, 0xF5, 0x40, 0x7F]).unwrap();
        assert_eq!(
            s,
            Site {
                kind: Kind::InsertImm,
                len: 7,
                dst: 14,
                src: 13,
                bits: 0,
                at: 63
            }
        );
        let s = d(&[0xF2, 0x0F, 0x79, 0xC1]).unwrap();
        assert_eq!((s.kind, s.len, s.dst, s.src), (Kind::InsertReg, 4, 0, 1));
        let s = d(&[0x66, 0x41, 0x0F, 0x78, 0xC1, 0x08, 0x04]).unwrap();
        assert_eq!(
            s,
            Site {
                kind: Kind::ExtractImm,
                len: 7,
                dst: 9,
                src: 9,
                bits: 8,
                at: 4
            }
        );
        let s = d(&[0x66, 0x44, 0x0F, 0x79, 0xCA]).unwrap();
        assert_eq!((s.kind, s.len, s.dst, s.src), (Kind::ExtractReg, 5, 9, 2));
        // Memory operand, REX.W, extrq /1, not an SSE4a opcode.
        assert_eq!(d(&[0xF2, 0x0F, 0x78, 0x01, 0x10, 0x10]), None);
        assert_eq!(d(&[0xF2, 0x48, 0x0F, 0x78, 0xC1, 0x10, 0x10]), None);
        assert_eq!(d(&[0x66, 0x0F, 0x78, 0xC8, 0x10, 0x10]), None);
        assert_eq!(d(&[0xF2, 0x0F, 0x7A, 0xC1, 0x10, 0x10]), None);
    }

    #[test]
    fn scan_skips_sites_a_jump_does_not_fit() {
        let mut code = vec![0x90];
        code.extend([0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10]); // 6 bytes at 1
        code.extend([0x66, 0x0F, 0x79, 0xC1]); // 4 bytes: stays on the trap
        code.extend([0x66, 0x40, 0x0F, 0x79, 0xC1]); // 5 bytes at 11
        assert_eq!(scan(&code), (vec![1, 11], 1));
    }

    #[cfg(unix)]
    #[test]
    fn trapped_sites_are_recorded_once_and_read_back() {
        let path = std::env::temp_dir().join(format!("sse4a-list-{}.txt", std::process::id()));
        std::fs::write(&path, "20 f20f78c11010\n").unwrap();
        use_list(0x1_0000, 0x1000, &path);
        assert_eq!(
            listed(0x1_0000),
            [(0x20, vec![0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10])]
        );
        assert!(listed(0x2_0000).is_empty());
        let site = [0xF2, 0x45, 0x0F, 0x78, 0xF5, 0x40, 0x7F];
        record(0x1_0100, &site);
        record(0x1_0100, &site); // again: not written twice
        record(0x1_0020, &site); // already listed
        record(0x1_0200, &[0x66, 0x0F, 0x79, 0xC1]); // too short for a jump
        record(0x1_0300, &[0x90; 6]); // not an instruction of ours
        record(0x9_0000, &site); // outside the image
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, "20 f20f78c11010\n100 f2450f78f5407f\n");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn every_site_shape_fits_its_slot() {
        for dst in 0..16u8 {
            for src in 0..16u8 {
                for (kind, bits, at) in [
                    (Kind::InsertImm, 0, 63),
                    (Kind::InsertReg, 0, 0),
                    (Kind::ExtractImm, 63, 63),
                    (Kind::ExtractReg, 0, 0),
                ] {
                    let s = Site {
                        kind,
                        len: 7,
                        dst,
                        src,
                        bits,
                        at,
                    };
                    let code = emit(s, 0x1_0000, 0x1_0100).unwrap();
                    assert!(code.len() <= SLOT, "{s:?} is {} bytes", code.len());
                }
            }
        }
        assert!(
            emit(
                Site {
                    kind: Kind::InsertImm,
                    len: 7,
                    dst: 0,
                    src: 1,
                    bits: 8,
                    at: 0
                },
                0x1_0000,
                0x9_0000_0000
            )
            .is_none()
        );
    }
}

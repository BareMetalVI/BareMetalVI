//! Load-time patching of Zen 2 cache-line loops Rosetta does not decode (`#110`).
//!
//! Xbox Series titles use two tight loop shapes thousands of times per frame:
//! - `clzero; add rax, 0x40; cmp rax, <limit>; jb -12` (12 bytes), and
//! - `clwb [p]` / `clflushopt [p]`; `add p, 0x40`; `cmp p, <limit>`; `jb`/`jbe` back
//!   (13 or 14 bytes).
//!
//! Left in place, every entry into either loop faults out of Rosetta's JIT through
//! `com.apple.rosetta.exceptionserver` into `seh::signal::on_signal` (~4,500 `SIGILL`s
//! a world frame, ~51 ms/frame of exception-server CPU). Both shapes are 12–14 bytes
//! of fixed opcodes — longer than any x86-64 immediate — so while an image is still
//! writable before `NativeImage::finalize` marks executable pages `READ_EXECUTE`:
//! - the 4- or 5-byte `clwb`/`clflushopt` at the head of a `cache_hint_loop` becomes
//!   a multi-byte `nop`, leaving the loop's own `add`, `cmp`, and `jb`/`jbe` intact;
//! - the leading 7 bytes (`clzero; add rax, 0x40`) of a 12-byte `clzero` loop become
//!   `jmp rel32; 66 90` to a per-site stub mapped within ±2 GiB of the image (leaving
//!   `cmp rax, <limit>; jb` at `site + 7..12` intact so rotated `while` loops entering
//!   at `cmp` still work). The stub zeroes `[rax & !63 .. +64]` with plain 64-bit stores,
//!   runs the same `add rax, 0x40; cmp rax, <limit>; jb`, and jumps back to `site + 12`
//!   with all other registers and flags preserved.
//!
//! Assumptions: whole executable sections (`IMAGE_SCN_MEM_EXECUTE`) are scanned so leaf
//! helpers without `.pdata` entries are covered too; no caller branches into `site + 3..7`
//! (mid-loop `add`); and the stub pool has no `.pdata` unwind entries (`walk_frames` stops
//! at a fault inside a stub, and the unaligned stub path temporarily pushes one scratch
//! register). `seh::signal` keeps its runtime handlers as a fallback (and when
//! `BAREMETAL_PATCH_ROSETTA_LOOPS=0` disables load-time patching).

/// Length of `clzero; add rax, 0x40; cmp rax, <reg>; jb clzero`.
pub const CLZERO_LOOP_LEN: usize = 12;

/// Bytes overwritten at the head of a `clzero` loop (`clzero; add rax, 0x40`),
/// leaving `cmp rax, <reg>; jb clzero` at `site + 7..12` intact.
pub const CLZERO_PATCH_LEN: usize = 7;

/// `BAREMETAL_PATCH_ROSETTA_LOOPS`: on by default; `=0` leaves the image bytes
/// untouched so `seh::signal` handles every loop trap as before.
pub fn patch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_PATCH_ROSETTA_LOOPS").as_deref() != Ok("0"))
}

/// For `clzero; add rax, 0x40; cmp rax, <reg>; jb clzero` (12 bytes), the x86
/// register encoding number (`0..16`) of `<reg>`.
pub fn clzero_loop_limit(code: &[u8]) -> Option<usize> {
    let [
        0x0F,
        0x01,
        0xFC,
        0x48,
        0x83,
        0xC0,
        0x40,
        rex,
        0x39,
        modrm,
        0x72,
        0xF4,
        ..,
    ] = *code
    else {
        return None;
    };
    // `cmp r/m64, r64` with rm = rax and a 64-bit operand.
    let reg = usize::from(rex & 4) << 1 | usize::from(modrm >> 3 & 7);
    (rex & 0xFB == 0x48 && modrm >> 6 == 3 && modrm & 7 == 0 && rex & 1 == 0).then_some(reg)
}

/// Length of a `clwb` or `clflushopt` (`66 [REX] 0F AE /6` or `/7`) at the start
/// of `code`. Rosetta does not implement them; they only write a cache line back,
/// so the title loses nothing when they do nothing.
pub fn cache_hint_len(code: &[u8]) -> Option<usize> {
    let mut i = usize::from(code.first() == Some(&0x66));
    if i == 0 {
        return None;
    }
    if code.get(i).is_some_and(|b| b & 0xF0 == 0x40) {
        i += 1;
    }
    if code.get(i..i + 2) != Some(&[0x0F, 0xAE]) {
        return None;
    }
    let modrm = *code.get(i + 2)?;
    let (md, reg, rm) = (modrm >> 6, modrm >> 3 & 7, modrm & 7);
    if reg != 6 && reg != 7 || md == 3 {
        return None;
    }
    let mut len = i + 3;
    let sib_base = (md != 3 && rm == 4)
        .then(|| code.get(len).map(|s| s & 7))
        .flatten();
    if rm == 4 {
        len += 1;
    }
    len += match md {
        0 if rm == 5 || sib_base == Some(5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

/// Decoded `clwb [p]` / `clflushopt [p]`; `add p, 0x40`; `cmp p, limit`; `jb`/`jbe` back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheHintLoop {
    /// Register encoding (`0..16`) of pointer `p`.
    pub ptr_reg: usize,
    /// Register encoding (`0..16`) of `limit`.
    pub limit_reg: usize,
    /// `true` for `jbe` (`<=`), `false` for `jb` (`<`).
    pub inclusive: bool,
    /// Byte length of the leading `clwb` / `clflushopt` instruction (`4` or `5`).
    pub hint_len: usize,
    /// Total byte length of the loop (`hint_len + 9`, i.e. `13` or `14`).
    pub loop_len: usize,
}

/// Recognises `clwb [p]` or `clflushopt [p]`; `add p, 0x40`; `cmp p, limit`; `jbe`/`jb` back.
pub fn cache_hint_loop(code: &[u8]) -> Option<CacheHintLoop> {
    let hint = cache_hint_len(code)?;
    if hint != 4 && hint != 5 {
        return None;
    }
    // A 5-byte register-indirect hint (`mod == 0`, no SIB/disp) must carry a REX byte at `code[1]`
    // (as opposed to a 5-byte no-REX SIB or disp8 form where `code[1] == 0x0F`).
    let has_rex = code[1] & 0xF0 == 0x40;
    if hint == 5 && !has_rex {
        return None;
    }
    let rex_b = usize::from(has_rex && code[1] & 1 != 0);
    let modrm = code[hint - 1];
    if modrm >> 6 != 0 || matches!(modrm & 7, 4 | 5) {
        return None;
    }
    let p = modrm as usize & 7 | rex_b << 3;
    let rest = code.get(hint..hint + 9)?;
    let w = 0x48 | rex_b as u8;
    let [add_rex, 0x83, add, 0x40, cmp_rex, 0x39, cmp, jump, back] = *rest else {
        return None;
    };
    let limit = usize::from(cmp >> 3 & 7) | usize::from(cmp_rex & 4) << 1;
    let ok = add_rex == w
        && add == 0xC0 | (p & 7) as u8
        && cmp_rex & 0xFB == w
        && cmp >> 6 == 3
        && usize::from(cmp & 7) == p & 7
        && matches!(jump, 0x72 | 0x76)
        && back as i8 as isize == -((hint + 9) as isize);
    ok.then_some(CacheHintLoop {
        ptr_reg: p,
        limit_reg: limit,
        inclusive: jump == 0x76,
        hint_len: hint,
        loop_len: hint + 9,
    })
}

/// Multi-byte `nop` replacing a 4- or 5-byte `clwb` / `clflushopt` instruction.
pub fn nop_bytes(len: usize) -> Option<&'static [u8]> {
    match len {
        4 => Some(&[0x0F, 0x1F, 0x40, 0x00]),
        5 => Some(&[0x0F, 0x1F, 0x44, 0x00, 0x00]),
        _ => None,
    }
}

/// The 7-byte replacement for `clzero; add rax, 0x40` at `site`: `jmp to` (5 bytes)
/// followed by a 2-byte `nop`, leaving `cmp rax, <limit>; jb site` at `site + 7..12`.
pub fn clzero_site_jump(site: u64, to: u64) -> Option<[u8; CLZERO_PATCH_LEN]> {
    let rel = i32::try_from(to as i64 - (site as i64 + 5)).ok()?;
    let b = rel.to_le_bytes();
    Some([
        0xE9, b[0], b[1], b[2], b[3], // jmp rel32
        0x66, 0x90, // 2-byte nop
    ])
}

/// Builds the x86-64 stub placed at `at` for a 12-byte `clzero` loop at `site`
/// whose limit is `limit_reg` (`0..16`, excluding `rsp` = 4).
///
/// When `rax` is 64-byte aligned (the common case), the stub touches no stack
/// memory and no register other than `rax` and `RFLAGS`. When `rax` is unaligned,
/// it temporarily pushes `rcx` (or `rdx` when `limit_reg == rcx`), zeroes
/// `rax & !63` on each iteration while advancing `rax` by 64 so `rax & 63` is
/// preserved, restores the scratch register, and jumps to `site + 12` with the
/// flags of the final `cmp rax, <limit_reg>`.
pub fn clzero_trampoline(site: u64, at: u64, limit_reg: usize) -> Option<Vec<u8>> {
    if limit_reg >= 16 || limit_reg == 4 {
        return None;
    }
    let cmp_rex = 0x48 | if limit_reg >= 8 { 0x04 } else { 0x00 };
    let cmp_modrm = 0xC0 | (((limit_reg & 7) as u8) << 3);

    let mut c = Vec::with_capacity(176);
    // test al, 0x3f; jnz .unaligned
    c.extend_from_slice(&[0xA8, 0x3F, 0x75, 0x00]);
    let jnz_disp_at = 3usize;

    // .aligned_loop:
    let aligned_loop = c.len();
    // mov qword ptr [rax], 0
    c.extend_from_slice(&[0x48, 0xC7, 0x00, 0, 0, 0, 0]);
    for disp in (8u8..64).step_by(8) {
        // mov qword ptr [rax + disp], 0
        c.extend_from_slice(&[0x48, 0xC7, 0x40, disp, 0, 0, 0, 0]);
    }
    // add rax, 0x40; cmp rax, <limit_reg>; jb .aligned_loop
    c.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40, cmp_rex, 0x39, cmp_modrm]);
    let jb_aligned = i8::try_from(aligned_loop as isize - (c.len() as isize + 2)).ok()?;
    c.extend_from_slice(&[0x72, jb_aligned as u8]);
    append_jmp_back(&mut c, site, at)?;

    // .unaligned:
    let unaligned_start = c.len();
    c[jnz_disp_at] = i8::try_from(unaligned_start as isize - (jnz_disp_at as isize + 1)).ok()? as u8;

    // Pick rcx (1) unless limit_reg is rcx, then rdx (2).
    let (scratch, push_op, pop_op) = if limit_reg == 1 {
        (2u8, 0x52u8, 0x5Au8)
    } else {
        (1u8, 0x51u8, 0x59u8)
    };
    c.push(push_op);
    let unaligned_loop = c.len();
    // mov scratch, rax; and scratch, -64
    c.extend_from_slice(&[0x48, 0x89, 0xC0 | scratch, 0x48, 0x83, 0xE0 | scratch, 0xC0]);
    // mov qword ptr [scratch], 0
    c.extend_from_slice(&[0x48, 0xC7, scratch, 0, 0, 0, 0]);
    for disp in (8u8..64).step_by(8) {
        // mov qword ptr [scratch + disp], 0
        c.extend_from_slice(&[0x48, 0xC7, 0x40 | scratch, disp, 0, 0, 0, 0]);
    }
    // add rax, 0x40; cmp rax, <limit_reg>; jb .unaligned_loop
    c.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40, cmp_rex, 0x39, cmp_modrm]);
    let jb_unaligned = i8::try_from(unaligned_loop as isize - (c.len() as isize + 2)).ok()?;
    c.extend_from_slice(&[0x72, jb_unaligned as u8]);
    // pop scratch (preserves RFLAGS); jmp site + 12
    c.push(pop_op);
    append_jmp_back(&mut c, site, at)?;
    Some(c)
}

fn append_jmp_back(c: &mut Vec<u8>, site: u64, at: u64) -> Option<()> {
    let target = site as i64 + CLZERO_LOOP_LEN as i64;
    let next_ip = at as i64 + c.len() as i64 + 5;
    let rel = i32::try_from(target - next_ip).ok()?;
    c.push(0xE9);
    c.extend_from_slice(&rel.to_le_bytes());
    Some(())
}

/// Candidate `clzero` loop site found during a section scan: `(rva, limit_reg)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClzeroSite {
    pub rva: usize,
    pub limit_reg: usize,
}

/// Scans an executable section slice (`section_rva .. section_rva + code.len()`),
/// rewriting every `cache_hint_loop`'s leading hint instruction to a multi-byte
/// `nop` in place and collecting patchable `clzero` loop sites into `clzero_out`.
/// Returns the number of `cache_hint_loop`s patched in `code`.
pub fn scan_and_nop_cache_hints(
    section_rva: usize,
    code: &mut [u8],
    clzero_out: &mut Vec<ClzeroSite>,
) -> usize {
    let mut cache_patched = 0usize;
    let mut i = 0usize;
    while i + CLZERO_LOOP_LEN <= code.len() {
        if let Some(m) = cache_hint_loop(&code[i..])
            && let Some(nop) = nop_bytes(m.hint_len)
        {
            code[i..i + m.hint_len].copy_from_slice(nop);
            cache_patched += 1;
            i += m.loop_len;
            continue;
        }
        if let Some(limit_reg) = clzero_loop_limit(&code[i..])
            && limit_reg != 4
        {
            clzero_out.push(ClzeroSite {
                rva: section_rva + i,
                limit_reg,
            });
            i += CLZERO_LOOP_LEN;
            continue;
        }
        i += 1;
    }
    cache_patched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_and_nops_cache_hint_loops_without_touching_body() {
        // clwb [rax]; add rax, 0x40; cmp rax, rdx; jb -13
        let mut loop4 = [
            0x66, 0x0F, 0xAE, 0x30, // clwb [rax]
            0x48, 0x83, 0xC0, 0x40, // add rax, 0x40
            0x48, 0x39, 0xD0, // cmp rax, rdx
            0x72, 0xF3, // jb -13
        ];
        let m4 = cache_hint_loop(&loop4).expect("4-byte clwb loop");
        assert_eq!((m4.ptr_reg, m4.limit_reg, m4.inclusive, m4.hint_len, m4.loop_len), (0, 2, false, 4, 13));

        // clflushopt [r9]; add r9, 0x40; cmp r9, r12; jbe -14
        let mut loop5 = [
            0x66, 0x41, 0x0F, 0xAE, 0x39, // clflushopt [r9]
            0x49, 0x83, 0xC1, 0x40, // add r9, 0x40
            0x4D, 0x39, 0xE1, // cmp r9, r12
            0x76, 0xF2, // jbe -14
        ];
        let m5 = cache_hint_loop(&loop5).expect("5-byte clflushopt loop");
        assert_eq!((m5.ptr_reg, m5.limit_reg, m5.inclusive, m5.hint_len, m5.loop_len), (9, 12, true, 5, 14));

        let mut code = Vec::new();
        code.push(0x90);
        code.extend_from_slice(&loop4);
        code.extend_from_slice(&loop5);
        let mut clzero = Vec::new();
        assert_eq!(scan_and_nop_cache_hints(0x1000, &mut code, &mut clzero), 2);
        assert!(clzero.is_empty());
        assert_eq!(&code[1..5], &[0x0F, 0x1F, 0x40, 0x00]);
        assert_eq!(&code[5..14], &loop4[4..]);
        assert_eq!(&code[14..19], &[0x0F, 0x1F, 0x44, 0x00, 0x00]);
        assert_eq!(&code[19..28], &loop5[5..]);

        // Re-scanning already patched code finds zero loops.
        assert_eq!(scan_and_nop_cache_hints(0x1000, &mut code, &mut clzero), 0);
        // Wrong backward displacement is rejected.
        loop4[12] = 0xF2;
        assert!(cache_hint_loop(&loop4).is_none());
        let _ = &mut loop5;
    }

    #[test]
    fn decodes_clzero_loops_and_skips_rsp_limit() {
        // clzero; add rax, 0x40; cmp rax, r8; jb -12
        let r8_loop = [
            0x0F, 0x01, 0xFC,
            0x48, 0x83, 0xC0, 0x40,
            0x4C, 0x39, 0xC0,
            0x72, 0xF4,
        ];
        assert_eq!(clzero_loop_limit(&r8_loop), Some(8));

        // cmp rax, rsp (reg 4) is decoded for signal.rs but skipped by load-time patching.
        let rsp_loop = [
            0x0F, 0x01, 0xFC,
            0x48, 0x83, 0xC0, 0x40,
            0x48, 0x39, 0xE0,
            0x72, 0xF4,
        ];
        assert_eq!(clzero_loop_limit(&rsp_loop), Some(4));
        assert!(clzero_trampoline(0x1_4000_1000, 0x1_3FFF_0000, 4).is_none());

        let mut section = Vec::new();
        section.extend_from_slice(&r8_loop);
        section.extend_from_slice(&rsp_loop);
        let mut sites = Vec::new();
        assert_eq!(scan_and_nop_cache_hints(0x2000, &mut section, &mut sites), 0);
        assert_eq!(sites, vec![ClzeroSite { rva: 0x2000, limit_reg: 8 }]);

        // ±2 GiB range check on jumps.
        assert!(clzero_trampoline(0x1_4000_1000, 0x5_0000_0000, 8).is_none());
        assert!(clzero_site_jump(0x1_4000_1000, 0x5_0000_0000).is_none());

        // 7-byte site patch preserves `cmp rax, r11; jb -12` at site + 7..12, and the r11
        // trampoline encodes `cmp rax, r11` (`4C 39 D8`) in both loops.
        let site = 0x1_4000_1000u64;
        let at = 0x1_4000_2000u64;
        let jmp = clzero_site_jump(site, at).expect("site jump");
        assert_eq!(jmp.len(), CLZERO_PATCH_LEN);
        assert_eq!((jmp[0], jmp[5], jmp[6]), (0xE9, 0x66, 0x90));
        assert_eq!(i32::from_le_bytes([jmp[1], jmp[2], jmp[3], jmp[4]]), 0x1000 - 5);

        let stub = clzero_trampoline(site, at, 11).expect("r11 trampoline");
        assert_eq!(&stub[0..3], &[0xA8, 0x3F, 0x75]); // test al, 0x3f; jnz .unaligned
        // Aligned loop ends with `add rax, 0x40; cmp rax, r11; jb` then `jmp site + 12`.
        assert!(
            stub.windows(7)
                .filter(|w| *w == [0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD8])
                .count()
                == 2,
            "both aligned and unaligned loops must encode `add rax, 0x40; cmp rax, r11`"
        );
        let unaligned = 4 + stub[3] as usize;
        assert_eq!(stub[unaligned], 0x51, "r11 limit uses rcx as scratch (push rcx)");
        let tail_jmp = stub.len() - 5;
        assert_eq!(stub[tail_jmp - 1], 0x59, "pop rcx before final jmp");
        assert_eq!(stub[tail_jmp], 0xE9);
        let back_rel = i32::from_le_bytes(stub[tail_jmp + 1..].try_into().unwrap());
        assert_eq!(at as i64 + stub.len() as i64 + i64::from(back_rel), site as i64 + 12);
    }
}

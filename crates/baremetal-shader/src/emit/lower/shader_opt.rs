//! `BAREMETAL_SHADER_OPT`: translator speed-ups, off by default (an experiment and a translation
//! switch, so part of the shader cache key), exact but for the four loose ones. A bitmask, decimal
//! or `0x` hex:
//!
//! - **16, early ends** (#745): with bit 33554432, a compute group of several console waves whose lanes
//!   may end early, at a skip to the end of the program, takes that form too. Before, such lanes were
//!   kept to the end (`ir::keep_lanes_to_end`), and with those skips went what shows that a group votes
//!   there and that one lane of a wave is alone behind them. Only programs that stored the same on the
//!   GPU in both forms and ran faster (`walk::ENDS_EARLY`); with **16** every program, for tests.
//! - **4, same stores** (#745): stores of one and the same constant to group memory need no group
//!   barrier between them where the host splits a console wave: a dword that two of them reach holds
//!   that constant in either order (`same_stores`). Before, each such store met all lanes.
//! - **8, own barriers without a needless fence** (after WinMac, sahib453/WinMac): a group barrier
//!   the translator adds fences writable views only where no other fence keeps
//!   the order of the accesses on either side of it (`bitcode/own_fences.rs`).
//! - **64, wide loads** (64bitMango `759c4d6b`, carried by the Halfwave fork line,
//!   0xjohnnydev/VIctory-macOS-halfwave50, GPL-3.0): the dwords of one console load
//!   (`s_buffer_load_dwordx2` to `x16` from a raw view, `global_load_dwordx2` to `x4`) are read
//!   by one `rawBufferLoad` for every four of them instead of one each ([`Lower::wide_dwords`]).
//!   Scalar raw views on the zero-copy Metal path keep one call per word for range checks.
//! - **128, quad swaps** (notmytempo's `quad_pick`, credit ryriiiigh, carried by the same fork
//!   as `VICTORY_QUAD_SWAP=1`): a quad permutation with a constant pattern that is the identity,
//!   a broadcast or a swap across X, Y or the diagonal is one quad operation instead of four
//!   `QuadReadLaneAt`s and four selects ([`Lower::quad_form_pick`]).
//! - **512, one wave in lockstep where it has fewer barriers** (#745, B3.3): a wave64 compute
//!   group of one console wave that uses LDS and no atomic ([`lockstep_first`]) is translated
//!   both in lockstep and as before, and lockstep's program is kept where it writes strictly
//!   fewer group barriers (`emit_kept`). On a 32-lane host the fast path runs the wave as two
//!   host waves whose exchanges meet at group barriers with UAV fences; lockstep, already the
//!   translation of such programs when the fast path refuses them, makes fewer for some programs
//!   and more for others (its guards and whole-mask branches cost barriers too). Over a corpus
//!   of 21,571 programs it is kept for 47: 2,769 group barriers become 1,794 and 1,571 fences
//!   586, with 1.5% more branches; the two hottest 8x8 programs of a world frame lose 56 of each.
//! - **1024, early depth**: emit `ForceEarlyDepthStencil` where the program explicitly
//!   requests depth-before-shader and its inputs and outputs support that order.
//! - **2048, tested legacy multiply** (#745): `v_mul_legacy_f32` as the plain product, and 0 where
//!   that is a NaN: another value than the console's only where a factor is a NaN already
//!   (`bitcode/legacy_mul.rs`). With bit 4194304 that one's form is taken, with bit 524288 this one's.
//! - **4096, own range checks in a draw** (#745): a vertex or mesh program that reads the title's memory
//!   asks at each of its buffer reads what the converter would ask, and is converted without the
//!   converter's checks, which keep an address of 64 bits alive for each (`bitcode/own_checks.rs`).
//! - **8192, own range checks** (#745): a compute program that writes a buffer checks its buffer
//!   reads and atomics itself, but for reads at fixed offsets, whose views the host looks at before
//!   each dispatch (`bitcode/own_checks.rs`). For `BAREMETAL_SHADER_OPT_B`: a second form is converted
//!   without the converter's checks, a first form would have both.
//! - **256, writes outside a view counted** (#745), and slots past the heap's end, for the host's
//!   log (`Lower::note_past`).
//! - **16384, held rows** (#745): a store or atomic in a structured view asks for no row whose bytes
//!   start past 4 GiB. The converter's own range check counts in 32 bits: such a row, which the
//!   console drops, could pass it and be written, by an atomic even outside the view
//!   (`Lower::written_row`). Nor is one of the host's own tables read past the heap's last slot
//!   (`Lower::table_index`).
//! - **65536, native halves in compute** (#745): `Options::native_f16` for compute programs only, so
//!   that `BAREMETAL_SHADER_OPT_B` can compare it inside one run. A 16-bit multiply-add rounds once, as
//!   the console's does; without the bit it rounds twice.
//! - **131072, one wave votes** (#745): with bit 33554432, a compute group of exactly one console wave
//!   that bit alone refuses votes on each branch its lanes cannot take apart, and all of them go the
//!   way of the wave there (`walk::one_wave`, `apart.rs`). Before, such a program ran in step.
//! - **262144, native wave32** (#745, C3.1): a wave64 compute program proven not to need 64-lane
//!   waves runs as 32-lane host waves, each a wave of its own (`native32.rs`).
//! - **524288, shorter legacy multiply** (#745): `v_mul_legacy_f32` as one multiply-add with +0, or
//!   that and one select, where its operands are proven not to need more (`bitcode/legacy_mul.rs`).
//! - **1048576, shorter normalized formats** (WinMac, sahib453/WinMac #75): a typed load's UNORM or
//!   SNORM code of up to 16 bits becomes the nearest float with a product and a multiply-add
//!   instead of an integer division and its rounding ([`Lower::split_norm`]).
//! - **2097152, lanes skip alone** (#745): a branch that jumps over code no lane of the console
//!   wave needs is decided by each lane's own bit, without the ballots and group barriers that ask
//!   both halves of the wave, where that code does nothing for a lane that is off
//!   (`lone_skip.rs`).
//! - **4194304, loose legacy multiply** (#745, after WinMac, sahib453/WinMac): `v_mul_legacy_f32`
//!   as the plain product wherever the program makes no infinity or NaN for it itself
//!   (`bitcode/legacy_mul.rs`).
//! - **8388608, loose maths** (#745, WinMac): a product and the sum it goes into may round once,
//!   reciprocals may be approximate (`fast_math.rs`).
//! - **16777216, loose minimum and maximum** (#745, WinMac): the host's own, which of two zeros may
//!   give either and may keep a denormal (`fast_math.rs`).
//! - **33554432, real branches** (#745): a compute program the host splits, whose halves read each
//!   other in code only some lanes run, keeps each lane on its own branches. Only the skips round
//!   those reads are voted on by the whole group (`walk.rs`); before, all of the program ran in step.
//! - **67108864, lanes alike** (#745): a mesh program's `v_readfirstlane_b32` reads the lane's own
//!   value, without the group-shared exchange and its two group barriers, where every lane is
//!   proven to hold the same one (`bitcode/same_lanes.rs`).
//! - **134217728, settled joins** (#745): a value a branch chooses for itself is brought to the join
//!   behind it as the one chosen, in every program (`Module::settle_joins`). The form of bit 33554432
//!   does so without the bit, because Metal's compiler gets some of its loops wrong otherwise.
//! - **268435456, lanes alike checked**: with 67108864, keeps the exchanges and counts the lanes
//!   that hold another value all the same (`Lower::check_first_lane`).
//! - **1073741824, barriers on every way** (#745): a wave64 compute group of several waves also
//!   takes lockstep's paired form, one host wave a console wave, where a title barrier lies outside
//!   a loop and on every way through the program but those of waves that end early with nothing left
//!   to do (`lockstep.rs`, `on_every_way`). Before, the early end and a counted loop kept such a
//!   program out, and each read across the halves of a wave was a meeting of the whole group.
//!
//! Bits 64 and 128 read the same bytes and lanes as the lowering without the switch; only the
//! number of operations changes. Bit 512 picks between two existing translations of the same
//! program. Bit 1024 only adds `ForceEarlyDepthStencil`. Bit 16384 drops writes the console drops.
//! Bit 256 only counts.
//! Bits 1, 4, 8, 16, 4096, 8192, 131072, 262144,
//! 524288, 1048576, 2097152, 33554432, 67108864, 134217728 and 1073741824 keep every value. Bits
//! 2048, 4194304, 8388608 and 16777216 do not: they change shading a little, and leave alone the
//! programs that place a vertex or write depth. Bit 65536 gives the console's value where it is
//! another one than today's. Other bits mean nothing yet.

use super::{Lower, Tail};
use crate::emit::bitcode::{Attr, Bin, V, pred};
use crate::ir::Program;
use crate::native::{NativeProgram, StageIo};

/// The bit of the wide loads.
pub(super) const WIDE_LOADS: u32 = 64;
/// The bit of the quad swaps.
pub(super) const QUAD_SWAP: u32 = 128;
/// The bit of one wave in lockstep first.
pub(super) const LOCKSTEP_FIRST: u32 = 512;
/// The bit of the 32-lane waves of proven wave64 compute (`native32.rs`).
pub(super) const NATIVE_WAVE32: u32 = 262144;
/// The bit of the shorter legacy multiplies (`bitcode/legacy_mul.rs`).
pub(super) const LEGACY_MUL: u32 = 524288;
/// The bit of the legacy multiplies with a test for a NaN (`bitcode/legacy_mul.rs`).
pub(super) const TESTED_LEGACY_MUL: u32 = 2048;
/// The bits of the range checks a program makes itself, of a draw and compute (`bitcode/own_checks.rs`).
pub(super) const OWN_DRAW_CHECKS: u32 = 4096;
pub(super) const OWN_CHECKS: u32 = 8192;
/// The bit of the shorter normalized formats (`Lower::split_norm`).
pub(super) const SHORT_NORMS: u32 = 1048576;
/// The bit of the branches each lane decides alone (`lone_skip.rs`).
pub(super) const LONE_SKIPS: u32 = 2097152;
/// The bits of the inexact multiply (`bitcode/legacy_mul.rs`), maths, and minimum and maximum
/// (`fast_math.rs`).
pub(super) const LOOSE_LEGACY_MUL: u32 = 4194304;
pub(super) const LOOSE_MATH: u32 = 8388608;
pub(super) const LOOSE_MINMAX: u32 = 16777216;
/// The bit of the real branches in groups the host splits (`walk.rs`).
pub(super) const REAL_BRANCHES: u32 = 33554432;
/// The bit of the first-lane reads all lanes agree on (`bitcode/same_lanes.rs`).
pub(super) const SAME_LANES: u32 = 67108864;
/// The bit of the joins that take what a branch has chosen (`Module::settle_joins`).
pub(super) const SETTLED_JOINS: u32 = 134217728;
/// The bit of the rows held below 4 GiB where a structured view is written (`Lower::written_row`).
pub(super) const HELD_ROWS: u32 = 16384;
/// The bit of the native halves in compute (`Lower::native16`).
pub(super) const NATIVE_HALVES: u32 = 65536;
/// The bit of the votes of a group that is one console wave (`walk::one_wave`), with [`REAL_BRANCHES`].
pub(super) const ONE_WAVE: u32 = 131072;
/// The bit of real branches for groups of several waves whose lanes may end early, with
/// [`REAL_BRANCHES`]: only the programs of `walk::ENDS_EARLY`.
pub(super) const EARLY_ENDS: u32 = 1;
/// [`EARLY_ENDS`] for every program, compared on the GPU or not: for tests.
pub(super) const ALL_EARLY_ENDS: u32 = 16;
/// The bit of the group memory stores of one constant (`same_stores`).
pub(super) const SAME_STORES: u32 = 4;
/// The bit of the barriers of our own that lose a needless fence (`bitcode/own_fences.rs`).
pub(super) const OWN_BARRIERS: u32 = 8;
/// The bit of the barriers on every way (`lockstep.rs`).
const EVERY_WAY: u32 = 1073741824;

/// Whether lockstep's paired form takes the barriers bit 1073741824 proves.
pub(in crate::emit) fn every_way() -> bool {
    on(EVERY_WAY)
}

/// Whether programs count the buffer writes that miss their view (bit 256).
pub fn count_outside() -> bool {
    on(256)
}

/// Whether a mesh program counts the lanes that hold another value than the first one where bit
/// 67108864 has proven them alike (bit 268435456, only together with it).
pub fn check_same_lanes() -> bool {
    on(SAME_LANES) && on(268435456)
}

/// Whether `emit_kept` also translates `p` in lockstep, to keep the one of fewer group barriers
/// (bit 512): wave64 compute
/// whose group is one console wave the host splits in two (33 to 64 threads), with LDS and no
/// atomic ([`super::atomic`]: buffer, global, image and LDS atomics, `ds_append`, GWS). Atomics
/// stay on the fast path: lockstep guards each vector instruction per thread, and no Metal test
/// covers its atomics against the fast path's yet.
pub(in crate::emit) fn lockstep_first(native: &NativeProgram, p: &Program) -> bool {
    on(LOCKSTEP_FIRST) && one_split_wave_with_lds(native, p)
}

/// [`lockstep_first`] without the switch. Pure, for testing.
fn one_split_wave_with_lds(native: &NativeProgram, p: &Program) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    let lanes = cs.threads.iter().product::<u32>();
    native.wave64
        && (33..=64).contains(&lanes)
        && cs.lds_bytes() != 0
        && !p.blocks.iter().flat_map(|b| &b.insts).any(super::atomic)
}
/// The bit of declared early depth.
pub(super) const EARLY_DEPTH: u32 = 1024;

/// Whether `bit` of `BAREMETAL_SHADER_OPT` is set; the variable is read once.
pub(super) fn on(bit: u32) -> bool {
    #[cfg(test)]
    if let Some(bits) = BITS.get() {
        return bits & bit != 0;
    }
    static BITS_SET: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS_SET.get_or_init(|| bits(Some(&baremetal_core::switches::SHADER_OPT.value()))) & bit
        != 0
}

#[cfg(test)]
thread_local! {
    /// [`on`]'s bits for the test running on this thread.
    pub(crate) static BITS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// For a test's loop: `cases` with the lanes of a wave in step, then again (`true`) with each lane on
/// its own branches ([`REAL_BRANCHES`]), whatever `BAREMETAL_SHADER_OPT` says of that. Its other bits
/// count in both.
#[cfg(test)]
pub(crate) fn in_both_forms<T>(
    cases: impl IntoIterator<Item = T> + Clone,
) -> impl Iterator<Item = (bool, T)> {
    let others = bits(Some(&baremetal_core::switches::SHADER_OPT.value())) & !REAL_BRANCHES;
    [0, REAL_BRANCHES]
        .into_iter()
        .flat_map(move |own| {
            BITS.set(Some(others | own));
            cases.clone().into_iter().map(move |case| (own != 0, case))
        })
        .chain(std::iter::from_fn(|| {
            BITS.set(None);
            None
        }))
}

/// `BAREMETAL_SHADER_OPT`'s bits; none when unset or unreadable. Pure, for testing.
pub(super) fn bits(value: Option<&str>) -> u32 {
    value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        })
        .unwrap_or(0)
}

/// What a constant quad permutation reads, where it is one quad operation or none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QuadForm {
    /// Every lane its own value.
    Own,
    /// Every lane quad lane `n`'s.
    Lane(u8),
    /// Every lane its partner's across X (0), Y (1) or the diagonal (2): quad lane `n XOR (k + 1)`
    /// (DXIL's `QuadOpKind`).
    Swap(u8),
}

/// The quad form of `pattern` (two bits a lane, lane 0's lowest, naming the quad lane it reads:
/// DPP's `quad_perm`, the low byte of `ds_swizzle`'s quad mode); `None` for the other patterns.
pub(super) fn quad_form(pattern: u8) -> Option<QuadForm> {
    let pick = |n: u8| pattern >> (2 * n) & 3;
    if (0..4).all(|n| pick(n) == n) {
        return Some(QuadForm::Own);
    }
    if (0..4).all(|n| pick(n) == pick(0)) {
        return Some(QuadForm::Lane(pick(0)));
    }
    // A swap: lane 0's partner is 1, 2 or 3 (0 would be the identity).
    let x = pick(0);
    (x != 0 && (0..4).all(|n| pick(n) == n ^ x)).then(|| QuadForm::Swap(x - 1))
}

/// The quad permutation of `ds_swizzle_b32` with this offset, where it is one: its quad mode
/// (bit 15), or its bit-mask mode where the masks keep lane bits 2 to 4 (and-mask bits 2-4 set,
/// or- and xor-mask bits 2-4 clear), so that each lane reads `(n & and | or) ^ xor` of its own
/// quad. The same test as the lowering's `quad`.
pub(super) fn swizzle_pattern(offset: u32) -> Option<u8> {
    if offset & 0x8000 != 0 {
        return Some(offset as u8);
    }
    if offset & 0x1C != 0x1C || offset & 0x380 != 0 || offset >> 10 & 0x1F >= 4 {
        return None;
    }
    let (and, or, xor) = (offset & 3, offset >> 5 & 3, offset >> 10 & 3);
    Some((0..4).fold(0u8, |p, n| p | (((n & and | or) ^ xor) as u8) << (2 * n)))
}

impl Lower<'_> {
    /// `x` of the quad lane `pattern` names for this lane, as one quad operation or none, where
    /// bit 128 is set and the pattern has a [`QuadForm`]; else `None`, and the caller reads as
    /// before. Exact: quad lane `n XOR 1` is across X from `n`, `n XOR 2` across Y (D3D's quad:
    /// 0 top left, 1 top right, 2 bottom left, 3 bottom right), and the four reads name quad
    /// lanes as the select's lane index (lane AND 3) does.
    pub(super) fn quad_form_pick(&mut self, x: V, pattern: Option<u8>) -> Option<V> {
        if !on(QUAD_SWAP) {
            return None;
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        Some(match quad_form(pattern?)? {
            QuadForm::Own => x,
            QuadForm::Lane(n) => {
                let lane = self.s.m.i32(u32::from(n));
                self.s.op(
                    c,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    i32t,
                    122,
                    &[x, lane],
                )
            }
            QuadForm::Swap(k) => {
                let kind = self.s.m.i8(k);
                self.s
                    .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, kind])
            }
        })
    }

    /// A raw dword in a Metal view. Grouped raw loads check only the first
    /// dword on this host. Give each dword its own load, keeping the upper
    /// end of a vector from wrapping to the beginning of the view.
    pub(super) fn metal_view_word(&mut self, h: V, base: V, k: u32) -> V {
        if k == 0 {
            return self.raw_dword(h, base);
        }
        let delta = 4 * k;
        if let Some(value) = self.s.m.int_value(base) {
            let Some(offset) = (value as u32).checked_add(delta) else {
                return self.s.m.i32(0);
            };
            let byte = self.s.m.i32(offset);
            return self.raw_dword(h, byte);
        }
        let c = self.cur;
        let delta = self.s.m.i32(delta);
        let byte = self.s.m.bin(c, Bin::Add, base, delta);
        let wrapped = self.s.m.cmp(c, pred::IULT, byte, base);
        // No view with a u32 byte size contains a dword at this aligned offset.
        let invalid = self.s.m.i32(u32::MAX - 3);
        let byte = self.s.m.select(c, wrapped, invalid, byte);
        self.raw_dword(h, byte)
    }

    /// `count` dwords from byte `addr` on of the raw view `h`, as integers, read in the current
    /// block by one call for every four of them, each then taken from `tail`'s page where it lies
    /// there ([`Self::tail_pick`], per dword as without the switch). They are the dwords of ONE
    /// console load: the same bytes a call a dword reads. Loads of different console
    /// instructions are never joined.
    ///
    /// A call a dword reads dword `k` at `addr + 4k`, wrapping at 32 bits; the host's bounds
    /// check of a call of four adds in 64 bits, per channel. So each group of four is one call
    /// only where its offset, `addr + 4 * first` as the per-dword reads add it, is a constant
    /// whose bytes all lie below 2^32; anywhere else (an offset computed at run time, or one
    /// that wraps) its dwords are read a call each, as without the switch. Channels past a
    /// view's end read zero, as single dwords there do.
    pub(super) fn wide_dwords(&mut self, h: V, addr: V, count: u32, tail: Option<Tail>) -> Vec<V> {
        let c = self.cur;
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let base = self.s.m.int_value(addr).map(|x| x as u32);
        let mut out = Vec::with_capacity(count as usize);
        let read = |l: &mut Self, out: &mut Vec<V>, a: V, n: u32| {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, a, u, mask, al],
            );
            for k in 0..n {
                let x = l.s.m.extract(c, r, k);
                out.push(l.as_int(x));
            }
        };
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let start = base.map(|b| b.wrapping_add(4 * first));
            if start.is_some_and(|s| u64::from(s) + u64::from(4 * n) <= 1 << 32) {
                let a = match first {
                    0 => addr,
                    _ => {
                        let off = self.s.m.i32(4 * first);
                        self.s.m.bin(c, Bin::Add, addr, off)
                    }
                };
                read(self, &mut out, a, n);
                continue;
            }
            for k in first..first + n {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                read(self, &mut out, a, 1);
            }
        }
        let pairs: Vec<(u32, V)> = (0..count).map(|k| (k, out[k as usize])).collect();
        self.tail_pick_many(tail, &pairs)
    }
}

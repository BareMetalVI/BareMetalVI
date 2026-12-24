//! `BAREMETAL_SHADER_OPT` bits 8388608 and 16777216 (#745): float operations without the last bit,
//! the denormals and the zero's sign the console gives. Ported from WinMac (sahib453/WinMac,
//! `emit/lower/fast_math.rs` and `emit/lower.rs`, GPL-3.0-or-later).
//!
//! - **8388608, loose maths**: a product and the sum it goes into may round once, and a reciprocal
//!   may be the approximate one ([`Module::loosen`]); a denormal operand is not read as zero; an
//!   output modifier is one product; a sine or cosine is not exactly 0 at a half or quarter turn;
//!   a float becomes an integer in one conversion, which saturates in hardware.
//! - **16777216, loose minimum and maximum**: the host's own, which of two zeros may give either; a
//!   median between two constants is a maximum and a minimum, between 0 and 1 a clamp.
//!
//! The multiply of bit 4194304 is a pass over the finished module (`bitcode/legacy_mul.rs`).
//!
//! None of the three touches a program of [`exact`], a comparison, `v_fract_f32` (WinMac's shorter
//! form reached 1), a median's answer to a NaN, or a ray test (`bvh.rs`).

use super::*;

/// Whether every operation of the program keeps the console's bits: a vertex, mesh or geometry
/// program (two passes that place one vertex must agree, or a depth test for equality fails) and a
/// pixel program that writes depth.
pub(super) fn exact(stage: HwStage, io: &Io) -> bool {
    !matches!(stage, HwStage::Cs | HwStage::Ps) || io.exports.iter().any(|e| e.target == Target::Depth)
}

impl Lower<'_> {
    /// `a op b` on floats, loose with bit 8388608.
    pub(super) fn arith(&mut self, op: Bin, a: V, b: V) -> V {
        let r = self.s.m.bin(self.cur, op, a, b);
        if self.loose_math {
            self.s.m.loosen(r);
        }
        r
    }

    /// [`Lower::med3`] with bit 16777216. With a NaN the host's minimum and maximum give the other
    /// operand, so between two constants that is the lower one, as on the console.
    pub(super) fn loose_med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let known = |l: &Self, v: V| l.s.m.const_bits(v).map(f32::from_bits).filter(|k| !k.is_nan());
        for (x, p, q) in [(a, b, third), (b, a, third), (third, a, b)] {
            if let (Some(kp), Some(kq)) = (known(self, p), known(self, q)) {
                let (lo, hi) = if kp <= kq { (p, q) } else { (q, p) };
                if (kp.min(kq), kp.max(kq)) == (0.0, 1.0) {
                    return self.unary(7, x);
                }
                let r = self.binary(35, x, lo);
                return self.binary(36, r, hi);
            }
        }
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        let least = self.binary(36, lo, third);
        let ab = self.s.m.cmp(c, pred::UNO, a, b);
        let nan3 = self.s.m.cmp(c, pred::UNO, third, third);
        let nan = self.s.m.bin(c, Bin::Or, ab, nan3);
        self.s.m.select(c, nan, least, median)
    }

    /// [`Lower::trig_turns`] with bit 8388608.
    pub(super) fn loose_trig(&mut self, x: V, cosine: bool) -> V {
        let whole = self.unary(26, x);
        let part = self.arith(Bin::Sub, x, whole);
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.arith(Bin::Mul, part, k);
        self.unary(if cosine { 12 } else { 13 }, angle)
    }

    /// `v_cvt_i32_f32` and `v_cvt_u32_f32` with bit 8388608: the bare cast. Not of a constant: the
    /// converter folds one that does not fit through it and drops what it feeds (#679).
    pub(super) fn loose_integer(&mut self, name: &str, x: V) -> Option<V> {
        let op = match name {
            "v_cvt_i32_f32" => Cast::FpToSi,
            "v_cvt_u32_f32" => Cast::FpToUi,
            _ => return None,
        };
        (self.loose_math && self.s.m.const_bits(x).is_none())
            .then(|| self.s.m.cast(self.cur, op, x, self.s.t.i32))
    }
}

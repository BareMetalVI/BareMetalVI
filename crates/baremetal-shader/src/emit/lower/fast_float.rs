//! Exact shortcuts in the existing f32 lowering. Keep the host float operation where its
//! NaN result, signed zero, or treatment of a denormal can affect the output.

use super::*;

const SIGN: u32 = 0x8000_0000;
const EXPONENT: u32 = 0x7f80_0000;

fn flush_bits(bits: u32) -> u32 {
    if bits & EXPONENT == 0 {
        bits & SIGN
    } else {
        bits
    }
}

/// Whether constant `p` lies below constant `q` (neither a NaN): -0 below +0.
fn below(p: u32, q: u32) -> bool {
    let (x, y) = (f32::from_bits(p), f32::from_bits(q));
    x < y || (x == y && p == SIGN && q == 0)
}

fn beats_denormals(max: bool, bits: u32) -> bool {
    let magnitude = bits & !SIGN;
    (0x0080_0000..=EXPONENT).contains(&magnitude) && ((bits & SIGN == 0) == max)
}

impl Lower<'_> {
    pub(super) fn known_ftz(&mut self, f: V) -> Option<V> {
        if !shader_opt::on(shader_opt::FAST_FLUSH) {
            return None;
        }
        if self.flushed_floats.contains(&f) {
            return Some(f);
        }
        let bits = self.s.m.f32_bits(f)?;
        Some(self.s.m.f32(flush_bits(bits)))
    }

    pub(super) fn mark_flushed(&mut self, f: V) -> V {
        if shader_opt::on(shader_opt::FAST_FLUSH) {
            self.flushed_floats.insert(f);
        }
        f
    }

    pub(super) fn known_max_min(&mut self, max: bool, a: V, b: V) -> Option<V> {
        if let Some(result) = self.zero_abs_max_min(max, a, b) {
            return Some(result);
        }
        if !shader_opt::on(shader_opt::FAST_MATH) {
            return None;
        }
        let op = if max { 35 } else { 36 };
        if a == b {
            let f = self.ftz(a);
            let result = self.max_min_flushed(max, f, f);
            return Some(self.mark_flushed(result));
        }
        // A normal value or infinity can never activate the two-zero fixup. Keep the
        // operand order, and keep flushing the other input unless the constant always wins.
        for (constant, other, first) in [(a, b, true), (b, a, false)] {
            let Some(bits) = self
                .s
                .m
                .f32_bits(constant)
                .filter(|b| (0x0080_0000..=EXPONENT).contains(&(b & !SIGN)))
            else {
                continue;
            };
            let other = if beats_denormals(max, bits) {
                other
            } else {
                self.ftz(other)
            };
            let (a, b) = if first {
                (constant, other)
            } else {
                (other, constant)
            };
            let result = self.binary(op, a, b);
            return Some(self.mark_flushed(result));
        }
        None
    }

    /// Remembers that `f`'s sign bit is clear (`|x|`), for bit 4096.
    pub(super) fn mark_sign_clear(&mut self, f: V) {
        if shader_opt::on(shader_opt::ZERO_ABS_CLAMP) {
            self.sign_clear_floats.insert(f);
        }
    }

    /// Bit 4096's forms of the hardware's f32 maximum or minimum (denormals read as zeros, -0
    /// below +0, a NaN operand gives the other one; [`Lower::max_min`]): against a ±0 constant,
    /// and of two operands with the sign bit clear. None where neither applies.
    pub(super) fn zero_abs_max_min(&mut self, max: bool, a: V, b: V) -> Option<V> {
        if !shader_opt::on(shader_opt::ZERO_ABS_CLAMP) {
            return None;
        }
        for (constant, x) in [(a, b), (b, a)] {
            match self.s.m.f32_bits(constant) {
                Some(bits) if bits & !SIGN == 0 => {
                    let result = self.signed_zero_max_min(max, bits == SIGN, x);
                    return Some(self.mark_flushed(result));
                }
                _ => {}
            }
        }
        if self.sign_clear_floats.contains(&a) && self.sign_clear_floats.contains(&b) {
            // Every zero among the operands and the result is +0, so only a denormal result
            // needs care: the host may keep it, the hardware reads it as +0. A NaN operand gives
            // the other one, as the host's FMax and FMin do.
            let c = self.cur;
            let r = self.binary(if max { 35 } else { 36 }, a, b);
            let bits = self.as_int(r);
            let exponent = self.s.m.i32(EXPONENT);
            let e = self.s.m.bin(c, Bin::And, bits, exponent);
            let zero = self.s.m.i32(0);
            let tiny = self.s.m.cmp(c, pred::EQ, e, zero);
            let plus_zero = self.s.m.f32(0);
            let result = self.s.m.select(c, tiny, plus_zero, r);
            return Some(self.mark_flushed(result));
        }
        None
    }

    /// The hardware maximum or minimum of `x` and the zero of sign `negative`, from `x`'s bits
    /// alone: no host float operation, so no host denormal or signed-zero choice.
    fn signed_zero_max_min(&mut self, max: bool, negative: bool, x: V) -> V {
        let c = self.cur;
        let bits = self.as_int(x);
        let zero = self.s.m.f32(if negative { SIGN } else { 0 });
        if max != negative {
            // max(x, +0) is x where x is a positive normal or +inf, else +0 (a NaN, a negative,
            // either zero, a denormal); min(x, -0) is the same with the signs swapped.
            let low = self
                .s
                .m
                .i32(if max { 0x0080_0000 } else { SIGN | 0x0080_0000 });
            let offset = self.s.m.bin(c, Bin::Sub, bits, low);
            let span = self.s.m.i32(EXPONENT - 0x0080_0000);
            let inside = self.s.m.cmp(c, pred::IULE, offset, span);
            self.s.m.select(c, inside, x, zero)
        } else {
            // max(x, -0) is x flushed where x's sign is clear and it is not a NaN, else -0;
            // min(x, +0) is the same with the signs swapped.
            let same = if max {
                bits
            } else {
                let sign = self.s.m.i32(SIGN);
                self.s.m.bin(c, Bin::Xor, bits, sign)
            };
            let infinity = self.s.m.i32(EXPONENT);
            let inside = self.s.m.cmp(c, pred::IULE, same, infinity);
            let flushed = self.ftz(x);
            self.s.m.select(c, inside, flushed, zero)
        }
    }

    /// Bit 4096: the hardware median of three where two operands are ±0 or normal constants,
    /// as `min(max(x, lo), hi)` with `lo` the lesser constant (-0 below +0). That is the median
    /// for every `x`, and the hardware's minimum of the three (`lo`) where `x` is a NaN.
    pub(super) fn known_med3(&mut self, a: V, b: V, third: V) -> Option<V> {
        if !shader_opt::on(shader_opt::ZERO_ABS_CLAMP) {
            return None;
        }
        let usable =
            |bits: u32| bits & !SIGN == 0 || (0x0080_0000..EXPONENT).contains(&(bits & !SIGN));
        let k = [a, b, third].map(|v| self.s.m.f32_bits(v).filter(|&bits| usable(bits)));
        let (x, p, q) = match k {
            [None, Some(p), Some(q)] => (a, p, q),
            [Some(p), None, Some(q)] => (b, p, q),
            [Some(p), Some(q), None] => (third, p, q),
            _ => return None,
        };
        let (lo, hi) = if below(q, p) { (q, p) } else { (p, q) };
        let (lo, hi) = (self.s.m.f32(lo), self.s.m.f32(hi));
        let t = self.max_min(true, x, lo);
        Some(self.max_min(false, t, hi))
    }

    pub(super) fn known_legacy_mul(&mut self, a: V, b: V) -> Option<V> {
        if !shader_opt::on(shader_opt::FAST_MATH) {
            return None;
        }
        // This lowering compares against zero as a float. Exponent-zero nonzero values
        // still depend on the host denormal mode, so only shortcut the two literal zeros.
        let zero = |f| self.s.m.f32_bits(f).is_some_and(|bits| bits & !SIGN == 0);
        if zero(a) || zero(b) {
            return Some(self.s.m.f32(0));
        }
        None
    }
}

#[test]
fn flush_and_dominance_keep_the_signed_zero_and_nan_cases() {
    assert_eq!(flush_bits(0x0000_0001), 0);
    assert_eq!(flush_bits(0x807f_ffff), SIGN);
    for bits in [
        0x0080_0000,
        0x8080_0000,
        0x7f80_0000,
        0x7fc0_0001,
        0xff80_0001,
    ] {
        assert_eq!(flush_bits(bits), bits);
    }
    assert!(below(SIGN, 0) && !below(0, SIGN) && !below(0, 0));
    assert!(below(0xbf80_0000, SIGN) && below(0, 0x0080_0000) && !below(0x3f80_0000, 0x3f00_0000));
    assert!(beats_denormals(true, 0x0080_0000));
    assert!(beats_denormals(false, 0x8080_0000));
    assert!(!beats_denormals(true, 0x8080_0000));
    for bits in [0, SIGN, 0x007f_ffff, 0x7fc0_0001, 0xff80_0001] {
        assert!(!beats_denormals(true, bits));
        assert!(!beats_denormals(false, bits));
    }
}

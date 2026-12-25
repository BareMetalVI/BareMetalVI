//! `BAREMETAL_SHADER_OPT` bit 524288 (#745): `v_mul_legacy_f32` in fewer operations where that
//! gives the same bits. One instruction in seven of the title's programs is this one.
//!
//! `Lower::legacy_mul` writes `a == 0 || b == 0 ? +0 : a * b`: five operations, 2.3 times a plain
//! product on an M5 Pro. The comparisons are there for a zero times an infinity or a NaN and for
//! the sign of a zero product. `fma(a, b, +0)` settles the sign alone: an exact zero product plus
//! +0 is +0, and one that only underflows keeps its sign, as the product does (one rounding, then
//! the flush). So, with what [`Module::float_ranges`] proves of the operands:
//!
//! - neither can be an infinity or a NaN, or one is a nonzero constant or range, or both are the
//!   same value but for its sign: `fma(a, b, +0)`;
//! - only `a` can not: `a == 0 ? +0 : fma(a, b, +0)`;
//! - nothing is known, or one is a denormal constant (Metal's compiler folds its test against zero
//!   without the flush, so the full form can give -0 there): as before.
//!
//! A pass over the finished module, so a value is known whatever made it.
//!
//! **Bit 4194304, loose** (after WinMac, sahib453/WinMac, `WINMAC_FAST_LEGACY_MUL` and its #653,
//! GPL-3.0-or-later): the plain product, whose zero may be -0, wherever the program itself makes no
//! infinity or NaN for it: [`Module::loose_range`] takes memory, inputs and what is worked out of
//! finite values for finite. Beside a quotient, an inverse root or a logarithm of what may be zero
//! the other factor keeps its test, so `0 * rsq(0)` stays 0 (WinMac's plain product gave NaN).
use super::*;

/// What a float can be: `lo..=hi` (zeros of either sign alike, a denormal as its zero), or a NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Range {
    lo: f64,
    hi: f64,
    nan: bool,
}

const ANY: Range = Range { lo: f64::NEG_INFINITY, hi: f64::INFINITY, nan: true };
const MAX: f64 = f32::MAX as f64;
const FINITE: Range = Range { lo: -MAX, hi: MAX, nan: false };
const ZERO: Range = Range { lo: 0.0, hi: 0.0, nan: false };
const MIN_NORMAL: f64 = f32::MIN_POSITIVE as f64;

/// `lo..=hi`, widened by more than any f32 rounding: a bound near the largest f32 is infinite, one
/// near the smallest normal is zero (the result may flush).
fn range(lo: f64, hi: f64, nan: bool) -> Range {
    let out = |x: f64, up: f64| {
        let y = x + x.abs() * 1e-6 * up;
        if y.abs() >= f64::from(f32::MAX) {
            f64::INFINITY.copysign(y)
        } else if x * up < 0.0 && y.abs() < 1.1 * MIN_NORMAL {
            0.0
        } else {
            y
        }
    };
    if lo.is_nan() || hi.is_nan() { ANY } else { Range { lo: out(lo, -1.0), hi: out(hi, 1.0), nan } }
}

impl Range {
    fn finite(self) -> bool {
        !self.nan && self.lo.is_finite() && self.hi.is_finite()
    }
    /// Never a zero, nor a denormal that reads as one.
    fn nonzero(self) -> bool {
        self.lo >= MIN_NORMAL || self.hi <= -MIN_NORMAL
    }
    fn holds(self, o: Range) -> bool {
        self.lo <= o.lo && self.hi >= o.hi && (self.nan || !o.nan)
    }
    fn or(self, o: Range) -> Range {
        Range { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi), nan: self.nan || o.nan }
    }
    fn neg(self) -> Range {
        Range { lo: -self.hi, hi: -self.lo, nan: self.nan }
    }
    fn abs(self) -> Range {
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 { 0.0 } else { self.lo.abs().min(self.hi.abs()) };
        Range { lo, hi: self.lo.abs().max(self.hi.abs()), nan: self.nan }
    }
    fn add(self, o: Range) -> Range {
        let opposite = |a: Range, b: Range| a.hi == f64::INFINITY && b.lo == f64::NEG_INFINITY;
        let nan = self.nan || o.nan || opposite(self, o) || opposite(o, self);
        // `inf - inf` of two bounds is any value.
        range(self.lo + o.lo, self.hi + o.hi, nan)
    }
    /// The product, a zero times an infinity being `zero_inf_nan` a NaN or else 0.
    fn mul(self, o: Range, zero_inf_nan: bool) -> Range {
        let zero = |r: Range| !r.nonzero();
        let inf = |r: Range| r.lo.is_infinite() || r.hi.is_infinite();
        let nan = self.nan || o.nan || zero_inf_nan && (zero(self) && inf(o) || inf(self) && zero(o));
        let p = |a: f64, b: f64| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
        let all = [p(self.lo, o.lo), p(self.lo, o.hi), p(self.hi, o.lo), p(self.hi, o.hi)];
        range(all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max), nan)
    }
    /// Metal's `fmax` or `fmin`: one NaN gives the other operand.
    fn extreme(self, o: Range, max: bool) -> Range {
        let pick = if max { f64::max } else { f64::min };
        let mut r = Range { lo: pick(self.lo, o.lo), hi: pick(self.hi, o.hi), nan: self.nan && o.nan };
        for (a, b) in [(self, o), (o, self)] {
            if a.nan {
                r = Range { nan: r.nan, ..r.or(b) };
            }
        }
        r
    }
}

impl Module {
    fn inst_op(&self, v: V) -> Option<&Op> {
        match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        }
    }

    /// `v` before any bitcast.
    fn uncast(&self, mut v: V) -> V {
        while let Some(&Op::Cast(Cast::Bitcast, x)) = self.inst_op(v) {
            v = x;
        }
        v
    }

    /// The bits of a 32-bit constant.
    pub(in crate::emit) fn const_bits(&self, v: V) -> Option<u32> {
        let V::Const(i) = self.uncast(v) else { return None };
        match self.consts[i as usize].1 {
            Const::Float(x) => Some(x),
            Const::Int(x) => Some(x as u32),
            _ => None,
        }
    }

    /// `v` as `(op x, constant)`, for the commutative integer operation `op`.
    fn masked(&self, v: V, op: Bin) -> Option<(V, u32)> {
        match self.inst_op(self.uncast(v))? {
            &Op::Bin(o, a, b) if o == op => match (self.const_bits(a), self.const_bits(b)) {
                (_, Some(k)) => Some((a, k)),
                (Some(k), _) => Some((b, k)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The `dx.op` of `v`: function, opcode, operands.
    fn dx_op(&self, v: V) -> Option<(&str, i64, &[V])> {
        let Op::Call(f, args) = self.inst_op(self.uncast(v))? else { return None };
        Some((self.funcs[*f as usize].name.strip_prefix("dx.op.")?, self.int_value(*args.first()?)?, &args[1..]))
    }

    /// `v` without the operations that change only its sign.
    fn unsigned(&self, mut v: V) -> V {
        loop {
            v = self.uncast(v);
            v = match self.inst_op(v) {
                Some(&Op::Bin(Bin::Sub, z, x)) if self.is_float(v) && self.const_bits(z) == Some(0x8000_0000) => x,
                _ => match (self.masked(v, Bin::And), self.masked(v, Bin::Xor), self.dx_op(v)) {
                    (Some((x, 0x7FFF_FFFF)), ..) | (_, Some((x, 0x8000_0000)), _) => x,
                    (_, _, Some(("unary.f32", 6, &[x]))) => x,
                    _ => return v,
                },
            };
        }
    }

    fn is_float(&self, v: V) -> bool {
        self.types[self.type_of(v).0 as usize] == TypeDef::Float
    }

    /// `(a, b, a * b)` where `v` is `Lower::legacy_mul`'s `a == 0 || b == 0 ? +0 : a * b`.
    fn legacy_product(&self, v: V) -> Option<(V, V, V)> {
        let &Op::Select(z, zero, m) = self.inst_op(v)? else { return None };
        let &Op::Bin(Bin::Or, az, bz) = self.inst_op(z)? else { return None };
        let &Op::Bin(Bin::Mul, a, b) = self.inst_op(m)? else { return None };
        let tests = |t: V, x: V| matches!(self.inst_op(t), Some(&Op::Cmp(pred::OEQ, y, k)) if y == x && self.const_bits(k) == Some(0));
        (self.is_float(m) && self.const_bits(zero) == Some(0) && tests(az, a) && tests(bz, b)).then_some((a, b, m))
    }

    /// `(maximum, a, b)` where `v` is `Lower::max_min_flushed`'s: the host's, but of two zeros a
    /// zero of the console's sign.
    fn console_extreme(&self, v: V) -> Option<(bool, V, V)> {
        let &Op::Select(zeros, sign, r) = self.inst_op(self.uncast(v))? else { return None };
        let ("binary.f32", code @ (35 | 36), &[a, b]) = self.dx_op(r)? else { return None };
        let &Op::Cmp(pred::EQ, either, k) = self.inst_op(zeros)? else { return None };
        let (either, 0x7FFF_FFFF) = self.masked(either, Bin::And)? else { return None };
        let both = |x: V, ops: &[Bin]| {
            matches!(self.inst_op(self.uncast(x)), Some(&Op::Bin(o, p, q))
                if ops.contains(&o) && self.uncast(p) == self.uncast(a) && self.uncast(q) == self.uncast(b))
        };
        (self.const_bits(k) == Some(0) && both(either, &[Bin::Or]) && both(sign, &[Bin::And, Bin::Or]))
            .then_some((code == 35, a, b))
    }

    /// What each instruction's value can be as a float (an integer's bits as one). Operands come
    /// before their users but for a loop's phis, whose later ones can be anything.
    fn float_ranges(&self) -> Vec<Range> {
        let mut known = Vec::with_capacity(self.insts.len());
        for i in 0..self.insts.len() as u32 {
            known.push(self.float_range(i, &known));
        }
        known
    }

    fn range_of(&self, v: V, known: &[Range]) -> Range {
        match (self.const_bits(v), v) {
            (Some(k), _) => {
                let x = f32::from_bits(k);
                let x = if x.is_subnormal() { 0.0 } else { f64::from(x) };
                if x.is_nan() { ANY } else { Range { lo: x, hi: x, nan: false } }
            }
            (None, V::Inst(i)) => known.get(i as usize).copied().unwrap_or(ANY),
            _ => ANY,
        }
    }

    fn float_range(&self, i: u32, known: &[Range]) -> Range {
        let v = V::Inst(i);
        let of = |x: V| self.range_of(x, known);
        let zero = Range { lo: 0.0, hi: 0.0, nan: false };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => of(*x),
            Op::Cast(Cast::UiToFp, _) => range(0.0, 2f64.powi(64), false),
            Op::Cast(Cast::SiToFp, _) => range(-(2f64.powi(63)), 2f64.powi(63), false),
            &Op::Bin(op, a, b) if self.is_float(v) => match op {
                Bin::Add => of(a).add(of(b)),
                Bin::Sub => of(a).add(of(b).neg()),
                Bin::Mul => of(a).mul(of(b), true),
                // A quotient by what is never near zero.
                Bin::SDiv if of(b).nonzero() && of(b).finite() => {
                    let d = of(b);
                    of(a).mul(range(1.0 / d.hi, 1.0 / d.lo, false), true)
                }
                _ => ANY,
            },
            // Sign operations on the bits.
            Op::Bin(Bin::And, ..) => match self.masked(v, Bin::And) {
                Some((_, 0x8000_0000)) => zero,
                Some((x, 0x7FFF_FFFF)) => of(x).abs(),
                _ => ANY,
            },
            Op::Bin(Bin::Xor, ..) => match self.masked(v, Bin::Xor) {
                Some((x, 0x8000_0000)) => of(x).neg(),
                _ => ANY,
            },
            &Op::Select(cond, t, f) => {
                if let Some((a, b, _)) = self.legacy_product(v) {
                    return of(a).mul(of(b), false).or(zero);
                }
                if let Some((max, a, b)) = self.console_extreme(v) {
                    return of(a).extreme(of(b), max);
                }
                // `Lower::med3`: with a NaN, the least of the others.
                if let Some(&Op::Bin(Bin::Or, ab, c)) = self.inst_op(cond)
                    && let (Some(&Op::Cmp(pred::UNO, a, b)), Some(&Op::Cmp(pred::UNO, c, c2))) = (self.inst_op(ab), self.inst_op(c))
                    && c == c2
                    && let Some((false, ab, c3)) = self.console_extreme(t)
                    && c3 == c
                    && self.console_extreme(ab) == Some((false, a, b))
                {
                    let all = [of(a), of(b), of(c)];
                    let mut others = all.iter().filter(|r| !r.nan);
                    if let (Some(&p), Some(&q)) = (others.next(), others.next()) {
                        return Range { nan: false, ..p.extreme(q, false) }.or(of(f));
                    }
                }
                of(t).or(of(f))
            }
            Op::Phi(incoming) if !incoming.is_empty() => {
                incoming.iter().map(|x| of(x.0)).reduce(Range::or).unwrap()
            }
            Op::Call(..) => match self.dx_op(v) {
                Some(("unary.f32", code, &[x])) => {
                    let x = of(x);
                    match code {
                        6 => x.abs(),
                        // Saturated: 0 of a NaN.
                        7 => {
                            let r = Range { lo: x.lo.clamp(0.0, 1.0), hi: x.hi.clamp(0.0, 1.0), nan: false };
                            if x.nan { r.or(zero) } else { r }
                        }
                        // Cosine, sine and fraction of a number.
                        12 | 13 => range(-1.001, 1.001, !x.finite()),
                        22 => range(0.0, 1.0, !x.finite()),
                        // Square root and its reciprocal.
                        24 if x.lo >= 0.0 => range(0.0, x.hi.sqrt() * 1.001, x.nan),
                        25 if x.lo >= MIN_NORMAL => range(0.0, 1.001 / x.lo.sqrt(), x.nan),
                        // To an integer.
                        26..=29 => range(x.lo - 1.0, x.hi + 1.0, x.nan),
                        _ => ANY,
                    }
                }
                Some(("binary.f32", code @ (35 | 36), &[a, b])) => of(a).extreme(of(b), code == 35),
                Some(("tertiary.f32", 46, &[a, b, c])) => of(a).mul(of(b), true).add(of(c)),
                _ => ANY,
            },
            _ => ANY,
        }
    }

    /// [`Self::float_range`] for the loose form: only a quotient, an inverse root or a logarithm of
    /// what may be zero is no finite value, and what is worked out of one.
    fn loose_range(&self, i: u32, known: &[Range]) -> Range {
        let v = V::Inst(i);
        let of = |x: V| match x {
            V::Inst(j) => known.get(j as usize).copied().unwrap_or(ANY),
            _ if self.const_bits(x).is_some() => self.range_of(x, known),
            _ => FINITE,
        };
        let made = |r: Range, of_these: &[V]| {
            if of_these.iter().all(|&x| of(x).finite()) {
                Range { lo: r.lo.max(-MAX), hi: r.hi.min(MAX), nan: false }
            } else {
                r
            }
        };
        let times = |a: V, b: V, zero_inf_nan: bool| {
            let square = self.uncast(a) == self.uncast(b);
            let of = |x| if square { of(x).abs() } else { of(x) };
            of(a).mul(of(b), zero_inf_nan)
        };
        let exact = self.float_range(i, known);
        match &self.insts[i as usize].op {
            // A loop's later values are not known in the first pass.
            Op::Phi(incoming) => incoming
                .iter()
                .filter(|x| !matches!(x.0, V::Inst(j) if j as usize >= known.len()))
                .map(|x| of(x.0))
                .reduce(Range::or)
                .unwrap_or(FINITE),
            Op::Cast(Cast::Bitcast, x) => of(*x),
            &Op::Bin(op, a, b) if self.is_float(v) => match op {
                Bin::Mul => made(times(a, b, true), &[a, b]),
                Bin::SDiv if !(of(b).finite() && of(b).nonzero()) => ANY,
                _ => made(exact, &[a, b]),
            },
            // The sign operations; any other integer is as good as one from memory.
            Op::Bin(..) if exact.finite() || self.unsigned(v) != v => exact,
            &Op::Select(_, t, f) => match self.legacy_product(v) {
                Some((a, b, _)) => made(times(a, b, false).or(ZERO), &[a, b]),
                None => made(exact, &[t, f]),
            },
            Op::Call(..) => match self.dx_op(v) {
                Some(("unary.f32", code, &[x])) => match (code, of(x)) {
                    // A power: the exponential of a logarithm that may be -infinity.
                    (21, r) if !r.nan && r.hi.is_finite() => Range { lo: 0.0, hi: r.hi.exp2().min(MAX), nan: false },
                    (23, r) if r.finite() && r.lo >= 0.0 => {
                        Range { lo: if r.nonzero() { -127.0 } else { f64::NEG_INFINITY }, hi: 129.0, nan: false }
                    }
                    (21 | 23..=25, _) => exact,
                    _ => made(exact, &[x]),
                },
                Some(("binary.f32", 35 | 36, &[a, b])) => made(exact, &[a, b]),
                Some(("tertiary.f32", 46, &[a, b, c])) => made(times(a, b, true).add(of(c)), &[a, b, c]),
                _ => FINITE,
            },
            _ => FINITE,
        }
    }

    /// [`Self::loose_range`] of each instruction, over again until no loop brings a phi more.
    fn loose_ranges(&self) -> Vec<Range> {
        let mut known = Vec::with_capacity(self.insts.len());
        for i in 0..self.insts.len() as u32 {
            known.push(self.loose_range(i, &known));
        }
        loop {
            let mut more = false;
            for i in 0..known.len() {
                let r = self.loose_range(i as u32, &known);
                if !matches!(self.insts[i].op, Op::Phi(_)) {
                    known[i] = r;
                } else if !known[i].holds(r) {
                    known[i] = if r.finite() { FINITE } else { ANY };
                    more = true;
                }
            }
            if !more {
                return known;
            }
        }
    }

    /// Rewrites every legacy product the notes above cover. How many became a multiply-add, a
    /// multiply-add and a select, and stayed.
    pub(crate) fn shorten_legacy_mul(&mut self, loose: bool) -> [u32; 3] {
        let known = if loose { self.loose_ranges() } else { self.float_ranges() };
        let mut done = [0; 3];
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            for i in body {
                if let Some((x, y, product)) = self.legacy_product(V::Inst(i)) {
                    let (rx, ry) = (self.range_of(x, &known), self.range_of(y, &known));
                    let safe = |p: Range, q: Range| p.finite() && (p.nonzero() || q.finite());
                    let alone = safe(rx, ry) || safe(ry, rx) || self.unsigned(x) == self.unsigned(y);
                    let denormal = |v| self.const_bits(v).is_some_and(|k| f32::from_bits(k).is_subnormal());
                    if (loose || !denormal(x) && !denormal(y)) && (alone || rx.finite() || ry.finite()) {
                        let zero = self.f32(0);
                        let m = if loose {
                            product
                        } else {
                            let (i32t, f32t) = (self.int(32), self.float());
                            let ty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
                            self.ptr(ty);
                            let f = self.function("dx.op.tertiary.f32", ty, Some(Attr::ReadNone), false);
                            let code = self.i32(46);
                            self.call(b, f, vec![code, x, y, zero])
                        };
                        self.insts[i as usize].op = if alone {
                            Op::Cast(Cast::Bitcast, m)
                        } else {
                            let z = self.cmp(b, pred::OEQ, if rx.finite() { x } else { y }, zero);
                            Op::Select(z, zero, m)
                        };
                        done[usize::from(!alone)] += 1;
                    } else {
                        done[2] += 1;
                    }
                }
                self.blocks[b].body.push(i);
            }
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_hold_every_result_and_widen_at_the_ends() {
        let r = |lo, hi| Range { lo, hi, nan: false };
        let big = f64::from(f32::MAX);
        assert!(r(-1.0, 2.0).add(r(3.0, 4.0)).finite());
        // A sum or product that can overflow is not finite; one that can underflow is not nonzero.
        assert!(!r(0.0, big).add(r(0.0, big)).finite());
        assert!(!r(1.0, 1e30).mul(r(1.0, 1e30), true).finite());
        assert!(!r(1e-30, 1.0).mul(r(1e-30, 1.0), true).nonzero());
        assert!(r(2.0, 3.0).mul(r(-5.0, -4.0), true).nonzero());
        // Infinities of both signs, and a zero times an infinity.
        assert!(r(0.0, f64::INFINITY).add(r(f64::NEG_INFINITY, 0.0)).nan);
        assert!(r(0.0, 1.0).mul(r(1.0, f64::INFINITY), true).nan);
        assert!(!r(0.0, 1.0).mul(r(1.0, f64::INFINITY), false).nan);
        // A maximum with a NaN is the other operand, whatever that is.
        let m = ANY.extreme(r(0.5, 1.0), true);
        assert!(!m.nan && m.nonzero() && m.hi == f64::INFINITY);
        assert_eq!(Range { nan: true, ..r(5.0, 6.0) }.extreme(r(0.0, 1.0), true), r(0.0, 6.0));
        assert_eq!(r(-3.0, 2.0).abs(), r(0.0, 3.0));
    }

    /// `Lower::legacy_mul` of two factors made of two inputs `p` and `q`, in a loop: how many the
    /// loose form writes as the plain product, as that with one test, and leaves.
    #[test]
    fn a_loose_product_keeps_a_test_beside_an_infinity_the_program_makes() {
        fn unary(m: &mut Module, b: usize, code: u32, x: V) -> V {
            let (i32t, f32t) = (m.int(32), m.float());
            let ty = m.func_ty(f32t, vec![i32t, f32t]);
            let f = m.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
            let code = m.i32(code);
            m.call(b, f, vec![code, x])
        }
        fn inverse(m: &mut Module, b: usize, x: V) -> V {
            let one = m.f32(1f32.to_bits());
            m.bin(b, Bin::SDiv, one, x)
        }
        const ABS: u32 = 6;
        const EXP: u32 = 21;
        const LOG: u32 = 23;
        const RSQ: u32 = 25;
        type Make = fn(&mut Module, usize, V, V) -> (V, V);
        // `carried`: the first factor is instead `p` plus the sum of it over the loop's passes.
        let count = |carried: bool, make: Make| {
            let mut m = Module::default();
            let (i32t, f32t) = (m.int(32), m.float());
            let (entry, body) = (m.new_block(), m.new_block());
            let ty = m.func_ty(f32t, vec![i32t]);
            let load = m.function("dx.op.loadInput.f32", ty, Some(Attr::ReadNone), false);
            let code = m.i32(4);
            let (p, q) = (m.call(entry, load, vec![code]), m.call(entry, load, vec![code]));
            m.terminate(entry, Term::Br(body));
            let sum = m.phi(body, f32t);
            let (mut x, y) = make(&mut m, body, p, q);
            let next = m.bin(body, Bin::Add, sum, x);
            m.set_phi(sum, vec![(p, entry), (next, body)]);
            if carried {
                x = sum;
            }
            let zero = m.f32(0);
            let (xz, yz) = (m.cmp(body, pred::OEQ, x, zero), m.cmp(body, pred::OEQ, y, zero));
            let either = m.bin(body, Bin::Or, xz, yz);
            let product = m.bin(body, Bin::Mul, x, y);
            m.select(body, either, zero, product);
            m.terminate(body, Term::Br(body));
            m.shorten_legacy_mul(true)
        };
        assert_eq!(count(false, |_, _, p, q| (p, q)), [1, 0, 0], "inputs are taken for finite");
        assert_eq!(count(true, |_, _, p, q| (p, q)), [1, 0, 0], "and so are their sums");
        assert_eq!(count(false, |m, b, p, q| (unary(m, b, RSQ, p), q)), [0, 1, 0]);
        assert_eq!(count(true, |m, b, p, q| (unary(m, b, RSQ, p), q)), [0, 1, 0], "through the loop");
        assert_eq!(count(false, |m, b, p, q| (unary(m, b, RSQ, p), unary(m, b, RSQ, q))), [0, 0, 1]);
        assert_eq!(count(false, |m, b, p, q| (unary(m, b, LOG, p), q)), [0, 1, 0]);
        assert_eq!(count(false, |m, b, p, q| (inverse(m, b, p), q)), [0, 1, 0]);
        // A power, `exp2(2 * log2(|p|))`, is finite again.
        let power: Make = |m, b, p, q| {
            let size = unary(m, b, ABS, p);
            let (l, two) = (unary(m, b, LOG, size), m.f32(2f32.to_bits()));
            let l = m.bin(b, Bin::Mul, l, two);
            (unary(m, b, EXP, l), q)
        };
        assert_eq!(count(false, power), [1, 0, 0]);
    }
}

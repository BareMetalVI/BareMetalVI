//! What a lane on its own branches would miss of its console wave, or do without it (#745).
//!
//! Where a branch tests a lane mask, the console's wave goes one way with all its lanes: that of the
//! lanes whose bit is set. With real branches ([`super::walk`]) a lane whose bit is clear goes the
//! other way by itself. That is the same to it, up to where the two ways meet and after, only if
//!
//! - nothing runs for it on either way: on its wave's it would miss that, on its own the console
//!   never did it;
//! - no later test asks for a bit of its own that sends the wave where the lanes left there do not go;
//! - every mask something reads later holds the same bit for it by both ways.
//!
//! [`Lower::harmless`] follows the lane's bit of each mask along both.

use super::walk::{meet, next, step, unread_after, wave_wide};
use super::*;
use crate::ir::VCC;

/// What a branch asks of the whole wave.
pub(super) struct Asks {
    /// What the lanes meet that have the bit it looks for, where that is known.
    pub(super) bit: Option<(Bool, bool)>,
    /// EXEC there.
    pub(super) exec: Option<Bool>,
    /// What those meet that come there and have not.
    pub(super) round: [(Bool, bool); 2],
    /// The block the wave goes to if some lane has the bit, and the other.
    pub(super) wave: usize,
    pub(super) own: usize,
}

/// What the branch at the end of block `b` asks of the whole wave.
pub(super) fn asks(p: &Program, st: &Structured, b: usize) -> Option<Asks> {
    let insts = &p.blocks[b].insts;
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return None;
    };
    let last = insts.last().filter(|_| taken != not_taken)?;
    let when = match st.exits[b] {
        LaneExit::Branch { when, .. } => when,
        LaneExit::Jump(t) if t == taken => Bool::TRUE,
        _ => Bool::FALSE,
    };
    let mask = |v: Value| st.masks.get(&v).or_else(|| st.other.get(&v)).copied();
    let exec = Reg::S(EXEC);
    let written = insts.iter().rev().find_map(|i| i.write(exec));
    let exec = written.or_else(|| insts.iter().find_map(|i| i.read(exec)));
    let exec = exec.and_then(mask);
    let vcc = || last.read(Reg::S(VCC)).and_then(mask).map(|m| (m, true));
    // The lanes that have the bit, and whether they send the wave to `taken`.
    let (bit, some) = match last.name() {
        "s_cbranch_execz" => (exec.map(|m| (m, true)), false),
        "s_cbranch_execnz" => (exec.map(|m| (m, true)), true),
        "s_cbranch_vccz" => (vcc(), false),
        "s_cbranch_vccnz" => (vcc(), true),
        name => {
            // (an `s_cmp_eq` of masks: the lanes that differ)
            let scc = last.read(Reg::Scc);
            let mut all = p.blocks.iter().flat_map(|q| &q.insts);
            let test = all.find(|i| scc.is_some() && i.write(Reg::Scc) == scc);
            let alike = test.is_some_and(|i| {
                i.name().starts_with("s_cmp_eq") || i.name().starts_with("s_cmpk_eq")
            });
            let some = (name == "s_cbranch_scc1") != alike;
            (Some((when, some)), some)
        }
    };
    let (wave, own) = if some {
        (taken, not_taken)
    } else {
        (not_taken, taken)
    };
    Some(Asks {
        bit,
        exec,
        round: [(st.reach[b], true), (when, !some)],
        wave,
        own,
    })
}

/// What is known of the lane's bit in a mask.
#[derive(Clone, Copy, PartialEq)]
enum Bit {
    Clear,
    /// As it was where the lane and its wave part.
    Old(Bool),
    Unknown,
}

/// The bits of the masks the ways make, each for all passes. [`Ways::own`] has those from before.
type Bits = Map<Value, Bit>;

/// What the scalar instruction `f` makes of two bits.
fn made(f: &str, a: Bit, b: Bit) -> Bit {
    let without = |a: Bit, b: Bit| match (a, b) {
        (Bit::Clear, _) => Bit::Clear,
        (_, Bit::Clear) => a,
        _ if a == b && a != Bit::Unknown => Bit::Clear,
        _ => Bit::Unknown,
    };
    match f {
        "and" if a == Bit::Clear || b == Bit::Clear => Bit::Clear,
        "and" | "or" if a == b => a,
        "or" | "xor" if a == Bit::Clear => b,
        "or" | "xor" | "andn2" => without(a, b),
        "andn1" => without(b, a),
        _ => Bit::Unknown,
    }
}

fn is_exec(r: Reg) -> bool {
    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

/// Whether `inst` reads or writes one lane of a register, whatever EXEC is.
fn of_one_lane(inst: &Inst) -> bool {
    matches!(inst.name(), "v_readlane_b32" | "v_writelane_b32")
}

/// The ways of a lane and its wave from the end of a block to where they meet.
struct Ways<'w, 'a> {
    lower: &'w Lower<'a>,
    /// What the lane meets at the end of that block.
    facts: &'w [(Bool, bool)],
    /// The blocks they go out to there, the blocks on them, and the one where they meet.
    out: [usize; 2],
    inside: Vec<bool>,
    after: usize,
    /// Those the lane has passed when it comes there, in the same pass of a loop round them; for each, once
    /// asked, the blocks the ways come to without it: there its values are still those from before.
    passed: Vec<bool>,
    still: std::cell::RefCell<Map<usize, Vec<bool>>>,
    /// The answers of [`Ways::own`].
    owned: std::cell::RefCell<Bits>,
}

impl Ways<'_, '_> {
    /// The lane's bit of the scalar value `v` as a mask, either dword of it.
    fn mask(&self, v: Value) -> Option<Bool> {
        let st = self.lower.x.st;
        let low = st.highs.get(&v).unwrap_or(&v);
        st.masks.get(low).or_else(|| st.other.get(low)).copied()
    }

    /// The bit of `v` where the lane parts.
    fn own(&self, v: Value) -> Bit {
        let set = |m| meet(self.lower.x.st, &[self.facts, &[(m, true)]].concat());
        let own = |m| if set(m) { Bit::Old(m) } else { Bit::Clear };
        let mut owned = self.owned.borrow_mut();
        *owned
            .entry(v)
            .or_insert_with(|| self.mask(v).map_or(Bit::Unknown, own))
    }

    /// The block of these that makes `v`.
    fn made_in(&self, v: Value) -> Option<usize> {
        let phi = self.lower.phi_at.get(&v).map(|f| f.0);
        let block = phi.or_else(|| self.lower.def_block.get(&v).copied());
        block.filter(|&b| self.inside[b])
    }

    /// Whether a way comes to block `at` without block `made`, which it passed before.
    fn still(&self, made: usize, at: usize) -> bool {
        let mut still = self.still.borrow_mut();
        let blocks = still.entry(made).or_insert_with(|| {
            let mut seen = vec![false; self.inside.len() + 1];
            let mut work = self.out.to_vec();
            while let Some(q) = next(&mut work) {
                if q != made && !std::mem::replace(&mut seen[q], true) && q != self.after {
                    work.extend(self.lower.x.p.blocks[q].exit.successors());
                }
            }
            seen
        });
        blocks[at]
    }

    /// The bit of `v` in block `at`.
    fn bit(&self, bits: &Bits, v: Option<Value>, at: usize) -> Bit {
        let Some(v) = v else { return Bit::Unknown };
        let new = bits.get(&v).copied();
        let old = match self.made_in(v) {
            Some(made) => self.passed[made] && self.still(made, at),
            None => new.is_none(),
        };
        let old = old.then(|| self.own(v));
        if new.is_some() && old.is_some() && new != old {
            return Bit::Unknown;
        }
        new.or(old).unwrap_or(Bit::Unknown)
    }

    /// Joins `bit` to what other passes and ways made of `v`. Whether that changed it.
    fn join(bits: &mut Bits, v: Value, bit: Bit) -> bool {
        let known = bits.get(&v).copied();
        let bit = if known.is_some_and(|k| k != bit) {
            Bit::Unknown
        } else {
            bit
        };
        bits.insert(v, bit) != Some(bit)
    }

    /// What `inst` of block `at` makes of them: SCC has the bit of the mask it tests. Whether that
    /// changed any.
    fn run(&self, bits: &mut Bits, inst: &Inst, at: usize) -> bool {
        let name = inst.name();
        let read = |r: u8| self.bit(bits, inst.read(Reg::S(r)), at);
        let mut new: Vec<(Option<Value>, Bit)> = Vec::new();
        if let Fields::Sop { dst, src, .. } = &inst.fields {
            let arg = |k: usize, half: u8| match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => read(code + half),
                Some(Operand::Const(128)) => Bit::Clear,
                Some(Operand::Const(193)) => Bit::Old(Bool::TRUE),
                _ => Bit::Unknown,
            };
            let op = name.strip_prefix("s_").unwrap_or(name);
            if let Some(op) = op.strip_suffix("_b64") {
                for half in 0..2 {
                    let (a, b, exec) = (arg(0, half), arg(1, half), read(EXEC + half));
                    let (result, exec) = match op.split_once('_') {
                        Some((f, "saveexec")) => (exec, made(f, a, exec)),
                        Some((f, "wrexec")) => (made(f, a, exec), made(f, a, exec)),
                        _ if op == "mov" || op == "cselect" && a == b => (a, a),
                        _ => (made(op, a, b), made(op, a, b)),
                    };
                    if let Some(&Operand::Scalar { code, .. }) = dst.as_ref() {
                        new.push((inst.write(Reg::S(code + half)), result));
                    }
                    new.push((inst.write(Reg::S(EXEC + half)), exec));
                    new.push((inst.write(Reg::Scc), exec));
                }
            } else if op.ends_with("_u64") {
                let differ = made("xor", arg(0, 0), arg(1, 0));
                new.push((inst.write(Reg::Scc), differ));
            }
        } else {
            let off = read(EXEC) == Bit::Clear;
            for w in &inst.writes {
                let spilled = self.lower.x.st.restored.get(&w.1);
                if spilled.is_some() {
                    new.push((Some(w.1), self.bit(bits, spilled.copied(), at)));
                } else if name.starts_with("v_cmp") && off {
                    new.push((Some(w.1), Bit::Clear));
                }
            }
        }
        let mut changed = false;
        for w in inst.writes.iter().filter(|w| !matches!(w.0, Reg::V(_))) {
            let bit = new.iter().find(|n| n.0 == Some(w.1));
            changed |= Self::join(bits, w.1, bit.map_or(Bit::Unknown, |n| n.1));
        }
        changed
    }

    /// What the joins where block `to` begins make of them, come from the end of block `from`, where the
    /// lanes part (`first`) or in a pass after that. Whether that changed any.
    fn enter(&self, bits: &mut Bits, from: usize, to: usize, first: bool) -> bool {
        let block = &self.lower.x.p.blocks[to];
        let edge = block.preds.iter().position(|&q| q == from);
        let mut changed = false;
        for f in block.phis.iter().filter(|f| !matches!(f.reg, Reg::V(_))) {
            let brought = edge.map(|k| f.args[k]);
            let brought = match brought {
                Some(v) if first => self.own(v),
                _ => self.bit(bits, brought, from),
            };
            changed |= Self::join(bits, f.value, brought);
        }
        changed
    }

    /// The lane's bit in what `branch` asks of the whole wave. (One on EXEC only lets the wave go round
    /// what nobody runs.)
    fn asked(&self, bits: &Bits, branch: &Inst, at: usize) -> Bit {
        let scc = branch.read(Reg::Scc);
        let test = scc.and_then(|v| self.lower.def_inst(v));
        let of_a_mask = |i: &Inst| {
            let mut reads = i.reads.iter();
            reads.any(|r| is_exec(r.0) || self.mask(r.1).is_some())
        };
        match branch.name() {
            "s_cbranch_vccz" | "s_cbranch_vccnz" => self.bit(bits, branch.read(Reg::S(VCC)), at),
            _ if scc.is_some() && test.is_none_or(of_a_mask) => self.bit(bits, scc, at),
            _ => Bit::Clear,
        }
    }
}

impl Lower<'_> {
    /// Whether lanes that come to the end of block `b` cannot go each its own way there. One lane that
    /// has the bit a branch asks for sends its whole wave, off or on. One that has not may go its own way
    /// only where that makes no difference ([`Self::harmless`]) and does not keep it in a loop its wave
    /// leaves. Else, at a test of VCC or SCC, the lanes that are on answer alike, and it makes none to
    /// those that are off.
    pub(super) fn goes_apart(&self, b: usize) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        let Some(asks) = asks(p, st, b) else {
            return false;
        };
        let [here, round] = asks.round;
        if st.bools.support(round.0).into_iter().all(wave_wide) {
            return false;
        }
        let after = postdominators(&successors(p))[b];
        let mut loops = wide_loops::natural_loops(p, &self.rpo).into_values();
        if loops.any(|l| l.contains(&b) && l.contains(&asks.own) && !l.contains(&after)) {
            return true;
        }
        if self.harmless(b, &asks, &asks.round) {
            return false;
        }
        let name = p.blocks[b].insts.last().map_or("", |i| i.name());
        let (Some(exec), Some(bit)) = (asks.exec, asks.bit) else {
            return true;
        };
        if name.starts_with("s_cbranch_exec") {
            return true;
        }
        let same = self.alike_atoms(round.0, b, &[here, (exec, true)], 0);
        let alike = |a: Atom| wave_wide(a) || same.contains(&a);
        let without = [here, (exec, true), round];
        st.bools
            .share_uniform(&[here, (exec, true), bit], &without, &alike)
            || st
                .bools
                .share_uniform(&[(exec, false), bit], &without, &wave_wide)
            || !self.harmless(b, &asks, &[here, round, (exec, false)])
    }

    /// Whether it makes no difference that a lane meeting `facts` at the end of block `b` goes its own way
    /// at the branch there (`asks`) and its wave the other, to the lane nor to the wave.
    pub(super) fn harmless(&self, b: usize, asks: &Asks, facts: &[(Bool, bool)]) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        if !meet(st, facts) {
            return true;
        }
        let n = p.blocks.len();
        let after = postdominators(&successors(p))[b];
        let mut inside = vec![false; n];
        let out = [asks.own, asks.wave];
        let mut work = out.to_vec();
        while let Some(q) = next(&mut work) {
            if q != after && !std::mem::replace(&mut inside[q], true) {
                work.extend(p.blocks[q].exit.successors());
            }
        }
        let passed = |q| inside[b] && inside[q] && self.dominates(q, b);
        let ways = Ways {
            lower: self,
            facts,
            passed: (0..n).map(passed).collect(),
            still: Default::default(),
            owned: Default::default(),
            out,
            inside,
            after,
        };
        let mut order: Vec<usize> = (0..n).filter(|&q| ways.inside[q]).collect();
        order.sort_unstable_by_key(|&q| self.rpo[q]);
        let mut bits = Bits::default();
        let mut come = vec![false; n + 1];
        for to in out {
            come[to] = true;
            ways.enter(&mut bits, b, to, true);
        }
        // (a round over the blocks come to so far, until one changes nothing)
        let mut changed = true;
        while changed {
            changed = false;
            for &q in &order {
                let block = &p.blocks[q];
                if !come[q] {
                    continue;
                }
                if !step(block.insts.len()) {
                    return false;
                }
                for inst in &block.insts {
                    changed |= ways.run(&mut bits, inst, q);
                }
                for to in block.exit.successors() {
                    changed |= !std::mem::replace(&mut come[to], true);
                    changed |= ways.enter(&mut bits, q, to, false);
                }
            }
        }
        let mut left = Set::default();
        for &q in &order {
            for inst in &p.blocks[q].insts {
                let exec = inst.read(Reg::S(EXEC));
                if exec.is_some() && ways.bit(&bits, exec, q) != Bit::Clear && !of_one_lane(inst) {
                    match inst.fields {
                        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => {}
                        Fields::Valu(_) if inst.name() != "v_readfirstlane_b32" => {
                            let vgpr = |w: &(Reg, Value)| match w.0 {
                                Reg::V(v) => Some(v),
                                _ => None,
                            };
                            left.extend(inst.writes.iter().filter_map(vgpr));
                        }
                        _ => return false,
                    }
                }
            }
            // (where the lanes left there all go its way anyway, or are off, its bit does nothing)
            let sent = p.blocks[q].insts.last().map(|i| ways.asked(&bits, i, q));
            if sent.is_some_and(|bit| bit != Bit::Clear)
                && let Some(later) = self::asks(p, st, q)
            {
                let on = later.exec.map(|m| (m, true));
                let round: Vec<_> = later.round.into_iter().chain(on).collect();
                if meet(st, &round) {
                    return false;
                }
            }
        }
        if after >= n {
            return left.is_empty();
        }
        if !left.is_empty() && !unread_after(p, st, after, &left) {
            return false;
        }
        // The masks that come out: joined there, or those of a loop's last pass.
        let joins = p.blocks[after].phis.iter().map(|f| (f.reg, f.value));
        let outside = (0..n).filter(|&q| ways.inside[b] && !ways.inside[q]);
        let reads = outside
            .flat_map(|q| &p.blocks[q].insts)
            .filter(|i| !of_one_lane(i))
            .flat_map(|i| i.reads.iter().copied())
            .filter(|r| ways.made_in(r.1).is_some());
        joins
            .chain(reads)
            .filter(|r| !matches!(r.0, Reg::V(_)))
            .all(|(reg, v)| {
                let mask = is_exec(reg) || ways.mask(v).is_some();
                !mask || ways.bit(&bits, Some(v), after) != Bit::Unknown || !self.mask_read(v)
            })
    }

    /// Whether an instruction reads the mask `v`, through joins some lane comes to. EXEC goes into every
    /// access of one lane, which does nothing with it.
    fn mask_read(&self, v: Value) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        let mut seen = Set::default();
        let mut work = vec![v];
        while let Some(v) = next(&mut work) {
            if !seen.insert(v) {
                continue;
            }
            let Some(users) = self.users().get(&v) else {
                continue;
            };
            let read = |&(b, i): &Site| {
                let inst = &p.blocks[b].insts[i];
                !of_one_lane(inst) || inst.reads.iter().any(|r| r.1 == v && !is_exec(r.0))
            };
            if users.1.iter().any(read) {
                return true;
            }
            work.extend(users.0.iter().copied().filter(|f| {
                let (b, i) = self.phi_at[f];
                let block = &p.blocks[b];
                let mut ways = block.preds.iter().zip(&block.phis[i].args);
                ways.any(|(&q, &a)| {
                    let taken = match st.exits[q] {
                        LaneExit::Branch {
                            when,
                            taken,
                            not_taken,
                        } if taken != not_taken => (when, b == taken),
                        _ => (Bool::TRUE, true),
                    };
                    a == v && meet(st, &[(st.reach[q], true), taken])
                })
            }));
        }
        // (a search out of steps ends here, and the program with it)
        false
    }
}

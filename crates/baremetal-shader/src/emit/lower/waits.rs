//! Whether a loop of a program with atomics on LDS can be one console wave waiting for another.
//!
//! In the communicating schedule and in lockstep's paired form alike each lane does its own LDS
//! atomic, once, in its wave's order. What differs is a wave that waits for another one through an
//! atomic: for a lock, its ticket, a count every wave adds to. The schedule takes the waves of a
//! group round a loop in step, a group barrier on every turn, so the awaited wave gets on with its
//! work. In the paired form the waiting wave spins, and SIMD groups that spin on each other are
//! not sound on Apple GPUs (#438). So `emit::paired_first` takes such a program only where every
//! loop its atomics share a barrier phase with ends by itself ([`no_wave_waits`]). One that a lane
//! leaves early, once it has a lock or sees a flag, is not taken even if its turns are counted. One
//! that a lane goes round to the last turn in any case is, whatever it looks at.

use super::*;

/// Whether `i` is an atomic on LDS that [`Lower::ds`] makes one host atomic of, for its own lane.
/// Not `ds_append`, `ds_consume`, GWS and ordered count, which are the whole wave's.
pub(super) fn lds_atomic(i: &Inst) -> bool {
    let kind = i.name().replace("_rtn", "");
    matches!(i.fields, Fields::Ds { gds: false, .. })
        && matches!(
            kind.as_str(),
            "ds_add_u32"
                | "ds_sub_u32"
                | "ds_and_b32"
                | "ds_or_b32"
                | "ds_xor_b32"
                | "ds_min_i32"
                | "ds_max_i32"
                | "ds_min_u32"
                | "ds_max_u32"
                | "ds_wrxchg_b32"
                | "ds_cmpst_b32"
        )
}

/// Whether every atomic of `p` is an [`lds_atomic`], and in the barrier phases they run in a lane
/// goes round a loop only
/// * on an edge that counts it out of the loop ([`Lanes::counted`]), or
/// * after its own `ds_cmpst` failed on a word it read in that turn ([`Lanes::swap_failed`]):
///   another lane's store came in between, and all other loops being counted, those run out.
///
/// Loops of other phases are not looked at, not even one that waits for a plain `ds_write` of
/// another wave: no atomic runs while they do, and a program without an atomic takes the paired
/// form whatever its loops wait for.
pub(super) fn no_wave_waits(p: &Program, st: &Structured) -> bool {
    let entered = barrier_phases(p);
    let mut phases = 0;
    for (b, block) in p.blocks.iter().enumerate() {
        let mut passed = 0;
        for inst in &block.insts {
            passed += u32::from(inst.name() == "s_barrier");
            if !atomic(inst) {
                continue;
            }
            match entered[b].and_then(|m| shift_phases(m, passed)) {
                Some(m) if lds_atomic(inst) => phases |= m,
                _ => return false,
            }
        }
    }
    if st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
        return false;
    }
    let lanes = Lanes::new(p, st);
    let mut next = lanes.next.clone();
    for (from, to) in lanes.counted().into_iter().chain(lanes.swap_failed()) {
        next[from].retain(|&s| s != to);
    }
    // What is left has no loop: taking away blocks that lead nowhere leaves nothing.
    let mut left: Vec<usize> = (0..next.len())
        .filter(|&b| entered[b].is_none_or(|m| m & phases != 0))
        .collect();
    loop {
        let (was, still) = (left.len(), left.iter().copied().collect::<Set<_>>());
        left.retain(|&b| next[b].iter().any(|s| still.contains(s)));
        if left.len() == was {
            return left.is_empty();
        }
    }
}

/// A program as one lane walks it.
struct Lanes<'a> {
    p: &'a Program,
    st: &'a Structured,
    next: Vec<Vec<usize>>,
    /// Where each value is made.
    defs: Map<Value, (usize, usize)>,
}

impl<'a> Lanes<'a> {
    fn new(p: &'a Program, st: &'a Structured) -> Self {
        let next = st.exits.iter().map(|e| match *e {
            LaneExit::Jump(to) => vec![to],
            LaneExit::Branch {
                taken, not_taken, ..
            } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        });
        let mut defs = Map::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|w| (w.1, (b, i))));
            }
        }
        Lanes {
            p,
            st,
            next: next.collect(),
            defs,
        }
    }

    /// The instruction that makes `v` in every lane that reaches it, and its block.
    fn made(&self, v: Value) -> Option<(&'a Inst, usize)> {
        let &(b, i) = self.defs.get(&v)?;
        self.st.guards[b][i]
            .is_none()
            .then(|| (&self.p.blocks[b].insts[i], b))
    }

    /// Whether a lane can get from block `from` to block `to` past `avoid`.
    fn reaches(&self, from: usize, to: usize, avoid: usize) -> bool {
        let (mut seen, mut work) = (Set::default(), vec![from]);
        while let Some(b) = work.pop() {
            if b == avoid || !seen.insert(b) {
                continue;
            }
            if b == to {
                return true;
            }
            work.extend(&self.next[b]);
        }
        false
    }

    /// The compare that alone decides the branch of block `b`, and where a lane goes from there
    /// when it holds and when it does not.
    fn decided(&self, b: usize) -> Option<(&'a Inst, usize, usize)> {
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = self.st.exits[b]
        else {
            return None;
        };
        let (Atom::Lane(v) | Atom::Uniform(v), no, yes) = self.st.bools.node(when)? else {
            return None;
        };
        let &(q, i) = self.defs.get(&v)?;
        let compare = &self.p.blocks[q].insts[i];
        match (no, yes) {
            (Bool::FALSE, Bool::TRUE) => Some((compare, taken, not_taken)),
            (Bool::TRUE, Bool::FALSE) => Some((compare, not_taken, taken)),
            _ => None,
        }
    }

    /// The edges round the loops that count a lane out ([`Lanes::ends`]).
    fn counted(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (head, block) in self.p.blocks.iter().enumerate() {
            for (n, &back) in block.preds.iter().enumerate() {
                let ends = |phi: &crate::ir::Phi| self.ends(head, back, [phi.value, phi.args[n]]);
                if block.phis.iter().any(ends) {
                    out.push((back, head));
                }
            }
        }
        out
    }

    /// Whether the edge from `back` to `head` adds a constant to `counter` (before and after it),
    /// and on every turn an ordered compare alone keeps a lane in the loop only while the counter
    /// has not come to its limit: a constant, a value from before the loop, or a dword of LDS read
    /// again. If a lane may leave in another way too, the loop reads, but for that limit, only words
    /// of LDS that the counter picks ([`Lanes::follows`]), others each turn: it searches, and does
    /// not look at one word until it changes.
    fn ends(&self, head: usize, back: usize, counter: [Value; 2]) -> bool {
        let Some(up) = self.adds(counter[1], counter[0]) else {
            return false;
        };
        let round = |b: usize| b == head || self.reaches(b, back, head);
        let turn: Vec<_> = (0..self.next.len()).filter(|&b| round(b)).collect();
        let blocks = || turn.iter().map(|&b| &self.p.blocks[b]);
        let made_in = |v: Value| {
            blocks().any(|b| {
                let mut written = b.insts.iter().flat_map(|i| &i.writes);
                b.phis.iter().any(|phi| phi.value == v) || written.any(|w| w.1 == v)
            })
        };
        let limit = |b: usize| {
            let (compare, yes, no) = self.decided(b)?;
            let (below, limit) = match (ordered(compare.name())?, &sources(compare)?[..]) {
                (less, &[Source::Value(v), limit]) if counter.contains(&v) => (less, limit),
                (less, &[limit, Source::Value(v)]) if counter.contains(&v) => (!less, limit),
                _ => return None,
            };
            let read = match limit {
                Source::Value(v) if made_in(v) => Some(self.made(v)?.0),
                _ => None,
            };
            (read.is_none_or(|i| i.name() == "ds_read_b32")
                && round(yes) != round(no)
                && (below == round(yes)) == up
                && !self.reaches(head, back, b))
            .then_some(read)
        };
        let searches = |limit: Option<&Inst>| {
            blocks().flat_map(|b| &b.insts).all(|i| match i.fields {
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Valu(_) => true,
                _ if i.name().contains("_store_") || i.name().starts_with("ds_write") => true,
                _ => {
                    limit.is_some_and(|l| std::ptr::eq(l, i))
                        || lds_access(i).is_some_and(|a| self.follows(a.0, counter))
                }
            })
        };
        turn.iter().any(|&b| {
            let stays = |&q: &usize| q == b || self.next[q].iter().all(|&to| round(to));
            limit(b).is_some_and(|read| turn.iter().all(stays) || searches(read))
        })
    }

    /// Whether `new` is more than `old`, if it is `old` and a constant other than 0.
    fn adds(&self, new: Value, old: Value) -> Option<bool> {
        let (inst, _) = self.made(new)?;
        match (inst.name(), &sources(inst)?[..]) {
            (
                "s_add_u32" | "s_add_i32" | "v_add_nc_u32",
                &([Source::Value(v), Source::Constant(k)]
                | [Source::Constant(k), Source::Value(v)]),
            ) if v == old && k != 0 => Some(k as i32 > 0),
            _ => None,
        }
    }

    /// Whether `v` is `counter` moved, shifted left by a constant below 16 or with one added.
    fn follows(&self, mut v: Value, counter: [Value; 2]) -> bool {
        while !counter.contains(&v) {
            let from = self
                .made(v)
                .and_then(|(i, _)| match (i.name(), &sources(i)?[..]) {
                    ("v_mov_b32" | "s_mov_b32", &[Source::Value(v)])
                    | ("s_lshl_b32", &[Source::Value(v), Source::Constant(0..16)])
                    | ("v_lshlrev_b32", &[Source::Constant(0..16), Source::Value(v)])
                    | (
                        "s_add_u32" | "s_add_i32" | "v_add_nc_u32",
                        &([Source::Value(v), Source::Constant(_)]
                        | [Source::Constant(_), Source::Value(v)]),
                    ) => Some(v),
                    _ => None,
                });
            let Some(from) = from else { return false };
            v = from;
        }
        true
    }

    /// The edges a lane takes when its `ds_cmpst_rtn_b32` found another number in LDS than the one
    /// it compares with, which `ds_read_b32` read from that word since the lane last went this way.
    fn swap_failed(&self) -> Vec<(usize, usize)> {
        let edge = |b: usize, inst: &Inst| {
            let (from, offset, data) = lds_access(inst)?;
            let (compare, yes, no) = self.decided(b)?;
            let differs = match compare.name() {
                "v_cmp_eq_u32" | "v_cmpx_eq_u32" => no,
                "v_cmp_ne_u32" | "v_cmpx_ne_u32" => yes,
                _ => return None,
            };
            let (expected, found) = (*data.first()?, inst.writes.first()?.1);
            let pair = sources(compare)?;
            if yes == no
                || ![expected, found]
                    .iter()
                    .all(|&v| pair.contains(&Source::Value(v)))
            {
                return None;
            }
            let (read, at) = self.made(expected)?;
            let (read_from, read_offset, _) = lds_access(read)?;
            (read.name() == "ds_read_b32"
                && read_offset == offset
                && self.copied(read_from) == self.copied(from)
                && (at == b || !self.reaches(differs, b, at)))
            .then_some((b, differs))
        };
        let mut out = Vec::new();
        for (b, block) in self.p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name() == "ds_cmpst_rtn_b32" && self.st.guards[b][i].is_none() {
                    out.extend(edge(b, inst));
                }
            }
        }
        out
    }

    /// The value `v` is a copy of through `v_mov_b32`s.
    fn copied(&self, mut v: Value) -> Value {
        while let Some((inst, _)) = self.made(v).filter(|m| m.0.name() == "v_mov_b32")
            && let Some(&[Source::Value(from)]) = sources(inst).as_deref()
        {
            v = from;
        }
        v
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Value(Value),
    Constant(u32),
}

/// What a scalar or vector instruction on whole dwords takes, or None with a modifier or anything
/// else among its sources.
fn sources(inst: &Inst) -> Option<Vec<Source>> {
    let src = match &inst.fields {
        Fields::Sop { src, imm: None, .. } => src,
        Fields::Valu(f) if f.sdwa.is_none() && f.dpp.is_none() && !has_vop3_mod(f) => &f.src,
        _ => return None,
    };
    let source = |o: &Operand| match *o {
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).map(Source::Value),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)).map(Source::Value),
        Operand::Literal(x) => Some(Source::Constant(x)),
        Operand::Const(code) => crate::resource::inline(code).map(Source::Constant),
        _ => None,
    };
    src.iter().map(source).collect()
}

/// The address an LDS instruction on one dword is given, its offset and its data.
fn lds_access(inst: &Inst) -> Option<(Value, [u8; 2], Vec<Value>)> {
    let Fields::Ds {
        addr: Some(a),
        data,
        offset0,
        offset1,
        gds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let value = |o: &Operand| match *o {
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
        _ => None,
    };
    Some((
        value(a)?,
        [*offset0, *offset1],
        data.iter().map(value).collect::<Option<_>>()?,
    ))
}

/// Whether an ordered compare of dwords is of less (or as much), not of more.
fn ordered(name: &str) -> Option<bool> {
    let mut parts = name.split('_').skip(2);
    match (parts.next()?, parts.next()?) {
        ("lt" | "le", "u32" | "i32") => Some(true),
        ("gt" | "ge", "u32" | "i32") => Some(false),
        _ => None,
    }
}

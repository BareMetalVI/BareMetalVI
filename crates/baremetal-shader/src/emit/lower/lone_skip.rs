//! Branches each lane may take by its own mask bit (#745, `BAREMETAL_SHADER_OPT` bit 2097152).
//!
//! `s_cbranch_execz` and its kin jump over code no lane of the console wave needs. Where the
//! host runs that wave as two SIMD groups, asking "is any lane on?" costs a ballot in each and
//! two group barriers. The answer matters only if the code jumped over does something for a lane
//! whose bit is off; where it does nothing, such a lane may leave by itself and nothing is asked.
//!
//! [`Lower::lone_skips`] proves that for a branch on mask `m` with a zero side `J`, where `R` is
//! every block reached from the other side before `J`. An off lane is one whose bit of `m` is off
//! while another lane of its wave is on, so a condition the wave has once (an SCC value, a compare
//! of scalars) is in the off lane what the other lane needs.
//!
//! 1. `R` is entered only from the branch and left only to `J`, and has no program end.
//! 2. No loop is left alone. A branch out of or back into a loop keeps the shared answer, and `R`
//!    holds a whole loop only in the group schedule and outside every other loop: there `J` waits
//!    for the loop to finish in every lane. Otherwise a lane would come to `J`'s exchanges in
//!    another pass than its wave.
//! 3. No instruction of `R` acts outside its lane: no LDS, GDS or message, no barrier, no lane
//!    read or write, no mode write, no scalar store. No off lane is in EXEC at a memory write.
//! 4. Every branch in `R` is on a scalar condition, or is itself proven here.
//! 5. Every value joined at `J` is, in an off lane, the same from `R` as from the branch: a VGPR
//!    written only under EXECs without off lanes (they keep the old one), or a lane mask whose bit
//!    is equal there. A scalar must be the same value on both edges. Joins no instruction reads do
//!    not count.
//!
//! [`Lower::check_lone_skips`] then reads the emitted code: a branch with a barrier or a wave or
//! quad operation left between it and `J` goes back to the shared answer, and the program is
//! lowered again.
//!
//! A mask made only of conditions the wave has once is the same bit in every lane, so its branch
//! needs no ballot whatever it jumps over.
//!
//! The exchanges taken away fence group-shared memory only, so no order between buffer or image
//! accesses is lost with them.

use super::*;

/// Why a branch on a lane mask keeps the console wave's shared answer (for the trace).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kept {
    Shape,
    Loop,
    Effect(&'static str),
    Write,
    Branch,
    Join(&'static str),
    Emitted,
}

/// The mask an instruction's SCC result tests, as [`Lower::scc_bit`] takes it.
pub(super) fn scc_mask(st: &Structured, inst: &Inst) -> Option<Bool> {
    inst.write(Reg::S(EXEC))
        .and_then(|w| st.masks.get(&w).copied())
        .or_else(|| {
            inst.writes
                .iter()
                .filter(|w| matches!(w.0, Reg::S(_)))
                .find_map(|w| st.masks.get(&w.1).copied())
        })
}

struct Proof<'a> {
    p: &'a Program,
    st: &'a Structured,
    /// Where each value is defined: block, and instruction or (`None`) join.
    defs: Map<Value, (usize, Option<usize>)>,
    phis: Map<Value, usize>,
    live: Set<Value>,
    rpo: &'a [usize],
    /// Whether an atom is the same bit in every lane of the console wave.
    scalar: &'a dyn Fn(Atom) -> bool,
    /// The group schedule brings lanes together once a pass of a cycle, not at every join.
    synchronized: bool,
}

/// What holds in a lane that skips code another lane of its wave runs.
type Facts = Vec<(Bool, bool)>;

impl<'a> Proof<'a> {
    fn new(p: &'a Program, st: &'a Structured, rpo: &'a [usize], scalar: &'a dyn Fn(Atom) -> bool, synchronized: bool) -> Self {
        let mut defs = Map::default();
        let mut phis = Map::default();
        let mut live = Set::default();
        let mut work = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (n, phi) in block.phis.iter().enumerate() {
                defs.insert(phi.value, (b, None));
                phis.insert(phi.value, n);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|w| (w.1, (b, Some(i)))));
                work.extend(inst.reads.iter().map(|r| r.1));
            }
        }
        while let Some(v) = work.pop() {
            if live.insert(v) && let Some((b, None)) = defs.get(&v).copied() {
                work.extend(&p.blocks[b].phis[phis[&v]].args);
            }
        }
        Self { p, st, defs, phis, live, rpo, scalar, synchronized }
    }

    /// The mask branch `b` tests; `None` for a scalar condition.
    fn mask(&self, b: usize) -> Option<Bool> {
        let inst = self.p.blocks[b].insts.last()?;
        match inst.name() {
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let (d, i) = *self.defs.get(&inst.read(Reg::Scc)?)?;
                scc_mask(self.st, &self.p.blocks[d].insts[i?])
            }
            name => {
                let reg = if name.contains("vcc") { crate::ir::VCC } else { EXEC };
                self.st.masks.get(&inst.read(Reg::S(reg))?).copied()
            }
        }
    }

    /// Whether every lane has the same bit of `m`.
    fn uniform(&self, m: Bool) -> bool {
        self.st.bools.support(m).iter().all(|&a| (self.scalar)(a))
    }

    /// The lane's bit of `m` is off, another lane's is on: the conditions the wave has once are
    /// then what that other lane needs of them.
    fn facts(&self, m: Bool) -> Facts {
        let bools = &self.st.bools;
        let mut facts = vec![(m, false)];
        for a in bools.support(m).into_iter().filter(|&a| (self.scalar)(a)) {
            let Some(bit) = bools.atom_bool(a) else { continue };
            for on in [true, false] {
                if !bools.meet(&[(m, true), (bit, !on)]) { facts.push((bit, on)); }
            }
        }
        facts
    }

    /// Whether no lane of `off` can also have `more`.
    fn never(&self, off: &Facts, more: &[(Bool, bool)]) -> bool {
        !self.st.bools.meet(&[off, more].concat())
    }

    /// Whether a lane of `off` is never in `e`.
    fn outside(&self, e: Option<Bool>, off: &Facts) -> bool {
        self.never(off, &[(e.unwrap_or(Bool::TRUE), true)])
    }

    /// Whether the program can come back to block `b`.
    fn cyclic(&self, b: usize) -> bool {
        let (mut seen, mut work) = (Set::default(), self.p.blocks[b].exit.successors());
        while let Some(q) = work.pop() {
            if q == b { return true; }
            if seen.insert(q) { work.extend(self.p.blocks[q].exit.successors()); }
        }
        false
    }

    fn skip(&self, b: usize, m: Bool, lone: &Map<usize, (Bool, bool)>) -> Result<(), Kept> {
        let Exit::Branch { taken, not_taken } = self.p.blocks[b].exit else { return Err(Kept::Shape) };
        let name = self.p.blocks[b].insts.last().map_or("", Inst::name);
        let on_zero = matches!(name, "s_cbranch_execz" | "s_cbranch_vccz" | "s_cbranch_scc0");
        let (join, first) = if on_zero { (taken, not_taken) } else { (not_taken, taken) };
        // Reverse postorder rises along every edge but a loop's back edge.
        if first == join || self.rpo[first] <= self.rpo[b] || self.rpo[join] <= self.rpo[b] {
            return Err(Kept::Loop);
        }
        let (mut inside, mut work) = (Set::default(), vec![first]);
        let mut looped = false;
        while let Some(q) = work.pop() {
            if q == join || !inside.insert(q) { continue; }
            let next = self.p.blocks[q].exit.successors();
            if next.is_empty() { return Err(Kept::Shape); }
            looped |= next.iter().any(|&n| self.rpo[n] <= self.rpo[q]);
            work.extend(next);
        }
        if inside.contains(&b) || looped && !(self.synchronized && !self.cyclic(b)) { return Err(Kept::Loop); }
        let off = self.facts(m);
        for &q in &inside {
            let block = &self.p.blocks[q];
            if !block.preds.iter().all(|p| inside.contains(p) || q == first && *p == b) {
                return Err(Kept::Shape);
            }
            if matches!(block.exit, Exit::Branch { .. }) && self.mask(q).is_some() && !lone.contains_key(&q) {
                return Err(Kept::Branch);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                self.instruction(inst, self.st.execs[q].get(i).copied().flatten(), &off)?;
            }
        }
        let at = &self.p.blocks[join];
        let from = |q: usize| at.preds.iter().position(|&p| p == q);
        let skip = from(b).ok_or(Kept::Shape)?;
        for phi in at.phis.iter().filter(|phi| self.live.contains(&phi.value)) {
            for (n, &q) in at.preds.iter().enumerate() {
                if inside.contains(&q) && !self.same(phi.value, phi.args[n], phi.args[skip], phi.reg, &off, &inside, &mut Set::default()) {
                    return Err(Kept::Join(match phi.reg {
                        Reg::V(_) => "a VGPR",
                        Reg::Scc => "SCC",
                        Reg::S(_) if self.st.masks.contains_key(&phi.value) => "a lane mask",
                        Reg::S(_) => "a scalar",
                    }));
                }
            }
        }
        Ok(())
    }

    /// Nothing but its own lane's registers, and memory writes only in lanes not `off`.
    fn instruction(&self, inst: &Inst, exec: Option<Bool>, off: &Facts) -> Result<(), Kept> {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } if name.starts_with("s_setreg") || name.starts_with("s_set_gpr") => Err(Kept::Effect("a mode write")),
            Fields::Sopp { .. } if !name.starts_with("s_cbranch_") && name != "s_branch" => Err(Kept::Effect("a scalar effect")),
            Fields::Smem { .. } if !name.starts_with("s_load_") && !name.starts_with("s_buffer_load_") => Err(Kept::Effect("a scalar effect")),
            Fields::Ds { .. } => Err(Kept::Effect("LDS or GDS")),
            Fields::Exp { .. } => Err(Kept::Effect("an export")),
            _ if matches!(name, "v_readlane_b32" | "v_writelane_b32" | "v_readfirstlane_b32") => Err(Kept::Effect("a lane access")),
            Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. }
                if (name.contains("store") || name.contains("atomic")) && !self.outside(exec, off) => Err(Kept::Write),
            _ => Ok(()),
        }
    }

    /// Whether `a`, which reaches the join `at` out of the blocks `inside`, is what the branch
    /// brings (`old`) in every lane of `off`.
    #[allow(clippy::too_many_arguments)]
    fn same(&self, at: Value, a: Value, old: Value, reg: Reg, off: &Facts, inside: &Set<usize>, seen: &mut Set<Value>) -> bool {
        if a == old || !seen.insert(a) { return true; }
        if !matches!(reg, Reg::V(_)) && !self.tracked(at) { return false; }
        let Some(&(b, i)) = self.defs.get(&a) else { return false };
        // A join between the two: each value it takes. A mask's must be known as one there
        // too, or the register's whole number is joined and other lanes' bits count.
        if inside.contains(&b) && i.is_none() && (matches!(reg, Reg::V(_)) || self.tracked(a)) {
            return self.p.blocks[b].phis[self.phis[&a]].args.iter()
                .all(|&x| self.same(a, x, old, reg, off, inside, seen));
        }
        match (reg, i) {
            (Reg::V(_), Some(i)) if inside.contains(&b) => {
                let inst = &self.p.blocks[b].insts[i];
                self.outside(self.st.execs[b][i], off)
                    && inst.read(reg).is_some_and(|x| self.same(at, x, old, reg, off, inside, seen))
            }
            (Reg::S(_), _) => {
                // The high dword is the same lanes' mask (`Structured::highs`).
                let low = |v| self.st.highs.get(&v).copied().unwrap_or(v);
                let (Some(&x), Some(&y)) = (self.st.masks.get(&low(a)), self.st.masks.get(&low(old))) else { return false };
                x == y || self.never(off, &[(x, true), (y, false)]) && self.never(off, &[(x, false), (y, true)])
            }
            _ => false,
        }
    }

    /// Whether the join `v` is lowered as each lane's own bit, not as a number.
    fn tracked(&self, v: Value) -> bool {
        let low = self.st.highs.get(&v).copied().unwrap_or(v);
        self.st.masks.get(&low).is_some_and(|&m| {
            !self.st.bools.support(m).iter().any(|a| matches!(a, Atom::Opaque(_) | Atom::Split(_)))
        })
    }
}

impl Lower<'_> {
    /// The branches (by block) each lane decides by its own bit of the mask given, and whether
    /// that bit is the same in the whole console wave.
    pub(super) fn lone_skips(&self, order: &[usize]) -> Map<usize, (Bool, bool)> {
        let p = self.x.p;
        // A waterfall's scalars are each lane's own, so a compare of one is no scalar condition.
        let waterfall = !self.x.res.waterfall.reads.is_empty();
        let scalar = |a| matches!(a, Atom::Uniform(_)) || !waterfall && self.uniform_atom(a);
        let proof = Proof::new(p, self.x.st, &self.rpo, &scalar, self.synchronized);
        let mut lone = Map::default();
        let mut kept: BTreeMap<Kept, usize> = BTreeMap::new();
        // From the last block up: a branch's inner ones are settled before it.
        for &b in order.iter().rev() {
            if !matches!(p.blocks[b].exit, Exit::Branch { .. }) { continue; }
            let Some(m) = proof.mask(b) else { continue };
            let wave = proof.uniform(m);
            let found = if wave { Ok(()) }
                else if self.shared_skips.contains(&b) { Err(Kept::Emitted) }
                else { proof.skip(b, m, &lone) };
            match found {
                Ok(()) => { lone.insert(b, (m, wave)); }
                Err(why) => *kept.entry(why).or_default() += 1,
            }
        }
        if std::env::var_os("BAREMETAL_TRACE_CONSOLE_FLOW").is_some() {
            eprintln!("console skips: {} branches decided by each lane; shared: {kept:?}", lone.len());
        }
        lone
    }

    /// No exchange between a branch each lane decides and where its sides meet: read from what
    /// was emitted, as the lowering places some exchanges where a value is made.
    pub(super) fn check_lone_skips(&self) -> Result<(), Stop> {
        if self.lone.is_empty() { return Ok(()); }
        let cross = self.s.m.cross_lane_blocks();
        let crosses = |b: usize| {
            let (Some(first), Some(last)) = (self.block[b], self.tail[b]) else { return false };
            self.s.m.any_between(first, last, &cross)
        };
        let shared: Vec<usize> = self.lone.iter().filter(|&(&b, &(_, wave))| {
            let Exit::Branch { taken, not_taken } = self.x.p.blocks[b].exit else { return true };
            // The same bit in every lane: no lane leaves alone.
            if wave { return false; }
            let on_zero = matches!(self.x.p.blocks[b].insts.last().map_or("", Inst::name),
                "s_cbranch_execz" | "s_cbranch_vccz" | "s_cbranch_scc0");
            let (join, first) = if on_zero { (taken, not_taken) } else { (not_taken, taken) };
            let (mut seen, mut work) = (Set::default(), vec![first]);
            while let Some(q) = work.pop() {
                if q == join || !seen.insert(q) { continue; }
                if crosses(q) { return true; }
                work.extend(self.x.p.blocks[q].exit.successors());
            }
            false
        }).map(|(&b, _)| b).collect();
        if shared.is_empty() { Ok(()) } else { Err(Stop::SharedSkips(shared)) }
    }
}

//! Lockstep: a console wave of at most 64 lanes whose fast translation is refused, run with every
//! thread of the host group following the wave's one program counter.
//!
//! The fast path (`structure`, decision 0003) runs the program as one lane does: a branch on EXEC
//! becomes a branch on the lane's own bit, and lanes split up. On a 32-lane host a console wave is
//! two host waves, and an operation that reaches across them (`lower/halves.rs`) needs both at a
//! group barrier, which split lanes never reach together: such a program is refused there
//! (`DIVERGENT_EXCHANGE`, `SPLIT_LDS` and others), one proof per shape.
//!
//! Here every branch the console takes on a lane mask (`s_cbranch_execz`, `execnz`, `vccz`,
//! `vccnz`, SCC of a mask operation) becomes a test of the whole mask as a number, which
//! [`branches`] makes explicit (`s_cmp_{eq,lg}_u64 mask, 0` before an SCC branch). The mask's
//! number is the console's ballot (`wide_ballot`), the same in every thread, so every branch is
//! uniform across the group: all threads reach every block, and every group barrier, the same
//! number of times, loops included. EXEC is then only a predicate: what reaching a block no longer
//! proves stays each vector instruction's guard (a per-thread `if` around it, with the old value
//! kept where it is skipped), and every scalar value stays the same in all threads because each
//! lane-to-scalar operation goes through the exchange: ballots, `v_readlane_b32`, and
//! `v_readfirstlane_b32` (the first lane of the wide EXEC). LDS gets a group barrier after each
//! write, outside its guard.
//!
//! Only programs whose group is one console wave (64 lanes or fewer) run this way: in a group of
//! several waves, one wave's branches are not the others'.

use super::{HostShader, Options, emit_fast};
use crate::dxbc::Container;
use crate::gfx10::{self, Fields};
use crate::io::Io;
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::structure::{self, Atom, LaneExit, Structured};
use crate::ShaderError;
use crate::resource::Resources;

/// A branch the lockstep structuriser could not make uniform.
pub(crate) const NOT_UNIFORM: &str = "a branch not uniform across a console wave run in lockstep";

/// Whether a refused program may run in lockstep: compute on a 32-lane host, either wave64 with
/// a group of one console wave, or wave32. A 32-lane console wave is one host wave: its ballots
/// and lane reads are the host's own wave operations, with no exchange and so no barrier of
/// lockstep's making, and each wave of a group follows its own program counter as on the console.
pub(super) fn fits(native: &NativeProgram, st: &Structured, options: &Options) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    let lanes = cs.threads.iter().product::<u32>();
    options.wave32_host
        && native.stage == HwStage::Cs
        && !st.lockstep
        && (!native.wave64 || lanes <= 64 || options.paired_waves && lanes.is_multiple_of(64))
        // BAREMETAL_NO_LOCKSTEP=1: refuse as the fast path does (for comparisons).
        && std::env::var_os("BAREMETAL_NO_LOCKSTEP").is_none()
}

/// A title barrier in a block a group of several console waves may reach unevenly: each wave
/// follows its own program counter, so only a barrier every thread reaches once is safe.
pub(crate) const UNEVEN_BARRIER: &str =
    "an s_barrier the console waves of a lockstep group may reach unevenly";

thread_local! {
    /// Set while `emit_kept` retries a program whose barrier lockstep refused and `unroll.rs`
    /// could not unroll: `group_blocks` then also takes barriers in loops the whole group runs
    /// alike, and blocks reached alike beyond one every wave runs once (#273). Off, it takes what
    /// it took before, so a loop the unroller takes stays unrolled.
    pub(super) static GROUP_LOOPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The lockstep translation of `p` (see the module).
pub(super) fn retry(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    io: &Io,
    res: &Resources,
    options: Options,
) -> Result<HostShader, ShaderError> {
    let q = branches(p);
    let mut st = structure::lockstep(&q)?;
    if let StageIo::Cs(cs) = &native.io
        && cs.threads.iter().product::<u32>() > if native.wave64 { 64 } else { 32 }
    {
        // Several console waves: wave64 takes the paired form (`Lower`'s `paired`); a 32-lane
        // wave is one host wave already. Each wave follows its own program counter, so a title
        // barrier is safe only where every thread arrives once.
        st.paired = native.wave64;
        let once = super::lower::once_blocks(&q);
        let alike = group_blocks(&q, &st, cs, &once);
        if let Some(offset) = (0..q.blocks.len()).find_map(|b| {
            let at = q.blocks[b].insts.iter().find(|i| i.name() == "s_barrier")?;
            (!once[b] && !alike[b]).then_some(at.machine.offset)
        }) {
            return Err(ShaderError::Unsupported { offset, what: UNEVEN_BARRIER });
        }
    }
    if let Some(offset) = divergent(&q, &st) {
        return Err(ShaderError::Unsupported { offset, what: NOT_UNIFORM });
    }
    // The fast path's resources: `q` keeps `p`'s values and sites (it only adds a compare before
    // a branch), and a waterfall loop is proved on `p`'s own `s_cbranch_execnz`.
    if let Some((offset, what)) = split_branch(&q, &st, &res.waterfall.reads) {
        return Err(ShaderError::Unsupported { offset, what });
    }
    emit_fast(c, native, &q, &st, io, res, options, None, super::MeshFit::default())
}

/// Whether `inst` is a uniform scalar memory load (`s_load_*` or `s_buffer_load_*`): per-wave
/// queries (`s_get_waveid_in_workgroup`), timers (`s_memtime`, `s_memrealtime`), scratch loads and
/// scalar atomics return each wave's own value and are excluded.
fn uniform_smem(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Smem { .. })
        && (inst.name().starts_with("s_load_") || inst.name().starts_with("s_buffer_load_"))
}

/// Blocks holding a title barrier that every console wave of the group still running reaches
/// alike (false for the others): each SCC their reach condition tests is the same in every wave
/// ([`group_split`] has none of them), or every branch on it is an early exit, one way running to
/// the end with no barrier, LDS write or memory write.
/// A title barrier there is reached once by all live waves or skipped by all (the tiled
/// lighting's barriers behind a constant buffer's flag, a group OR read back from LDS, and an exit
/// of waves with no lane on screen; issue #1). In a cycle, also every edge into, out of and back
/// around it must be taken alike, so that all live waves make the same passes and reach the
/// barrier once on each (#273; the shape AnastasisKon worked out there). Because the exiting side
/// writes neither LDS nor memory, nothing it does races with waves released from the barrier.
/// Guess: Metal's group barrier does not wait for a simdgroup that ended without reaching it, as
/// the console's barrier does not wait for an ended wave (`barrier_blocks`).
fn group_blocks(p: &Program, st: &Structured, cs: &crate::native::ComputeIo, once: &[bool]) -> Vec<bool> {
    let mut once_above = OnceAbove::new(p, st, once);
    let split = group_split(p, st, cs, &mut once_above);
    let n = p.blocks.len();
    let side_effect = |i: &Inst| {
        let name = i.name();
        name == "s_barrier"
            || name.starts_with("s_sendmsg")
            || match i.fields {
                Fields::Ds { gds, .. } => {
                    gds || !["ds_read", "ds_swizzle", "ds_permute", "ds_bpermute"]
                        .iter()
                        .any(|k| name.starts_with(k))
                }
                Fields::Buffer { lds, .. } | Fields::Flat { lds, .. } => {
                    lds || name.contains("store") || name.contains("atomic")
                }
                Fields::Image { .. } => name.contains("store") || name.contains("atomic"),
                Fields::Smem { .. } => {
                    name.contains("store")
                        || name.contains("atomic")
                        || name.starts_with("s_dcache_wb")
                        || name.starts_with("s_dcache_discard")
                }
                Fields::Exp { .. } => true,
                _ => false,
            }
    };
    // Blocks every path from which ends with no barrier, LDS write or memory write.
    let mut free = vec![false; n];
    loop {
        let mut changed = false;
        for b in 0..n {
            let ok = !p.blocks[b].insts.iter().any(side_effect)
                && match st.exits[b] {
                    LaneExit::End => true,
                    LaneExit::Indirect => false,
                    _ => p.blocks[b].exit.successors().iter().all(|&s| free[s]),
                };
            if ok && !free[b] {
                free[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let exit_only = |v: Value| {
        (0..n).all(|q| match st.exits[q] {
            LaneExit::Branch { when, taken, not_taken } if st.bools.support(when).contains(&Atom::Uniform(v)) => {
                free[taken] || free[not_taken]
            }
            _ => true,
        })
    };
    let strict = |a: &Atom| !matches!(*a, Atom::Uniform(v) if !split.contains(&v));
    let apart = |a: &Atom| strict(a) && !matches!(*a, Atom::Uniform(v) if exit_only(v));
    let differs = |c: structure::Bool| st.bools.support(c).iter().any(apart);
    let cycles = cycles(p);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        rpo[b] = k;
    }
    // Asked only where a barrier needs it: the answer can take diagrams work (`OnceAbove`).
    let mut known = vec![None; n];
    let mut reach_alike = |q: usize| *known[q].get_or_insert_with(|| once_above.alike(q, &apart));
    let mut out = vec![false; n];
    for b in (0..n).filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier")) {
        if !reach_alike(b) {
            continue;
        }
        let Some(c) = cycles[b] else {
            out[b] = true;
            continue;
        };
        if !GROUP_LOOPS.get() {
            continue;
        }
        // In a cycle (#273, the rule debug30157 prototyped there): `reach` says what holds on each
        // pass, not how many passes a wave makes. Every wave makes the same passes, and so reaches
        // the barrier as often, when each edge that enters the cycle, leaves it or goes back to
        // its top is taken alike: the block it leaves is reached alike and its branch is the same
        // in every live wave. A branch
        // inside a pass that joins again before the barrier may differ, as outside a cycle
        // (`reach_alike(b)` above). The same cycle as on the console: the loops whose trip count
        // comes from a constant buffer or halves a scalar counter.
        let inside = |q: usize| cycles[q] == Some(c);
        out[b] = (0..n).all(|q| {
            let succ = p.blocks[q].exit.successors();
            let decides = if inside(q) {
                succ.iter().any(|&s| !inside(s) || rpo[s] <= rpo[q])
            } else {
                succ.iter().any(|&s| inside(s))
            };
            // Inside the cycle no early exit counts as alike (debug30157 on #273): a wave that
            // leaves at its own pass would miss trips on which the others wait at the barrier.
            let branch_differs = |c: structure::Bool| {
                if inside(q) { st.bools.support(c).iter().any(strict) } else { differs(c) }
            };
            !decides
                || match st.exits[q] {
                    LaneExit::Indirect => false,
                    LaneExit::Branch { when, .. } => !branch_differs(when) && reach_alike(q),
                    _ => reach_alike(q),
                }
        });
    }
    out
}

/// Per block, the strongly connected component of the control flow graph it is in when that
/// component holds a cycle (a loop, nested loops included, through the block), else None.
fn cycles(p: &Program) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let mut preds = vec![Vec::new(); n];
    for (b, s) in succ.iter().enumerate() {
        for &x in s {
            preds[x].push(b);
        }
    }
    // Kosaraju: finishing order over the successors, then components over the predecessors.
    let mut seen = vec![false; n];
    let mut finished = Vec::with_capacity(n);
    for root in 0..n {
        if std::mem::replace(&mut seen[root], true) {
            continue;
        }
        let mut stack = vec![(root, 0)];
        while let Some(&mut (b, ref mut next)) = stack.last_mut() {
            if let Some(&x) = succ[b].get(*next) {
                *next += 1;
                if !std::mem::replace(&mut seen[x], true) {
                    stack.push((x, 0));
                }
            } else {
                finished.push(b);
                stack.pop();
            }
        }
    }
    let mut comp = vec![usize::MAX; n];
    for (c, &root) in finished.iter().rev().enumerate() {
        if comp[root] != usize::MAX {
            continue;
        }
        comp[root] = c;
        let mut stack = vec![root];
        while let Some(b) = stack.pop() {
            for &x in &preds[b] {
                if comp[x] == usize::MAX {
                    comp[x] = c;
                    stack.push(x);
                }
            }
        }
    }
    (0..n)
        .map(|b| {
            let cyclic = succ[b].contains(&b) || (0..n).any(|x| x != b && comp[x] == comp[b]);
            cyclic.then_some(comp[b])
        })
        .collect()
}

/// Whether every live wave of a group reaches a block alike, the atoms `apart` accepts being those
/// that can differ between waves: it runs once (`once`), or what holds on entering it tests none
/// of them, or it is that much beyond what holds on entering its nearest dominator `d` that every
/// wave runs once (#273). `reach[d]` holds in every wave, so then whether a wave reaches the block
/// is the same in all of them. What `reach` tests besides can be a loop each wave leaves at its
/// own pass before `d` (the waterfall loop before the barrier loop of `30bfa2f7a5230ba7`): `reach`
/// keeps that loop's exit, though every wave has passed it by `d`.
struct OnceAbove<'a> {
    st: &'a Structured,
    once: &'a [bool],
    /// The nearest dominator each block has that every thread runs once.
    above: Vec<Option<usize>>,
    /// A copy of the diagrams to compute in, made the first time one is needed.
    bools: Option<structure::Bools>,
    /// Per block, the last answer and which atoms of its `reach` differed for it.
    seen: Vec<Option<(Vec<bool>, bool)>>,
}

impl<'a> OnceAbove<'a> {
    fn new(p: &Program, st: &'a Structured, once: &'a [bool]) -> Self {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (k, &b) in order.iter().enumerate() {
            rpo[b] = k;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &rpo);
        let above = (0..p.blocks.len())
            .map(|q| {
                let mut d = q;
                loop {
                    let up = idom[d];
                    if up == usize::MAX || up == d {
                        return None;
                    }
                    d = up;
                    if once[d] {
                        return Some(d);
                    }
                }
            })
            .collect();
        OnceAbove { st, once, above, bools: None, seen: vec![None; p.blocks.len()] }
    }

    fn alike(&mut self, q: usize, apart: &dyn Fn(&Atom) -> bool) -> bool {
        let st = self.st;
        let differ: Vec<bool> = st.bools.support(st.reach[q]).iter().map(apart).collect();
        if !differ.contains(&true) {
            return true;
        }
        if !GROUP_LOOPS.get() {
            return false;
        }
        if self.once[q] {
            return true;
        }
        let Some(d) = self.above[q] else { return false };
        // The answer depends on `apart` only through the atoms `reach[q]` tests.
        if let Some((was, answer)) = &self.seen[q]
            && *was == differ
        {
            return *answer;
        }
        let bools = self.bools.get_or_insert_with(|| st.bools.clone());
        let answer = bools.given_and_only(st.reach[q], st.reach[d], &|a| apart(&a));
        self.seen[q] = Some((differ, answer));
        answer
    }
}

/// Values that can differ between the console waves of one group. The same in all of them:
/// the user SGPRs and group ids on entry, constants, scalar ALU and scalar loads (`s_load_*`,
/// `s_buffer_load_*`) on such values, `v_readfirstlane_b32` of an LDS word every thread reads
/// alike after a barrier (`barrier_reads`), a join of such values reached by such branches, and
/// whether a mask that is each wave's lanes on entry or none is zero ([`zero_tests`]).
/// Everything else a vector instruction gives an SGPR, EXEC, the group info SGPR, per-wave or
/// atomic SMEM operations, timers and hardware registers can differ. Guess: a scalar load of the
/// same address reads the same value in every wave of the group (none of them writes it meanwhile).
fn group_split(
    p: &Program,
    st: &Structured,
    cs: &crate::native::ComputeIo,
    once_above: &mut OnceAbove<'_>,
) -> crate::structure::Set<Value> {
    let (ids, _) = cs.system_sgprs();
    let entry = |r: Reg| matches!(r, Reg::S(s) if s < cs.user_sgprs() || ids.contains(&Some(s)));
    let alike = super::lower::barrier_reads(p, st, cs);
    let mut split: crate::structure::Set<Value> =
        p.inputs.iter().filter(|&&(r, _)| !entry(r)).map(|&(_, v)| v).collect();
    let mut preds = vec![Vec::new(); p.blocks.len()];
    for (b, block) in p.blocks.iter().enumerate() {
        for s in block.exit.successors() {
            preds[s].push(b);
        }
    }
    loop {
        let before = split.len();
        let tests = zero_tests(p, &split);
        // Whether the waves can enter block `j` by different edges: something that decides
        // reaching a predecessor, or its branch, differs between them. A join there may then
        // bring each wave its own value. (Starting from none split, a loop counter compared
        // with a uniform bound stays alike.) Reaching the predecessor is decided alike also when
        // it is beyond a block every wave runs once only by what is alike ([`OnceAbove`]).
        let differs = |a: &Atom| !matches!(a, Atom::Uniform(v) if !split.contains(v));
        // Only joins of different values that are not split yet need it.
        let joins = |j: usize| {
            p.blocks[j].phis.iter().any(|phi| {
                phi.args.iter().any(|a| *a != phi.args[0]) && !phi.args.iter().any(|a| split.contains(a))
            })
        };
        let mut reached = vec![None; p.blocks.len()];
        let apart: Vec<bool> = (0..p.blocks.len())
            .map(|j| {
                joins(j)
                    && preds[j].iter().any(|&q| {
                        let when = match st.exits[q] {
                            LaneExit::Branch { when, .. } => Some(when),
                            LaneExit::Indirect => return true,
                            _ => None,
                        };
                        when.is_some_and(|c| st.bools.support(c).iter().any(differs))
                            || !*reached[q].get_or_insert_with(|| once_above.alike(q, &differs))
                    })
            })
            .collect();
        for (j, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                let differ = phi.args.iter().any(|a| *a != phi.args[0]);
                if phi.args.iter().any(|a| split.contains(a)) || differ && apart[j] {
                    split.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. })
                    || uniform_smem(inst);
                let first_lane_alike = inst.name() == "v_readfirstlane_b32"
                    && inst.reads.iter().any(|r| matches!(r.0, Reg::V(_)) && alike.contains(&r.1));
                // (The first lane of EXEC reads one word that every lane holds alike.)
                let reads_own = inst.reads.iter().any(|r| match r.0 {
                    Reg::V(_) => false,
                    Reg::S(s) if s == EXEC || s == EXEC + 1 => !first_lane_alike,
                    _ => split.contains(&r.1),
                });
                let own = !(scalar || first_lane_alike)
                    || ["s_memtime", "s_memrealtime", "s_getreg"].iter().any(|k| inst.name().starts_with(k))
                    || reads_own;
                if own {
                    // A mask's own number can differ, but whether it is zero is alike (`zero_tests`).
                    let kept = |w: &(Reg, Value)| w.0 == Reg::Scc && tests.contains(&w.1);
                    split.extend(inst.writes.iter().filter(|w| !matches!(w.0, Reg::V(_)) && !kept(w)).map(|w| w.1));
                }
            }
        }
        if split.len() == before {
            return split;
        }
    }
}

/// SCCs that say whether a lane mask is zero, for masks that in every wave of the group are either
/// all the lanes that wave started with or none, chosen alike (#331): EXEC on entry, zero, and
/// `s_mov`, `s_and`, `s_or`, `s_andn2`, `s_xor`, their `_saveexec` forms and `s_cselect` on an
/// SCC not in `split` of such masks. That is how a compiler makes a branch on a value the whole
/// group shares into a mask branch (`s_cselect_b64 s, exec, 0`, `s_and_b64 vcc, exec, s`,
/// `s_cbranch_vccz`). Every console wave of a compute group starts with a lane in EXEC, so such a
/// mask is zero in a wave exactly when the choice says none, the same in every wave; the mask's
/// own number differs between a full wave and a partial one, so it stays split. Not for programs
/// run by thread counts, where a wave past the count starts with EXEC empty.
fn zero_tests(p: &Program, split: &crate::structure::Set<Value>) -> crate::structure::Set<Value> {
    /// What a mask is in every wave: its lanes on entry, none, or one of the two chosen alike.
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Entry,
        Zero,
        Either,
    }
    use Kind::*;
    let mut tests = crate::structure::Set::default();
    if p.thread_counts {
        return tests;
    }
    let wide = p.wave64;
    let dwords = 1 + u8::from(wide);
    let width = if wide { "_b64" } else { "_b32" };
    let input = |r: u8| p.inputs.iter().find(|i| i.0 == Reg::S(r)).map(|i| i.1);
    // Such masks by low dword: the high one (the low one again in wave32) and the kind.
    let mut masks: crate::structure::Map<Value, (Value, Kind)> = Default::default();
    let Some(lo) = input(EXEC) else { return tests };
    let Some(hi) = (if wide { input(EXEC + 1) } else { Some(lo) }) else { return tests };
    masks.insert(lo, (hi, Entry));
    let pair = |at: &[(Reg, Value)], code: u8| -> Option<(Value, Value)> {
        let lo = at.iter().find(|r| r.0 == Reg::S(code))?.1;
        Some((lo, if wide { at.iter().find(|r| r.0 == Reg::S(code + 1))?.1 } else { lo }))
    };
    let kind = |masks: &crate::structure::Map<Value, (Value, Kind)>, inst: &Inst, code: u8| {
        let (lo, hi) = pair(&inst.reads, code)?;
        masks.get(&lo).filter(|m| m.0 == hi).map(|m| m.1)
    };
    let and = |a: Kind, b: Kind| match (a, b) {
        (Zero, _) | (_, Zero) => Zero,
        (Entry, Entry) => Entry,
        _ => Either,
    };
    let not = |a: Kind| match a {
        Entry => Zero,
        Zero => Entry,
        Either => Either,
    };
    let or = |a: Kind, b: Kind| not(and(not(a), not(b)));
    let xor = |a: Kind, b: Kind| match (a, b) {
        (Zero, x) | (x, Zero) => x,
        (Entry, Entry) => Zero,
        _ => Either,
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    for &b in &order {
        let block = &p.blocks[b];
        // A join of the same kind on every edge, Entry or Zero: whichever edge a wave takes.
        for phi in &block.phis {
            let Reg::S(r) = phi.reg else { continue };
            let hi_phi = if wide { block.phis.iter().find(|q| q.reg == Reg::S(r + 1)) } else { Some(phi) };
            let Some(hi_phi) = hi_phi else { continue };
            let kinds: Option<Vec<Kind>> = phi
                .args
                .iter()
                .zip(&hi_phi.args)
                .map(|(lo, hi)| masks.get(lo).filter(|m| m.0 == *hi).map(|m| m.1))
                .collect();
            if let Some(k) = kinds.and_then(|k| k.first().copied().filter(|&f| f != Either && k.iter().all(|&x| x == f))) {
                masks.insert(phi.value, (hi_phi.value, k));
            }
        }
        for inst in &block.insts {
            let Fields::Sop { dst, src, imm: None } = &inst.fields else { continue };
            let operand = |masks: &crate::structure::Map<Value, (Value, Kind)>, op: &gfx10::Operand| match *op {
                gfx10::Operand::Const(128) | gfx10::Operand::Literal(0) => Some(Zero),
                gfx10::Operand::Scalar { code, dwords: d } if d == dwords => kind(masks, inst, code),
                _ => None,
            };
            let srcs: Option<Vec<Kind>> = src.iter().map(|o| operand(&masks, o)).collect();
            let name = inst.name();
            let cmp = if wide { ["s_cmp_eq_u64", "s_cmp_lg_u64"] } else { ["s_cmp_eq_u32", "s_cmp_lg_u32"] };
            if cmp.contains(&name) {
                if srcs.is_some_and(|k| k.len() == 2) {
                    tests.extend(inst.write(Reg::Scc));
                }
                continue;
            }
            let Some(base) = name.strip_suffix(width) else { continue };
            let Some(gfx10::Operand::Scalar { code, dwords: d }) = *dst else { continue };
            if d != dwords {
                continue;
            }
            let put = |masks: &mut crate::structure::Map<Value, (Value, Kind)>, code: u8, k: Kind| {
                if let Some((lo, hi)) = pair(&inst.writes, code) {
                    masks.insert(lo, (hi, k));
                }
            };
            if let Some(op) = base.strip_suffix("_saveexec") {
                // `dst` takes the old EXEC, whatever the source.
                let Some(exec) = kind(&masks, inst, EXEC) else { continue };
                if let Some([k]) = srcs.as_deref() {
                    let new = match op {
                        "s_and" => Some(and(*k, exec)),
                        "s_or" => Some(or(*k, exec)),
                        "s_andn2" => Some(and(*k, not(exec))),
                        "s_xor" => Some(xor(*k, exec)),
                        _ => None,
                    };
                    if let Some(new) = new {
                        put(&mut masks, EXEC, new);
                        tests.extend(inst.write(Reg::Scc));
                    }
                }
                put(&mut masks, code, exec);
                continue;
            }
            let Some(k) = srcs else { continue };
            let made = match (base, k.as_slice()) {
                ("s_mov", &[a]) => a,
                ("s_and", &[a, b]) => and(a, b),
                ("s_or", &[a, b]) => or(a, b),
                ("s_andn2", &[a, b]) => and(a, not(b)),
                ("s_xor", &[a, b]) => xor(a, b),
                ("s_cselect", &[a, b]) if inst.read(Reg::Scc).is_some_and(|c| !split.contains(&c)) => {
                    if a == b { a } else { Either }
                }
                _ => continue,
            };
            put(&mut masks, code, made);
            if !matches!(base, "s_mov" | "s_cselect") {
                tests.extend(inst.write(Reg::Scc));
            }
        }
    }
    tests
}

/// The offset of a branch whose condition is not a uniform (SCC) value alone.
fn divergent(p: &Program, st: &Structured) -> Option<usize> {
    (0..p.blocks.len()).find_map(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return None };
        let lanes = st.bools.support(when).iter().any(|a| !matches!(a, Atom::Uniform(_)));
        lanes.then(|| p.blocks[b].insts.last().map_or(0, |i| i.machine.offset))
    })
}

/// A lockstep branch on a value a vector instruction gives each lane (or each host wave) its own of.
pub(crate) const LANE_SOURCE: &str =
    "a branch in lockstep on a scalar a vector instruction writes per lane";
/// The same, of a waterfall loop's first-lane read (each thread reads its own descriptor dword).
pub(crate) const WATERFALL_SOURCE: &str =
    "a branch in lockstep on a waterfall loop's first-lane read, each lane's own";
/// The same, of a VGPR read on entry.
pub(crate) const VECTOR_INPUT: &str = "a branch in lockstep on a vector input";

/// The first branch whose SCC can differ between the threads of a lockstep group, which would
/// split them at the next barrier, with where that comes from: a value is the same in every thread
/// when it comes from scalar inputs, a lane mask (its number is the ballot), `v_readlane_b32` of a
/// lane that is (the exchange), `v_readfirstlane_b32` outside a waterfall loop (the wide EXEC's
/// first lane), or scalar ALU and uniform scalar loads (`s_load_*`, `s_buffer_load_*`) on such
/// values. `waterfall` are the first-lane reads a waterfall loop keeps per lane.
pub(crate) fn split_branch(
    p: &Program,
    st: &Structured,
    waterfall: &[Value],
) -> Option<(usize, &'static str)> {
    let mut bad: crate::structure::Map<Value, (usize, &'static str)> = Default::default();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::V(_)) {
            bad.insert(v, (0, VECTOR_INPUT));
        }
    }
    let mask = |v: &Value| st.masks.contains_key(v) || st.highs.contains_key(v);
    // Grows to a fixpoint: a value is split if what it is made from is.
    loop {
        let n = bad.len();
        for block in &p.blocks {
            for phi in &block.phis {
                if !bad.contains_key(&phi.value)
                    && let Some(&why) = phi.args.iter().find_map(|a| bad.get(a))
                {
                    bad.insert(phi.value, why);
                }
            }
            for inst in &block.insts {
                let offset = inst.machine.offset;
                let from_reads = |bad: &crate::structure::Map<Value, (usize, &'static str)>| {
                    inst.reads
                        .iter()
                        .filter(|r| !matches!(r.0, Reg::V(_)))
                        .find_map(|r| bad.get(&r.1).copied())
                };
                let scalar = (matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. })
                    || uniform_smem(inst))
                    && !inst.name().starts_with("s_getreg");
                for &(reg, w) in &inst.writes {
                    if matches!(reg, Reg::V(_)) || bad.contains_key(&w) || mask(&w) {
                        continue;
                    }
                    let why = match inst.name() {
                        _ if scalar => from_reads(&bad),
                        "v_readfirstlane_b32" if waterfall.contains(&w) => Some((offset, WATERFALL_SOURCE)),
                        "v_readfirstlane_b32" => None,
                        // A malformed/vector selector cannot elect a console-wide scalar.
                        "v_readlane_b32" if matches!(&inst.fields, Fields::Valu(v)
                            if matches!(v.src.get(1), Some(gfx10::Operand::Vector { .. }))) => Some((offset, LANE_SOURCE)),
                        // The lane is a scalar; the value comes through the exchange.
                        "v_readlane_b32" => from_reads(&bad),
                        _ => Some((offset, LANE_SOURCE)),
                    };
                    if let Some(why) = why {
                        bad.insert(w, why);
                    }
                }
            }
        }
        if bad.len() == n {
            break;
        }
    }
    (0..p.blocks.len()).find_map(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return None };
        st.bools.support(when).iter().find_map(|a| match a {
            Atom::Uniform(scc) => bad.get(scc).copied(),
            _ => None,
        })
    })
}

/// `p` with each branch on EXEC or VCC (`s_cbranch_execz` and the like) made a compare of the
/// whole mask with 0 (64-bit, or 32-bit in a 32-lane program) and a branch on its SCC.
pub(crate) fn branches(p: &Program) -> Program {
    let mut q = p.clone();
    let mut next = max_value(p).map_or(0, |v| v.0 + 1);
    for block in &mut q.blocks {
        if !matches!(block.exit, Exit::Branch { .. }) {
            continue;
        }
        let Some(last) = block.insts.last() else { continue };
        let (reg, eq) = match last.name() {
            "s_cbranch_execz" => (EXEC, true),
            "s_cbranch_execnz" => (EXEC, false),
            "s_cbranch_vccz" => (VCC, true),
            "s_cbranch_vccnz" => (VCC, false),
            _ => continue,
        };
        // The mask's dwords: one in a 32-lane program.
        let dwords = reg..=reg + u8::from(p.wave64);
        let Some(mask) = dwords.map(|r| Some((Reg::S(r), last.read(Reg::S(r))?))).collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let scc = Value(next);
        next += 1;
        // s_cmp_eq_u64 / s_cmp_lg_u64 reg, 0 (or _u32); s_cbranch_scc1, the branch's distance kept.
        let op = if p.wave64 { 0x12 } else { 0x06 } + u8::from(!eq);
        let cmp = 0xBF00_8000 | u32::from(op) << 16 | u32::from(reg);
        let branch = 0xBF85_0000 | last.machine.words[0] & 0xFFFF;
        let offset = last.machine.offset;
        let made = |word: u32, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>| {
            let mut machine = gfx10::decode(&[word, 0xBF81_0000].map(u32::to_le_bytes).concat())
                .ok()?
                .swap_remove(0);
            machine.offset = offset;
            machine.words[0] = word;
            let fields: Fields = machine.fields(p.wave64);
            Some(Inst { machine, fields, reads, writes })
        };
        // The distance decodes from offset 0: made at a distance of 0, then given the branch's.
        let Some(cmp) = made(cmp, mask, vec![(Reg::Scc, scc)]) else { continue };
        let Some(mut br) = made(0xBF85_0000, vec![(Reg::Scc, scc)], vec![]) else { continue };
        br.machine.words[0] = branch;
        br.fields = br.machine.fields(p.wave64);
        block.insts.pop();
        block.insts.extend([cmp, br]);
    }
    q
}

/// Where lockstep LDS takes group barriers, by block and instruction (a barrier goes before the
/// instruction; at the block's length, after its last): around each LDS write, so what one host
/// wave writes is seen by the other's next read, and neither writes over what the other has yet to
/// read. Every thread reaches each one, so they sit outside the guards.
pub(crate) fn lds_barriers(p: &Program) -> crate::structure::Set<(usize, usize)> {
    let mut at = crate::structure::Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let n = inst.name();
            let reads = n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.contains("permute");
            if matches!(inst.fields, Fields::Ds { .. }) && !reads {
                at.extend([(b, i), (b, i + 1)]);
            }
        }
    }
    at
}

fn max_value(p: &Program) -> Option<Value> {
    let insts = p.blocks.iter().flat_map(|b| &b.insts);
    let regs = insts.flat_map(|i| i.reads.iter().chain(&i.writes).map(|r| r.1));
    let phis = p.blocks.iter().flat_map(|b| &b.phis).flat_map(|f| f.args.iter().copied().chain([f.value]));
    regs.chain(phis).chain(p.inputs.iter().map(|r| r.1)).filter(|v| v.0 != u32::MAX).max()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{RootParam, RootType};
    use crate::resource::tests::WATERFALL_FETCHED_WAVE64;

    /// The waterfall's structured lockstep form and the first-lane reads it keeps per lane.
    fn check(words: &[u32]) -> Option<(usize, &'static str)> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fast = crate::ir::build(&code, true, 256).unwrap();
        let p = branches(&fast);
        let st = structure::lockstep(&p).unwrap();
        let table = |user_data| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let fast_st = structure::structure(&fast).unwrap();
        let res =
            crate::resource::track(&fast, &[table(0), table(1)], HwStage::Cs, Some(&fast_st)).unwrap();
        assert!(!res.waterfall.reads.is_empty(), "the waterfall is found");
        split_branch(&p, &st, &res.waterfall.reads)
    }

    #[test]
    fn a_waterfall_alone_keeps_every_branch_uniform() {
        // Its loop tests EXEC, the wide mask: the same in every thread.
        assert_eq!(check(WATERFALL_FETCHED_WAVE64), None);
    }

    #[test]
    fn a_branch_on_a_waterfall_read_would_split_the_halves_and_is_refused() {
        // After the loop, a branch on the descriptor dword the last trip read: in lockstep each
        // lane read its own, so threads would take different ways and miss each other's barriers.
        let mut w = WATERFALL_FETCHED_WAVE64.to_vec();
        let end = w.len() - 1;
        w.splice(
            end..end,
            [
                0xBF06_800C, // s_cmp_eq_u32 s12, 0
                0xBF85_0001, // s_cbranch_scc1 1
                0x7E1A_0280, // v_mov_b32 v13, 0
            ],
        );
        let (offset, what) = check(&w).expect("refused");
        assert_eq!(what, WATERFALL_SOURCE);
        assert_eq!(offset, 0x3c, "the first-lane read of s12");
    }

    #[test]
    fn smem_non_loads_are_split_across_group_and_refused_in_lockstep_branches() {
        let cs = crate::native::ComputeIo {
            rsrc2: 1 << 15 | 8 << 1, // 8 user SGPRs (s0..s7)
            threads: [128, 1, 1],
        };
        let run = |smem: &[u32]| {
            let mut w = smem.to_vec();
            w.extend([
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xBF06_800C, // s_cmp_eq_u32 s12, 0
                0xBF85_0001, // s_cbranch_scc1 +1
                0xBF8A_0000, // s_barrier
                0xBF8A_0000, // s_barrier
                0xBF81_0000, // s_endpgm
            ]);
            let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let fast = crate::ir::build(&code, true, 16).unwrap();
            let q = branches(&fast);
            let st = structure::lockstep(&q).unwrap();
            let once = crate::emit::lower::once_blocks(&q);
            let split = group_split(&q, &st, &cs, &mut OnceAbove::new(&q, &st, &once));
            let scc = q.blocks[0]
                .insts
                .iter()
                .find(|i| i.name() == "s_cmp_eq_u32")
                .and_then(|i| i.write(Reg::Scc))
                .unwrap();
            let group_ok = group_blocks(&q, &st, &cs, &crate::emit::lower::once_blocks(&q))[1];
            let branch = split_branch(&q, &st, &[]);
            (split.contains(&scc), group_ok, branch)
        };

        // Uniform SMEM loads (`s_load_dword`, `s_buffer_load_dword`) keep SCC group-uniform and
        // pass `split_branch`.
        assert_eq!(run(&[0xF400_0300, 0xFA00_0000]), (false, true, None));
        assert_eq!(run(&[0xF420_0300, 0xFA00_0000]), (false, true, None));

        // Per-wave, scratch, timer and atomic SMEM (`s_get_waveid_in_workgroup`,
        // `s_scratch_load_dword`, `s_memtime`, `s_buffer_atomic_add ... glc`) differ across waves
        // and host halves: marked split in `group_split` and refused in `split_branch`.
        for words in [
            [0xF4A8_0300u32, 0xFA00_0000], // s_get_waveid_in_workgroup s12
            [0xF414_0300, 0xFA00_0000],    // s_scratch_load_dword s12, s[0:1], 0
            [0xF490_0300, 0xFA00_0000],    // s_memtime s[12:13]
        ] {
            assert_eq!(run(&words), (true, false, Some((0, LANE_SOURCE))));
        }

        // `s_buffer_atomic_add` is not yet built by `ir::build`; verify `group_split` and
        // `split_branch` directly once an IR node carries its decoded `Fields::Smem`.
        let w = [
            0xF420_0300u32,
            0xFA00_0000, // s_buffer_load_dword s12, s[0:3], 0 (placeholder for IR SSA)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF06_800C, // s_cmp_eq_u32 s12, 0
            0xBF85_0001, // s_cbranch_scc1 +1
            0xBF8A_0000, // s_barrier
            0xBF8A_0000, // s_barrier
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fast = crate::ir::build(&code, true, 16).unwrap();
        let mut q = branches(&fast);
        let st = structure::lockstep(&q).unwrap();
        let atomic_bytes: Vec<u8> = [0xF509_0300u32, 0xFA00_0000, 0xBF81_0000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let machine = gfx10::decode(&atomic_bytes).unwrap().swap_remove(0);
        assert_eq!(machine.name(), Some("s_buffer_atomic_add"));
        q.blocks[0].insts[0].fields = machine.fields(true);
        q.blocks[0].insts[0].machine = machine;
        let scc = q.blocks[0]
            .insts
            .iter()
            .find(|i| i.name() == "s_cmp_eq_u32")
            .and_then(|i| i.write(Reg::Scc))
            .unwrap();
        let once = crate::emit::lower::once_blocks(&q);
        assert!(group_split(&q, &st, &cs, &mut OnceAbove::new(&q, &st, &once)).contains(&scc));
        assert!(!group_blocks(&q, &st, &cs, &crate::emit::lower::once_blocks(&q))[1]);
        assert_eq!(split_branch(&q, &st, &[]), Some((0, LANE_SOURCE)));
    }

    /// The console compiler's form of a branch on a value the whole group shares, after a
    /// lane-masked region (0452fc2d2e2fc4c3 and two more, #331): `s_cselect_b64 s[6:7], exec, 0`
    /// on a user SGPR's compare, `s_and_b64 vcc, exec, s[6:7]`, `s_cbranch_vccz` past a barrier.
    /// With EXEC back to what each wave started with, the mask is zero in every wave or in none,
    /// so a group of two wave64s reaches the barrier alike, also where EXEC is a join of two
    /// copies of it. With EXEC still the lanes below 5, the second wave's mask is zero while the
    /// first one's is not: refused.
    #[test]
    fn a_mask_branch_on_a_shared_value_reaches_a_barrier_alike() {
        let cs = crate::native::ComputeIo { rsrc2: 1 << 15 | 5 << 1, threads: [128, 1, 1] };
        let alike_by = |head: &[u32], select: u32| {
            let mut w = head.to_vec();
            w.extend([
                0xBF06_8004, // s_cmp_eq_u32 s4, 0 (a user SGPR)
                select,      // s_cselect_b64 s[6:7], exec, 0
                0x87EA_067E, // s_and_b64 vcc, exec, s[6:7]
                0xBF86_0001, // s_cbranch_vccz +1
                0xBF8A_0000, // s_barrier
                0xBF8A_0000, // s_barrier
                0xBF81_0000, // s_endpgm
            ]);
            let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let q = branches(&crate::ir::build(&code, true, 16).unwrap());
            let st = structure::lockstep(&q).unwrap();
            let out = group_blocks(&q, &st, &cs, &crate::emit::lower::once_blocks(&q));
            (0..q.blocks.len())
                .filter(|&b| q.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .all(|b| out[b])
        };
        let alike = |head: &[u32]| alike_by(head, 0x8586_807E);
        let saved = [
            0x7D88_0085, // v_cmp_gt_u32 vcc, 5, v0
            0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        ];
        assert!(alike(&saved));
        // EXEC a join of itself and of a copy restored after a `v_cmpx` the group may skip.
        let joined = [
            0xBF06_8104, // s_cmp_eq_u32 s4, 1
            0xBF85_0003, // s_cbranch_scc1 JOIN
            0xBE82_047E, // s_mov_b64 s[2:3], exec
            0x7DA8_0085, // v_cmpx_gt_u32 exec, 5, v0
            0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        ];
        assert!(alike(&joined));
        assert!(alike(&[]));
        // EXEC left at the lanes below 5.
        assert!(!alike(&saved[..3]));
        // The lanes below 5 (`vcc`) chosen in place of EXEC: s_cselect_b64 s[6:7], vcc, 0.
        assert!(!alike_by(&saved, 0x8586_806A));
    }

}

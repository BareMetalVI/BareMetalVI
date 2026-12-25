//! A walk whose own code of a candidate stays: the host query feeds it.
//!
//! [`super::substitute`] takes a walk out whole, which a walk with code of
//! the program's own in it (a candidate's alpha test) or one that does not
//! commit the nearest triangle (it keeps the front faces' and the back
//! faces' apart) does not allow. Such a walk keeps what it does with a
//! triangle and loses the rest:
//!
//! * the **triangle code** is the part of the loop a node pointer's kind
//!   below 4 lets in (`v_cmpx_gt_u32 exec, 4, kind`, to the join that puts
//!   EXEC back): the walk's test of t against the ray, its cull and opacity
//!   tests, the program's code of a candidate and the commit, all in the
//!   walk's own registers;
//! * everything else in the loop (the stack, the box and instance nodes,
//!   the ray in the instance's space) is the host's.
//!
//! The loop that is left makes one pass a candidate. Before it one
//! instruction traces ([`Candidates::trace`]). Each pass begins with one
//! that steps the query ([`Query::at`]) and writes what the triangle code
//! reads of the walk ([`Fed`]) as a triangle node of the console's would
//! leave it: the node test's four dwords (t, 1 or -1 by the facing, the
//! barycentrics), a triangle's kind, node pointers that are not 0, a node
//! word that says not opaque. The triangle code runs as it is. Then one
//! instruction ([`Candidates::commit`]) commits the candidate on the host
//! where the walk shortened its extent to the candidate's t, and says
//! whether the lane goes round again.
//!
//! A host query commits an opaque triangle itself, with no candidate. When
//! the query has no more candidates and its committed hit is nearer than
//! the walk's extent, one last pass feeds that hit as an opaque triangle,
//! which the walk's code commits without its candidate code.
//!
//! What the loop leaves is then in the walk's own registers, as the
//! program's code after it reads them; a register only the walk's lost
//! parts wrote keeps its value on entry or a constant ([`Role`]).
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), `crates/winmac-shader/src/ir/sites/feed.rs`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::{
    Field, Flow, Level, Made, Query, Role, Site, TMin, Traced, Word, copies, instance_choice, is_mask, node_pointers,
    node_reads, traced,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, EXEC, Exit, Inst, Program, Reg, Value, rebuilt};

/// What the stepping instruction writes in a register the triangle code
/// reads of the walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fed {
    /// A result dword of the node test: 0 t times the sign, 1 the sign (1.0
    /// a front face, -1.0 a back face), 2 and 3 the barycentrics times it.
    Dword(u8),
    /// The node pointer's kind: 0, a triangle; 7 where there is no
    /// candidate, which the triangle code is not entered for.
    Kind,
    /// A node pointer: 1 while the pass has a triangle, 0 when the walk is
    /// over.
    Pointer,
    /// A dword of the triangle node's words from +48: 0 the geometry's
    /// index above the low byte, with the opaque bit (0 for a candidate, 1
    /// for the last pass's committed hit); 1 and 2 the primitive's index;
    /// 3 the order of the vertices as stored.
    Node(u8),
    /// The walk's word of the instance: its contribution to the hit group
    /// index from bit 7; the facing, cull and opacity bits below 0, which
    /// the host has applied.
    Instance,
}

/// The mask a query is traced with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mask {
    Fixed(u8),
    /// A register's low byte, from before the walk.
    Register(Reg),
}

/// What [`feed`] leaves of a walk, for the lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidates {
    /// The code offsets of the tracing and the committing instructions.
    pub trace: usize,
    pub commit: usize,
    /// The ray's registers at the trace: extent, origin, direction.
    pub ray: [Reg; 7],
    pub t_min: Option<Reg>,
    pub mask: Mask,
    /// Dynamic `RayFlags` register (bits 9:0), if not fixed at compile time.
    pub flags: Option<Reg>,
    /// What the stepping instruction writes, in the order of its writes
    /// (after them [`SCRATCH`]).
    pub fed: Vec<(Reg, Fed)>,
    /// The constants the tracing instruction writes.
    pub fixed: Vec<(Reg, u32)>,
    /// The registers it writes a scalar register's value to (a count of
    /// passes, as on entry): register, scalar.
    pub copied: Vec<(Reg, Reg)>,
    /// The scalar registers the tracing instruction writes the query's
    /// node pointer to (an instance's, which a walk of two node tests keeps
    /// for the whole wave).
    pub pointers: Vec<Reg>,
    /// The register the latch reads and the value that goes round again.
    pub state: (Reg, u32),
    /// The triangle code writes the state itself (a walk that ends a lane
    /// at its first commit): the committing instruction leaves it in a
    /// pass with a candidate, and ends the lane in any other.
    pub state_kept: bool,
    /// Registers the latch tests for a node still to walk: the committing
    /// instruction writes 1.
    pub more: Vec<Reg>,
    /// The loads inside the loop of the candidate's fields, by code offset.
    pub fields: Vec<(usize, Field)>,
    /// The first-lane reads and scalar loads of the triangle code, by code offset. A walk of two
    /// node tests has its whole wave in one instance, so the title reads that instance's data once
    /// a wave; the lanes of a query have candidates of different instances and read each its own.
    pub own: Vec<usize>,
}

/// The register the stepping instruction leaves the pass's kind in for the
/// committing one: 0 no candidate, 1 a candidate, 2 the committed hit fed
/// as the last pass; above the low two bits, how many candidates there were. No program has this
/// many VGPRs.
pub const SCRATCH: Reg = Reg::V(255);

fn scalar(o: Option<&Operand>) -> Option<u8> {
    match o {
        Some(Operand::Scalar { code, .. }) => Some(*code),
        _ => None,
    }
}

/// `s_mov exec, s<y>`: y.
pub(super) fn puts_exec_back(inst: &Inst) -> Option<u8> {
    let Fields::Sop { dst, src, .. } = &inst.fields else { return None };
    (matches!(inst.name(), "s_mov_b32" | "s_mov_b64") && scalar(dst.as_ref()) == Some(EXEC))
        .then(|| scalar(src.first()))
        .flatten()
        .filter(|c| *c < 104)
}

/// `s_mov s<y>, exec`: y.
fn keeps_exec(inst: &Inst) -> Option<u8> {
    let Fields::Sop { dst, src, .. } = &inst.fields else { return None };
    (matches!(inst.name(), "s_mov_b32" | "s_mov_b64") && scalar(src.first()) == Some(EXEC))
        .then(|| scalar(dst.as_ref()))
        .flatten()
        .filter(|c| *c < 104)
}

/// `s_mov s<y>, exec` or `s_and_saveexec s<y>, ...`: y.
fn saves_exec(inst: &Inst) -> Option<u8> {
    if let Some(y) = keeps_exec(inst) {
        return Some(y);
    }
    let Fields::Sop { dst, .. } = &inst.fields else { return None };
    matches!(inst.name(), "s_and_saveexec_b32" | "s_and_saveexec_b64")
        .then(|| scalar(dst.as_ref()))
        .flatten()
        .filter(|c| *c < 104)
}

/// `s_andn2 exec, s<y>, exec`: y.
pub(super) fn flips_exec(inst: &Inst) -> Option<u8> {
    let Fields::Sop { dst, src, .. } = &inst.fields else { return None };
    (matches!(inst.name(), "s_andn2_b32" | "s_andn2_b64")
        && scalar(dst.as_ref()) == Some(EXEC)
        && scalar(src.get(1)) == Some(EXEC))
        .then(|| scalar(src.first()))
        .flatten()
        .filter(|c| *c < 104)
}

/// Whether the walk `site` is one for [`feed`] and not [`super::substitute`]:
/// it has code of the program's own, or chooses by the face it met.
pub fn fed(p: &Program, site: &Site) -> bool {
    site.blocks.iter().any(|&b| {
        p.blocks[b].insts.iter().any(|inst| match &inst.fields {
            Fields::Image { .. } => !super::is_test(inst.name()),
            Fields::Buffer { .. } => true,
            Fields::Valu(v) => {
                inst.name().starts_with("v_cmp") && v.src.iter().any(|o| matches!(super::constant(o), Some(0xFE | 0xFF)))
            }
            _ => false,
        })
    })
}

/// The level of the node pointer `v` holds, if it is one: back through the
/// joins and copies to the pointers the node test was given
/// (`pointers`), by the choices on a node's kind ([`instance_choice`]).
fn pointer_level(
    p: &Program,
    flow: &Flow,
    body: &BTreeSet<usize>,
    pointers: &HashMap<Value, Level>,
    v: Value,
) -> Option<Level> {
    let mut levels = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut work: Vec<(Value, Option<Level>)> = vec![(v, None)];
    while let Some((x, told)) = work.pop() {
        if !seen.insert((x, told)) {
            continue;
        }
        if seen.len() > 4096 {
            return None;
        }
        if let Some(&level) = pointers.get(&x) {
            levels.insert(if level == Level::Either { told.unwrap_or(level) } else { level });
            continue;
        }
        match flow.made.get(&x) {
            None => {}
            Some(&Made::Phi(b, _)) | Some(&Made::Inst(b, _)) if !body.contains(&b) => {}
            Some(&Made::Phi(b, k)) => work.extend(p.blocks[b].phis[k].args.iter().map(|&a| (a, told))),
            Some(&Made::Inst(b, i)) => {
                let inst = &p.blocks[b].insts[i];
                if !copies(inst.name()) {
                    return None;
                }
                // Not the register's old value, which only the lanes the
                // copy did not run in keep.
                let choice = instance_choice(p, flow, inst);
                let ops = &flow.operands[&(b, i)];
                for (r, y) in &inst.reads {
                    let mask = matches!(r, Reg::S(_)) && inst.name() == "v_cndmask_b32" && is_mask(inst, *r);
                    if !ops.contains(y) || matches!(r, Reg::S(EXEC) | Reg::S(127) | Reg::Scc) || mask {
                        continue;
                    }
                    let level = match choice {
                        Some((node, _)) if node == *y => Some(Level::Top),
                        Some((_, other)) if other == *y => Some(Level::Bottom),
                        _ => told,
                    };
                    work.push((*y, level));
                }
                // A constant a copy hands on: 0, no such node.
                let zero = match &inst.fields {
                    Fields::Valu(valu) => valu.src.iter().all(|o| super::constant(o).is_none_or(|k| k == 0)),
                    Fields::Sop { src, .. } => src.iter().all(|o| super::constant(o).is_none_or(|k| k == 0)),
                    _ => true,
                };
                if !zero {
                    return None;
                }
            }
        }
    }
    let mut levels = levels.into_iter();
    match (levels.next(), levels.next()) {
        (Some(level), None) => Some(level),
        _ => None,
    }
}

/// The shape of a walk [`feed`] takes: its way round and its triangle code.
///
/// A walk of one node test for both levels is one loop of the lanes. A walk
/// of two has the top level's loop, which the whole wave takes with the
/// instance in scalar registers, and inside it the bottom level's loop of
/// the lanes: the way round and the triangle code are that loop's.
struct Shape {
    /// The node test the triangle code follows.
    test: super::Test,
    back: usize,
    latch: usize,
    /// The scalar register the latch puts EXEC back from, and the one it
    /// keeps the lanes still walking in.
    kept: u8,
    walking: u8,
    state: (Reg, u32),
    /// `true` when the latch tests an explicit state register
    /// (`v_cmp*_ne_u32`); `false` when it tests the next-node pointer directly
    /// (`v_cmp_gt_i32 _, 1, v_next`).
    has_state: bool,
    /// The gate's block, the index of its compare there, and the register
    /// of the kind it compares.
    gate: usize,
    at: usize,
    kind: Reg,
    join: usize,
    first: usize,
    region: BTreeSet<usize>,
    /// Where the walk leaves to, and its ways out that only jump there
    /// and go with it.
    place: usize,
    dropped: BTreeSet<usize>,
}

fn shape(p: &Program, site: &Site) -> Result<Shape, &'static str> {
    let outer: BTreeSet<usize> = site.blocks.iter().copied().collect();
    let Some(&test) = site.tests.last() else { return Err("a walk with no node test") };
    if site.tests.len() > 2 {
        return Err("a walk of more than two node tests with code of the program's own in it");
    }
    // The loop of the lanes: the walk's own, or of two node tests the
    // smallest loop inside it that holds the second.
    let (head, body) = if site.tests.len() == 1 {
        (site.entry, outer.clone())
    } else {
        let idom = super::dominators(p);
        let inner = super::loops(p, &idom)
            .into_iter()
            .filter(|(h, b)| *h != site.entry && b.contains(&test.block) && b.is_subset(&outer))
            .min_by_key(|(_, b)| b.len());
        let Some(inner) = inner else { return Err("a walk of two node tests with no loop of the lanes") };
        inner
    };
    // The way round: the latch, then a block that makes EXEC the lanes
    // still walking, then the head.
    let mut round = p.blocks[head].preds.iter().copied().filter(|q| body.contains(q));
    let (Some(back), None) = (round.next(), round.next()) else {
        return Err("a walk with more than one way round");
    };
    let [latch] = p.blocks[back].preds[..] else {
        return Err("a walk whose way round is joined");
    };
    let Exit::Branch { taken, not_taken: out } = p.blocks[latch].exit else {
        return Err("a walk whose latch does not branch");
    };
    if taken != back || !body.contains(&latch) || body.contains(&out) || back == head || latch == head {
        return Err("a walk with ways out this reading does not take");
    }
    if !p.blocks[back].insts.iter().all(|i| matches!(i.fields, Fields::Sop { .. })) {
        return Err("a walk whose way round is not EXEC's alone");
    }
    // The latch puts back the EXEC the pass had, and takes the lanes that
    // leave out of the register of those still walking.
    let Some(kept) = p.blocks[latch].insts.first().and_then(puts_exec_back) else {
        return Err("a walk whose latch does not put EXEC back");
    };
    let walking = p.blocks[latch].insts.iter().find_map(|inst| {
        let Fields::Sop { dst, src, .. } = &inst.fields else { return None };
        (matches!(inst.name(), "s_andn2_b32" | "s_andn2_b64") && scalar(src.get(1)) == Some(EXEC) && scalar(dst.as_ref()) == scalar(src.first()))
            .then(|| scalar(dst.as_ref()))
            .flatten()
    });
    let Some(walking) = walking else {
        return Err("a walk whose latch does not take the lanes that leave out of a register");
    };
    // The lanes that go round: those whose state is `go`, or (when a walk
    // has no separate state register) whose next node pointer is still >= 1.
    let state = p.blocks[latch].insts.iter().find_map(|inst| {
        let Fields::Valu(v) = &inst.fields else { return None };
        if !matches!(inst.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32") {
            return None;
        }
        match (v.src.first()?, v.src.get(1)?) {
            (k, Operand::Vector { reg, .. }) => Some(((Reg::V(*reg), super::constant(k)?), true)),
            _ => None,
        }
    });
    let state = state.or_else(|| {
        p.blocks[latch].insts.iter().find_map(|inst| {
            let Fields::Valu(v) = &inst.fields else { return None };
            if inst.name() != "v_cmp_gt_i32" {
                return None;
            }
            match (v.src.first()?, v.src.get(1)?) {
                (k, Operand::Vector { reg, .. }) if super::constant(k) == Some(1) => Some(((Reg::V(*reg), 1u32), false)),
                _ => None,
            }
        })
    });
    let Some((mut state, has_state)) = state else {
        return Err("a walk whose latch does not test a state");
    };
    // (Where the latch first makes that of the state and its cap on the
    // passes, `tested = capped ? 0 : state`, the state is the register it
    // is made of.)
    if has_state {
        for inst in &p.blocks[latch].insts {
            let Fields::Valu(v) = &inst.fields else { continue };
            if inst.name() == "v_cndmask_b32"
                && inst.write(state.0).is_some()
                && v.src.first().and_then(super::constant) == Some(0)
                && let Some(Operand::Vector { reg, .. }) = v.src.get(1)
            {
                state.0 = Reg::V(*reg);
                break;
            }
        }
    }
    // The triangle code's gate: the node's kind below 4, or of a walk of
    // two node tests not 7 (its box nodes are taken before).
    let gates = |name: &str, k: u32| {
        let mut gates = Vec::new();
        for &b in &body {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let Fields::Valu(v) = &inst.fields else { continue };
                if inst.name() == name
                    && v.src.first().and_then(super::constant) == Some(k)
                    && let Some(Operand::Vector { reg, .. }) = v.src.get(1)
                {
                    gates.push((b, i, Reg::V(*reg)));
                }
            }
        }
        gates
    };
    let found = match gates("v_cmpx_gt_u32", 4)[..] {
        [one] => Some(one),
        [] => match gates("v_cmpx_ne_u32", 7)[..] {
            [one] => Some(one),
            _ => None,
        },
        _ => None,
    };
    let Some((gate, at, kind)) = found else {
        return Err("a walk with no one gate of its triangle code");
    };
    let Exit::Branch { taken: join, not_taken: first } = p.blocks[gate].exit else {
        return Err("a walk whose triangle gate does not branch");
    };
    let gate_insts = &p.blocks[gate].insts;
    let ends = at + 2 == gate_insts.len() && matches!(gate_insts[at + 1].fields, Fields::Sopp { .. });
    let saved = at.checked_sub(1).and_then(|k| keeps_exec(&gate_insts[k]));
    if !ends || saved.is_none() || p.blocks[join].insts.first().and_then(puts_exec_back) != saved {
        return Err("a walk whose triangle gate is not kept and put back");
    }
    // The triangle code: what the gate lets in, up to the join.
    let mut region = BTreeSet::new();
    let mut work = vec![first];
    while let Some(b) = work.pop() {
        if b == join || !region.insert(b) {
            continue;
        }
        if !body.contains(&b) || b == head || b == latch || b == back || b == gate {
            return Err("a walk whose triangle code leaves by more than its join");
        }
        work.extend(p.blocks[b].exit.successors());
    }
    if region.iter().any(|&b| p.blocks[b].preds.iter().any(|q| !region.contains(q) && *q != gate)) {
        return Err("a walk whose triangle code is entered past its gate");
    }
    if site.tests.iter().any(|t| region.contains(&t.block)) {
        return Err("a walk whose node test is in its triangle code");
    }
    // The walk's ways out: one block, or blocks that only jump to one
    // place (as `substitute` takes them).
    let only_jumps = |b: usize| {
        let block = &p.blocks[b];
        block.insts.iter().all(|i| matches!(i.fields, Fields::Sopp { .. }))
            && block.preds.iter().all(|q| outer.contains(q))
            && matches!(block.exit, Exit::Jump(_))
    };
    let to = |x: usize| match p.blocks[x].exit {
        Exit::Jump(to) if only_jumps(x) && p.blocks[x].phis.is_empty() => to,
        _ => x,
    };
    let Some(&first_out) = site.exits.first() else { return Err("a walk with no way out") };
    let place = to(first_out);
    if !site.exits.iter().all(|&x| to(x) == place) {
        return Err("a walk with ways out to more than one place");
    }
    let dropped: BTreeSet<usize> = site.exits.iter().copied().filter(|&x| x != place).collect();
    let _ = out;
    Ok(Shape { test, back, latch, kept, walking, state, has_state, gate, at, kind, join, first, region, place, dropped })
}

/// `p` with the walk `site` made a loop of the host query's candidates (the
/// module notes), and that query. Why not, otherwise.
///
/// `all`: the program's walks. What only the lost code of another of them
/// reads is not read: that walk is taken too, or the program is left as
/// it is.
pub fn feed(p: &Program, site: &Site, all: &[Site]) -> Result<(Program, Query), &'static str> {
    let Some(words) = site.ray.filter(|_| site.ray_known()) else {
        return Err("a walk whose ray is not read");
    };
    let body: BTreeSet<usize> = site.blocks.iter().copied().collect();
    let head = site.entry;
    let flow = Flow::of(p);
    let mut outside = p.blocks[head].preds.iter().enumerate().filter(|(_, q)| !body.contains(q));
    let (Some((pre_at, _)), None) = (outside.next(), outside.next()) else {
        return Err("a walk entered from more than one block");
    };
    let Shape { test, back, latch, kept, walking, state, has_state, gate, at, kind, join, first, region, place, dropped } = shape(p, site)?;
    // What is lost: the loop's blocks but the triangle code, less the
    // instructions kept of them.
    let gone: BTreeSet<usize> = body.difference(&region).copied().collect();
    let mut pieces: BTreeSet<(usize, usize)> = BTreeSet::new();
    pieces.extend([(gate, at - 1), (gate, at), (gate, at + 1), (join, 0)]);
    pieces.extend((0..p.blocks[latch].insts.len()).map(|i| (latch, i)));
    pieces.extend((0..p.blocks[back].insts.len()).map(|i| (back, i)));
    let lost = |b: usize, i: usize| gone.contains(&b) && !pieces.contains(&(b, i));
    // Complement `if/else` diamonds save `EXEC` in `b_if`, branch past the
    // `if` arm to `b_flip` when empty, invert `EXEC` via `s_andn2 exec, saved,
    // exec`, and branch past the `else` arm to `b_join` when empty. Both
    // branches cannot be taken on the same wave (`saved` was non-empty on
    // entry), so the `b_if -> b_flip -> b_join` phi edge is unreachable.
    let mut dead_bypass: HashMap<(usize, usize), usize> = HashMap::new();
    for &b_join in &region {
        let Some(saved) = p.blocks[b_join].insts.first().and_then(puts_exec_back) else { continue };
        for &b_flip in &p.blocks[b_join].preds {
            if !region.contains(&b_flip)
                || !matches!(p.blocks[b_flip].exit, Exit::Branch { taken, .. } if taken == b_join)
                || !p.blocks[b_flip].insts.iter().any(|i| flips_exec(i) == Some(saved))
            {
                continue;
            }
            for &b_if in &p.blocks[b_flip].preds {
                if region.contains(&b_if)
                    && matches!(p.blocks[b_if].exit, Exit::Branch { taken, .. } if taken == b_flip)
                    && p.blocks[b_if].insts.iter().any(|i| saves_exec(i) == Some(saved))
                {
                    dead_bypass.insert((b_join, b_flip), b_if);
                }
            }
        }
    }
    // The lost instructions a value is made by, through the joins.
    let makers = |v: Value| -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        let mut seen = BTreeSet::new();
        let mut work = vec![v];
        while let Some(x) = work.pop() {
            if !seen.insert(x) || seen.len() > 4096 {
                continue;
            }
            match flow.made.get(&x) {
                Some(&Made::Phi(b, k)) => {
                    let block = &p.blocks[b];
                    for (&pred, &arg) in block.preds.iter().zip(&block.phis[k].args) {
                        if let Some(&b_if) = dead_bypass.get(&(b, pred))
                            && let Some(&Made::Phi(fb, fk)) = flow.made.get(&arg)
                            && fb == pred
                        {
                            let fblock = &p.blocks[pred];
                            for (&fp, &farg) in fblock.preds.iter().zip(&fblock.phis[fk].args) {
                                if fp != b_if {
                                    work.push(farg);
                                }
                            }
                        } else {
                            work.push(arg);
                        }
                    }
                }
                Some(&Made::Inst(b, i)) if lost(b, i) => found.push((b, i)),
                _ => {}
            }
        }
        found
    };
    let mut foreign: BTreeSet<usize> = BTreeSet::new();
    for other in all.iter().filter(|o| o.entry != site.entry) {
        let theirs = if fed(p, other) { shape(p, other).map(|s| s.region).unwrap_or_default() } else { BTreeSet::new() };
        foreign.extend(other.blocks.iter().copied().filter(|b| !theirs.contains(b) && !body.contains(b)));
    }
    // An instruction of the triangle code that only keeps the walk's lost
    // state going (the next node's pointer): what it writes nothing kept
    // inside the loop reads. It goes too.
    let mut idle: BTreeSet<(usize, usize)> = BTreeSet::new();
    let unread = |b: usize, i: usize, idle: &BTreeSet<(usize, usize)>| {
        let inst = &p.blocks[b].insts[i];
        if !matches!(inst.fields, Fields::Valu(_)) || inst.writes.is_empty() || inst.writes.iter().any(|w| !matches!(w.0, Reg::V(_))) {
            return false;
        }
        let mut seen = BTreeSet::new();
        let mut work: Vec<Value> = inst.writes.iter().map(|w| w.1).collect();
        while let Some(x) = work.pop() {
            if !seen.insert(x) {
                continue;
            }
            if seen.len() > 512 {
                return false;
            }
            for &(rb, ri) in flow.readers.get(&x).map_or(&[][..], |r| r) {
                let kept = region.contains(&rb) || pieces.contains(&(rb, ri));
                if (rb, ri) != (b, i) && kept && !idle.contains(&(rb, ri)) && flow.operands[&(rb, ri)].contains(&x) {
                    return false;
                }
            }
            for &(pb, k) in flow.joined.get(&x).map_or(&[][..], |j| j) {
                if body.contains(&pb) {
                    work.push(p.blocks[pb].phis[k].value);
                }
            }
        }
        true
    };
    let pointers = node_pointers(p, &flow, &site.tests).0;
    let test_inst = &p.blocks[test.block].insts[test.inst];
    let Fields::Image { data: Operand::Vector { reg: data, .. }, addr, .. } = &test_inst.fields else {
        return Err("a node test that is not an image instruction");
    };
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let _ = regs;
    // The ray is the first node test's: the top level's, in the program's
    // own space.
    let top = site.tests[0];
    let top_inst = &p.blocks[top.block].insts[top.inst];
    let Fields::Image { addr: top_addr, .. } = &top_inst.fields else {
        return Err("a node test that is not an image instruction");
    };
    let mut regs = Vec::new();
    for a in top_addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let after_pointer = 1 + usize::from(top.wide);
    if regs.len() < after_pointer + 7 {
        return Err("a node test's ray");
    }
    let mut ray: [Reg; 7] = std::array::from_fn(|k| Reg::V(regs[after_pointer + k]));
    // What the kept code inside the loop reads of the lost code.
    let mut fed: BTreeMap<Reg, Fed> = BTreeMap::new();
    let mut left: HashMap<Value, Level> = HashMap::new();
    let mut memo: HashMap<Value, Option<Level>> = HashMap::new();
    let mut level = |v: Value| *memo.entry(v).or_insert_with(|| pointer_level(p, &flow, &body, &pointers, v));
    let mut why = None;
    // (The latch's reads are told apart below.)
    let inside: Vec<(usize, usize)> = region
        .iter()
        .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .chain(pieces.iter().copied().filter(|x| x.0 != latch))
        .collect();
    // Scalar registers the triangle code reads of the walk: a node pointer
    // (the instance's, which a walk of two node tests keeps for the whole
    // wave), and the parts of a node's address, which only its loads of a
    // candidate's fields are made of.
    let mut scalar_pointers: BTreeSet<Reg> = BTreeSet::new();
    let mut address_parts: BTreeSet<Reg> = BTreeSet::new();
    for &(b, i) in &inside {
        let inst = &p.blocks[b].insts[i];
        if idle.contains(&(b, i)) {
            continue;
        }
        for &(reg, v) in &inst.reads {
            if matches!(reg, Reg::S(EXEC) | Reg::S(127) | Reg::Scc) || reg == state.0 && pieces.contains(&(b, i)) {
                continue;
            }
            // The old value of a register the instruction writes is not an
            // operand: nothing is computed from it.
            if !flow.operands[&(b, i)].contains(&v) {
                continue;
            }
            let from = makers(v);
            if from.is_empty() {
                continue;
            }
            if let Reg::S(_) = reg {
                if let Some(l) = level(v) {
                    left.insert(v, l);
                    scalar_pointers.insert(reg);
                    continue;
                }
                if matches!(inst.name(), "s_and_b32" | "s_add_u32" | "s_addc_u32" | "s_or_b32" | "v_add_co_u32" | "v_add_co_ci_u32") {
                    address_parts.insert(reg);
                    continue;
                }
                // The walk's word of the instance, kept for the whole wave:
                // its facing, cull and opacity bits (below bit 6), which
                // the host has applied, are 0.
                let low_bits = match &inst.fields {
                    Fields::Valu(valu) if matches!(inst.name(), "v_bfe_u32" | "v_bfe_i32") => {
                        let k = |n: usize| valu.src.get(n).and_then(super::constant);
                        matches!((k(1), k(2)), (Some(at), Some(width)) if at + width <= 6)
                    }
                    _ => false,
                };
                if low_bits {
                    address_parts.insert(reg);
                    continue;
                }
            }
            let class = if reg == kind {
                Some(Fed::Kind)
            } else if let Reg::V(r) = reg
                && (*data..*data + 4).contains(&r)
                && from.contains(&(test.block, test.inst))
            {
                // (Its other makers are the box nodes' code, which writes
                // the registers in the lanes at a box.)
                Some(Fed::Dword(r - *data))
            } else if let Some(l) = level(v) {
                left.insert(v, l);
                Some(Fed::Pointer)
            } else if from.iter().all(|&(mb, mi)| p.blocks[mb].insts[mi].name() == "global_load_dwordx4") {
                // The node's words from +48: the register's place in them.
                let (mb, mi) = from[0];
                match (&p.blocks[mb].insts[mi].fields, reg) {
                    (Fields::Flat { dst: Some(Operand::Vector { reg: d, .. }), .. }, Reg::V(r)) if r >= *d && r < *d + 4 => {
                        Some(Fed::Node(r - *d))
                    }
                    _ => None,
                }
            } else if from.iter().all(|&(mb, mi)| {
                // One dword of them, at +48.
                let load = &p.blocks[mb].insts[mi];
                let Fields::Flat { addr: Some(Operand::Vector { reg: a, .. }), .. } = &load.fields else { return false };
                load.name() == "global_load_dword"
                    && load.read(Reg::V(*a)).and_then(|x| flow.made.get(&x)).is_some_and(|m| match *m {
                        Made::Inst(ab, ai) => {
                            let or = &p.blocks[ab].insts[ai];
                            let Fields::Valu(valu) = &or.fields else { return false };
                            or.name() == "v_or_b32" && valu.src.iter().any(|o| super::constant(o) == Some(48))
                        }
                        Made::Phi(..) => false,
                    })
            }) {
                Some(Fed::Node(0))
            } else if from.iter().all(|&(mb, mi)| p.blocks[mb].insts[mi].name() == "v_bfi_b32") {
                Some(Fed::Instance)
            } else {
                None
            };
            match class {
                Some(class) if fed.get(&reg).is_none_or(|c| *c == class) => {
                    fed.insert(reg, class);
                }
                _ if region.contains(&b) && unread(b, i, &idle) => {
                    idle.insert((b, i));
                }
                _ => {
                    why = Some("a walk whose triangle code reads something of the walk's that is not explained");
                }
            }
        }
    }
    // What the code after the loop reads of the lost code.
    let role_of: HashMap<Reg, Role> = site.results.iter().copied().collect();
    let mut fixed: BTreeMap<Reg, u32> = BTreeMap::new();
    let mut copied: BTreeMap<Reg, Reg> = BTreeMap::new();
    // The scalar register `v` is a copy of, where every lost instruction
    // that makes it is `v_mov_b32 v, s` of one scalar that the loop only
    // counts in (`s_add_i32 s, s, 1`).
    let counter = |v: Value| -> Option<Reg> {
        let mut from = BTreeSet::new();
        for (mb, mi) in makers(v) {
            let inst = &p.blocks[mb].insts[mi];
            let Fields::Valu(valu) = &inst.fields else { return None };
            match (inst.name(), valu.src.first()) {
                ("v_mov_b32", Some(Operand::Scalar { code, .. })) if *code < 104 => from.insert(Reg::S(*code)),
                _ => return None,
            };
        }
        let mut from = from.into_iter();
        let (Some(scalar), None) = (from.next(), from.next()) else { return None };
        let counts = body.iter().all(|&b| {
            p.blocks[b].insts.iter().filter(|i| i.write(scalar).is_some()).all(|i| {
                let Fields::Sop { src, .. } = &i.fields else { return false };
                i.name() == "s_add_i32" && src.iter().any(|o| super::constant(o) == Some(1))
            })
        });
        counts.then_some(scalar)
    };
    for (b, block) in p.blocks.iter().enumerate() {
        if body.contains(&b) || foreign.contains(&b) {
            continue;
        }
        let operands = &flow.operands;
        let reads = block
            .insts
            .iter()
            .enumerate()
            .flat_map(|(i, inst)| inst.reads.iter().filter(move |r| operands[&(b, i)].contains(&r.1)).copied());
        for (reg, v) in reads {
            if matches!(reg, Reg::S(EXEC) | Reg::S(127) | Reg::Scc) {
                continue;
            }
            // A pointer the walk's own code committed, or the walk's.
            if let Some(l) = level(v) {
                left.insert(v, l);
                if !makers(v).is_empty() {
                    match reg {
                        Reg::S(_) => {
                            scalar_pointers.insert(reg);
                        }
                        _ => {
                            fed.entry(reg).or_insert(Fed::Pointer);
                        }
                    }
                }
                continue;
            }
            if makers(v).is_empty() {
                continue;
            }
            if fed.contains_key(&reg) {
                continue;
            }
            match role_of.get(&reg) {
                Some(Role::Kept | Role::Count | Role::Exec) | None => {}
                Some(&Role::Fixed(k)) => {
                    fixed.insert(reg, k);
                }
                // The walk's own registers, which the triangle code keeps.
                Some(_) if region.iter().any(|&r| p.blocks[r].insts.iter().any(|i| i.write(reg).is_some())) => {}
                // The ray's registers: the walk puts the instance's ray
                // there and the program's back when it leaves the
                // instance, so after it they hold what they did on entry.
                Some(_) if regs[after_pointer..].iter().any(|&r| Reg::V(r) == reg) => {}
                // A copy each pass of a scalar the walk counts its passes
                // in: the count, which the code after tests against the
                // walk's cap. A query's walk makes no passes: the scalar's
                // value on entry.
                Some(_) if counter(v).is_some() => {
                    copied.insert(reg, counter(v).unwrap());
                }
                // Anything else is the lost code's scratch (its stack,
                // the node it was at, its state): nothing a program's
                // source can read of a query. Where the code after the walk
                // names such a register, it is on a way no lane takes.
                Some(_) => {
                }
            }
        }
    }
    // The pointers the triangle code and the code after the loop hold, and
    // the fields of the candidate and of the committed hit they load.
    for &(b, i) in &inside {
        for &(_, v) in &p.blocks[b].insts[i].reads {
            if let Some(l) = level(v) {
                left.insert(v, l);
            }
        }
    }
    // And the pointers the loop leaves that a join after it takes (a walk
    // some lanes skip: the code after reads the join).
    for (b, block) in p.blocks.iter().enumerate() {
        if body.contains(&b) || foreign.contains(&b) {
            continue;
        }
        for phi in &block.phis {
            for &a in &phi.args {
                if flow.block_of(a).is_some_and(|ab| body.contains(&ab))
                    && let Some(l) = level(a)
                {
                    left.insert(a, l);
                }
            }
        }
    }
    if let Some(why) = why {
        return Err(why);
    }
    let apart: BTreeSet<usize> = gone.union(&foreign).copied().collect();
    let Some(loads) = node_reads(p, &flow, &apart, &left, true) else {
        return Err("a walk whose code does something with a node pointer that is not explained");
    };
    let block_of = |offset: usize| p.blocks.iter().position(|block| block.insts.iter().any(|i| i.machine.offset == offset));
    let (candidate, committed): (Vec<_>, Vec<_>) =
        loads.into_iter().partition(|(offset, _)| block_of(*offset).is_some_and(|b| region.contains(&b)));
    // What the query is traced with.
    // The latch. Its state is the triangle code's own where that writes it
    // and nothing lost writes it after (a walk that ends a lane at its
    // first commit says so there); else the committing instruction's. A
    // register it tests for a node still to walk (`1 > next`) is one the
    // committing instruction keeps above 0; a count of passes is as on
    // entry.
    let mut after: BTreeSet<usize> = BTreeSet::new();
    let mut work = vec![join];
    while let Some(b) = work.pop() {
        if b == latch || !after.insert(b) {
            continue;
        }
        work.extend(p.blocks[b].exit.successors().into_iter().filter(|x| body.contains(x) && !region.contains(x)));
    }
    let writes_state = |b: usize, i: usize| p.blocks[b].insts[i].write(state.0).is_some();
    let state_kept = has_state
        && region.iter().any(|&b| (0..p.blocks[b].insts.len()).any(|i| writes_state(b, i) && !idle.contains(&(b, i))))
        && !after.iter().any(|&b| (0..p.blocks[b].insts.len()).any(|i| lost(b, i) && writes_state(b, i)));
    let mut more: BTreeSet<Reg> = BTreeSet::new();
    for (i, inst) in p.blocks[latch].insts.iter().enumerate() {
        let Fields::Valu(valu) = &inst.fields else { continue };
        for &(reg, v) in &inst.reads {
            if !matches!(reg, Reg::V(_)) || reg == state.0 || !flow.operands[&(latch, i)].contains(&v) {
                continue;
            }
            // (What the latch makes itself is its own.)
            if matches!(flow.made.get(&v), Some(&Made::Inst(b, _)) if b == latch) {
                continue;
            }
            let next = inst.name() == "v_cmp_gt_i32" && valu.src.first().and_then(super::constant) == Some(1);
            let counted = makers(v).iter().all(|&(mb, _)| body.contains(&mb))
                && makers(v).iter().all(|&(mb, mi)| super::counts(p, &flow, &body, p.blocks[mb].insts[mi].writes[0].1));
            if next {
                more.insert(reg);
            } else if !counted || region.iter().any(|&b| p.blocks[b].insts.iter().any(|x| x.write(reg).is_some())) {
                return Err("a walk whose latch tests something that is not explained");
            }
        }
    }
    let Traced { view, view_also, root, mask, cull, t_min, opaque, flags } =
        traced(p, &flow, site, pre_at, true, Some(first))?;
    let flags = flags.map(|(reg, _)| reg);
    // The ray is in the node test's registers when the walk begins.
    let at_entry = |reg: Reg, want: Value, read: Value| {
        if read == want {
            return true;
        }
        let Some(phi) = p.blocks[head].phis.iter().find(|phi| phi.reg == reg) else { return false };
        let mut x = phi.args[pre_at];
        for _ in 0..16 {
            if x == want {
                return true;
            }
            let Some(&Made::Inst(b, i)) = flow.made.get(&x) else { break };
            let inst = &p.blocks[b].insts[i];
            if inst.name() != "v_mov_b32" {
                break;
            }
            let ops = &flow.operands[&(b, i)];
            let Some(&(_, from)) = inst.reads.iter().find(|(r, v)| matches!(r, Reg::V(_)) && ops.contains(v)) else { break };
            x = from;
        }
        false
    };
    for k in 0..7 {
        let reg = ray[k];
        let read = top_inst.read(reg).ok_or("a node test's ray")?;
        let want = match words[k] {
            Word::Before(v) => v,
            Word::Carried { entry } => entry,
            Word::Inside => unreachable!(),
        };
        if at_entry(reg, want, read) {
            continue;
        }
        // A word the loop moves into the test's register each pass, from a
        // register nothing in the loop writes: that register holds it.
        let from = match flow.made.get(&read) {
            Some(&Made::Inst(b, i)) if p.blocks[b].insts[i].name() == "v_mov_b32" => {
                let inst = &p.blocks[b].insts[i];
                let ops = &flow.operands[&(b, i)];
                inst.reads.iter().find(|(r, v)| ops.contains(v) && matches!(r, Reg::V(_) | Reg::S(0..=103))).copied()
            }
            _ => None,
        };
        match from {
            Some((src, v)) if v == want && !body.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.write(src).is_some())) => {
                ray[k] = src;
            }
            _ => return Err("a walk whose ray is not in the node test's registers when it begins"),
        }
    }
    let t_min = match t_min {
        None => None,
        Some((reg, v)) => {
            // The register holds it at the head: nothing in the loop
            // writes it, or the head carries it.
            let written = body.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.write(reg).is_some()));
            if written && !at_entry(reg, v, Value(u32::MAX)) {
                return Err("a walk whose t min is not in a register when it begins");
            }
            Some(reg)
        }
    };
    // The carriers: the node test with no descriptor, at code offsets of
    // lost instructions.
    let mut free = gone
        .iter()
        .flat_map(|&b| p.blocks[b].insts.iter().enumerate().filter(move |(i, _)| lost(b, *i)).map(|(_, inst)| inst.machine.offset))
        .filter(|&o| o != test_inst.machine.offset);
    let (Some(trace_at), Some(commit_at)) = (free.next(), free.next()) else {
        return Err("a walk with no room for its query");
    };
    let lanes = 1 + u8::from(p.wave64);
    let exec = || (0..lanes).map(|k| (Reg::S(EXEC + k), Value(0)));
    let carrier = |offset: usize, reads: Vec<Reg>, writes: Vec<Reg>| {
        let mut inst = test_inst.clone();
        inst.machine.offset = offset;
        if let Fields::Image { rsrc, .. } = &mut inst.fields {
            *rsrc = Operand::Scalar { code: crate::gfx10::NULL, dwords: 4 };
        }
        inst.reads = exec().chain(reads.into_iter().map(|r| (r, Value(0)))).collect();
        inst.writes = writes.into_iter().map(|r| (r, Value(0))).collect();
        inst
    };
    let fed: Vec<(Reg, Fed)> = fed.into_iter().collect();
    // The parts of an address are 0 at the trace: nothing but a load the
    // query answers is made of them.
    for reg in address_parts {
        fixed.entry(reg).or_insert(0);
    }
    let fixed: Vec<(Reg, u32)> = fixed.into_iter().collect();
    let scalar_pointers: Vec<Reg> = scalar_pointers.into_iter().collect();
    let more: Vec<Reg> = more.into_iter().collect();
    let mask = match mask {
        super::Masked::Fixed(m) => Mask::Fixed(m),
        super::Masked::Register(reg) => Mask::Register(reg),
    };
    let copied: Vec<(Reg, Reg)> = copied.into_iter().collect();
    let mut trace_reads: Vec<Reg> = ray.to_vec();
    trace_reads.extend(copied.iter().map(|c| c.1));
    trace_reads.extend(t_min);
    if let Mask::Register(reg) = mask {
        trace_reads.push(reg);
    }
    trace_reads.extend(flags);
    let trace = carrier(
        trace_at,
        trace_reads,
        fixed.iter().map(|f| f.0).chain(copied.iter().map(|c| c.0)).chain(scalar_pointers.iter().copied()).chain([SCRATCH]).collect(),
    );
    let step = carrier(
        test_inst.machine.offset,
        vec![ray[0], SCRATCH],
        fed.iter().map(|f| f.0).chain([SCRATCH]).collect(),
    );
    let mut commit_reads = vec![ray[0], SCRATCH];
    if state_kept {
        commit_reads.push(state.0);
    }
    let commit = carrier(commit_at, commit_reads, [state.0].into_iter().chain(more.iter().copied()).collect());
    // The moves of EXEC the new loop needs and the walk's lost code made:
    // a move of the program's with its registers named again.
    let dwords = lanes;
    let template = p.blocks.iter().flat_map(|b| &b.insts).find(|i| {
        i.name() == if p.wave64 { "s_mov_b64" } else { "s_mov_b32" }
            && i.machine.words.len() == 1
            && matches!(&i.fields, Fields::Sop { src, .. } if matches!(src.first(), Some(Operand::Scalar { .. })))
    });
    let Some(template) = template else {
        return Err("a walk in a program with no move of a scalar register to make its own of");
    };
    let moved = |offset: usize, dst: u8, src: u8| -> Result<Inst, &'static str> {
        let mut machine = template.machine.clone();
        machine.offset = offset;
        machine.words[0] = machine.words[0] & !(0x7F << 16 | 0xFF) | u32::from(dst) << 16 | u32::from(src);
        let name = machine.name().ok_or("a move that is not one")?;
        let fields = machine.fields(p.wave64);
        let (reads, writes) =
            crate::ir::effects(&machine, &fields, name, dwords, 256, None, true).ok().flatten().ok_or("a move with no effects")?;
        let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, Value(u32::MAX))).collect();
        Ok(Inst { machine, fields, reads: unset(reads), writes: unset(writes) })
    };
    // A scalar register of the walk's lost code that nothing kept reads:
    // EXEC as the walk found it stays there.
    // (Nothing kept inside the loop names it, and no code after reads
    // what the lost code left in it.)
    let read_kept = |code: u8| {
        p.blocks.iter().enumerate().any(|(b, block)| {
            block.insts.iter().enumerate().any(|(i, inst)| {
                let inside = region.contains(&b) || pieces.contains(&(b, i));
                let after = !body.contains(&b) && !foreign.contains(&b);
                (0..dwords).any(|k| {
                    let reg = Reg::S(code + k);
                    inside && (inst.read(reg).is_some() || inst.write(reg).is_some())
                        || after && inst.read(reg).is_some_and(|v| !makers(v).is_empty())
                })
            })
        })
    };
    let written_lost = |code: u8| {
        gone.iter().any(|&b| p.blocks[b].insts.iter().enumerate().any(|(i, inst)| lost(b, i) && inst.write(Reg::S(code)).is_some()))
    };
    let spare = (0..100u8).step_by(usize::from(dwords)).find(|&c| {
        c != kept && c != walking && written_lost(c) && !read_kept(c) && !fixed.iter().any(|f| f.0 == Reg::S(c)) && !scalar_pointers.contains(&Reg::S(c))
    });
    // (Where the code the walk leaves to puts EXEC back itself, from a
    // register kept before the walk, none is needed.)
    let restores = p.blocks[place].insts.first().and_then(puts_exec_back).is_some();
    let (Some(a1), Some(a2), Some(a3), Some(a4)) = (free.next(), free.next(), free.next(), free.next()) else {
        return Err("a walk with no room for its query");
    };
    let around = match (restores, spare) {
        (true, _) => None,
        (false, Some(spare)) => Some((moved(a1, spare, EXEC)?, moved(a4, EXEC, spare)?)),
        (false, None) => return Err("a walk with no scalar register to keep EXEC in"),
    };
    let start_walking = moved(a2, walking, EXEC)?;
    let keep_pass = moved(a3, kept, EXEC)?;
    // The new blocks, the loop's in the place of its first.
    let at_loop = *body.iter().next().unwrap();
    let mut number = vec![usize::MAX; p.blocks.len()];
    let mut blocks: Vec<Block> = Vec::new();
    let (mut t_block, mut e_block, mut x_block) = (0, 0, 0);
    for (b, block) in p.blocks.iter().enumerate() {
        if b == at_loop {
            let new = |offset: usize, insts: Vec<Inst>| Block { offset, preds: Vec::new(), phis: Vec::new(), insts, exit: Exit::End };
            t_block = blocks.len();
            let mut begin = vec![trace.clone()];
            begin.extend(around.iter().map(|a| a.0.clone()));
            begin.push(start_walking.clone());
            blocks.push(new(trace_at, begin));
            number[back] = blocks.len();
            blocks.push(new(p.blocks[back].offset, p.blocks[back].insts.clone()));
            e_block = blocks.len();
            let gate_insts = &p.blocks[gate].insts;
            blocks.push(new(
                p.blocks[head].offset,
                vec![step.clone(), gate_insts[at - 1].clone(), gate_insts[at].clone(), gate_insts[at + 1].clone()],
            ));
            for &r in &region {
                number[r] = blocks.len();
                let insts = p.blocks[r].insts.iter().enumerate().filter(|(i, _)| !idle.contains(&(r, *i))).map(|(_, inst)| {
                    let mut inst = inst.clone();
                    // A load of a candidate's field reads which pass this
                    // is: the last one's is the committed hit's.
                    if candidate.iter().any(|f| f.0 == inst.machine.offset) {
                        inst.reads.push((SCRATCH, Value(0)));
                    }
                    inst
                });
                blocks.push(new(p.blocks[r].offset, insts.collect()));
            }
            number[join] = blocks.len();
            blocks.push(new(p.blocks[join].offset, vec![p.blocks[join].insts[0].clone(), commit.clone(), keep_pass.clone()]));
            number[latch] = blocks.len();
            blocks.push(new(p.blocks[latch].offset, p.blocks[latch].insts.clone()));
            x_block = blocks.len();
            blocks.push(new(a4, around.iter().map(|a| a.1.clone()).collect()));
        }
        if body.contains(&b) || dropped.contains(&b) {
            continue;
        }
        number[b] = blocks.len();
        blocks.push(Block { offset: block.offset, preds: Vec::new(), phis: Vec::new(), insts: block.insts.clone(), exit: Exit::End });
    }
    // The ways on. From outside the loop begins at the trace.
    let to = |b: usize| -> Result<usize, &'static str> {
        if b == head {
            return Ok(t_block);
        }
        match number[b] {
            usize::MAX => Err("a walk whose kept code goes on into its lost code"),
            n => Ok(n),
        }
    };
    let on = |exit: Exit| -> Result<Exit, &'static str> {
        Ok(match exit {
            Exit::Jump(t) => Exit::Jump(to(t)?),
            Exit::Branch { taken, not_taken } => Exit::Branch { taken: to(taken)?, not_taken: to(not_taken)? },
            e => e,
        })
    };
    for (b, block) in p.blocks.iter().enumerate() {
        if body.contains(&b) || dropped.contains(&b) {
            continue;
        }
        blocks[number[b]].exit = on(block.exit)?;
    }
    blocks[t_block].exit = Exit::Jump(e_block);
    blocks[number[back]].exit = Exit::Jump(e_block);
    blocks[e_block].exit = Exit::Branch { taken: number[join], not_taken: number[first] };
    for &r in &region {
        blocks[number[r]].exit = on(p.blocks[r].exit)?;
    }
    blocks[number[join]].exit = Exit::Jump(number[latch]);
    blocks[number[latch]].exit = Exit::Branch { taken: number[back], not_taken: x_block };
    blocks[x_block].exit = Exit::Jump(to(place)?);
    let own = region
        .iter()
        .flat_map(|&b| &p.blocks[b].insts)
        .filter(|i| i.name() == "v_readfirstlane_b32" || i.name().starts_with("s_load_dword"))
        .map(|i| i.machine.offset)
        .collect();
    let program = rebuilt(blocks, p);
    let query = Query {
        at: test_inst.machine.offset,
        ray: [Value(0); 7],
        mask: match mask {
            Mask::Fixed(m) => m,
            Mask::Register(_) => 0xFF,
        },
        cull,
        t_min: TMin::Zero,
        opaque,
        results: Vec::new(),
        fields: committed,
        view,
        view_also,
        root,
        replaced: Vec::new(),
        candidates: Some(Candidates {
            trace: trace_at,
            commit: commit_at,
            ray,
            t_min,
            mask,
            flags,
            fed,
            fixed,
            copied,
            pointers: scalar_pointers,
            state,
            state_kept,
            more,
            fields: candidate,
            own,
        }),
        flags: None,
    };
    Ok((program, query))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10;

    fn decode_one(words: &[u32], offset: usize) -> Inst {
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
        let mut machine = gfx10::decode(&bytes).unwrap().into_iter().next().unwrap();
        machine.offset = offset;
        let fields = machine.fields(false);
        Inst { machine, fields, reads: Vec::new(), writes: Vec::new() }
    }

    #[test]
    fn shape_accepts_direct_next_node_latch_without_state_register() {
        // Block 0: entry preheader -> block 1 (head/gate)
        // Block 1: head/gate (keeps EXEC in s0, v_cmpx_ne_u32 exec, 7, v6, branches to join=3 or body=2)
        // Block 2: triangle body -> join=3
        // Block 3: join (restores EXEC from s0) -> latch=4
        // Block 4: latch (restores s0, cap compare, v_cmp_gt_i32 s0, 1, v5, or, saveexec, andn2 s20, cbranch_scc1 back=5 / out=6)
        // Block 5: back (SOP only) -> head=1
        // Block 6: exit
        let keep_exec = decode_one(&[0xBE80_037E], 0x10);
        let gate_cmp = decode_one(&[0x7DAA_0C87], 0x14);
        let gate_br = decode_one(&[0xBF88_0000], 0x18);
        let restore_exec = decode_one(&[0xBEFE_0300], 0x20);
        let cap_cmp = decode_one(&[0x7D86_060A], 0x30);
        let node_cmp = decode_one(&[0xD484_0000, 0x0002_0A81], 0x34);
        let or_leave = decode_one(&[0x8800_6A00], 0x3C);
        let save_leave = decode_one(&[0xBE80_3C00], 0x40);
        let andn2 = decode_one(&[0x8A14_7E14], 0x44);
        let latch_br = decode_one(&[0xBF85_0000], 0x48);
        let back_nop = decode_one(&[0xBE80_0300], 0x50);
        let blocks = vec![
            Block { offset: 0x00, preds: vec![], phis: vec![], insts: vec![], exit: Exit::Jump(1) },
            Block { offset: 0x10, preds: vec![0, 5], phis: vec![], insts: vec![keep_exec, gate_cmp, gate_br], exit: Exit::Branch { taken: 3, not_taken: 2 } },
            Block { offset: 0x1C, preds: vec![1], phis: vec![], insts: vec![], exit: Exit::Jump(3) },
            Block { offset: 0x20, preds: vec![1, 2], phis: vec![], insts: vec![restore_exec.clone()], exit: Exit::Jump(4) },
            Block {
                offset: 0x24,
                preds: vec![3],
                phis: vec![],
                insts: vec![restore_exec, cap_cmp, node_cmp, or_leave, save_leave, andn2, latch_br],
                exit: Exit::Branch { taken: 5, not_taken: 6 },
            },
            Block { offset: 0x50, preds: vec![4], phis: vec![], insts: vec![back_nop], exit: Exit::Jump(1) },
            Block { offset: 0x60, preds: vec![4], phis: vec![], insts: vec![], exit: Exit::End },
        ];
        let p = Program { vgprs: 32, wave64: false, blocks, inputs: vec![], thread_counts: false };
        let site = Site {
            entry: 1,
            blocks: vec![1, 2, 3, 4, 5],
            exits: vec![6],
            tests: vec![super::super::Test { block: 1, inst: 0, offset: 0x10, wide: false }],
            ray: None,
            results: vec![],
            leaves: vec![],
            fields: vec![],
        };
        let s = shape(&p, &site).expect("direct next-node latch should be accepted");
        assert_eq!(s.state, (Reg::V(5), 1));
        assert!(!s.has_state);
    }

    #[test]
    fn saves_and_flips_exec_helpers_match_complement_diamond() {
        let mov_save = decode_one(&[0xBE94_037E], 0x00); // s_mov_b32 s20, exec_lo
        let and_save = decode_one(&[0xBE94_3C03], 0x04); // s_and_saveexec_b32 s20, s3
        let flip = decode_one(&[0x8A7E_7E14], 0x08); // s_andn2_b32 exec_lo, s20, exec_lo
        let other = decode_one(&[0x8A14_7E14], 0x0C); // s_andn2_b32 s20, s20, exec_lo
        assert_eq!(saves_exec(&mov_save), Some(20));
        assert_eq!(saves_exec(&and_save), Some(20));
        assert_eq!(flips_exec(&flip), Some(20));
        assert_eq!(flips_exec(&other), None);
    }
}

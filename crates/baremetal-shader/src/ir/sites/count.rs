//! Marks round each walk for counting its rays and hits (`Options::ray_count`): one instruction
//! before the loop and one where every way out meets, so a walk in the title's own code and the host
//! ray query that takes its place are counted by the same code from the same registers.

use std::collections::BTreeSet;

use super::feed::puts_exec_back;
use super::{Role, Site, Word, sites};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, EXEC, Exit, Inst, Program, Reg, Value, rebuilt};

/// 1 in the lanes that began the walk, else 0; and what [`Count::hit`] held then. (`feed`'s scratch
/// is V255; no program has this many VGPRs.)
pub const BEGAN: Reg = Reg::V(254);
pub const BEFORE: Reg = Reg::V(253);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Count {
    /// The code offsets of the instruction before the walk and of the one after it.
    pub before: usize,
    pub after: usize,
    /// The register a hit changes, and whether it is the ray's extent, the hit's t.
    pub hit: Reg,
    pub is_t: bool,
}

/// `p` with every walk marked, in code order.
pub fn counted(p: &Program) -> Result<(Program, Vec<Count>), &'static str> {
    let mut p = p.clone();
    let mut counts = Vec::new();
    for k in 0..sites(&p).len() {
        let all = sites(&p);
        let site = all.get(k).ok_or("a walk lost while marking another")?;
        let (next, count) = marked(&p, site)?;
        counts.push(count);
        p = next;
    }
    Ok((p, counts))
}

fn marked(p: &Program, site: &Site) -> Result<(Program, Count), &'static str> {
    let body: BTreeSet<usize> = site.blocks.iter().copied().collect();
    let test = site.tests[0];
    let test_inst = &p.blocks[test.block].insts[test.inst];
    let Fields::Image { addr, .. } = &test_inst.fields else { return Err("a node test that is not an image instruction") };
    let extent = addr
        .iter()
        .filter_map(|a| if let Operand::Vector { reg, dwords } = *a { Some((0..dwords).map(move |k| reg + k)) } else { None })
        .flatten()
        .nth(1 + usize::from(test.wide))
        .ok_or("a node test with no extent")?;
    // An extent the loop does not shorten (any hit ends the walk): the node pointer it leaves.
    let (hit, is_t) = match site.ray.map(|r| r[0]) {
        Some(Word::Carried { .. }) => (Reg::V(extent), true),
        _ => match site.results.iter().find(|r| matches!(r, (Reg::V(_), Role::Pointer(_)))) {
            Some(&(reg, _)) => (reg, false),
            None => return Err("a walk whose hit is in no register"),
        },
    };
    // Its ways out: one block, or blocks that only jump to one.
    let only_jumps = |b: usize| {
        let block = &p.blocks[b];
        block.insts.iter().all(|i| matches!(i.fields, Fields::Sopp { .. })) && block.preds.iter().all(|q| body.contains(q))
    };
    let to = |x: usize| match p.blocks[x].exit {
        Exit::Jump(to) if only_jumps(x) && p.blocks[x].phis.is_empty() => to,
        _ => x,
    };
    let place = to(*site.exits.first().ok_or("a walk with no way out")?);
    if !site.exits.iter().all(|&x| to(x) == place) {
        return Err("a walk with ways out to more than one place");
    }
    let (head_at, place_at) = (p.blocks[site.entry].offset, p.blocks[place].offset);
    // No instruction of the program's is at an odd offset.
    let count = Count { before: head_at - 1, after: place_at - 2, hit, is_t };
    let taken = |at: usize| p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.machine.offset == at);
    if taken(count.before) || taken(count.after) {
        return Err("two walks that go on to one place");
    }
    let lanes = 1 + u8::from(p.wave64);
    let mark = |offset: usize, reads: &[Reg], writes: &[Reg]| -> Inst {
        let mut inst = test_inst.clone();
        inst.machine.offset = offset;
        if let Fields::Image { rsrc, .. } = &mut inst.fields {
            *rsrc = Operand::Scalar { code: crate::gfx10::NULL, dwords: 4 };
        }
        inst.reads = (0..lanes).map(|k| Reg::S(EXEC + k)).chain(reads.iter().copied()).map(|r| (r, Value(0))).collect();
        inst.writes = writes.iter().map(|&r| (r, Value(0))).collect();
        inst
    };
    let new = |offset: usize, insts: Vec<Inst>| Block { offset, preds: Vec::new(), phis: Vec::new(), insts, exit: Exit::End };
    // The move that puts EXEC back stays the first thing after the walk, where `feed` looks for it.
    let restore = p.blocks[place].insts.first().filter(|i| puts_exec_back(i).is_some()).map(|i| {
        let mut i = i.clone();
        i.machine.offset = place_at - 3;
        i
    });
    let dropped = |b: usize| b != place && site.exits.contains(&b);
    let (mut number, mut blocks) = (vec![usize::MAX; p.blocks.len()], Vec::new());
    let (mut before, mut after) = (0, 0);
    for (b, block) in p.blocks.iter().enumerate() {
        if dropped(b) {
            continue;
        }
        if b == place {
            after = blocks.len();
            let marks = restore.iter().cloned().chain([mark(count.after, &[BEGAN, BEFORE, hit], &[])]).collect();
            blocks.push(new(place_at - 3, marks));
        }
        if b == site.entry {
            before = blocks.len();
            blocks.push(new(count.before, vec![mark(count.before, &[hit], &[BEGAN, BEFORE])]));
        }
        number[b] = blocks.len();
        blocks.push(block.clone());
    }
    for (b, block) in p.blocks.iter().enumerate() {
        if dropped(b) {
            continue;
        }
        let on = |s: usize| match (body.contains(&b), body.contains(&s)) {
            (true, false) => after,
            (false, true) => before,
            _ => number[s],
        };
        blocks[number[b]].exit = match block.exit {
            Exit::Jump(s) => Exit::Jump(on(s)),
            Exit::Branch { taken, not_taken } => Exit::Branch { taken: on(taken), not_taken: on(not_taken) },
            e => e,
        };
    }
    blocks[before].exit = Exit::Jump(number[site.entry]);
    blocks[after].exit = Exit::Jump(number[place]);
    Ok((rebuilt(blocks, p), count))
}

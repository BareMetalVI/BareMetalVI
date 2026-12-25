//! Where a program walks a ray-tracing structure: the first step of turning
//! such a walk into a host ray query in the translation itself, with no
//! per-program table and no replacement source.
//!
//! The console's compiler inlines the traversal of a ray query into the
//! program: a loop that tests one node of the structure per pass
//! (`image_bvh_intersect_ray`, `image_bvh64_intersect_ray`; `emit::lower::bvh`
//! emulates the instruction), with its own stack, instance transform and
//! commit. Nothing marks the loop. Here it is found from the program's shape
//! alone, and what a query needs of it is read from the SSA form:
//!
//! * A **site** is a natural loop with a node test in its own body: not only
//!   in loops inside it. A loop whose node tests all lie in inner loops is
//!   code around walks (a loop over rays, over a tile's pixels) and its inner
//!   loops are looked at in its place.
//! * Its **entry** is the loop's head (every loop has one: `ir::build` copies
//!   blocks until it has), its **exits** the blocks outside it that its
//!   blocks branch to.
//! * Its **ray** is what the first node test in code order, the top level's,
//!   is given: extent, origin, direction, inverse direction. A walk tests the
//!   top level with the ray as the program made it and the bottom level with
//!   the ray in the instance's space, which it computes inside the loop. So
//!   each word of the top level's ray is either made before the loop
//!   ([`Word::Before`]) or carried round it ([`Word::Carried`], with its
//!   value on entry): the extent of a closest-hit walk shrinks at each
//!   commit. A word made inside the loop with no value on entry
//!   ([`Word::Inside`]) is a ray this reading does not explain, and the site
//!   is then not one to substitute.
//! * Its **results** are the registers the loop writes that code after it
//!   reads: the committed hit as the walk keeps it (node pointers, t,
//!   barycentrics, a pass count), which a query's committed fields have to
//!   stand in for.
//!
//! This finds and describes; it changes nothing. What each result register
//! means, and the walk's flags, mask and t min, are read by the next step.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), `crates/winmac-shader/src/ir/sites.rs`.

use std::collections::{BTreeSet, HashMap};

use super::{Program, Reg, Value};

mod count;
mod feed;
pub use count::{BEFORE, BEGAN, Count, counted};
pub use feed::{Candidates, Fed, Mask, SCRATCH, fed, feed};
use crate::gfx10::{Fields, Operand};

/// One word of the ray a site's first node test is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Word {
    /// Made before the loop: the same in every pass.
    Before(Value),
    /// Carried round the loop, with its one value on entry: what the loop
    /// puts in the register besides is its own (a committed t, the ray in an
    /// instance's space).
    Carried { entry: Value },
    /// Made inside the loop with no value on entry, or with more than one.
    Inside,
}

/// A node test of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Test {
    pub block: usize,
    pub inst: usize,
    pub offset: usize,
    /// `image_bvh64_intersect_ray`: the node pointer is two dwords.
    pub wide: bool,
}

/// A walk of a ray-tracing structure (the module notes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    /// The loop's head.
    pub entry: usize,
    /// The loop's blocks, in order.
    pub blocks: Vec<usize>,
    /// The blocks outside the loop its blocks branch to, in order.
    pub exits: Vec<usize>,
    /// The node tests in the loop's own body and in loops inside it, in code
    /// order.
    pub tests: Vec<Test>,
    /// The first test's ray: extent, origin xyz, direction xyz, inverse
    /// direction xyz. `None` where the test's operands are not that.
    pub ray: Option<[Word; 10]>,
    /// The registers the loop writes that code after it uses, in order, each
    /// with what the walk leaves in it ([`Role`]).
    pub results: Vec<(Reg, Role)>,
    /// For each result that is [`Role::Other`]: the instructions of the loop
    /// that put a value there, by code offset, each with what it computes
    /// (a diagnostic of what is left to read).
    pub leaves: Vec<(Reg, Vec<(usize, Role)>)>,
    /// The loads of the committed hit's fields after the walk, by code
    /// offset ([`Field`]).
    pub fields: Vec<(usize, Field)>,
}

/// Which level of the structure a node pointer is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// The top level: an instance's node.
    Top,
    /// The bottom level: a triangle's node.
    Bottom,
    /// A walk that tests both levels at one node test: not told apart yet.
    Either,
}

/// A field of the committed hit's nodes that code after a walk loads
/// through the node pointers the walk leaves: what a query gives in its
/// place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Field {
    /// Instance +60: the bottom level's address, only ever the base of the
    /// triangle loads. 0.
    InstanceBase,
    /// Instance +112, its low 16 bits: the instance's index in the top
    /// level.
    InstanceIndex,
    /// Instance +52: the instance's contribution to the hit group index.
    InstanceContribution,
    /// Instance +48: the instance's ID.
    InstanceId,
    /// Triangle +48: the geometry's index, shifted left 8.
    TriangleGeometry,
    /// Triangle +52 or +56 by the pointer's kind: the primitive's index.
    TrianglePrimitive,
    /// Instance +0, +16 or +32, four dwords: row 0, 1 or 2 of the
    /// instance's transform from its bottom level's space to the world
    /// (as a D3D12 instance has it).
    InstanceTransform(u8),
    /// Triangle +60: an order byte per triangle of the node, which picks
    /// the three of the node's vertex slots the triangle's vertices are in.
    /// The same byte for every triangle of a query's node
    /// ([`TRIANGLE_ORDER`]).
    TriangleOrder,
    /// The bottom level's own +60: how its vertices are scaled and turned.
    /// Neither ([`BOTTOM_FRAME`]): the host's copy holds them as they are.
    BottomFrame,
    /// Triangle + 12 x slot, three dwords: the vertex in that slot of the
    /// node (the slot is in the address, which the code makes of the order
    /// byte and the pointer's kind).
    TriangleVertex,
}

/// What [`Field::TriangleOrder`] reads: the order byte `0x09` for each of
/// the node's triangles. Its bits 1:0 (1) and 3:2 (2) name the second and
/// third vertex among the three slots of the triangle's kind, and the first
/// is the one left (0): the kind's slots hold the triangle's vertices in the
/// order of its indices.
pub const TRIANGLE_ORDER: u32 = 0x0909_0909;
/// What [`Field::BottomFrame`] reads: no scale (the three exponent bytes
/// 0x7F, with bit 31 clear nothing is scaled) and no frame (bits 29:24 0).
pub const BOTTOM_FRAME: u32 = 0x007f_7f7f;

/// What a walk leaves in a result register, read from where the values the
/// loop puts there come from. A node test's four result dwords are, for a
/// triangle node, t's numerator and denominator and the numerators of the
/// barycentrics I and J (`emit::lower::bvh`); so a value computed from
/// dwords 0 and 1 is a t, from 1 and 2 an I, from 1 and 3 a J, and from the
/// denominator alone the side the ray met.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// The ray's extent, which the walk shortens at a commit: the committed
    /// t, or the ray's t max on a miss.
    Extent,
    /// A copy of the node pointer a node test was given: the committed
    /// instance's (the top level's) or triangle's (the bottom level's)
    /// pointer (0 or the value on entry on a miss).
    Pointer(Level),
    /// A t the loop computed from a triangle test.
    T,
    BaryI,
    BaryJ,
    /// Computed from a triangle test's denominator alone: the facing.
    Facing,
    /// The committed hit's kind as D3D12 numbers it: 0xFE for a front face,
    /// 0xFF for a back face (the walk picks the two by the denominator's
    /// sign and turns them over by the instance's winding).
    HitKind,
    /// The register on entry plus a constant each pass: a count of passes.
    Count,
    /// EXEC, which a walk leaves as it found it or narrows.
    Exec,
    /// The register as the walk found it (nothing in the loop puts
    /// anything else there), or read after the walk only as the old value
    /// of a register an instruction there writes: what the lanes outside
    /// that instruction's EXEC keep. The walk leaves its scratch there, the same on the console
    /// in whichever lanes did not run that code, and nothing is computed
    /// from it for a lane that did; any value stands for it.
    Kept,
    /// A constant, once the walk's cap on its passes is never reached: the
    /// walk writes the register from constants chosen by a compare of its
    /// pass count with the cap (a flag that the walk was cut short). A
    /// query is not cut short.
    Fixed(u32),
    /// Anything else: not yet read.
    Other,
}

impl Site {
    /// Whether every result is one this reading explains.
    pub fn results_known(&self) -> bool {
        self.results.iter().all(|(_, role)| *role != Role::Other)
    }

    /// Whether the ray is one a query can be given: its extent, origin and
    /// direction each made before the loop or carried round it from one
    /// value. A query takes no inverse direction.
    pub fn ray_known(&self) -> bool {
        self.ray.is_some_and(|r| r[..7].iter().all(|w| !matches!(w, Word::Inside)))
    }
}

fn is_test(name: &str) -> bool {
    matches!(name, "image_bvh_intersect_ray" | "image_bvh64_intersect_ray")
}

/// Whether `inst` is a substituted host ray-query carrier: a node test whose
/// descriptor was cleared to [`crate::gfx10::NULL`].
fn is_query(inst: &super::Inst) -> bool {
    is_test(inst.name())
        && matches!(
            &inst.fields,
            Fields::Image { rsrc: Operand::Scalar { code, .. }, .. } if *code == crate::gfx10::NULL
        )
}

/// The VGPRs a query carrier genuinely reads as operands: the 7 ray words
/// (extent, origin, direction) from `addr`, plus [`SCRATCH`] for `feed`'s
/// stepping/committing carriers. The pre-substitution node pointer and inverse
/// direction left in `addr` are not query operands, so reads of those
/// registers that the carrier also writes are pass-throughs.
fn query_ray_vgprs(inst: &super::Inst) -> Vec<u8> {
    let mut regs = Vec::new();
    if let Fields::Image { addr, .. } = &inst.fields {
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
    }
    let first = 1 + usize::from(inst.name() == "image_bvh64_intersect_ray");
    let mut named: Vec<u8> = regs.into_iter().skip(first).take(7).collect();
    if let Reg::V(scratch) = SCRATCH {
        named.push(scratch);
    }
    named
}

/// Each block's immediate dominator (block 0 its own); `usize::MAX` for a
/// block nothing reaches. Cooper, Harvey and Kennedy's iteration over a
/// reverse post-order.
fn dominators(p: &Program) -> Vec<usize> {
    let n = p.blocks.len();
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut next)) = stack.last_mut() {
        let succ = p.blocks[b].exit.successors();
        if let Some(&s) = succ.get(*next) {
            *next += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    let mut number = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        number[b] = i;
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let meet = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while number[a] > number[b] {
                a = idom[a];
            }
            while number[b] > number[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &q in &p.blocks[b].preds {
                if idom[q] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX { q } else { meet(&idom, q, new) };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    loop {
        if a == b {
            return true;
        }
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    }
}

/// The program's natural loops, by head: the blocks that reach a back edge
/// to the head without passing it.
fn loops(p: &Program, idom: &[usize]) -> Vec<(usize, BTreeSet<usize>)> {
    let mut by_head: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if idom[b] == usize::MAX {
            continue;
        }
        for head in block.exit.successors() {
            if !dominates(idom, head, b) {
                continue;
            }
            let body = by_head.entry(head).or_default();
            body.insert(head);
            let mut work = vec![b];
            while let Some(x) = work.pop() {
                if body.insert(x) {
                    work.extend(p.blocks[x].preds.iter().copied().filter(|&q| idom[q] != usize::MAX));
                }
            }
        }
    }
    let mut all: Vec<_> = by_head.into_iter().collect();
    all.sort_by_key(|(head, _)| *head);
    all
}

/// The walks of `p`, by their entry (the module notes).
pub fn sites(p: &Program) -> Vec<Site> {
    let mut tests = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            // A node test with no descriptor stands for a walk already
            // taken ([`substitute`]): a query, not a test.
            if is_test(inst.name()) && !is_query(inst) {
                tests.push(Test {
                    block: b,
                    inst: i,
                    offset: inst.machine.offset,
                    wide: inst.name() == "image_bvh64_intersect_ray",
                });
            }
        }
    }
    if tests.is_empty() {
        return Vec::new();
    }
    let idom = dominators(p);
    let loops = loops(p, &idom);
    // A loop with a node test in its own body: not only in loops inside it.
    let own: Vec<bool> = loops
        .iter()
        .enumerate()
        .map(|(k, (_, body))| {
            tests.iter().any(|t| {
                body.contains(&t.block)
                    && !loops.iter().enumerate().any(|(j, (h, l))| j != k && body.contains(h) && l.len() < body.len() && l.contains(&t.block))
            })
        })
        .collect();
    let flow = Flow::of(p);
    let mut out = Vec::new();
    for (k, (head, body)) in loops.iter().enumerate() {
        // A loop inside a site is part of that site's walk.
        let inside = loops.iter().enumerate().any(|(j, (_, l))| j != k && own[j] && l.contains(head) && l.len() > body.len());
        if !own[k] || inside {
            continue;
        }
        let mut mine: Vec<Test> = tests.iter().copied().filter(|t| body.contains(&t.block)).collect();
        mine.sort_by_key(|t| t.offset);
        let mut exits = BTreeSet::new();
        for &b in body {
            exits.extend(p.blocks[b].exit.successors().into_iter().filter(|s| !body.contains(s)));
        }
        let ray = ray(p, &flow, *head, body, &mine[0]);
        let (results, leaves, fields) = results(p, &flow, *head, body, &mine, ray.as_ref());
        out.push(Site {
            entry: *head,
            blocks: body.iter().copied().collect(),
            exits: exits.into_iter().collect(),
            tests: mine,
            ray,
            results,
            leaves,
            fields,
        });
    }
    out
}

/// The ray of the node test `t` of the loop `body` with head `head`.
fn ray(p: &Program, flow: &Flow, head: usize, body: &BTreeSet<usize>, t: &Test) -> Option<[Word; 10]> {
    let inst = &p.blocks[t.block].insts[t.inst];
    let Fields::Image { addr, a16, .. } = &inst.fields else {
        return None;
    };
    if *a16 {
        return None;
    }
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let first = 1 + usize::from(t.wide);
    let mut words = [Word::Inside; 10];
    for (k, w) in words.iter_mut().enumerate() {
        let v = inst.read(Reg::V(*regs.get(first + k)?))?;
        *w = word(p, flow, head, body, v);
    }
    Some(words)
}

fn word(p: &Program, flow: &Flow, head: usize, body: &BTreeSet<usize>, v: Value) -> Word {
    let outside = |x: Value| flow.block_of(x).is_none_or(|b| !body.contains(&b));
    if outside(v) {
        return Word::Before(v);
    }
    // Carried round the loop by the head itself: its value on entry.
    if let Made::Phi(b, k) = flow.made[&v]
        && b == head
    {
        let block = &p.blocks[head];
        let mut from = block.preds.iter().zip(&block.phis[k].args).filter(|(q, _)| !body.contains(q)).map(|(_, &a)| a);
        if let (Some(entry), None) = (from.next(), from.next()) {
            return Word::Carried { entry };
        }
    }
    // The same value under two names (a register copied before the loop) is
    // one value.
    let named = |mut x: Value| {
        for _ in 0..16 {
            let Some(&Made::Inst(b, i)) = flow.made.get(&x) else { break };
            let inst = &p.blocks[b].insts[i];
            if inst.name() != "v_mov_b32" || !flow.passes[&(b, i)].is_empty() && body.contains(&b) {
                break;
            }
            let ops = &flow.operands[&(b, i)];
            let Some(&(_, from)) = inst.reads.iter().find(|(r, v)| matches!(r, Reg::V(_)) && ops.contains(v)) else { break };
            x = from;
        }
        x
    };
    // A walk that tests both levels at one node test keeps the ray in the
    // registers the test reads and puts the instance's ray there for the
    // bottom level, then the program's back. Back through the copies and the
    // joins, the values from before the loop are the ray on entry; what the
    // loop computes on the way is the other space's ray (the extent: a
    // committed t).
    // (`kept`: reached as the old value of a register an instruction
    // writes, what the lanes outside its EXEC keep. Such a value says what
    // the word is only where nothing an instruction names does.)
    let mut entry = BTreeSet::new();
    let mut weak = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut work = vec![(v, false)];
    while let Some((x, kept)) = work.pop() {
        if !seen.insert((x, kept)) {
            continue;
        }
        let mut found = |e: Value| if kept { weak.insert(e) } else { entry.insert(e) };
        if outside(x) {
            found(named(x));
            continue;
        }
        match flow.made[&x] {
            Made::Phi(b, k) => {
                let block = &p.blocks[b];
                for (q, &arg) in block.preds.iter().zip(&block.phis[k].args) {
                    // The head's values from outside are the entry's.
                    if b == head && !body.contains(q) {
                        found(named(arg));
                    } else {
                        work.push((arg, kept));
                    }
                }
            }
            Made::Inst(b, i) => {
                let inst = &p.blocks[b].insts[i];
                work.extend(flow.passes[&(b, i)].iter().filter(|(_, into)| *into == x).map(|p| (p.0, true)));
                if copies(inst.name()) {
                    let ops = &flow.operands[&(b, i)];
                    // (A move of a scalar register too: a ray's word that
                    // is the same in every lane, a light's direction.)
                    let moved = inst.name() == "v_mov_b32";
                    work.extend(
                        inst.reads
                            .iter()
                            .filter(|(r, v)| (matches!(r, Reg::V(_)) || moved && matches!(r, Reg::S(c) if *c < 104)) && ops.contains(v))
                            .map(|r| (r.1, kept)),
                    );
                }
            }
        }
    }
    if entry.is_empty() {
        entry = weak;
    }
    let mut entry = entry.into_iter();
    match (entry.next(), entry.next()) {
        (Some(entry), None) => Word::Carried { entry },
        _ => Word::Inside,
    }
}

/// Where a value comes from.
#[derive(Clone, Copy)]
enum Made {
    Phi(usize, usize),
    Inst(usize, usize),
}

/// How the program's values flow: where each is made, what each instruction
/// names as operands (not the old value of a VGPR it writes, which the lanes
/// outside EXEC keep: that only passes through), and which values something
/// uses in the end.
struct Flow {
    made: HashMap<Value, Made>,
    /// By instruction: the values it reads as operands.
    operands: HashMap<(usize, usize), Vec<Value>>,
    /// By instruction: the old values that pass through it, each with the
    /// value it passes into.
    passes: HashMap<(usize, usize), Vec<(Value, Value)>>,
    live: BTreeSet<Value>,
    /// Of them, the values an instruction reads as an operand, itself or
    /// through joins: not those only kept as a register's old value.
    direct: BTreeSet<Value>,
    /// By value: the instructions that read it as an operand, and the
    /// joins it is an argument of.
    readers: HashMap<Value, Vec<(usize, usize)>>,
    joined: HashMap<Value, Vec<(usize, usize)>>,
}

impl Flow {
    fn of(p: &Program) -> Flow {
        let mut made = HashMap::new();
        let mut operands = HashMap::new();
        let mut passes = HashMap::new();
        let mut live = BTreeSet::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                made.insert(phi.value, Made::Phi(b, k));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, Made::Inst(b, i));
                }
                let named = if is_query(inst) {
                    Some(query_ray_vgprs(inst))
                } else {
                    super::operand_vgprs(inst, p.wave64)
                };
                let mut ops = Vec::new();
                let mut pass = Vec::new();
                for &(reg, v) in &inst.reads {
                    let old = match (reg, &named) {
                        (Reg::V(r), Some(named)) => !named.contains(&r),
                        _ => false,
                    };
                    match (old, inst.write(reg)) {
                        (true, Some(into)) => pass.push((v, into)),
                        _ => ops.push(v),
                    }
                }
                live.extend(ops.iter().copied());
                operands.insert((b, i), ops);
                passes.insert((b, i), pass);
            }
        }
        // A value that only passes into values nothing uses is not used.
        let mut feeds: HashMap<Value, Vec<Value>> = HashMap::new();
        for block in &p.blocks {
            for phi in &block.phis {
                for &a in &phi.args {
                    feeds.entry(phi.value).or_default().push(a);
                }
            }
        }
        let mut direct = live.clone();
        let mut work: Vec<Value> = direct.iter().copied().collect();
        while let Some(v) = work.pop() {
            for &from in feeds.get(&v).map_or(&[][..], |f| f) {
                if direct.insert(from) {
                    work.push(from);
                }
            }
        }
        for pass in passes.values() {
            for &(from, into) in pass {
                feeds.entry(into).or_default().push(from);
            }
        }
        let mut work: Vec<Value> = live.iter().copied().collect();
        while let Some(v) = work.pop() {
            for &from in feeds.get(&v).map_or(&[][..], |f| f) {
                if live.insert(from) {
                    work.push(from);
                }
            }
        }
        let mut readers: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (&at, ops) in &operands {
            for &v in ops {
                readers.entry(v).or_default().push(at);
            }
        }
        let mut joined: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                for &a in &phi.args {
                    joined.entry(a).or_default().push((b, k));
                }
            }
        }
        Flow { made, operands, passes, live, direct, readers, joined }
    }

    fn block_of(&self, v: Value) -> Option<usize> {
        self.made.get(&v).map(|m| match *m {
            Made::Phi(b, _) | Made::Inst(b, _) => b,
        })
    }
}

/// Instructions that hand a value on unchanged (for some lanes).
fn copies(name: &str) -> bool {
    matches!(name, "v_mov_b32" | "s_mov_b32" | "v_cndmask_b32" | "v_readfirstlane_b32" | "s_cselect_b32")
}

/// The node pointers the tests are given, each with its level, and the
/// tests' result dwords.
fn node_pointers(p: &Program, flow: &Flow, tests: &[Test]) -> (HashMap<Value, Level>, HashMap<Value, u8>) {
    // The node pointers the tests are given, and the tests' result dwords.
    let mut pointers: HashMap<Value, Level> = HashMap::new();
    let mut dwords: HashMap<Value, u8> = HashMap::new();
    // A walk of two node tests has the top level's first; a walk of one
    // tests both levels there.
    let two = tests.len() > 1;
    for (n, t) in tests.iter().enumerate() {
        let level = match (two, n) {
            (false, _) => Level::Either,
            (true, 0) => Level::Top,
            (true, _) => Level::Bottom,
        };
        let inst = &p.blocks[t.block].insts[t.inst];
        let Fields::Image { data, addr, .. } = &inst.fields else { continue };
        if let Some(Operand::Vector { reg, .. }) = addr.first()
            && let Some(v) = inst.read(Reg::V(*reg))
        {
            pointers.insert(v, level);
            // A walk that takes the top level with the whole wave keeps
            // its node pointer in a scalar and moves it into the test's
            // operand: the scalar is the pointer.
            if let Some(&Made::Inst(b, i)) = flow.made.get(&v)
                && p.blocks[b].insts[i].name() == "v_mov_b32"
            {
                let mov = &p.blocks[b].insts[i];
                pointers.extend(
                    mov.reads
                        .iter()
                        .filter(|(r, x)| matches!(r, Reg::S(c) if *c < 104) && flow.operands[&(b, i)].contains(x))
                        .map(|r| (r.1, level)),
                );
            }
            // A 64-bit test is given the node's address: the structure's,
            // shifted into place, plus the node pointer, which is what a
            // walk keeps of a committed node.
            if t.wide
                && let Some(&Made::Inst(b, i)) = flow.made.get(&v)
                && p.blocks[b].insts[i].name() == "v_add_co_u32"
            {
                let add = &p.blocks[b].insts[i];
                pointers.extend(
                    add.reads
                        .iter()
                        .filter(|(r, x)| matches!(r, Reg::V(_)) && flow.operands[&(b, i)].contains(x))
                        .map(|r| (r.1, level)),
                );
            }
        }
        if let Operand::Vector { reg, .. } = *data {
            for k in 0..4 {
                if let Some(v) = inst.write(Reg::V(reg + k)) {
                    dwords.insert(v, k);
                }
            }
        }
    }
    (pointers, dwords)
}

/// The result registers of the loop `body` and what the walk leaves in each.
fn results(
    p: &Program,
    flow: &Flow,
    head: usize,
    body: &BTreeSet<usize>,
    tests: &[Test],
    ray: Option<&[Word; 10]>,
) -> (Vec<(Reg, Role)>, Vec<(Reg, Vec<(usize, Role)>)>, Vec<(usize, Field)>) {
    // The loop's values something outside it uses: read as an operand there,
    // or passed into a value that is used.
    let mut out: BTreeSet<Value> = BTreeSet::new();
    // Of them, those read as an operand outside (through joins).
    let mut read: BTreeSet<Value> = BTreeSet::new();
    let inside = |v: Value| flow.block_of(v).is_some_and(|b| body.contains(&b));
    for (b, block) in p.blocks.iter().enumerate() {
        if body.contains(&b) {
            continue;
        }
        for phi in &block.phis {
            if flow.live.contains(&phi.value) {
                out.extend(phi.args.iter().copied().filter(|&v| inside(v)));
            }
            if flow.direct.contains(&phi.value) {
                read.extend(phi.args.iter().copied().filter(|&v| inside(v)));
            }
        }
        for i in 0..block.insts.len() {
            out.extend(flow.operands[&(b, i)].iter().copied().filter(|&v| inside(v)));
            read.extend(flow.operands[&(b, i)].iter().copied().filter(|&v| inside(v)));
            out.extend(flow.passes[&(b, i)].iter().filter(|(v, into)| inside(*v) && flow.live.contains(into)).map(|p| p.0));
        }
    }
    let reg_of = |v: Value| match flow.made[&v] {
        Made::Phi(b, k) => p.blocks[b].phis[k].reg,
        Made::Inst(b, i) => p.blocks[b].insts[i].writes.iter().find(|w| w.1 == v).map(|w| w.0).unwrap(),
    };
    // The extent's register: the head's phi the first test's extent reads.
    let extent = tests.first().and_then(|t| {
        let inst = &p.blocks[t.block].insts[t.inst];
        let Fields::Image { addr, .. } = &inst.fields else { return None };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let reg = Reg::V(*regs.get(1 + usize::from(t.wide))?);
        matches!(ray?.first()?, Word::Carried { .. }).then_some(reg)
    });
    let (pointers, dwords) = node_pointers(p, flow, tests);
    let mut by_reg: std::collections::BTreeMap<Reg, BTreeSet<Role>> = Default::default();
    let mut leaves: std::collections::BTreeMap<Reg, BTreeSet<(usize, Role)>> = Default::default();
    let mut nulls: BTreeSet<Reg> = BTreeSet::new();
    for &v in &out {
        let reg = reg_of(v);
        let roles = by_reg.entry(reg).or_default();
        if matches!(reg, Reg::S(super::EXEC) | Reg::S(127)) {
            roles.insert(Role::Exec);
            continue;
        }
        if Some(reg) == extent {
            roles.insert(Role::Extent);
            continue;
        }
        // Back through the copies to what the loop put there.
        // A value reached only as the old value of a register an
        // instruction writes is what the lanes outside EXEC keep there: the
        // walk writes its results in the lanes that commit, so such a value
        // says what the register holds only where nothing else does.
        let mut weak = BTreeSet::new();
        let mut seen = BTreeSet::new();
        // `told`: the level a choice on the way said the value is of (a
        // walk of one node test for both levels; [`instance_choice`]).
        let mut work: Vec<(Value, bool, Option<Level>)> = vec![(v, false, None)];
        while let Some((x, kept, told)) = work.pop() {
            if !seen.insert((x, kept, told)) {
                continue;
            }
            if let Some(&level) = pointers.get(&x) {
                let level = if level == Level::Either { told.unwrap_or(level) } else { level };
                if kept { weak.insert(Role::Pointer(level)) } else { roles.insert(Role::Pointer(level)) };
                continue;
            }
            match flow.made.get(&x) {
                // From before the loop: the value on entry, a miss's.
                None => {}
                Some(&Made::Phi(b, _)) | Some(&Made::Inst(b, _)) if !body.contains(&b) => {}
                Some(&Made::Phi(b, k)) => work.extend(p.blocks[b].phis[k].args.iter().map(|&a| (a, kept, told))),
                Some(&Made::Inst(b, i)) => {
                    let inst = &p.blocks[b].insts[i];
                    work.extend(flow.passes[&(b, i)].iter().filter(|(_, into)| *into == x).map(|p| (p.0, true, told)));
                    if copies(inst.name()) {
                        // Not the lane mask a choice is made by.
                        let mask = inst.name() == "v_cndmask_b32" || inst.name() == "s_cselect_b32";
                        let ops = &flow.operands[&(b, i)];
                        let values = inst.reads.iter().filter(|(r, v)| {
                            ops.contains(v)
                                && !matches!(r, Reg::S(super::EXEC) | Reg::S(127) | Reg::Scc)
                                && !(mask && matches!(r, Reg::S(_)) && inst.name() == "v_cndmask_b32" && is_mask(inst, *r))
                        });
                        let choice = instance_choice(p, flow, inst);
                        work.extend(values.map(|r| {
                            let level = match choice {
                                Some((node, _)) if node == r.1 => Some(Level::Top),
                                Some((_, other)) if other == r.1 => Some(Level::Bottom),
                                _ => told,
                            };
                            (r.1, kept, level)
                        }));
                        // A constant the copy hands on is a value of the
                        // walk's own: a flag it sets.
                        let constants = match &inst.fields {
                            Fields::Valu(v) => v.src.iter().take(if mask { 2 } else { 1 }).any(|o| constant(o).is_some()),
                            Fields::Sop { src, .. } => src.iter().any(|o| constant(o).is_some()),
                            _ => false,
                        };
                        // A register's 0 where the walk has no such node
                        // (the instance pointer, back at the top level):
                        // nothing a pointer's register holds at a commit.
                        let zero = match &inst.fields {
                            Fields::Valu(v) => v.src.iter().take(if mask { 2 } else { 1 }).all(|o| constant(o).is_none_or(|k| k == 0)),
                            _ => false,
                        };
                        if constants && zero && fold(p, flow, head, body, x, 0).is_none() {
                            if !kept {
                                nulls.insert(reg);
                            }
                        } else if constants {
                            let role = match fold(p, flow, head, body, x, 0) {
                                Some(k) => Role::Fixed(k),
                                None => Role::Other,
                            };
                            if !kept {
                                leaves.entry(reg).or_default().insert((inst.machine.offset, role));
                            }
                            if kept { weak.insert(role) } else { roles.insert(role) };
                        }
                    } else {
                        let role = computed(p, flow, head, body, &dwords, reg, (b, i));
                        if !kept {
                            leaves.entry(reg).or_default().insert((inst.machine.offset, role));
                        }
                        if kept { weak.insert(role) } else { roles.insert(role) };
                    }
                }
            }
        }
        if roles.is_empty() {
            roles.extend(weak);
        }
        if roles.is_empty() {
            // Only ever the value on entry, through the loop's joins and
            // copies: the walk leaves the register as it found it.
            roles.insert(Role::Kept);
        }
    }
    // A 0 the walk puts in a register that is not a pointer's is a value
    // of its own.
    for reg in nulls {
        let roles = by_reg.entry(reg).or_default();
        if !roles.iter().any(|r| matches!(r, Role::Pointer(_))) {
            roles.insert(Role::Other);
        }
    }
    // The node pointers the walk leaves, and what the code after it does
    // with them: tests them, or loads the committed hit's fields through
    // them ([`node_reads`]). Anything else is not explained.
    let mut left: HashMap<Value, Level> = HashMap::new();
    for &v in &out {
        if let Some(roles) = by_reg.get(&reg_of(v))
            && let (Some(&Role::Pointer(level)), 1) = (roles.iter().next(), roles.len())
        {
            left.insert(v, level);
        }
    }
    let fields = match node_reads(p, flow, body, &left, false) {
        Some(fields) => fields,
        None => {
            for &v in left.keys() {
                by_reg.entry(reg_of(v)).or_default().insert(Role::Other);
            }
            Vec::new()
        }
    };
    let read_regs: BTreeSet<Reg> = read.iter().map(|&v| reg_of(v)).collect();
    let results: Vec<(Reg, Role)> = by_reg
        .into_iter()
        .map(|(reg, roles)| {
            let mut roles: Vec<Role> = roles.into_iter().collect();
            let role = if roles.len() == 1 { roles.remove(0) } else { Role::Other };
            (reg, if role == Role::Other && !read_regs.contains(&reg) { Role::Kept } else { role })
        })
        .collect();
    let leaves = results
        .iter()
        .filter(|r| r.1 == Role::Other)
        .map(|r| (r.0, leaves.get(&r.0).map(|l| l.iter().copied().collect()).unwrap_or_default()))
        .collect();
    (results, leaves, fields)
}

/// For a `v_cndmask_b32` that chooses by whether a node is an instance's
/// (`v_cmp_eq_u32 mask, 6, kind`, the kind a node pointer's low three bits):
/// the value it takes where the node is one, and the value where it is not.
/// A walk of one node test for both levels keeps the pointer it tested by
/// such choices: the instance's in one register, the triangle's in another.
fn instance_choice(p: &Program, flow: &Flow, inst: &super::Inst) -> Option<(Value, Value)> {
    if inst.name() != "v_cndmask_b32" {
        return None;
    }
    let Fields::Valu(valu) = &inst.fields else { return None };
    let value = |o: &Operand| match *o {
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    };
    let Operand::Scalar { code, .. } = valu.src.last()? else { return None };
    let &Made::Inst(b, i) = flow.made.get(&inst.read(Reg::S(*code))?)? else { return None };
    let cmp = &p.blocks[b].insts[i];
    let Fields::Valu(c) = &cmp.fields else { return None };
    let equal = match cmp.name() {
        "v_cmp_eq_u32" => true,
        "v_cmp_ne_u32" => false,
        _ => return None,
    };
    let (six, kind) = match (constant(c.src.first()?), constant(c.src.get(1)?)) {
        (Some(6), None) => (true, c.src.get(1)?),
        (None, Some(6)) => (true, c.src.first()?),
        _ => (false, c.src.first()?),
    };
    if !six {
        return None;
    }
    // The kind: a pointer's low three bits.
    let Operand::Vector { reg, .. } = *kind else { return None };
    let &Made::Inst(kb, ki) = flow.made.get(&cmp.read(Reg::V(reg))?)? else { return None };
    let and = &p.blocks[kb].insts[ki];
    let Fields::Valu(a) = &and.fields else { return None };
    if and.name() != "v_and_b32" || !a.src.iter().any(|o| constant(o) == Some(7)) {
        return None;
    }
    let (unset, set) = (value(valu.src.first()?), value(valu.src.get(1)?));
    let (node, other) = if equal { (set, unset) } else { (unset, set) };
    // One side may be a constant (0 where there is no such node).
    Some((node.unwrap_or(Value(u32::MAX)), other.unwrap_or(Value(u32::MAX))))
}

/// Whether `reg` is the lane mask `v_cndmask_b32` chooses by: its last
/// operand.
fn is_mask(inst: &super::Inst, reg: Reg) -> bool {
    let Fields::Valu(valu) = &inst.fields else {
        return false;
    };
    let Some(Operand::Scalar { code, .. }) = valu.src.last() else {
        return false;
    };
    matches!(reg, Reg::S(c) if c == *code || c == *code + 1)
}

/// What an instruction of the loop computes for a result register, from the
/// node tests' result dwords it is made of within one pass.
fn computed(
    p: &Program,
    flow: &Flow,
    head: usize,
    body: &BTreeSet<usize>,
    dwords: &HashMap<Value, u8>,
    reg: Reg,
    at: (usize, usize),
) -> Role {
    let inst = &p.blocks[at.0].insts[at.1];
    // The register plus a constant: a count.
    if matches!(inst.name(), "v_add_nc_u32" | "s_add_i32" | "s_add_u32" | "v_add_u32")
        && inst.read(reg).is_some()
        && flow.operands[&at].iter().filter(|v| flow.made.contains_key(v)).count() <= 2
        && inst.reads.iter().filter(|(r, _)| matches!(r, Reg::V(_))).all(|(r, _)| *r == reg)
    {
        return Role::Count;
    }
    // 0xFE or 0xFF, turned over by a bit: the hit kind.
    let kinds = |v: Value| match flow.made.get(&v) {
        Some(&Made::Inst(b, i)) => {
            let pick = &p.blocks[b].insts[i];
            let Fields::Valu(valu) = &pick.fields else { return false };
            let mut ks: Vec<u32> = valu.src.iter().filter_map(constant).collect();
            // A register a literal was moved into counts as it.
            for o in &valu.src {
                if let Operand::Vector { reg, .. } = o
                    && let Some(x) = pick.read(Reg::V(*reg))
                    && let Some(&Made::Inst(mb, mi)) = flow.made.get(&x)
                    && p.blocks[mb].insts[mi].name() == "v_mov_b32"
                    && let Fields::Valu(m) = &p.blocks[mb].insts[mi].fields
                {
                    ks.extend(m.src.first().and_then(constant));
                }
            }
            pick.name() == "v_cndmask_b32" && ks.contains(&0xFE) && ks.contains(&0xFF)
        }
        _ => false,
    };
    if inst.name() == "v_xor_b32" && flow.operands[&at].iter().any(|&v| kinds(v)) {
        return Role::HitKind;
    }
    let mut from = BTreeSet::new();
    let mut seen = BTreeSet::new();
    // Values only: not EXEC and the masks that guard the instruction, which
    // on the triangle path are made from the node's type and so from the
    // box tests' results.
    let mut work: Vec<Value> =
        inst.reads.iter().filter(|(r, v)| matches!(r, Reg::V(_)) && flow.operands[&at].contains(v)).map(|r| r.1).collect();
    while let Some(x) = work.pop() {
        if !seen.insert(x) || seen.len() > 4096 {
            continue;
        }
        if let Some(&k) = dwords.get(&x) {
            from.insert(k);
            continue;
        }
        match flow.made.get(&x) {
            Some(&Made::Inst(b, i)) if body.contains(&b) => {
                // Values only: not the masks and flags that guard them.
                let inst = &p.blocks[b].insts[i];
                work.extend(
                    inst.reads
                        .iter()
                        .filter(|(r, v)| matches!(r, Reg::V(_)) && flow.operands[&(b, i)].contains(v))
                        .map(|r| r.1),
                );
            }
            // Not across passes. The registers a test writes are used
            // again on the box path (sorting the children); the code that
            // reads a triangle's result runs in the lanes that tested a
            // triangle, so where a join brings a test's own result dword
            // that is what it reads.
            Some(&Made::Phi(b, k)) if body.contains(&b) && b != head => {
                let args = &p.blocks[b].phis[k].args;
                if args.iter().any(|a| dwords.contains_key(a)) {
                    work.extend(args.iter().copied().filter(|a| dwords.contains_key(a)));
                } else {
                    work.extend(args.iter().copied());
                }
            }
            _ => {}
        }
    }
    let from: Vec<u8> = from.into_iter().collect();
    match from[..] {
        [0, 1] => Role::T,
        [1, 2] => Role::BaryI,
        [1, 3] => Role::BaryJ,
        [1] => Role::Facing,
        _ => Role::Other,
    }
}

/// Which side of a triangle a walk leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cull {
    None,
    Back,
    Front,
}

/// Where a walk's ray begins: a triangle is taken from this t on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TMin {
    Zero,
    /// A register's value from before the walk (f32).
    Value(Value),
}

/// What a walk does with a triangle by its opacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opaque {
    /// It has no test of it: every triangle is taken.
    Force,
    /// It takes only triangles that are opaque (the triangle's own flag,
    /// with the instance's overrides) and has no code for the others.
    Only,
    /// It takes each triangle as the triangle's flag and the instance's
    /// overrides say, with code of its own for the others ([`feed`]).
    Found,
    /// It takes every triangle as not opaque (the walk's own override).
    ForceNon,
}

/// The instance mask a walk tests with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Masked {
    Fixed(u8),
    /// A scalar register's low byte, which nothing in the walk writes.
    Register(Reg),
}

/// A result of a [`Query`]: the register, the value the query's instruction
/// writes there, what it is, and the register's value on entry (a miss's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Out {
    pub reg: Reg,
    pub value: Value,
    pub role: Role,
    pub entry: Option<Value>,
}

/// A walk as one host ray query: what [`substitute`] leaves in the walk's
/// place, for the lowering (`emit::lower::bvh`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    /// The code offset of the instruction that stands for the query in the
    /// new program: the walk's first node test, alone in a block, reading
    /// the ray and writing the results.
    pub at: usize,
    /// Extent (t max), origin xyz, direction xyz, as on entry.
    pub ray: [Value; 7],
    /// The instance mask the walk tests an instance's own against.
    pub mask: u8,
    pub cull: Cull,
    pub t_min: TMin,
    pub opaque: Opaque,
    pub results: Vec<Out>,
    /// The loads after the walk of the committed hit's fields, by code
    /// offset: each is the query's own field in the lowering.
    pub fields: Vec<(usize, Field)>,
    /// The scalar load whose first two dwords are the structure view's
    /// address (the view's descriptor in a table), by its code offset.
    pub view: Option<usize>,
    /// Other loads the view's address may come from, on other ways to the
    /// walk: all of the same view, or the walk is not taken.
    pub view_also: Vec<usize>,
    /// The scalar load of the structure's root pointer, by its code offset:
    /// with no console structure in memory it reads nothing, and a root not
    /// above 0 skips the walk, so the lowering makes it 1 (an empty host
    /// structure is a miss of the query itself).
    pub root: Option<usize>,
    /// The walk's values that code outside it read, each with what stands
    /// for it now: for a query taken earlier whose ray or values on entry
    /// were this walk's results ([`Query::renamed`]).
    pub replaced: Vec<(Value, Value)>,
    /// For a walk whose own code of a candidate stays ([`feed`]): the
    /// instructions and registers of the loop left. Then `at` is the
    /// stepping instruction, and `ray`, `t_min`, `results` and `replaced`
    /// say nothing.
    pub candidates: Option<Candidates>,
    /// Dynamic `RayFlags` value from before the walk, if not fixed.
    pub flags: Option<Value>,
}

impl Query {
    /// This query after `later` was taken out of the same program: a ray
    /// word or a value on entry that was a value of that walk is what
    /// stands for it.
    pub fn renamed(&mut self, later: &Query) {
        let new = |v: &mut Value| {
            if let Some(&(_, to)) = later.replaced.iter().find(|r| r.0 == *v) {
                *v = to;
            }
        };
        self.ray.iter_mut().for_each(new);
        if let TMin::Value(v) = &mut self.t_min {
            new(v);
        }
        if let Some(v) = &mut self.flags {
            new(v);
        }
        for out in &mut self.results {
            if let Some(entry) = &mut out.entry {
                new(entry);
            }
        }
    }
}

/// What a walk's query is traced with, read from the walk's code.
struct Traced {
    view: Option<usize>,
    view_also: Vec<usize>,
    root: Option<usize>,
    mask: Masked,
    cull: Cull,
    /// `None`: 0. Else the register the walk compares a t with and its
    /// value, made before the walk.
    t_min: Option<(Reg, Value)>,
    opaque: Opaque,
    /// Dynamic `RayFlags` register when the walk decodes cull bits from a
    /// register instead of a compile-time constant, with its value before the
    /// walk.
    flags: Option<(Reg, Value)>,
}

/// A candidate's initial filters can occupy several blocks: each excludes
/// lanes with `s_cbranch_execz` to the same exit. Follow only their unique
/// fallthrough edges, not the later, arbitrary triangle code.
fn candidate_test_blocks(p: &Program, body: &BTreeSet<usize>, first: usize) -> Vec<usize> {
    let mut blocks = vec![first];
    let mut current = first;
    loop {
        let block = &p.blocks[current];
        let super::Exit::Branch { taken, not_taken } = block.exit else { break };
        if block.insts.last().is_none_or(|i| i.name() != "s_cbranch_execz")
            || taken == not_taken
            || !body.contains(&not_taken)
            || p.blocks[not_taken].preds != [current]
            || blocks.contains(&not_taken)
        {
            break;
        }
        let next = &p.blocks[not_taken];
        if !matches!(next.exit, super::Exit::Branch { taken: target, .. } if target == taken)
            || next.insts.last().is_none_or(|i| i.name() != "s_cbranch_execz")
        {
            break;
        }
        blocks.push(not_taken);
        current = not_taken;
    }
    blocks
}

#[cfg(test)]
mod candidate_tests {
    use super::*;

    fn program(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 32).unwrap()
    }

    #[test]
    fn candidate_filters_follow_only_the_common_exec_zero_exit() {
        let p = program(&[
            0xBF88_0004, // s_cbranch_execz -> 20
            0xBF88_0003, // s_cbranch_execz -> 20 (distance test's block)
            0xBF88_0001, // s_cbranch_execz -> 16 (the candidate's own code)
            0xBF81_0000, // s_endpgm
            0xBF81_0000, // s_endpgm
            0xBF81_0000, // s_endpgm
        ]);
        let body = (0..p.blocks.len()).collect();
        assert_eq!(candidate_test_blocks(&p, &body, 0), vec![0, 1]);
        assert_eq!(candidate_test_blocks(&p, &BTreeSet::from([0]), 0), vec![0]);
    }

    #[test]
    fn candidate_filters_stop_at_a_join() {
        let p = program(&[
            0xBF84_0001, // s_cbranch_scc0 -> 8
            0xBF88_0002, // s_cbranch_execz -> 16
            0xBF88_0001, // s_cbranch_execz -> 16, also reached from the entry
            0xBF81_0000, // s_endpgm
            0xBF81_0000, // s_endpgm
        ]);
        let body = (0..p.blocks.len()).collect();
        assert_eq!(candidate_test_blocks(&p, &body, 1), vec![1]);
    }
}

/// `candidates`: for a walk whose own code of a candidate stays
/// ([`feed`]), which may hold code of the program's own.
fn traced(p: &Program, flow: &Flow, site: &Site, pre_at: usize, candidates: bool, tested: Option<usize>) -> Result<Traced, &'static str> {
    let body_set: BTreeSet<usize> = site.blocks.iter().copied().collect();
    let body = &body_set;
    let head = site.entry;
    let first = site.tests[0];
    // The loads before the walk it depends on.
    let before = |v: Value, load: &str| -> Option<usize> {
        // Back through copies and shifts into place to a scalar load.
        let mut x = v;
        for _ in 0..32 {
            let &Made::Inst(b, i) = flow.made.get(&x)? else {
                // A join: the head's, from before the walk.
                let &Made::Phi(pb, k) = flow.made.get(&x)? else { return None };
                if pb != head {
                    return None;
                }
                x = p.blocks[pb].phis[k].args[pre_at];
                continue;
            };
            let inst = &p.blocks[b].insts[i];
            if inst.name().starts_with(load) {
                return (!body.contains(&b)).then_some(inst.machine.offset);
            }
            if !matches!(inst.name(), "s_mov_b32" | "v_mov_b32" | "s_lshr_b64" | "v_readfirstlane_b32" | "v_readlane_b32") {
                return None;
            }
            // A lane read of a register every lane of which is the value
            // (a scalar moved into it): the register, not the lane's number.
            let lane_read = inst.name().starts_with("v_read");
            x = inst
                .reads
                .iter()
                .find(|(r, _)| {
                    !matches!(r, Reg::S(super::EXEC) | Reg::S(127) | Reg::Scc)
                        && inst.write(*r).is_none()
                        && (!lane_read || matches!(r, Reg::V(_)))
                })?
                .1;
        }
        None
    };
    let test = &p.blocks[first.block].insts[first.inst];
    let Fields::Image { addr, .. } = &test.fields else {
        return Err("a node test that is not an image instruction");
    };
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let Fields::Image { rsrc: Operand::Scalar { code, .. }, .. } = &test.fields else {
        return Err("a node test with no descriptor");
    };
    let mut view_also: Vec<usize> = Vec::new();
    let (view, root) = if first.wide {
        // A 64-bit node test is given the node's address, made in the loop
        // from the structure's own (the view's, shifted into place before
        // the loop) and the node pointer: the view is the one load of a
        // descriptor before the loop that address is made of. (The root
        // pointer is loaded per lane: `emit::queries::lane_roots`.)
        // The loads `from` is made of, and the scalar registers' values
        // from before the loop that the loop's own instructions name on the
        // way.
        let made_of = |from: Vec<Value>| {
            let mut loads = BTreeSet::new();
            let mut scalars = Vec::new();
            let mut seen = BTreeSet::new();
            let mut work = from;
            while let Some(x) = work.pop() {
                if !seen.insert(x) || seen.len() > 4096 {
                    continue;
                }
                match flow.made.get(&x) {
                    Some(&Made::Phi(b, k)) => work.extend(p.blocks[b].phis[k].args.iter().copied()),
                    Some(&Made::Inst(b, i)) => {
                        let inst = &p.blocks[b].insts[i];
                        if inst.name().starts_with("s_load_dwordx") {
                            if !body.contains(&b) {
                                loads.insert(inst.machine.offset);
                            }
                            continue;
                        }
                        if matches!(
                            inst.name(),
                            "v_mov_b32" | "s_mov_b32" | "v_cndmask_b32" | "v_add_co_u32" | "v_add_co_ci_u32" | "v_lshlrev_b64" | "s_lshr_b64" | "s_and_b32"
                        ) {
                            // Its operands: not the old value of a register it
                            // writes, which an earlier walk's base may be.
                            let ops = &flow.operands[&(b, i)];
                            for (r, v) in &inst.reads {
                                if !ops.contains(v) || matches!(r, Reg::S(super::EXEC) | Reg::S(127) | Reg::Scc) {
                                    continue;
                                }
                                let before = flow.block_of(*v).is_none_or(|vb| !body.contains(&vb));
                                if body.contains(&b) && before && matches!(r, Reg::S(_)) {
                                    scalars.push(*v);
                                }
                                work.push(*v);
                            }
                        }
                    }
                    None => {}
                }
            }
            (loads, scalars)
        };
        let (mut loads, scalars) = made_of((0..2).filter_map(|k| test.read(Reg::V(regs[k]))).collect());
        // The structure's address the walk goes back to at the top level is
        // a scalar register's from before the loop; what the node's address
        // register held on entry may be an earlier walk's.
        if loads.len() > 1 {
            let (named, _) = made_of(scalars);
            if named.len() == 1 {
                loads = named;
            }
        }
        // More than one: the loads on the ways to the walk, which the
        // lowering takes when they are all of one view.
        let mut loads = loads.into_iter();
        let first_load = loads.next();
        view_also = loads.collect();
        match first_load {
            Some(view) => (Some(view), None),
            _ => (None, None),
        }
    } else {
        (
            test.read(Reg::S(*code)).and_then(|v| before(v, "s_load_dwordx")),
            test.read(Reg::V(regs[0])).and_then(|v| before(v, "s_load_dword")),
        )
    };
    // The cull's multiplier of the triangle's facing: 1 leaves out back
    // faces, -1 front faces.
    let mut culls = BTreeSet::new();
    for &b in body {
        for inst in &p.blocks[b].insts {
            if let (Fields::Valu(v), "v_mul_i32_i24") = (&inst.fields, inst.name()) {
                culls.extend(v.src.iter().filter_map(|o| match o {
                    Operand::Const(129) => Some(Cull::Back as u8),
                    Operand::Const(193) => Some(Cull::Front as u8),
                    _ => None,
                }));
            }
        }
    }
    // A walk that chooses by the hit kind it made (0xFE a front face, 0xFF a
    // back face) does not commit the nearest triangle it meets: it keeps
    // one thing of the front faces and another of the back faces. One
    // query's committed hit is neither.
    for &b in body.iter().filter(|_| !candidates) {
        for inst in &p.blocks[b].insts {
            if let Fields::Valu(v) = &inst.fields
                && inst.name().starts_with("v_cmp")
                && v.src.iter().any(|o| matches!(constant(o), Some(0xFE | 0xFF)))
            {
                return Err("a walk that commits by the face it met");
            }
        }
    }
    // Code of the program's own inside the walk (a candidate's alpha test:
    // samples, buffer and image loads) is not a walk this reading takes.
    for &b in body.iter().filter(|_| !candidates) {
        for inst in &p.blocks[b].insts {
            let own = match &inst.fields {
                Fields::Image { .. } => !is_test(inst.name()),
                Fields::Buffer { .. } => true,
                _ => false,
            };
            if own {
                return Err("a walk with code of the program's own in it");
            }
        }
    }
    // Whether the walk tests a triangle's opacity: the node's flag bit and
    // the instance's two override bits made one number, compared with 1.
    let mut opaque = Opaque::Force;
    for &b in body {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let Fields::Valu(valu) = &inst.fields else { continue };
            if inst.name() != "v_and_or_b32" || valu.src.get(1).and_then(constant) != Some(1) {
                continue;
            }
            let Some(made) = inst.writes.first().map(|w| w.1) else { continue };
            let compared = flow.readers.get(&made).is_some_and(|r| {
                r.iter().any(|&(rb, ri)| {
                    let cmp = &p.blocks[rb].insts[ri];
                    let Fields::Valu(c) = &cmp.fields else { return false };
                    cmp.name() == "v_cmp_eq_u32" && c.src.iter().any(|o| constant(o) == Some(1))
                })
            });
            let _ = i;
            if compared {
                opaque = Opaque::Only;
            }
        }
    }
    // Where the ray begins: the walk's compare of a triangle's t with
    // something other than the extent.
    let first_test = site.tests[0];
    let extent_reg = {
        let t = &p.blocks[first_test.block].insts[first_test.inst];
        let Fields::Image { addr, .. } = &t.fields else { return Err("a node test that is not an image instruction") };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        Reg::V(regs[1 + usize::from(first_test.wide)])
    };
    let mut dwords: HashMap<Value, u8> = HashMap::new();
    for t in &site.tests {
        let inst = &p.blocks[t.block].insts[t.inst];
        if let Fields::Image { data: Operand::Vector { reg, .. }, .. } = &inst.fields {
            for k in 0..4 {
                if let Some(v) = inst.write(Reg::V(reg + k)) {
                    dwords.insert(v, k);
                }
            }
        }
    }
    let is_t = |v: Value| match flow.made.get(&v) {
        Some(&Made::Inst(b, i)) if body.contains(&b) => {
            let inst = &p.blocks[b].insts[i];
            inst.name().starts_with("v_mul")
                && inst.writes.first().is_some_and(|w| computed(p, flow, head, body, &dwords, w.0, (b, i)) == Role::T)
        }
        _ => false,
    };
    let mut starts: BTreeSet<Option<(Reg, Value)>> = BTreeSet::new();
    // For a fed walk, the distance test may follow another candidate
    // filter. Stop at the first block that supplies the near bound; later
    // comparisons belong to the program's own triangle code.
    let test_blocks = match tested {
        Some(first) => candidate_test_blocks(p, body, first),
        None => body.iter().copied().collect(),
    };
    for b in test_blocks {
        for inst in &p.blocks[b].insts {
            let Fields::Valu(valu) = &inst.fields else { continue };
            if !(inst.name().starts_with("v_cmp") && inst.name().ends_with("_f32")) || valu.src.len() < 2 {
                continue;
            }
            let side = |o: &Operand| match o {
                Operand::Vector { reg, .. } => inst.read(Reg::V(*reg)).map(|v| (Reg::V(*reg), v)),
                _ => None,
            };
            let (a, b2) = (side(&valu.src[0]), side(&valu.src[1]));
            let other = match (a, b2) {
                (Some((_, t)), None) if is_t(t) => constant(&valu.src[1]).map(|k| (k, None)),
                (None, Some((_, t))) if is_t(t) => constant(&valu.src[0]).map(|k| (k, None)),
                (Some((_, t)), Some((reg, v))) if is_t(t) => Some((1, Some((reg, v)))),
                (Some((reg, v)), Some((_, t))) if is_t(t) => Some((1, Some((reg, v)))),
                _ => None,
            };
            match other {
                // Against the constant 0.
                Some((0, None)) => {
                    starts.insert(None);
                }
                Some((_, None)) => return Err("a walk whose t min is not read"),
                // Against the extent: the far end. Against another
                // register: the near end, a value from before the walk.
                Some((_, Some((reg, v)))) if reg != extent_reg => match word(p, flow, head, body, v) {
                    Word::Before(x) | Word::Carried { entry: x } => {
                        starts.insert(Some((reg, x)));
                    }
                    Word::Inside => return Err("a walk whose t min is not read"),
                },
                _ => {}
            }
        }
        if tested.is_some() && !starts.is_empty() {
            break;
        }
    }
    let mut starts = starts.into_iter();
    let t_min = match (starts.next(), starts.next()) {
        (Some(None), None) => None,
        (Some(Some(v)), None) => Some(v),
        _ => return Err("a walk whose t min is not read"),
    };
    let masks = instance_masks(p, flow, body);
    let mask = match masks[..] {
        [one] => Masked::Fixed(one),
        [] => match mask_register(p, flow, body) {
            Some(reg) => Masked::Register(reg),
            None => return Err("a walk whose instance mask is not read"),
        },
        _ => return Err("a walk with more than one instance mask"),
    };
    // A walk with code of a candidate: the override it gives every
    // instance (`(flags & 3) | k`, k from bit 2: 1 opaque, 2 not), else
    // none of its own.
    if candidates {
        opaque = Opaque::Found;
        for &b in body {
            for inst in &p.blocks[b].insts {
                let Fields::Valu(valu) = &inst.fields else { continue };
                if inst.name() == "v_and_or_b32" && valu.src.get(1).and_then(constant) == Some(3) {
                    match valu.src.get(2).and_then(constant) {
                        Some(8) => opaque = Opaque::ForceNon,
                        Some(4) => opaque = Opaque::Force,
                        _ => {}
                    }
                }
            }
        }
    }
    let cull = match culls.into_iter().collect::<Vec<u8>>()[..] {
        [] => Cull::None,
        [c] if c == Cull::Back as u8 => Cull::Back,
        [c] if c == Cull::Front as u8 => Cull::Front,
        _ => return Err("a walk with more than one cull"),
    };
    let flags = flags_register(p, flow, head, body)?;
    if flags.is_some() && cull != Cull::None {
        return Err("a walk with both fixed and register ray flags");
    }
    Ok(Traced { view, view_also, root, mask, cull, t_min, opaque, flags })
}

/// `p` with the walk `site` taken out and one instruction in its place that
/// stands for a host ray query, and that query. Only a walk this reading
/// explains in full: why not, otherwise.
///
/// What is taken: a walk of 32-bit node tests whose ray is known, whose
/// results are each the extent, a node pointer, a pass count or EXEC as it
/// was, entered from one block, and whose ways out all go to one place.
pub fn substitute(p: &Program, site: &Site) -> Result<(Program, Query), &'static str> {
    let Some(words) = site.ray.filter(|_| site.ray_known()) else {
        return Err("a walk whose ray is not read");
    };
    let body: BTreeSet<usize> = site.blocks.iter().copied().collect();
    let head = site.entry;
    let flow = Flow::of(p);
    let mut outside = p.blocks[head].preds.iter().enumerate().filter(|(_, q)| !body.contains(q));
    let (Some((pre_at, &pre)), None) = (outside.next(), outside.next()) else {
        return Err("a walk entered from more than one block");
    };
    // A register's value on entry: the head's phi, from the block before.
    let entry_of = |reg: Reg| p.blocks[head].phis.iter().find(|phi| phi.reg == reg).map(|phi| phi.args[pre_at]);
    let ray: [Value; 7] = std::array::from_fn(|k| match words[k] {
        Word::Before(v) => v,
        Word::Carried { entry } => entry,
        Word::Inside => unreachable!(),
    });
    // The ways out: one block, or blocks that only jump to one place.
    let only_jumps = |b: usize| {
        let block = &p.blocks[b];
        block.insts.iter().all(|i| matches!(i.fields, Fields::Sopp { .. }))
            && block.preds.iter().all(|q| body.contains(q))
            && matches!(block.exit, super::Exit::Jump(_))
    };
    // Each way out is the place itself or a block that only jumps there.
    let place = |x: usize| match p.blocks[x].exit {
        super::Exit::Jump(to) if only_jumps(x) && p.blocks[x].phis.is_empty() => to,
        _ => x,
    };
    let first = *site.exits.first().ok_or("a walk with no way out")?;
    let to = place(first);
    if !site.exits.iter().all(|&x| place(x) == to) {
        return Err("a walk with ways out to more than one place");
    }
    // The query's block jumps to the place where the walk reaches it
    // directly, else to the first of the blocks that jump there; the other
    // such blocks go.
    let kept = if site.exits.contains(&to) { to } else { first };
    let dropped: BTreeSet<usize> = site.exits.iter().copied().filter(|&x| x != kept).collect();
    // EXEC as the walk finds it.
    let lanes = 1 + u8::from(p.wave64);
    let mut exec = Vec::new();
    for k in 0..lanes {
        let reg = Reg::S(super::EXEC + k);
        let found = entry_of(reg).or_else(|| p.blocks[head].insts.iter().find_map(|i| i.read(reg)));
        exec.push((reg, found.ok_or("a walk whose EXEC on entry is not read")?));
    }
    // What stands for each of the loop's values outside it.
    let role_of: HashMap<Reg, Role> = site.results.iter().copied().collect();
    let reg_of = |v: Value| match flow.made[&v] {
        Made::Phi(b, k) => p.blocks[b].phis[k].reg,
        Made::Inst(b, i) => p.blocks[b].insts[i].writes.iter().find(|w| w.1 == v).map(|w| w.0).unwrap(),
    };
    let mut next = flow.made.keys().map(|v| v.0).chain(p.inputs.iter().map(|i| i.1.0)).max().unwrap_or(0) + 1;
    let mut results: Vec<Out> = Vec::new();
    let mut why = None;
    let mut differ = false;
    let mut replaced: Vec<(Value, Value)> = Vec::new();
    let mut stand_in = |v: Value| -> Value {
        if !flow.block_of(v).is_some_and(|b| body.contains(&b)) {
            return v;
        }
        let reg = reg_of(v);
        if let Some(&(_, e)) = exec.iter().find(|e| e.0 == reg) {
            replaced.push((v, e));
            return e;
        }
        if let Some(out) = results.iter().find(|o| o.reg == reg) {
            replaced.push((v, out.value));
            return out.value;
        }
        // A register nothing after the walk uses (a dead join's) is Other
        // and not among the site's results.
        let role = match role_of.get(&reg) {
            Some(Role::Other) => {
                why = Some("a walk with a result this reading does not explain");
                Role::Other
            }
            Some(&role) => role,
            None => Role::Other,
        };
        let entry = entry_of(reg);
        if entry.is_none() && matches!(role, Role::Extent | Role::Pointer(_) | Role::Count | Role::Kept) {
            why = Some("a walk's result with no value on entry");
        }
        let value = Value(next);
        next += 1;
        results.push(Out { reg, value, role, entry });
        replaced.push((v, value));
        value
    };
    // The new program's blocks: the walk's are gone but its head, which
    // holds the query.
    let mut number = vec![usize::MAX; p.blocks.len()];
    let mut blocks = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if (body.contains(&b) && b != head) || dropped.contains(&b) {
            continue;
        }
        number[b] = blocks.len();
        blocks.push(block.clone());
    }
    for (b, block) in p.blocks.iter().enumerate() {
        if number[b] == usize::MAX || b == head {
            continue;
        }
        let new = &mut blocks[number[b]];
        // The walk's blocks before this one are now the query's block; the
        // ways out that are gone are gone from the joins after them.
        let mut preds = Vec::new();
        let mut keep = Vec::new();
        let mut from_walk: Option<usize> = None;
        for (k, &q) in block.preds.iter().enumerate() {
            if dropped.contains(&q) {
                continue;
            }
            if body.contains(&q) {
                if from_walk.is_none() {
                    from_walk = Some(k);
                    preds.push(number[head]);
                    keep.push(k);
                }
                continue;
            }
            preds.push(number[q]);
            keep.push(k);
        }
        new.preds = preds;
        for (phi, old) in new.phis.iter_mut().zip(&block.phis) {
            // Every way into this block from the walk brings the same
            // result, the query's.
            let walk: BTreeSet<Value> =
                block.preds.iter().zip(&old.args).filter(|(q, _)| body.contains(q)).map(|(_, &a)| stand_in(a)).collect();
            if walk.len() > 1 {
                differ = true;
            }
            phi.args = keep.iter().map(|&k| stand_in(old.args[k])).collect();
        }
        for inst in &mut new.insts {
            for r in &mut inst.reads {
                r.1 = stand_in(r.1);
            }
        }
        new.exit = match block.exit {
            super::Exit::Jump(t) => super::Exit::Jump(number[t]),
            super::Exit::Branch { taken, not_taken } => {
                super::Exit::Branch { taken: number[taken], not_taken: number[not_taken] }
            }
            e => e,
        };
        if new.exit.successors().contains(&usize::MAX) {
            return Err("a jump into a walk past its head");
        }
    }
    if differ {
        return Err("a walk whose ways out leave different values");
    }
    if let Some(why) = why {
        return Err(why);
    }
    // The query's instruction: the first node test, reading EXEC, the ray
    // and each result register's value on entry, writing the results.
    let first = site.tests[0];
    let mut carrier = p.blocks[first.block].insts[first.inst].clone();
    let Fields::Image { addr, .. } = &carrier.fields else {
        return Err("a node test that is not an image instruction");
    };
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let mut reads: Vec<(Reg, Value)> = exec.clone();
    for out in &results {
        if let Some(entry) = out.entry {
            reads.push((out.reg, entry));
        }
    }
    for (k, &v) in ray.iter().enumerate() {
        let reg = Reg::V(regs[1 + usize::from(first.wide) + k]);
        if !reads.iter().any(|r| r.0 == reg) {
            reads.push((reg, v));
        }
    }
    carrier.reads = reads;
    // With no descriptor: the mark of a query (`resource`'s BVH descriptor).
    if let Fields::Image { rsrc, .. } = &mut carrier.fields {
        *rsrc = Operand::Scalar { code: crate::gfx10::NULL, dwords: 4 };
    }
    carrier.writes = results.iter().map(|o| (o.reg, o.value)).collect();
    let q = &mut blocks[number[head]];
    q.preds = vec![number[pre]];
    q.phis.clear();
    q.insts = vec![carrier];
    q.exit = super::Exit::Jump(number[kept]);
    let Traced { view, view_also, root, mask, cull, t_min, opaque, flags } = traced(p, &flow, site, pre_at, false, None)?;
    let flags = flags.map(|(_, v)| v);
    let t_min = match t_min {
        None => TMin::Zero,
        Some((_, v)) => TMin::Value(v),
    };
    let Masked::Fixed(mask) = mask else {
        return Err("a walk whose instance mask is a register's");
    };
    let program = Program { wave64: p.wave64, blocks, inputs: p.inputs.clone(), thread_counts: p.thread_counts, vgprs: p.vgprs };
    let query = Query {
        at: first.offset,
        ray,
        mask,
        cull,
        t_min,
        opaque,
        results,
        fields: site.fields.clone(),
        view,
        view_also,
        root,
        replaced,
        candidates: None,
        flags,
    };
    Ok((program, query))
}

/// An inline constant or literal operand's value.
fn constant(o: &Operand) -> Option<u32> {
    match *o {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((192i32 - i32::from(c)) as u32),
        Operand::Literal(l) => Some(l),
        _ => None,
    }
}

/// The register a walk's instance mask is in, where it is not a constant:
/// `x & (reg << 24) != 0`, the register one nothing in the walk writes.
fn mask_register(p: &Program, flow: &Flow, body: &BTreeSet<usize>) -> Option<Reg> {
    let mut found = BTreeSet::new();
    for &b in body {
        for and in &p.blocks[b].insts {
            let src: &[Operand] = match (&and.fields, and.name()) {
                (Fields::Valu(valu), "v_and_b32") => &valu.src,
                (Fields::Sop { src, .. }, "s_and_b32") => src,
                _ => continue,
            };
            for o in src {
                let Operand::Scalar { code, .. } = o else { continue };
                let Some(&Made::Inst(sb, si)) = and.read(Reg::S(*code)).and_then(|v| flow.made.get(&v)) else { continue };
                let shift = &p.blocks[sb].insts[si];
                let Fields::Sop { src, .. } = &shift.fields else { continue };
                if shift.name() != "s_lshl_b32" || src.get(1).and_then(constant) != Some(24) {
                    continue;
                }
                if let Some(Operand::Scalar { code, .. }) = src.first() {
                    found.insert(Reg::S(*code));
                }
            }
        }
    }
    let mut found = found.into_iter();
    let (Some(reg), None) = (found.next(), found.next()) else { return None };
    let written = body.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.write(reg).is_some()));
    (!written).then_some(reg)
}

/// The register a walk's dynamic `RayFlags` are in, where cull bits are
/// decoded from bits 5:4 (`v_bfe_i32 dst, reg, 4, 2` feeding `v_max_i32 _, -1,
/// dst`) rather than hardcoded.
fn flags_register(p: &Program, flow: &Flow, head: usize, body: &BTreeSet<usize>) -> Result<Option<(Reg, Value)>, &'static str> {
    let mut found = std::collections::BTreeMap::new();
    for &b in body {
        for bfe in &p.blocks[b].insts {
            if bfe.name() != "v_bfe_i32" {
                continue;
            }
            let Fields::Valu(valu) = &bfe.fields else { continue };
            if valu.src.len() < 3 || constant(&valu.src[1]) != Some(4) || constant(&valu.src[2]) != Some(2) {
                continue;
            }
            let Some(made) = bfe.writes.first().map(|w| w.1) else { continue };
            let clamped = flow.readers.get(&made).is_some_and(|r| {
                r.iter().any(|&(rb, ri)| {
                    if !body.contains(&rb) {
                        return false;
                    }
                    let max = &p.blocks[rb].insts[ri];
                    let Fields::Valu(m) = &max.fields else { return false };
                    max.name() == "v_max_i32" && m.src.iter().any(|o| constant(o) == Some(u32::MAX))
                })
            });
            if !clamped {
                continue;
            }
            let reg = match valu.src[0] {
                Operand::Vector { reg, .. } => Reg::V(reg),
                Operand::Scalar { code, .. } if code < 104 => Reg::S(code),
                _ => return Err("a walk whose ray flags are not in a register"),
            };
            let Some(read_v) = bfe.read(reg) else {
                return Err("a walk whose ray flags are not in a register");
            };
            let val = match word(p, flow, head, body, read_v) {
                Word::Before(x) | Word::Carried { entry: x } => x,
                Word::Inside => return Err("a walk whose ray flags register is written in the walk"),
            };
            if let Some(&prev) = found.get(&reg)
                && prev != val
            {
                return Err("a walk with more than one ray flags register");
            }
            found.insert(reg, val);
        }
    }
    let mut found = found.into_iter();
    match (found.next(), found.next()) {
        (None, None) => Ok(None),
        (Some((reg, val)), None) => {
            let written = body.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.write(reg).is_some()));
            if written {
                Err("a walk whose ray flags register is written in the walk")
            } else {
                Ok(Some((reg, val)))
            }
        }
        _ => Err("a walk with more than one ray flags register"),
    }
}

/// The instance masks the loop `body` tests: each a query's
/// `InstanceInclusionMask`, in order.
///
/// A walk skips an instance whose own mask, the top byte of the first dword
/// of its node (which the walk loads with the node's next three, a scalar
/// load of four dwords inside the loop), has no bit of the ray's. The
/// compiler writes the test by the mask's shape, and its result picks EXEC
/// or nothing (`s_cselect_b32 s, exec_lo, 0`):
///
/// * `x & (mask << 24) != 0`;
/// * one bit: `(x >> k) & 1 == 1`;
/// * the top bits: `x >> k != 0`, or a field of them (`s_bfe_u32`) `!= 0`;
/// * bit 7 alone: `x < 0`;
/// * the top bits: `x > 2^n - 1`, the constant in a register.
///
/// Read back from each such choice of EXEC through the compare to a dword 0
/// of a load of four inside the loop, as which bits of `x` decide it; a
/// choice whose compare is of anything else is not a mask test.
fn instance_masks(p: &Program, flow: &Flow, body: &BTreeSet<usize>) -> Vec<u8> {
    let inst_of = |v: Value| match flow.made.get(&v) {
        Some(&Made::Inst(b, i)) if body.contains(&b) => Some(&p.blocks[b].insts[i]),
        _ => None,
    };
    let mut found = BTreeSet::new();
    for &b in body {
        for pick in &p.blocks[b].insts {
            if pick.name() != "s_cselect_b32" {
                continue;
            }
            let Fields::Sop { src, .. } = &pick.fields else { continue };
            let picks_exec = matches!(src.first(), Some(Operand::Scalar { code, .. }) if *code == super::EXEC)
                && src.get(1).and_then(constant) == Some(0);
            if !picks_exec {
                continue;
            }
            let Some(cmp) = pick.read(Reg::Scc).and_then(inst_of) else { continue };
            let Fields::Sop { src, .. } = &cmp.fields else { continue };
            // An operand's constant: inline, or a register a constant was
            // moved into.
            let fixed = |o: &Operand| {
                constant(o).or_else(|| {
                    let Operand::Scalar { code, .. } = o else { return None };
                    let made = inst_of(cmp.read(Reg::S(*code))?).or_else(|| match flow.made.get(&cmp.read(Reg::S(*code))?) {
                        Some(&Made::Inst(b, i)) => Some(&p.blocks[b].insts[i]),
                        _ => None,
                    })?;
                    let Fields::Sop { src, .. } = &made.fields else { return None };
                    let k = src.first().and_then(constant)?;
                    match made.name() {
                        "s_mov_b32" => Some(k),
                        "s_brev_b32" => Some(k.reverse_bits()),
                        _ => None,
                    }
                })
            };
            let (Some(first), Some(second)) = (src.first(), src.get(1)) else { continue };
            // The dword's side and the constant's; `swapped`: constant first.
            let (value, against, swapped) = match (fixed(first), fixed(second)) {
                (None, Some(k)) => (first, k, false),
                (Some(k), None) => (second, k, true),
                _ => continue,
            };
            let Operand::Scalar { code, .. } = value else { continue };
            let Some(mut x) = cmp.read(Reg::S(*code)) else { continue };
            // The compared value as `(x >> shift) & and`, `x` going back
            // through the instructions that made it.
            let (mut shift, mut and) = (0u32, u32::MAX);
            for _ in 0..8 {
                let Some(inst) = inst_of(x) else { break };
                let Fields::Sop { src, .. } = &inst.fields else { break };
                let reg = src.iter().find_map(|o| if let Operand::Scalar { code, .. } = o { Some(Reg::S(*code)) } else { None });
                let k = src.iter().find_map(constant);
                let (Some(from), true) = (reg.and_then(|r| inst.read(r)), shift < 32) else { break };
                match (inst.name(), k) {
                    ("s_mov_b32", None) => {}
                    // `x = y & k`.
                    ("s_and_b32", Some(k)) => and &= k >> shift,
                    // `x = y >> k`.
                    ("s_lshr_b32", Some(k)) if k < 32 => shift += k,
                    // `x = (y >> offset) & (2^width - 1)`.
                    ("s_bfe_u32", Some(k)) => {
                        let (offset, width) = (k & 31, (k >> 16) & 127);
                        let field = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
                        and &= field >> shift;
                        shift += offset;
                    }
                    _ => break,
                }
                x = from;
            }
            // From the first dword of a load of four inside the loop.
            let from_node = flow.made.get(&x).is_some_and(|m| match *m {
                Made::Inst(lb, li) => {
                    let load = &p.blocks[lb].insts[li];
                    body.contains(&lb) && load.name() == "s_load_dwordx4" && load.writes.first().is_some_and(|w| w.1 == x)
                }
                Made::Phi(..) => false,
            });
            if !from_node || shift >= 32 {
                continue;
            }
            // The bits of the dword the compared value is made of.
            let field = (u32::MAX >> shift & and) << shift;
            let whole = shift == 0 && and == u32::MAX;
            let bits = match (cmp.name(), against, swapped) {
                ("s_cmp_lg_u32" | "s_cmp_lg_i32", 0, _) => field,
                ("s_cmp_eq_u32" | "s_cmp_eq_i32", k, _) if k != 0 && k == and && and.count_ones() == 1 => field,
                ("s_cmp_lt_i32", 0, false) if whole => 1 << 31,
                // Above `2^n - 1`: one of the bits from n up.
                ("s_cmp_lt_u32", k, true) | ("s_cmp_gt_u32", k, false) if whole && (k & k.wrapping_add(1)) == 0 => !k,
                _ => continue,
            };
            if bits != 0 && bits & 0x00FF_FFFF == 0 {
                found.insert((bits >> 24) as u8);
            }
        }
    }
    // The per-lane form: the node's dwords are loaded per lane (a global
    // load of four inside the loop) and the test is of lanes:
    // `(x >> k) & ... != 0`, an operand that is 0 or 1 in each lane standing
    // for `& 1`.
    // The first dword of a load of four inside the loop, as it is or joined
    // with the register's value in the lanes that did not load (the load
    // runs under a narrowed EXEC).
    let node_dword = |x: Value| {
        let mut from_node = false;
        let mut seen = BTreeSet::new();
        let mut work = vec![x];
        while let Some(y) = work.pop() {
            if !seen.insert(y) || seen.len() > 64 {
                continue;
            }
            match flow.made.get(&y) {
                Some(&Made::Inst(lb, li)) if body.contains(&lb) => {
                    let load = &p.blocks[lb].insts[li];
                    from_node |= load.name() == "global_load_dwordx4" && load.writes.first().is_some_and(|w| w.1 == y);
                }
                Some(&Made::Phi(pb, k)) if body.contains(&pb) => work.extend(p.blocks[pb].phis[k].args.iter().copied()),
                _ => {}
            }
        }
        from_node
    };
    // Above `2^n - 1`: one of the bits from n up.
    for &b in body {
        for cmp in &p.blocks[b].insts {
            let Fields::Valu(valu) = &cmp.fields else { continue };
            let (k, x) = match (cmp.name(), valu.src.first(), valu.src.get(1)) {
                ("v_cmp_lt_u32", Some(k), Some(Operand::Vector { reg, .. })) => (constant(k), cmp.read(Reg::V(*reg))),
                ("v_cmp_gt_u32", Some(Operand::Vector { reg, .. }), Some(k)) => (constant(k), cmp.read(Reg::V(*reg))),
                _ => continue,
            };
            let (Some(k), Some(x)) = (k, x) else { continue };
            if (k & k.wrapping_add(1)) == 0 && !k & 0x00FF_FFFF == 0 && !k != 0 && node_dword(x) {
                found.insert((!k >> 24) as u8);
            }
        }
    }
    let zero_or_one = |v: Value| {
        inst_of(v).is_some_and(|i| {
            let Fields::Valu(valu) = &i.fields else { return false };
            i.name() == "v_cndmask_b32"
                && valu.src.iter().filter_map(constant).filter(|k| *k <= 1).count() == 2
        })
    };
    for &b in body {
        for cmp in &p.blocks[b].insts {
            if !matches!(cmp.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32") {
                continue;
            }
            let Fields::Valu(valu) = &cmp.fields else { continue };
            if !valu.src.iter().any(|o| constant(o) == Some(0)) {
                continue;
            }
            let Some(mut x) = valu.src.iter().find_map(|o| match o {
                Operand::Vector { reg, .. } => cmp.read(Reg::V(*reg)),
                _ => None,
            }) else {
                continue;
            };
            let (mut shift, mut and) = (0u32, u32::MAX);
            for _ in 0..8 {
                let Some(inst) = inst_of(x) else { break };
                let Fields::Valu(valu) = &inst.fields else { break };
                let values: Vec<Value> = valu
                    .src
                    .iter()
                    .filter_map(|o| match o {
                        Operand::Vector { reg, .. } => inst.read(Reg::V(*reg)),
                        _ => None,
                    })
                    .collect();
                let k = valu.src.iter().find_map(constant);
                if shift >= 32 {
                    break;
                }
                let from = match (inst.name(), &values[..], k) {
                    ("v_mov_b32", [y], None) => *y,
                    ("v_and_b32", [y], Some(k)) => {
                        and &= k >> shift;
                        *y
                    }
                    ("v_and_b32", [y, z], None) if zero_or_one(*z) || zero_or_one(*y) => {
                        and &= 1 >> shift;
                        if zero_or_one(*z) { *y } else { *z }
                    }
                    // `v_lshrrev_b32 dst, k, y`.
                    ("v_lshrrev_b32", [y], Some(k)) if k < 32 => {
                        shift += k;
                        *y
                    }
                    _ => break,
                };
                x = from;
            }
            let from_node = node_dword(x);
            if !from_node || shift >= 32 {
                continue;
            }
            let bits = (u32::MAX >> shift & and) << shift;
            if bits != 0 && bits & 0x00FF_FFFF == 0 {
                found.insert((bits >> 24) as u8);
            }
        }
    }
    found.into_iter().collect()
}

/// The value an operand of `inst` holds: a constant, or the register's.
enum Held {
    Constant(u32),
    Register(Value),
}

fn held(inst: &super::Inst, o: &Operand) -> Option<Held> {
    if let Some(k) = constant(o) {
        return Some(Held::Constant(k));
    }
    match *o {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(Held::Register),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(Held::Register),
        _ => None,
    }
}

/// Whether `v` counts the loop's passes: the register plus 1.
fn counts(p: &Program, flow: &Flow, body: &BTreeSet<usize>, v: Value) -> bool {
    let Some(&Made::Inst(b, i)) = flow.made.get(&v) else { return false };
    let inst = &p.blocks[b].insts[i];
    let src = match &inst.fields {
        Fields::Sop { src, .. } => src,
        Fields::Valu(valu) => &valu.src,
        _ => return false,
    };
    body.contains(&b)
        && matches!(inst.name(), "s_add_i32" | "s_add_u32" | "v_add_nc_u32" | "v_add_u32")
        && src.iter().any(|o| constant(o) == Some(1))
        && inst.writes.first().is_some_and(|w| inst.read(w.0).is_some())
}

/// A cap on a walk's passes is at least this (the title's are 0xFFFE and
/// 0xFFFF): a compare of a pass count with less is something else.
const CAP: u32 = 0x100;

/// `v` as a constant, where the walk makes it from constants chosen by
/// compares of its pass count with a cap, the count taken to be under it.
fn fold(p: &Program, flow: &Flow, head: usize, body: &BTreeSet<usize>, v: Value, depth: u32) -> Option<u32> {
    if depth > 12 {
        return None;
    }
    let &Made::Inst(b, i) = flow.made.get(&v)? else { return None };
    if !body.contains(&b) {
        return None;
    }
    let inst = &p.blocks[b].insts[i];
    let value = |o: &Operand| match held(inst, o)? {
        Held::Constant(k) => Some(k),
        Held::Register(x) => fold(p, flow, head, body, x, depth + 1),
    };
    match (&inst.fields, inst.name()) {
        (Fields::Valu(valu), "v_mov_b32") => value(valu.src.first()?),
        (Fields::Sop { src, .. }, "s_mov_b32") => value(src.first()?),
        (Fields::Valu(valu), "v_and_b32") => Some(value(valu.src.first()?)? & value(valu.src.get(1)?)?),
        (Fields::Sop { src, .. }, "s_and_b32") => Some(value(src.first()?)? & value(src.get(1)?)?),
        (Fields::Sop { src, .. }, "s_cselect_b32") => {
            let set = flag(p, flow, head, body, inst.read(Reg::Scc)?, depth + 1)?;
            value(src.get(usize::from(!set))?)
        }
        (Fields::Valu(valu), "v_cndmask_b32") => {
            let Operand::Scalar { code, .. } = valu.src.last()? else { return None };
            let set = flag(p, flow, head, body, inst.read(Reg::S(*code))?, depth + 1)?;
            value(valu.src.get(usize::from(set))?)
        }
        _ => None,
    }
}

/// A compare's result (SCC, or a lane mask by its low dword) as a constant,
/// as [`fold`] takes it.
fn flag(p: &Program, flow: &Flow, head: usize, body: &BTreeSet<usize>, v: Value, depth: u32) -> Option<bool> {
    if depth > 12 {
        return None;
    }
    let &Made::Inst(b, i) = flow.made.get(&v)? else { return None };
    if !body.contains(&b) {
        return None;
    }
    let inst = &p.blocks[b].insts[i];
    let (src, imm) = match &inst.fields {
        Fields::Sop { src, imm, .. } => (src, imm.map(u32::from)),
        Fields::Valu(valu) => (&valu.src, None),
        _ => return None,
    };
    let first = held(inst, src.first()?)?;
    let second = match (src.get(1), imm) {
        (Some(o), _) => held(inst, o)?,
        (None, Some(k)) => Held::Constant(k),
        _ => return None,
    };
    let name = inst.name();
    // A pass count against the cap: the count is under it.
    let under = |count: &Held, cap: &Held| match (count, cap) {
        (Held::Register(x), Held::Constant(k)) => *k >= CAP && counts(p, flow, body, *x),
        // A cap the program loads before the walk (the title's is 0xFFFF).
        (Held::Register(x), Held::Register(k)) => {
            let before = match flow.made.get(k) {
                None => true,
                Some(&Made::Phi(b, _)) | Some(&Made::Inst(b, _)) => !body.contains(&b),
            };
            before && counts(p, flow, body, *x)
        }
        _ => false,
    };
    if matches!(name, "s_cmpk_gt_u32" | "s_cmp_gt_u32" | "s_cmpk_ge_u32" | "s_cmp_ge_u32" | "v_cmp_gt_u32" | "v_cmp_ge_u32")
        && under(&first, &second)
    {
        return Some(false);
    }
    // `cap > count`.
    if matches!(name, "s_cmp_gt_u32" | "s_cmp_ge_u32" | "v_cmp_gt_u32" | "v_cmp_ge_u32") && under(&second, &first) {
        return Some(true);
    }
    if matches!(name, "s_cmpk_lt_u32" | "s_cmp_lt_u32" | "s_cmpk_le_u32" | "s_cmp_le_u32" | "v_cmp_lt_u32" | "v_cmp_le_u32") {
        if under(&first, &second) {
            return Some(true);
        }
        // `cap < count`.
        if under(&second, &first) {
            return Some(false);
        }
    }
    let known = |h: &Held| match h {
        Held::Constant(k) => Some(*k),
        Held::Register(x) => fold(p, flow, head, body, *x, depth + 1),
    };
    match name {
        "v_cmp_eq_u32" | "s_cmp_eq_u32" | "s_cmp_eq_i32" => Some(known(&first)? == known(&second)?),
        "v_cmp_ne_u32" | "s_cmp_lg_u32" | "s_cmp_lg_i32" => Some(known(&first)? != known(&second)?),
        _ => None,
    }
}

/// What an address after a walk is made of, as far as a node's field needs.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Abs {
    /// One of these constants.
    Const(Vec<u32>),
    /// A node pointer the walk left.
    Ptr(Level),
    /// It over 8: the node's number.
    Index(Level),
    /// Its low three bits: the node's kind.
    Kind(Level),
    /// A sum: a node's offset in its structure (its number times 64), one
    /// of the constants `off`, and bases that are not told (the structure's
    /// address). `kinded`: the constant was picked by the node's kind.
    Sum { node: Option<Level>, off: Vec<u32>, kinded: bool },
    /// The bottom level's address: what the committed instance's +60
    /// holds, or that shifted left 8.
    Root,
    /// It plus one of these constants: a field of the bottom level's own.
    Header(Vec<u32>),
    /// Anything else: taken as a base.
    Base,
}

impl Abs {
    fn sum(&self) -> Option<(Option<Level>, Vec<u32>, bool)> {
        match self {
            Abs::Const(k) => Some((None, k.clone(), false)),
            Abs::Base | Abs::Root => Some((None, vec![0], false)),
            Abs::Sum { node, off, kinded } => Some((*node, off.clone(), *kinded)),
            Abs::Ptr(_) | Abs::Index(_) | Abs::Kind(_) | Abs::Header(_) => None,
        }
    }
}

/// Scalar arithmetic an address is made by.
fn scalar_address(name: &str) -> bool {
    matches!(name, "s_lshr_b32" | "s_lshl_b64" | "s_add_u32" | "s_addc_u32" | "s_or_b32" | "s_mov_b32")
}

fn plus(a: &Abs, b: &Abs) -> Abs {
    match (a, b) {
        (Abs::Root, Abs::Const(k)) | (Abs::Const(k), Abs::Root) => return Abs::Header(k.clone()),
        (Abs::Header(h), Abs::Const(k)) | (Abs::Const(k), Abs::Header(h)) if h.len() * k.len() <= 16 => {
            let mut off: Vec<u32> = h.iter().flat_map(|x| k.iter().map(move |y| x.wrapping_add(*y))).collect();
            off.sort_unstable();
            off.dedup();
            return Abs::Header(off);
        }
        _ => {}
    }
    let (Some((an, ao, ak)), Some((bn, bo, bk))) = (a.sum(), b.sum()) else {
        return Abs::Base;
    };
    if an.is_some() && bn.is_some() || ao.len() * bo.len() > 16 {
        return Abs::Base;
    }
    let mut off: Vec<u32> = ao.iter().flat_map(|x| bo.iter().map(move |y| x.wrapping_add(*y))).collect();
    off.sort_unstable();
    off.dedup();
    Abs::Sum { node: an.or(bn), off, kinded: ak || bk }
}

/// The loads after the walk `body` of the committed hit's fields, through
/// the node pointers `left` it leaves, by code offset; `None` where code
/// after the walk does anything with a pointer but test it, copy it, make
/// such an address of it and load one dword there.
///
/// A node is 64 bytes at its number (the pointer over 8) times 64 from its
/// structure's address; the fields are at +48 on. The top level's address
/// is the view's; the bottom level's is the committed instance's +60,
/// which the code loads first.
fn node_reads(
    p: &Program,
    flow: &Flow,
    body: &BTreeSet<usize>,
    left: &HashMap<Value, Level>,
    tolerant: bool,
) -> Option<Vec<(usize, Field)>> {
    /// What `eval` made of the values.
    #[derive(Default)]
    struct Memo {
        made: HashMap<Value, Abs>,
        /// For a load in one half of a branch: EXEC of the other half, whose lanes do not run it.
        others: Option<Value>,
        /// Whether a write of those lanes was passed over.
        passed: bool,
    }
    fn eval(p: &Program, flow: &Flow, body: &BTreeSet<usize>, left: &HashMap<Value, Level>, memo: &mut Memo, v: Value, depth: u32) -> Abs {
        if let Some(&level) = left.get(&v) {
            return Abs::Ptr(level);
        }
        if let (Some(others), Some(&Made::Inst(b, i))) = (memo.others, flow.made.get(&v))
            && let inst = &p.blocks[b].insts[i]
            && inst.read(Reg::S(super::EXEC)) == Some(others)
            && let Some(old) = inst.writes.iter().find(|w| w.1 == v && matches!(w.0, Reg::V(_))).and_then(|w| inst.read(w.0))
        {
            memo.passed = true;
            return eval(p, flow, body, left, memo, old, depth + 1);
        }
        if let Some(a) = memo.made.get(&v) {
            return a.clone();
        }
        if depth > 24 {
            return Abs::Base;
        }
        memo.made.insert(v, Abs::Base);
        let made = match flow.made.get(&v) {
            // A join: the one thing it brings that is not a base or 0 (the
            // other ways into it are a miss's).
            Some(&Made::Phi(b, k)) if !body.contains(&b) => {
                let mut told: Vec<Abs> = Vec::new();
                for &a in &p.blocks[b].phis[k].args {
                    let x = eval(p, flow, body, left, memo, a, depth + 1);
                    if x != Abs::Base && x != Abs::Const(vec![0]) && !told.contains(&x) {
                        told.push(x);
                    }
                }
                // Of several, the one made of a node: the register is the
                // node's address in the lanes that go on to load through
                // it, and other values' in the others.
                let of_node = |x: &Abs| matches!(x, Abs::Ptr(_) | Abs::Index(_) | Abs::Kind(_) | Abs::Sum { node: Some(_), .. });
                if told.len() > 1 && told.iter().filter(|x| of_node(x)).count() == 1 {
                    told.retain(of_node);
                }
                if told.len() == 1 { told.remove(0) } else { Abs::Base }
            }
            // The bottom level's address: the dword at the instance's +60.
            Some(&Made::Inst(b, i)) if !body.contains(&b) && p.blocks[b].insts[i].name() == "global_load_dword" => {
                let inst = &p.blocks[b].insts[i];
                let at = match &inst.fields {
                    Fields::Flat { addr: Some(Operand::Vector { reg, .. }), saddr, offset, .. }
                        if !matches!(saddr, Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL) =>
                    {
                        inst.read(Reg::V(*reg)).map(|x| (eval(p, flow, body, left, memo, x, depth + 1), *offset as i32 as u32))
                    }
                    _ => None,
                };
                match at.map(|(at, offset)| plus(&at, &Abs::Const(vec![offset]))) {
                    Some(Abs::Sum { node: Some(Level::Top), off, kinded: false }) if off == [60] => Abs::Root,
                    _ => Abs::Base,
                }
            }
            // (Also in the walk's lost code where the instruction is scalar
            // arithmetic: a walk of two node tests makes the instance
            // node's address there, for the whole wave.)
            Some(&Made::Inst(b, i)) if !body.contains(&b) || scalar_address(p.blocks[b].insts[i].name()) => {
                let inst = &p.blocks[b].insts[i];
                let src: &[Operand] = match &inst.fields {
                    Fields::Valu(valu) => &valu.src,
                    Fields::Sop { src, .. } => src,
                    _ => &[],
                };
                let of = |o: &Operand, memo: &mut Memo| -> Abs {
                    if let Some(k) = constant(o) {
                        return Abs::Const(vec![k]);
                    }
                    let x = match *o {
                        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    x.map_or(Abs::Base, |x| eval(p, flow, body, left, memo, x, depth + 1))
                };
                let low = inst.writes.first().is_some_and(|w| w.1 == v);
                let a = src.first().map(|o| of(o, memo));
                let b2 = src.get(1).map(|o| of(o, memo));
                let made = match (inst.name(), a, b2) {
                    ("v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32", Some(a), _) => a,
                    ("v_lshrrev_b32", Some(Abs::Const(k)), Some(Abs::Ptr(l))) if k == [3] => Abs::Index(l),
                    ("s_lshr_b32", Some(Abs::Ptr(l)), Some(Abs::Const(k))) if k == [3] => Abs::Index(l),
                    ("s_lshl_b64", Some(Abs::Index(l)), Some(Abs::Const(k))) if k == [6] && low => {
                        Abs::Sum { node: Some(l), off: vec![0], kinded: false }
                    }
                    ("v_and_b32", Some(Abs::Const(k)), Some(Abs::Ptr(l))) | ("v_and_b32", Some(Abs::Ptr(l)), Some(Abs::Const(k))) if k == [7] => Abs::Kind(l),
                    ("v_lshlrev_b64", Some(Abs::Const(k)), Some(Abs::Index(l))) if k == [6] && low => {
                        Abs::Sum { node: Some(l), off: vec![0], kinded: false }
                    }
                    ("v_lshlrev_b64", Some(Abs::Const(k)), Some(Abs::Root)) if k == [8] && low => Abs::Root,
                    // `kind * 4 + c`: the field's offset by the node's kind.
                    ("v_lshl_add_u32", Some(Abs::Kind(_)), Some(Abs::Const(k))) if k == [2] => match src.get(2).map(|o| of(o, memo)) {
                        Some(Abs::Const(c)) if c.len() == 1 => Abs::Sum { node: None, off: vec![c[0], c[0] + 4], kinded: true },
                        _ => Abs::Base,
                    },
                    ("v_cndmask_b32", Some(a), Some(b2)) => match (a.sum(), b2.sum()) {
                        (Some((None, ao, ak)), Some((None, bo, bk))) if a != Abs::Base && b2 != Abs::Base => {
                            let mut off = [ao, bo].concat();
                            off.sort_unstable();
                            off.dedup();
                            Abs::Sum { node: None, off, kinded: ak || bk }
                        }
                        _ if a == b2 => a,
                        _ => Abs::Base,
                    },
                    // A constant or-ed into an aligned address is added.
                    ("v_or_b32" | "s_or_b32" | "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32", Some(a), Some(b2)) if low => plus(&a, &b2),
                    _ => Abs::Base,
                };
                // An instruction writes the register only in its own
                // lanes: in the others, which are those that go on to use
                // it as a node's, it is what it was. So where what it
                // writes is nothing of a node and what the register held
                // is, the register is still the node's. (Not through a
                // load: what it replaces is its own address.)
                let of_node = |x: &Abs| matches!(x, Abs::Ptr(_) | Abs::Index(_) | Abs::Kind(_) | Abs::Sum { node: Some(_), .. });
                // (Only where the instruction makes nothing an address is
                // made of: a constant, or a value of another kind.)
                // And only an instruction that is no part of an address
                // itself: a constant moved in, or float arithmetic.
                let name = inst.name();
                let other = name.ends_with("_f32") || name.ends_with("_f16") || name == "v_mov_b32" && matches!(made, Abs::Const(_));
                let blank = other && matches!(made, Abs::Base | Abs::Const(_));
                if !blank || !matches!(inst.fields, Fields::Valu(_)) {
                    made
                } else {
                    match flow.passes[&(b, i)].iter().find(|(_, into)| *into == v) {
                        Some(&(old, _)) => {
                            let was = eval(p, flow, body, left, memo, old, depth + 1);
                            if of_node(&was) { was } else { made }
                        }
                        None => made,
                    }
                }
            }
            _ => Abs::Base,
        };
        memo.made.insert(v, made.clone());
        made
    }
    // The field of a node that load `inst` reads.
    let field_of = |inst: &super::Inst, memo: &mut Memo| -> Option<Field> {
        let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), saddr, offset, .. } = &inst.fields else {
            return None;
        };
        let based = matches!(saddr, Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL);
        let at = eval(p, flow, body, left, memo, inst.read(Reg::V(*reg))?, 0);
        if based {
            return None;
        }
        let at = plus(&at, &Abs::Const(vec![*offset as i32 as u32]));
        Some(match (inst.name(), &at) {
            ("global_load_dword", Abs::Header(off)) if off[..] == [60] => Field::BottomFrame,
            (name, _) => {
                let (node, off, kinded) = at.sum()?;
                match (name, node?, &off[..], kinded) {
                    ("global_load_dword", Level::Top, [60], false) => Field::InstanceBase,
                    ("global_load_dword", Level::Top, [112], false) => Field::InstanceIndex,
                    ("global_load_dword", Level::Top, [52], false) => Field::InstanceContribution,
                    ("global_load_dword", Level::Top, [48], false) => Field::InstanceId,
                    ("global_load_dword", Level::Bottom, [48], false) => Field::TriangleGeometry,
                    ("global_load_dword", Level::Bottom, [52, 56], true) => Field::TrianglePrimitive,
                    ("global_load_dword", Level::Bottom, [60], false) => Field::TriangleOrder,
                    ("global_load_dwordx4", Level::Top, &[row @ (0 | 16 | 32)], false) => Field::InstanceTransform((row / 16) as u8),
                    // (The slot's 12 bytes times its number are not
                    // told: a base, as the bottom level's address.)
                    ("global_load_dwordx3", Level::Bottom, [0], false) => Field::TriangleVertex,
                    _ => return None,
                }
            }
        })
    };
    let mut memo = Memo::default();
    let mut fields: std::collections::BTreeMap<usize, Field> = Default::default();
    // (`tolerant`) What a join outside the walk makes of a pointer and of
    // other values: on the ways there that lanes take it may be another
    // value altogether, so a use of it that makes no address is let be.
    let mut soft: BTreeSet<Value> = BTreeSet::new();
    let mut derived: BTreeSet<Value> = left.keys().copied().collect();
    let mut work: Vec<Value> = derived.iter().copied().collect();
    while let Some(v) = work.pop() {
        if derived.len() > 4096 {
            return None;
        }
        for &(b, k) in flow.joined.get(&v).map_or(&[][..], |j| j) {
            let phi = &p.blocks[b].phis[k];
            if !body.contains(&b) && flow.live.contains(&phi.value) && derived.insert(phi.value) {
                soft.insert(phi.value);
                work.push(phi.value);
            }
        }
        for &(b, i) in flow.readers.get(&v).map_or(&[][..], |r| r) {
            if body.contains(&b) {
                // In the walk's lost code, only on through the scalar
                // arithmetic an address is made by.
                let inst = &p.blocks[b].insts[i];
                if scalar_address(inst.name()) {
                    for w in &inst.writes {
                        if matches!(w.0, Reg::S(c) if c < 104) && flow.live.contains(&w.1) && derived.insert(w.1) {
                            work.push(w.1);
                        }
                    }
                }
                continue;
            }
            let inst = &p.blocks[b].insts[i];
            let name = inst.name();
            // Kept as the old value of a register the instruction writes in
            // its own lanes: what it writes is still the pointer's in the
            // others.
            if !flow.operands[&(b, i)].contains(&v) {
                for &(old, into) in &flow.passes[&(b, i)] {
                    if old == v && flow.live.contains(&into) && derived.insert(into) {
                        soft.insert(into);
                        work.push(into);
                    }
                }
                continue;
            }
            // A test of it.
            if name.starts_with("v_cmp") || name.starts_with("s_cmp") {
                continue;
            }
            if name.starts_with("global_load_") {
                let field = field_of(inst, &mut memo)?;
                fields.insert(inst.machine.offset, field);
                // The bottom level's address goes on into the triangle
                // loads' addresses; a field read is the program's to use.
                if field == Field::InstanceBase {
                    for w in &inst.writes {
                        if derived.insert(w.1) {
                            work.push(w.1);
                        }
                    }
                }
                continue;
            }
            // A number made of the node's kind (a shift count, an index
            // into a table of the kinds' vertex slots): nothing of the
            // node's address, and not followed.
            if name == "v_lshlrev_b32" && matches!(eval(p, flow, body, left, &mut memo, v, 0), Abs::Kind(_)) {
                continue;
            }
            // A copy of it, its kind or flag bits, or an address made of it.
            if matches!(
                name,
                "v_mov_b32"
                    | "v_cndmask_b32"
                    | "s_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_and_b32"
                    | "s_and_b32"
                    | "v_lshrrev_b32"
                    | "v_lshlrev_b64"
                    | "v_lshl_add_u32"
                    | "v_or_b32"
                    | "v_add_co_u32"
                    | "v_add_co_ci_u32"
                    | "v_add_nc_u32"
                    | "s_lshr_b32"
                    | "s_lshl_b64"
                    | "s_add_u32"
                    | "s_addc_u32"
                    | "s_or_b32"
            ) {
                for w in &inst.writes {
                    if flow.live.contains(&w.1) && matches!(w.0, Reg::V(_) | Reg::S(0..=103)) && derived.insert(w.1) {
                        if soft.contains(&v) {
                            soft.insert(w.1);
                        }
                        work.push(w.1);
                    }
                }
                continue;
            }
            if tolerant && soft.contains(&v) {
                continue;
            }
            // Float arithmetic on it: the register is another value's on
            // the ways there that lanes take (a join with a value from
            // outside the walk); no address is made so.
            if tolerant && (name.ends_with("_f32") || name.ends_with("_f16")) {
                continue;
            }
            return None;
        }
    }
    // No operand leads from a pointer to a load in one half of a branch where the lanes of the other
    // half wrote the registers of its address before: it is found from the load back.
    // shortcut: the load runs with the half's own EXEC, look through further branches when one is in them.
    for (b, inst) in p.blocks.iter().enumerate().flat_map(|(b, block)| block.insts.iter().map(move |i| (b, i))) {
        if body.contains(&b) || !inst.name().starts_with("global_load_") || fields.contains_key(&inst.machine.offset) {
            continue;
        }
        let Some(&Made::Inst(b, i)) = inst.read(Reg::S(super::EXEC)).and_then(|v| flow.made.get(&v)) else { continue };
        let flip = &p.blocks[b].insts[i];
        if feed::flips_exec(flip).is_none() {
            continue;
        }
        let mut memo = Memo { others: flip.read(Reg::S(super::EXEC)), ..Memo::default() };
        if let Some(field) = field_of(inst, &mut memo).filter(|_| memo.passed) {
            fields.insert(inst.machine.offset, field);
        }
    }
    Some(fields.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::{self, Fields, Operand};
    use crate::ir::{Block, Exit, Inst};

    #[test]
    fn query_carrier_treats_pointer_slot_as_passthrough_not_operand() {
        // Synthetic `image_bvh_intersect_ray` with v4 as node pointer and v5..v11 as ray.
        let words: [u32; 6] = [0xF198_9F07, 0x0003_3E04, 0x3305_3128, 0x3532_301D, 0x0000_3736, 0xBF81_0000];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let machine = gfx10::decode(&bytes).unwrap().into_iter().next().unwrap();
        let mut fields = machine.fields(false);
        if let Fields::Image { addr, rsrc, .. } = &mut fields {
            *addr = (4u8..15u8).map(|reg| Operand::Vector { reg, dwords: 1 }).collect();
            *rsrc = Operand::Scalar { code: gfx10::NULL, dwords: 4 };
        } else {
            panic!("expected image fields");
        }
        let carrier = Inst {
            machine,
            fields,
            reads: vec![(Reg::V(4), Value(1)), (Reg::V(5), Value(3))],
            writes: vec![(Reg::V(4), Value(2)), (Reg::V(5), Value(4))],
        };
        assert!(is_query(&carrier));
        let p = Program {
            vgprs: 32,
            wave64: false,
            blocks: vec![Block { offset: 0, preds: Vec::new(), phis: Vec::new(), insts: vec![carrier], exit: Exit::End }],
            inputs: vec![(Reg::V(4), Value(1)), (Reg::V(5), Value(3))],
            thread_counts: false,
        };
        let flow = Flow::of(&p);
        assert!(flow.passes[&(0, 0)].contains(&(Value(1), Value(2))));
        assert!(!flow.operands[&(0, 0)].contains(&Value(1)));
        assert!(flow.operands[&(0, 0)].contains(&Value(3)));
        assert!(!flow.passes[&(0, 0)].contains(&(Value(3), Value(4))));
    }

    #[test]
    fn flags_register_reads_unwritten_bfe_max_pattern() {
        // Synthetic `v_bfe_i32 v10, v3, 4, 2` -> `v_max_i32 v10, -1, v10`.
        let bfe_bytes: Vec<u8> = [0xD549_000A_u32, 0x0209_0903, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
        let max_bytes: Vec<u8> = [0x2414_14C1_u32, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
        let bfe_m = gfx10::decode(&bfe_bytes).unwrap().into_iter().next().unwrap();
        let max_m = gfx10::decode(&max_bytes).unwrap().into_iter().next().unwrap();
        let mut bfe_f = bfe_m.fields(false);
        if let Fields::Valu(v) = &mut bfe_f {
            v.src = vec![Operand::Vector { reg: 3, dwords: 1 }, Operand::Const(132), Operand::Const(130)];
        }
        let mut max_f = max_m.fields(false);
        if let Fields::Valu(v) = &mut max_f {
            v.src = vec![Operand::Const(193), Operand::Vector { reg: 10, dwords: 1 }];
        }
        let bfe = Inst {
            machine: bfe_m.clone(),
            fields: bfe_f.clone(),
            reads: vec![(Reg::V(3), Value(1))],
            writes: vec![(Reg::V(10), Value(2))],
        };
        let max = Inst {
            machine: max_m.clone(),
            fields: max_f.clone(),
            reads: vec![(Reg::V(10), Value(2))],
            writes: vec![(Reg::V(10), Value(3))],
        };
        let body: BTreeSet<usize> = [0].into_iter().collect();
        let p = Program {
            vgprs: 32,
            wave64: false,
            blocks: vec![Block { offset: 0, preds: Vec::new(), phis: Vec::new(), insts: vec![bfe, max], exit: Exit::End }],
            inputs: vec![(Reg::V(3), Value(1))],
            thread_counts: false,
        };
        let flow = Flow::of(&p);
        assert_eq!(flags_register(&p, &flow, 0, &body), Ok(Some((Reg::V(3), Value(1)))));

        // Writing v3 inside the walk must be rejected.
        let mut p_written = p.clone();
        p_written.blocks[0].insts.push(Inst {
            machine: max_m,
            fields: max_f,
            reads: vec![(Reg::V(3), Value(1))],
            writes: vec![(Reg::V(3), Value(4))],
        });
        let flow_written = Flow::of(&p_written);
        assert_eq!(
            flags_register(&p_written, &flow_written, 0, &body),
            Err("a walk whose ray flags register is written in the walk")
        );
    }

    #[test]
    fn mask_register_reads_scalar_s_and_pattern() {
        // Synthetic `s_lshl_b32 s3, s70, 24; s_and_b32 s3, s48, s3`.
        let lshl_bytes: Vec<u8> = [0x8F03_9846_u32, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
        let and_bytes: Vec<u8> = [0x8703_0330_u32, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
        let lshl_m = gfx10::decode(&lshl_bytes).unwrap().into_iter().next().unwrap();
        let and_m = gfx10::decode(&and_bytes).unwrap().into_iter().next().unwrap();
        let lshl = Inst {
            machine: lshl_m.clone(),
            fields: lshl_m.fields(false),
            reads: vec![(Reg::S(70), Value(1))],
            writes: vec![(Reg::S(3), Value(2))],
        };
        let and = Inst {
            machine: and_m.clone(),
            fields: and_m.fields(false),
            reads: vec![(Reg::S(48), Value(3)), (Reg::S(3), Value(2))],
            writes: vec![(Reg::S(3), Value(4))],
        };
        let body: BTreeSet<usize> = [0].into_iter().collect();
        let p = Program {
            vgprs: 32,
            wave64: false,
            blocks: vec![Block { offset: 0, preds: Vec::new(), phis: Vec::new(), insts: vec![lshl, and], exit: Exit::End }],
            inputs: vec![(Reg::S(70), Value(1)), (Reg::S(48), Value(3))],
            thread_counts: false,
        };
        let flow = Flow::of(&p);
        assert_eq!(mask_register(&p, &flow, &body), Some(Reg::S(70)));
    }
}

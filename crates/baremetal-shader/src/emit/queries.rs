//! A program's walks of a ray-tracing structure as host ray queries (`Options::ray_queries`): the
//! translation itself traces.
//!
//! [`crate::ir::sites`] finds the walks and takes out each one it explains
//! in full, leaving one instruction that stands for a query
//! ([`crate::ir::sites::substitute`]). Here the program without those walks
//! is structured and tracked again and lowered with a [`Plan`]: which
//! instructions are queries and which host structure each traces
//! (`lower::bvh_query`), and which loads of a structure's root pointer are the
//! constant 1.
//!
//! The host binds the structure at root SRV `t<SLOT_STRUCTURE + k>` of [`super::ROOT_CBV_SPACE`],
//! listed in [`HostShader::root_srvs`]. A user-data dword of kind [`USER_STRUCTURE`]` + k`, not
//! read, names the descriptor table and the dword in it where the title's structure view stands.
//!
//! A program with a walk that is not taken is left as it is: half a
//! program's walks as queries would trace one structure two ways.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), `crates/winmac-shader/src/emit/queries.rs`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use super::{HostShader, MeshFit, Options, SamplerRetryHints, emit_fast, retry_dead_lanes_with};
use crate::ir::sites::{Count, Query, counted, fed, feed, sites, substitute};
use crate::native::{HwStage, NativeProgram};
use crate::{Container, RootType, io, resource, structure};

/// The first root SRV of a host structure; at most [`STRUCTURES`] of them.
pub const SLOT_STRUCTURE: u8 = 248;
pub const STRUCTURES: u8 = 4;
/// The user-data kind `USER_STRUCTURE + k` (`RootType::Other`): names the structure view whose
/// host top level is bound at `t<SLOT_STRUCTURE + k>`.
pub const USER_STRUCTURE: u32 = 0x4c41_0105;

/// Raw root SRV `t<SLOT_PLACES + k>`: the buffer whose start is structure `k` again, for the programs
/// that read a hit triangle's vertices (`lower::hit_vertex`). At [`PLACES_AT`] three dwords: the
/// instances, the byte offset of the [`Place`]s, the bytes they take. After the places comes a dword an
/// instance: where among them its bottom level's geometries start, [`NO_PLACES`] for none.
pub const SLOT_PLACES: u8 = SLOT_STRUCTURE - STRUCTURES;
pub const PLACES_AT: u32 = 64;
/// The offset of a [`Place`] of zeros, which names no memory.
pub const NO_PLACE: u32 = 80;
pub const NO_PLACES: u32 = 1 << 31;
/// Where a geometry's triangles are in title memory. The index buffer's address with the
/// `PLACE_*` bits; the vertex buffer's address (a quantised one's header) with the stride from bit 48.
pub type Place = [u64; 2];
/// The console's packed indices, not 16-bit ones.
pub const PLACE_PACKED: u64 = 1 << 48;
/// Corners 0 and 2 of a packed triangle change places.
pub const PLACE_SWAPPED: u64 = 1 << 49;
/// The console's quantised positions behind their header, not three floats.
pub const PLACE_QUANTISED: u64 = 1 << 50;
/// After the per-instance dwords, one dword per place. Only a place with this flag reads
/// its dword. It gives the byte offset of three float4 rows in the same side buffer.
/// Apply that geometry transform to the decoded position, before any instance transform.
pub const PLACE_TRANSFORM: u64 = 1 << 51;

/// Where the host ray-tracing structure a query traces is bound (root SRV `SLOT_STRUCTURE + k`),
/// and the title's view of it: the dword `dword` of the table at root parameter `slot`.
#[derive(Clone, Copy)]
pub(crate) struct Structure {
    pub k: u8,
    pub slot: u8,
    pub dword: u32,
}

/// What a query may cost at most, whatever is in the structure it traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    /// The longest ray traced, an `f32`'s bits: what is further is missed. `None`: the program's own.
    pub reach: Option<u32>,
    /// How many triangles that are not opaque a ray stops at; past them it has the closest hit
    /// until then.
    pub candidates: u16,
    /// The structure's own index of an instance is not the title's, which is in the top bytes of
    /// its ID and its contribution (`BAREMETAL_METAL_RT_TOP_REFIT`).
    pub seated: bool,
}

impl Default for Bounds {
    fn default() -> Self {
        Self { reach: None, candidates: 1024, seated: false }
    }
}

/// A query and the structure it traces.
pub(crate) struct Planned {
    pub bounds: Bounds,
    pub query: Query,
    pub structure: Structure,
    /// The query's number, from 1: a node pointer the query leaves is
    /// `1 + 8 * id` ([`pointer`]), so code that two walks share (a lane
    /// that commits at one skips the other, and both go on to load the
    /// committed hit's fields) tells per lane whose hit it holds.
    pub id: u32,
}

/// The node pointer a query of number `id` leaves: a triangle's (kind 1),
/// not 0, with the query's number in the node's index.
pub(crate) fn pointer(id: u32) -> u32 {
    1 + 8 * id
}

/// Counters a program has for each of its walks in the lock words ([`super::ATOMIC_LOCKS_AT`], which
/// no program on this host takes): the rays, the rays that met nothing, then the hits by distance.
pub const COUNT_WORDS: u32 = 256;
/// The walks counted of a program, and the programs.
pub const COUNT_WALKS: u32 = 8;
pub const COUNT_PROGRAMS: u32 = super::ATOMIC_LOCKS / (COUNT_WALKS * COUNT_WORDS);
/// The first word of the distances; four to an octave, from 2^-10.
pub const COUNT_DISTANCES: u32 = 2;
pub const COUNT_SMALLEST: u32 = (127 - 10) << 2;

#[derive(Default)]
pub(crate) struct Plan {
    /// The marks of counted walks (`Options::ray_count`), each with the first of its counters.
    pub counts: Vec<(Count, u32)>,
    pub queries: Vec<Planned>,
    /// Code offsets of the loads of a structure's root pointer.
    pub roots: Vec<usize>,
    /// For a load of a committed hit's field that more than one query
    /// names: the node pointer its address is made of, whose index is the
    /// number of the query the lane's hit is of.
    pub pointers: Vec<(usize, crate::ir::Value)>,
}

/// The node pointer the address of the load at code offset `at` is made
/// of: the one value shifted right by 3 (the node's index) on the way to
/// the address, back through the sums, shifts and joins. `None` where there
/// is not exactly one.
fn pointer_of(p: &crate::ir::Program, at: usize) -> Option<crate::ir::Value> {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::{Reg, Value};
    use std::collections::{BTreeSet, HashMap};
    enum Made {
        Phi(usize, usize),
        Inst(usize, usize),
    }
    let mut made: HashMap<Value, Made> = HashMap::new();
    let mut load = None;
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            made.insert(phi.value, Made::Phi(b, k));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for w in &inst.writes {
                made.insert(w.1, Made::Inst(b, i));
            }
            if inst.machine.offset == at && inst.name().starts_with("global_load_") {
                load = Some(inst);
            }
        }
    }
    let load = load?;
    let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), .. } = &load.fields else { return None };
    let mut found = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut work = vec![load.read(Reg::V(*reg))?];
    while let Some(x) = work.pop() {
        if !seen.insert(x) || seen.len() > 4096 {
            continue;
        }
        match made.get(&x) {
            Some(&Made::Phi(b, k)) => work.extend(p.blocks[b].phis[k].args.iter().copied()),
            Some(&Made::Inst(b, i)) => {
                let inst = &p.blocks[b].insts[i];
                // What the register was before an instruction that writes it
                // only in its own lanes.
                let old = inst.writes.iter().find(|w| w.1 == x).and_then(|w| inst.read(w.0));
                // (A load's result is the bottom level's address: not on.)
                let Fields::Valu(valu) = &inst.fields else { continue };
                let operands = || {
                    valu.src.iter().filter_map(|o| match *o {
                        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                        _ => None,
                    })
                };
                match inst.name() {
                    "v_lshrrev_b32" if valu.src.first() == Some(&Operand::Const(131)) => found.extend(operands()),
                    "v_mov_b32" | "v_or_b32" | "v_add_co_u32" | "v_add_nc_u32" | "v_lshlrev_b64" | "v_cndmask_b32"
                        if operands().next().is_some() =>
                    {
                        work.extend(operands())
                    }
                    // Float arithmetic, or a constant moved in, writes the
                    // register only in other lanes.
                    name if name.ends_with("_f32") || name.ends_with("_f16") => work.extend(old),
                    "v_mov_b32" if matches!(valu.src.first(), Some(Operand::Const(_) | Operand::Literal(_))) => work.extend(old),
                    _ => {}
                }
            }
            None => {}
        }
    }
    let mut found = found.into_iter();
    match (found.next(), found.next()) {
        (Some(v), None) => Some(v),
        _ => None,
    }
}

/// The loads per lane of a traced structure's root pointer, by code offset: the dword at 48 of its
/// header, as the walks by 64-bit node addresses load it ([`Query::root`] is the scalar load of the
/// others). `views` are the first dwords of the traced views' descriptors.
fn lane_roots(p: &crate::ir::Program, views: &BTreeSet<crate::ir::Value>) -> Vec<usize> {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::Reg;
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    let made: std::collections::HashMap<_, _> = insts().flat_map(|i| i.writes.iter().map(move |w| (w.1, i))).collect();
    // The scalar that instruction `name` makes `x` of, with the constant beside it.
    let step = |x: crate::ir::Value, name: &str, constant: Option<Operand>| {
        let inst = made.get(&x).filter(|i| i.name() == name)?;
        let src = match &inst.fields {
            Fields::Valu(v) => &v.src[..],
            Fields::Sop { src, .. } => &src[..],
            _ => return None,
        };
        let scalar = src.iter().find_map(|o| match *o {
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
            _ => None,
        });
        scalar.filter(|_| constant.is_none_or(|c| src.contains(&c)))
    };
    let root = |inst: &crate::ir::Inst| {
        let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), offset: 0, .. } = inst.fields else { return None };
        let at_48 = step(inst.read(Reg::V(reg))?, "v_mov_b32", None)?;
        let header = step(at_48, "s_or_b32", Some(Operand::Const(128 + 48)))?;
        step(header, "s_and_b32", Some(Operand::Literal(!0xFF)))
    };
    let loads = insts().filter(|i| i.name() == "global_load_dword" && root(i).is_some_and(|v| views.contains(&v)));
    loads.map(|i| i.machine.offset).collect()
}

thread_local! {
    static PLAN: RefCell<Option<Rc<Plan>>> = const { RefCell::new(None) };
}

/// The plan of the form being lowered, if it has queries.
pub(crate) fn current() -> Option<Rc<Plan>> {
    PLAN.with(|p| p.borrow().clone())
}

/// `p` with every walk taken out ([`substitute`]) and the queries left in
/// their places, or why a walk is not one `substitute` takes.
///
/// The last walk in code order is taken first, then the sites are found
/// again. A walk leaves its scratch registers as they were at its end, and
/// the next walk's loop joins them at its head before it writes them: to
/// the reading of the first walk alone they are results something uses.
/// With the later walk gone, nothing does.
fn take_all(p: &crate::ir::Program) -> Result<(crate::ir::Program, Vec<Query>), String> {
    let mut p = p.clone();
    let mut queries: Vec<Query> = Vec::new();
    // First the walks whose own code of a candidate stays (`feed`): each
    // numbers the program's values again, which a query taken whole names.
    loop {
        let all = sites(&p);
        let Some(site) = all.iter().rev().find(|site| fed(&p, site)) else { break };
        match feed(&p, site, &all) {
            Ok((next, query)) => {
                p = next;
                queries.push(query);
            }
            Err(e) => return Err(format!("a walk at {:#x} is not taken: {e}", p.blocks[site.entry].offset)),
        }
    }
    loop {
        let all = sites(&p);
        if all.is_empty() {
            break;
        }
        let mut taken = None;
        let mut why = None;
        for site in all.iter().rev() {
            match substitute(&p, site) {
                Ok(t) => {
                    taken = Some(t);
                    break;
                }
                Err(e) => {
                    why.get_or_insert_with(|| {
                        let other: Vec<String> = site
                            .leaves
                            .iter()
                            .map(|(reg, from)| {
                                let from: Vec<String> = from.iter().map(|(at, role)| format!("{at:#x}{role:?}")).collect();
                                format!("{reg:?}<-[{}]", from.join(","))
                            })
                            .collect();
                        format!("a walk at {:#x} is not taken ({}): {e}", p.blocks[site.entry].offset, other.join(" "))
                    });
                }
            }
        }
        let Some((next, query)) = taken else {
            return Err(why.unwrap_or_default());
        };
        p = next;
        // A query taken before this one (a later walk) may read this
        // walk's results.
        for earlier in &mut queries {
            earlier.renamed(&query);
        }
        queries.push(query);
    }
    Ok((p, queries))
}

/// The program `p` with its walks as host ray queries, if every walk is one [`substitute`] or
/// [`feed`] takes and each traces a structure view of a table; else why not ([`last`]).
pub(super) fn form(c: &Container, native: &NativeProgram, p: &crate::ir::Program, options: Options) -> Option<HostShader> {
    if native.stage != HwStage::Cs || sites(p).is_empty() {
        return None;
    }
    let (p, counts) = match options.ray_count.map(|program| (program, counted(p))) {
        Some((program, Ok((p, counts)))) => {
            let at = |k: usize| COUNT_WORDS * (COUNT_WALKS * u32::from(program) + (k as u32).min(COUNT_WALKS - 1));
            (Cow::Owned(p), counts.into_iter().enumerate().map(|(k, c)| (c, at(k))).collect())
        }
        // Not counted: its counters stay 0.
        _ => (Cow::Borrowed(p), Vec::new()),
    };
    if options.ray_queries.is_none() {
        return software(c, native, &p, counts, options);
    }
    let made = traced(c, native, &p, counts.clone(), options);
    if made.is_err() && !counts.is_empty() {
        LAST.with(|l| *l.borrow_mut() = made.as_ref().err().map(|e| Err(e.clone())));
        return software(c, native, &p, counts, options);
    }
    LAST.with(|l| *l.borrow_mut() = Some(made.as_ref().map(|m| m.1).map_err(Clone::clone)));
    made.ok().map(|m| m.0)
}

/// Takes the thread's plan away, also when a lowering panics (the host catches that and goes on).
struct Cleared;

impl Drop for Cleared {
    fn drop(&mut self) {
        PLAN.with(|p| *p.borrow_mut() = None);
    }
}

/// The program with its own walks, counted.
fn software(c: &Container, native: &NativeProgram, p: &crate::ir::Program, counts: Vec<(Count, u32)>, options: Options) -> Option<HostShader> {
    if counts.is_empty() {
        return None;
    }
    let st = structure::structure(p).ok()?;
    let res = resource::track_graphics(p, &native.layout, native.stage, Some(&st), options.zero_copy_memory).ok()?;
    let io = io::raise(p, native).ok()?;
    PLAN.with(|p| *p.borrow_mut() = Some(Rc::new(Plan { counts, ..Plan::default() })));
    let _cleared = Cleared;
    let options = Options { ray_queries: None, ray_count: None, ..options };
    super::emit_kept(c, native, p, &st, &io, &res, options, None, MeshFit::default()).ok()
}

/// The candidates' code reads per lane what the title reads of a wave's one instance
/// (`Candidates::own`), as a waterfall loop's accesses do.
fn read_own(p: &crate::ir::Program, queries: &[Query], res: &mut resource::Resources) {
    let own: BTreeSet<usize> = queries.iter().filter_map(|q| q.candidates.as_ref()).flat_map(|c| c.own.iter().copied()).collect();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate().filter(|(_, inst)| own.contains(&inst.machine.offset)) {
            if inst.name() == "v_readfirstlane_b32" {
                res.waterfall.reads.extend(inst.writes.iter().map(|w| w.1));
            } else if res.scalar.iter().any(|(site, a)| *site == (b, i) && a.dynamic.is_some()) {
                res.waterfall.loads.push((b, i));
            }
        }
    }
}

fn traced(c: &Container, native: &NativeProgram, p: &crate::ir::Program, counts: Vec<(Count, u32)>, options: Options) -> Result<(HostShader, usize), String> {
    let (p, queries) = take_all(p)?;
    let walks = queries.len();
    let st = structure::structure(&p).map_err(|e| format!("not structured: {e}"))?;
    let mut res = resource::track_graphics(&p, &native.layout, native.stage, Some(&st), options.zero_copy_memory)
        .map_err(|e| format!("not tracked: {e}"))?;
    read_own(&p, &queries, &mut res);
    let io = io::raise(&p, native).map_err(|e| format!("io: {e}"))?;
    let address_at = |offset: usize| {
        let site = p.blocks.iter().enumerate().find_map(|(b, block)| {
            block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i))
        })?;
        res.scalar.iter().find(|s| s.0 == site).map(|s| s.1)
    };
    let mut views: Vec<(u8, u32)> = Vec::new();
    let mut planned = Vec::new();
    let mut roots = Vec::new();
    for query in queries {
        let at = query.at;
        let Some(address) = query.view.and_then(address_at) else {
            return Err(format!("the query at {at:#x} traces a view that is not read from a load"));
        };
        if query.view_also.iter().any(|&o| address_at(o) != Some(address)) {
            return Err(format!("the query at {at:#x} traces a view read from loads of more than one place"));
        }
        let table = native.layout.get(address.param).filter(|rp| {
            rp.root == RootType::Table && address.dynamic.is_none() && address.offset % 4 == 0
        });
        let Some(table) = table else {
            let root = native.layout.get(address.param).map(|rp| rp.root);
            return Err(format!("the query at {at:#x} traces a view that is not a table's ({root:?})"));
        };
        let view = (table.slot, address.offset / 4);
        let k = views.iter().position(|v| *v == view).unwrap_or_else(|| {
            views.push(view);
            views.len() - 1
        });
        if k >= usize::from(STRUCTURES) {
            return Err(format!("more than {STRUCTURES} structure views"));
        }
        roots.extend(query.root);
        let id = planned.len() as u32 + 1;
        planned.push(Planned { bounds: options.ray_queries.unwrap_or_default(), query, structure: Structure { k: k as u8, slot: view.0, dword: view.1 }, id });
    }
    let bases = res.scalar.iter().flat_map(|&((b, i), a)| {
        let table = native.layout.get(a.param).filter(|rp| rp.root == RootType::Table && a.dynamic.is_none());
        let writes = &p.blocks[b].insts[i].writes;
        let dwords = views.iter().filter(move |v| table.is_some_and(|rp| rp.slot == v.0) && v.1 * 4 >= a.offset);
        dwords.filter_map(move |v| writes.get((v.1 - a.offset / 4) as usize).map(|w| w.1))
    });
    roots.extend(lane_roots(&p, &bases.collect()));
    // The loads of a committed hit's field that more than one query names.
    let mut pointers = Vec::new();
    let mut loads: Vec<usize> = planned.iter().flat_map(|q| q.query.fields.iter().map(|f| f.0)).collect();
    loads.sort_unstable();
    for pair in loads.windows(2) {
        if pair[0] == pair[1] && !pointers.iter().any(|x: &(usize, crate::ir::Value)| x.0 == pair[0]) {
            // (Where it is not read, the lowering refuses a field that
            // differs by query.)
            if let Some(pointer) = pointer_of(&p, pair[0]) {
                pointers.push((pair[0], pointer));
            }
        }
    }
    // Lockstep's forms are left out: they run a console wave's halves in one host lane, and a
    // query's handle is one lane's.
    PLAN.with(|p| *p.borrow_mut() = Some(Rc::new(Plan { counts, queries: planned, roots, pointers })));
    let _cleared = Cleared;
    let made = retry_dead_lanes_with(SamplerRetryHints::of(&p), options.sampler_words, &mut || {
        emit_fast(c, native, &p, &st, &io, &res, options, None, MeshFit::default())
    });
    made.map(|s| (s, walks)).map_err(|e| format!("not lowered: {}", e.error))
}

thread_local! {
    static LAST: RefCell<Option<Result<usize, String>>> = const { RefCell::new(None) };
}

/// What became of the walks of the last program on this thread that had any, taken: how many are
/// ray queries now, or why the program keeps them.
pub fn last() -> Option<Result<usize, String>> {
    LAST.with(|l| l.borrow_mut().take())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, StageIo};
    use crate::{emit, ir};

    /// A walk of the structure whose view is dword 8 of the table at root parameter 1 (s0), for
    /// the closest triangle along z: a node test a pass, the instance mask 0xFF of a node's dword 0
    /// at `s[4:5] + 8n`, the box's first child next. Lane n stores its t and whether it hit to
    /// `s[2:3] + 8n`. Assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize32`.
    const WALK: &[u32] = &[
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0500, 0xFA00_0020, // s_load_dwordx4 s[20:23], s[0:1], 0x20
        0x8715_FF15, 0x0000_FFFF, // s_and_b32 s21, s21, 0xffff
        0x9088_8814, // s_lshr_b64 s[8:9], s[20:21], 8
        0x8809_FF09, 0x8000_0000, // s_or_b32 s9, s9, 0x80000000
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF, 0x8900_03FF, // s_mov_b32 s11, 0x890003ff
        0x3438_0083, // v_lshlrev_b32_e32 v28, 3, v0
        0x7E02_02FF, 0x7149_F2CA, // v_mov_b32_e32 v1, 0x7149f2ca
        0x7E04_0D00, // v_cvt_f32_u32_e32 v2, v0
        0x7E06_0280, // v_mov_b32_e32 v3, 0
        0x7E08_0280, // v_mov_b32_e32 v4, 0
        0x7E0A_0280, // v_mov_b32_e32 v5, 0
        0x7E0C_0280, // v_mov_b32_e32 v6, 0
        0x7E0E_02F2, // v_mov_b32_e32 v7, 1.0
        0x7E10_5505, // v_rcp_f32_e32 v8, v5
        0x7E12_5506, // v_rcp_f32_e32 v9, v6
        0x7E14_5507, // v_rcp_f32_e32 v10, v7
        0x7E16_0285, // v_mov_b32_e32 v11, 5
        0x7E28_0280, // v_mov_b32_e32 v20, 0
        0xBE8E_037E, // s_mov_b32 s14, exec_lo
        // image_bvh_intersect_ray v[16:19], [v11, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10], s[8:11]
        0xF198_9F07, 0x0002_100B, 0x0403_0201, 0x0807_0605, 0x0000_0A09,
        0xDC38_8000, 0x1804_001C, // global_load_dwordx4 v[24:27], v28, s[4:5]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x361A_1684, // v_and_b32_e32 v13, 4, v11
        0xBE8F_037E, // s_mov_b32 s15, exec_lo
        0x7D84_1A80, // v_cmp_eq_u32_e32 vcc_lo, 0, v13
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0x7E2A_5511, // v_rcp_f32_e32 v21, v17
        0x102C_2B10, // v_mul_f32_e32 v22, v16, v21
        0x7C02_2C80, // v_cmp_lt_f32_e32 vcc_lo, 0, v22
        0xD404_0011, 0x0002_2D01, // v_cmp_gt_f32_e64 s17, v1, v22
        0x876A_116A, // s_and_b32 vcc_lo, vcc_lo, s17
        0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
        0x7E02_0316, // v_mov_b32_e32 v1, v22
        0x7E28_030B, // v_mov_b32_e32 v20, v11
        0xBEFE_030F, // s_mov_b32 exec_lo, s15
        0x2C30_3098, // v_lshrrev_b32_e32 v24, 24, v24
        0x7D8A_3080, // v_cmp_ne_u32_e32 vcc_lo, 0, v24
        0x021C_20C1, // v_cndmask_b32_e32 v14, -1, v16, vcc_lo
        0x7D8A_1A80, // v_cmp_ne_u32_e32 vcc_lo, 0, v13
        0x0216_1CC1, // v_cndmask_b32_e32 v11, -1, v14, vcc_lo
        0x7D8A_16C1, // v_cmp_ne_u32_e32 vcc_lo, -1, v11
        0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
        0xBF89_FFE2, // s_cbranch_execnz loop
        0xBEFE_030E, // s_mov_b32 exec_lo, s14
        0x7D8A_2880, // v_cmp_ne_u32_e32 vcc_lo, 0, v20
        0xD501_0002, 0x01A9_0280, // v_cndmask_b32_e64 v2, 0, 1, vcc_lo
        0xDC74_8000, 0x0002_011C, // global_store_dwordx2 v28, v[1:2], s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    /// [`WALK`] with a rule of the program's own: a triangle that is not opaque counts only from its
    /// front, and what is stored of a hit is its kind, 0xFE or 0xFF.
    const RULED: &[u32] = &[
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0600, 0xFA00_0020, // s_load_dwordx4 s[24:27], s[0:1], 0x20
        0x8719_FF19, 0x0000_FFFF, // s_and_b32 s25, s25, 0xffff
        0x9088_8818, // s_lshr_b64 s[8:9], s[24:25], 8
        0x8809_FF09, 0x8000_0000, // s_or_b32 s9, s9, 0x80000000
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF, 0x8900_03FF, // s_mov_b32 s11, 0x890003ff
        0x3438_0083, // v_lshlrev_b32_e32 v28, 3, v0
        0x7E02_02FF, 0x7149_F2CA, // v_mov_b32_e32 v1, 0x7149f2ca
        0x7E04_0D00, // v_cvt_f32_u32_e32 v2, v0
        0x7E06_0280, // v_mov_b32_e32 v3, 0
        0x7E08_0280, // v_mov_b32_e32 v4, 0
        0x7E0A_0280, // v_mov_b32_e32 v5, 0
        0x7E0C_0280, // v_mov_b32_e32 v6, 0
        0x7E0E_02F2, // v_mov_b32_e32 v7, 1.0
        0x7E10_5505, // v_rcp_f32_e32 v8, v5
        0x7E12_5506, // v_rcp_f32_e32 v9, v6
        0x7E14_5507, // v_rcp_f32_e32 v10, v7
        0x7E16_0285, // v_mov_b32_e32 v11, 5
        0x7E28_0280, // v_mov_b32_e32 v20, 0
        0x7E3A_0280, // v_mov_b32_e32 v29, 0
        0xBE93_037E, // s_mov_b32 s19, exec_lo
        0xBE92_037E, // s_mov_b32 s18, exec_lo
        0xBF82_0001, // s_branch loop
        0xBEFE_0312, // s_mov_b32 exec_lo, s18
        0xBE8E_037E, // s_mov_b32 s14, exec_lo
        // image_bvh_intersect_ray v[16:19], [v11, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10], s[8:11]
        0xF198_9F07, 0x0002_100B, 0x0403_0201, 0x0807_0605, 0x0000_0A09,
        0xDC38_8000, 0x1804_001C, // global_load_dwordx4 v[24:27], v28, s[4:5]
        0xDC38_8030, 0x1E04_001C, // global_load_dwordx4 v[30:33], v28, s[4:5] offset:48
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x361A_1687, // v_and_b32_e32 v13, 7, v11
        0x2C30_3098, // v_lshrrev_b32_e32 v24, 24, v24
        0x7D8A_3080, // v_cmp_ne_u32_e32 vcc_lo, 0, v24
        0x021C_20C1, // v_cndmask_b32_e32 v14, -1, v16, vcc_lo
        0x7D82_1A83, // v_cmp_lt_u32_e32 vcc_lo, 3, v13
        0x0244_1CC1, // v_cndmask_b32_e32 v34, -1, v14, vcc_lo
        0xBE8F_037E, // s_mov_b32 s15, exec_lo
        0x7DA8_1A84, // v_cmpx_gt_u32_e32 4, v13
        0xBF88_0019, // s_cbranch_execz join
        0x7E2A_5511, // v_rcp_f32_e32 v21, v17
        0x102C_2B10, // v_mul_f32_e32 v22, v16, v21
        0x7C02_2C80, // v_cmp_lt_f32_e32 vcc_lo, 0, v22
        0xD404_0011, 0x0002_2D01, // v_cmp_gt_f32_e64 s17, v1, v22
        0x876A_116A, // s_and_b32 vcc_lo, vcc_lo, s17
        0xD401_0011, 0x0002_2280, // v_cmp_lt_f32_e64 s17, 0, v17
        0x7E46_02FF, 0x0000_00FF, // v_mov_b32_e32 v35, 0xff
        // v_cndmask_b32_e64 v23, v35, 0xfe, s17
        0xD501_0017, 0x0045_FF23, 0x0000_00FE,
        // v_cmp_eq_u32_e64 s17, 0xfe, v23
        0xD4C2_0011, 0x0002_2EFF, 0x0000_00FE,
        0x3648_3C81, // v_and_b32_e32 v36, 1, v30
        0xD4C2_0014, 0x0002_4881, // v_cmp_eq_u32_e64 s20, 1, v36
        0x8811_1411, // s_or_b32 s17, s17, s20
        0x876A_116A, // s_and_b32 vcc_lo, vcc_lo, s17
        0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
        0x7E02_0316, // v_mov_b32_e32 v1, v22
        0x7E28_030B, // v_mov_b32_e32 v20, v11
        0x7E3A_0317, // v_mov_b32_e32 v29, v23
        0xBEFE_030F, // s_mov_b32 exec_lo, s15
        0x7E16_0322, // v_mov_b32_e32 v11, v34
        0x7D8A_44C1, // v_cmp_ne_u32_e32 vcc_lo, -1, v34
        0xD501_0025, 0x01A9_0280, // v_cndmask_b32_e64 v37, 0, 1, vcc_lo
        0xBF88_0000, // s_cbranch_execz latch
        0xBEFE_030E, // s_mov_b32 exec_lo, s14
        0x7DAA_4A81, // v_cmpx_ne_u32_e32 1, v37
        0x8A12_7E12, // s_andn2_b32 s18, s18, exec_lo
        0xBF85_FFC8, // s_cbranch_scc1 back
        0xBEFE_0313, // s_mov_b32 exec_lo, s19
        0x7D8A_2880, // v_cmp_ne_u32_e32 vcc_lo, 0, v20
        0x0204_3A80, // v_cndmask_b32_e32 v2, 0, v29, vcc_lo
        0xDC74_8000, 0x0002_011C, // global_store_dwordx2 v28, v[1:2], s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    /// In place of [`WALK`]'s last six words: a lane that hit stores the triangle's vertices, from
    /// slots 1, 3 and 2 of its node, to `s[2:3] + 48n`, 16 bytes each.
    const CORNERS: &[u32] = &[
        0x7DAA_2880, // v_cmpx_ne_u32_e32 0, v20
        0x2C2C_2883, // v_lshrrev_b32_e32 v22, 3, v20
        0x7E2E_0280, // v_mov_b32_e32 v23, 0
        0xD6FF_0016, 0x0002_2C86, // v_lshlrev_b64 v[22:23], 6, v[22:23]
        0x1638_00B0, // v_mul_u32_u24_e32 v28, 48, v0
        0x7E30_0281, // v_mov_b32_e32 v24, 1
        0x1630_308C, // v_mul_u32_u24_e32 v24, 12, v24
        0xD70F_6A19, 0x0002_3116, // v_add_co_u32 v25, vcc_lo, v22, v24
        0x5034_2E80, // v_add_co_ci_u32_e32 v26, vcc_lo, 0, v23, vcc_lo
        0xDC3C_8000, 0x1F7D_0019, // global_load_dwordx3 v[31:33], v[25:26], off
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC7C_8000, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3]
        0x7E30_0283, // v_mov_b32_e32 v24, 3
        0x1630_308C, // v_mul_u32_u24_e32 v24, 12, v24
        0xD70F_6A19, 0x0002_3116, // v_add_co_u32 v25, vcc_lo, v22, v24
        0x5034_2E80, // v_add_co_ci_u32_e32 v26, vcc_lo, 0, v23, vcc_lo
        0xDC3C_8000, 0x1F7D_0019, // global_load_dwordx3 v[31:33], v[25:26], off
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC7C_8010, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3] offset:16
        0x7E30_0282, // v_mov_b32_e32 v24, 2
        0x1630_308C, // v_mul_u32_u24_e32 v24, 12, v24
        0xD70F_6A19, 0x0002_3116, // v_add_co_u32 v25, vcc_lo, v22, v24
        0x5034_2E80, // v_add_co_ci_u32_e32 v26, vcc_lo, 0, v23, vcc_lo
        0xDC3C_8000, 0x1F7D_0019, // global_load_dwordx3 v[31:33], v[25:26], off
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC7C_8020, 0x0002_1F1C, // global_store_dwordx3 v28, v[31:33], s[2:3] offset:32
        0xBF81_0000, // s_endpgm
    ];
    /// Likewise: a lane that hit stores dword 48 of the triangle's node, after the lanes that missed
    /// put values of their own into the registers of its address.
    const MISSED: &[u32] = &[
        0x2C2C_2883, // v_lshrrev_b32_e32 v22, 3, v20
        0x7E2E_0280, // v_mov_b32_e32 v23, 0
        0xD6FF_0016, 0x0002_2C86, // v_lshlrev_b64 v[22:23], 6, v[22:23]
        0xBE8F_037E, // s_mov_b32 s15, exec_lo
        0x7DA4_2880, // v_cmpx_eq_u32_e32 0, v20
        0x7E2C_02C1, // v_mov_b32_e32 v22, -1
        0x7E2E_0280, // v_mov_b32_e32 v23, 0
        0x8A7E_7E0F, // s_andn2_b32 exec_lo, s15, exec_lo
        0x382C_2CB0, // v_or_b32_e32 v22, 48, v22
        0xDC30_8000, 0x027D_0016, // global_load_dword v2, v[22:23], off
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBEFE_030E, // s_mov_b32 exec_lo, s14
        0xDC74_8000, 0x0002_011C, // global_store_dwordx2 v28, v[1:2], s[2:3]
        0xBF81_0000, // s_endpgm
    ];
    /// [`WALK`] that keeps the pointer of a triangle's node only, as the title's do, and ends with
    /// `end`.
    fn ending(end: &[u32]) -> Vec<u32> {
        let mut words = WALK[..WALK.len() - 6].to_vec();
        let keep = words.iter().position(|&w| w == 0x7E28_030B).unwrap();
        // v_and_b32_e32 v30, 7, v11; v_cmp_eq_u32_e32 vcc_lo, 6, v30; v_cndmask_b32_e32 v20, v11, v20, vcc_lo
        words.splice(keep..=keep, [0x363C_1687, 0x7D84_3C86, 0x0228_290B]);
        // The loop is two words longer.
        *words.iter_mut().find(|w| **w == 0xBF89_FFE2).unwrap() -= 2;
        words.extend(end);
        words
    }

    /// [`RULED`] whose rule reads a texture chosen by the first lane's triangle, as the title does
    /// where a whole wave is in one instance: its texel must be the lane's own triangle word.
    fn first_lanes() -> Vec<u32> {
        const RULE: [u32; 11] = [
            0x7E2A_051E, // v_readfirstlane_b32 s21, v30
            0x8F15_8515, // s_lshl_b32 s21, s21, 5
            0xF40C_0A00, 0x2A00_0000, // s_load_dwordx8 s[40:47], s[0:1], s21
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF000_1108, 0x000A_241E, // image_load v36, v[30:31], s[40:47] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xD4C2_0014, 0x0002_3D24, // v_cmp_eq_u32_e64 s20, v36, v30
            0x8711_1411, // s_and_b32 s17, s17, s20
        ];
        let mut words = RULED.to_vec();
        // The jumps over the triangle's code and back to the loop's start.
        *words.iter_mut().find(|w| **w == 0xBF88_0019).unwrap() += RULE.len() as u32;
        *words.iter_mut().find(|w| **w == 0xBF85_FFC8).unwrap() -= RULE.len() as u32;
        let after = words.iter().position(|&w| w == 0x8811_1411).unwrap() + 1;
        words.splice(after..after, RULE);
        words
    }

    /// The instance mask's `v_cmp_ne_u32_e32 vcc_lo, 0, v24`.
    const MASK: u32 = 0x7D8A_3080;

    fn native(words: &[u32]) -> NativeProgram {
        let param = |root, sgprs, user_data, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 40,
            // (s1 is the table's high half, which the program sets.)
            layout: vec![param(RootType::Table, 1, 0, 1), param(RootType::Constants, 4, 2, 0)],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn translated(words: &[u32], ray_queries: bool) -> HostShader {
        let native = native(words);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        // A container of no parts.
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0]);
        let c = Container::parse(&empty).unwrap();
        let options = Options { wave32_host: true, zero_copy_memory: true, ray_queries: ray_queries.then(Bounds::default), ..Default::default() };
        emit::emit_with(&c, &native, &p, &st, &io, &res, options).unwrap()
    }

    #[test]
    fn a_walk_that_is_explained_traces_the_tables_structure_and_another_stays() {
        last();
        let off = translated(WALK, false);
        assert_eq!((last(), off.root_srvs.contains(&SLOT_STRUCTURE)), (None, false));

        let on = translated(WALK, true);
        assert_eq!(last(), Some(Ok(1)));
        assert!(on.root_srvs.contains(&SLOT_STRUCTURE));
        let named: Vec<_> = on.user_data.iter().filter(|u| u.root == RootType::Other(USER_STRUCTURE)).collect();
        assert!(matches!(named[..], [u] if (u.slot, u.dword) == (1, 8)), "{:?}", on.user_data);

        let ruled = translated(RULED, true);
        assert_eq!(last(), Some(Ok(1)));
        assert!(ruled.root_srvs.contains(&SLOT_STRUCTURE));

        // A hit's vertices come from title memory, by the raw buffer that says where.
        assert!(!on.root_srvs.contains(&SLOT_PLACES));
        let corners = translated(&ending(CORNERS), true);
        assert_eq!(last(), Some(Ok(1)));
        assert!(corners.memory && [SLOT_PLACES, SLOT_STRUCTURE].iter().all(|s| corners.root_srvs.contains(s)));

        // Without the test of the instance mask the walk is not explained: today's code, whole.
        let words: Vec<u32> = WALK.iter().map(|&w| if w == MASK { MASK - 0x80 + 0x81 } else { w }).collect();
        let kept = translated(&words, true);
        assert!(last().unwrap().unwrap_err().contains("instance mask"));
        assert_eq!(kept.dxil, translated(&words, false).dxil);
    }

    /// A field of the hit is the query's also where the lanes that missed wrote the registers of its
    /// address before the load.
    #[test]
    fn a_field_is_found_behind_a_write_of_other_lanes() {
        let native = native(&ending(MISSED));
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let (_, queries) = take_all(&p).unwrap();
        assert!(matches!(queries[0].fields[..], [(_, crate::ir::sites::Field::TriangleGeometry)]), "{:?}", queries[0].fields);
    }

    /// What the title reads once for a wave in one instance, a query's lanes read each for itself.
    #[test]
    fn a_candidates_code_reads_each_lanes_own_descriptor() {
        let native = native(&first_lanes());
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let (p, queries) = take_all(&p).unwrap();
        let st = structure::structure(&p).unwrap();
        let mut res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        assert_eq!(res.waterfall, resource::Waterfall::default());
        read_own(&p, &queries, &mut res);
        assert_eq!((res.waterfall.reads.len(), res.waterfall.loads.len()), (1, 1));

        // Of the form itself: no operation across the lanes is left.
        const WAVE_OPS: u8 = 0x40;
        let across = |s: &HostShader| Container::parse(&s.dxil).unwrap().part(crate::FourCC::SFI0).unwrap().data[1] & WAVE_OPS != 0;
        assert_eq!([false, true].map(|queries| across(&translated(&first_lanes(), queries))), [true, false]);
        assert_eq!(last(), Some(Ok(1)));
    }

    /// The root pointer of a traced structure is 1 also where each lane loads it: nothing of the
    /// title's structure is read.
    #[test]
    fn a_root_pointer_that_each_lane_loads_is_not_read_from_memory() {
        // [`WALK`] that stores, in place of whether it hit, what `load` puts into v2.
        let walk = |header: u32, load: [u32; 2]| {
            let mut words = WALK[..WALK.len() - 3].to_vec();
            words.extend([
                0x8716_FF14, 0xFFFF_FF00, // s_and_b32 s22, s20, 0xffffff00
                header, // s_or_b32 s22, s22, 48 (or 52)
                0x7E3C_0216, // v_mov_b32_e32 v30, s22
                0x7E3E_0215, // v_mov_b32_e32 v31, s21
            ]);
            words.extend(load);
            words.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
            words.extend(&WALK[WALK.len() - 3..]);
            translated(&words, true).dxil
        };
        const LOAD: [u32; 2] = [0xDC30_8000, 0x027D_001E]; // global_load_dword v2, v[30:31], off
        const ONE: [u32; 2] = [0x7E04_0281, 0xBF80_0000]; // v_mov_b32_e32 v2, 1; s_nop 0
        assert_eq!(walk(0x8816_B016, LOAD), walk(0x8816_B016, ONE));
        assert_eq!(last(), Some(Ok(1)));
        // Another dword of the header is what it is.
        assert_ne!(walk(0x8816_B416, LOAD), walk(0x8816_B416, ONE));
    }
}

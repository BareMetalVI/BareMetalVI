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

/// The lockstep translation of `p` (see the module); with `swaps`, of [`structure::lockstep_swaps`].
pub(super) fn retry(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    io: &Io,
    res: &Resources,
    options: Options,
    swaps: bool,
) -> Result<HostShader, ShaderError> {
    let q = branches(p);
    let mut st = if swaps { structure::lockstep_swaps(&q)? } else { structure::lockstep(&q)? };
    if let StageIo::Cs(cs) = &native.io
        && cs.threads.iter().product::<u32>() > if native.wave64 { 64 } else { 32 }
    {
        // Several console waves: wave64 takes the paired form (`Lower`'s `paired`); a 32-lane
        // wave is one host wave already. Each wave follows its own program counter, so a title
        // barrier is safe only where every thread arrives once.
        st.paired = native.wave64;
        let once = super::lower::once_blocks(&q);
        let alike = group_blocks(&q, &st, cs);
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

/// Blocks outside any cycle that every console wave of the group still running reaches alike:
/// each SCC their reach condition tests is the same in every wave ([`group_split`] has none of
/// them), or every branch on it is an early exit, one way running to the end with no barrier,
/// LDS write or memory write. A title barrier there is reached once by all live waves or skipped
/// by all (the tiled lighting's barriers behind a constant buffer's flag, a group OR read back
/// from LDS, and an exit of waves with no lane on screen; issue #1). Because the exiting side
/// writes neither LDS nor memory, nothing it does races with waves released from the barrier.
/// Guess: Metal's group barrier does not wait for a simdgroup that ended without reaching it, as
/// the console's barrier does not wait for an ended wave (`barrier_blocks`).
fn group_blocks(p: &Program, st: &Structured, cs: &crate::native::ComputeIo) -> Vec<bool> {
    let split = group_split(p, st, cs);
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
    (0..n)
        .map(|b| {
            let apart = |a: &Atom| !matches!(*a, Atom::Uniform(v) if !split.contains(&v) || exit_only(v));
            if st.bools.support(st.reach[b]).iter().any(apart) {
                return false;
            }
            let mut seen = vec![false; n];
            let mut stack = p.blocks[b].exit.successors();
            while let Some(x) = stack.pop() {
                if x == b {
                    return false;
                }
                if !std::mem::replace(&mut seen[x], true) {
                    stack.extend(p.blocks[x].exit.successors());
                }
            }
            true
        })
        .collect()
}

/// Values that can differ between the console waves of one group. The same in all of them:
/// the user SGPRs and group ids on entry, constants, scalar ALU and scalar loads (`s_load_*`,
/// `s_buffer_load_*`) on such values, `v_readfirstlane_b32` of an LDS word every thread reads
/// alike after a barrier (`barrier_reads`), and a join of such values reached by such branches.
/// Everything else a vector instruction gives an SGPR, EXEC, the group info SGPR, per-wave or
/// atomic SMEM operations, timers and hardware registers can differ. Guess: a scalar load of the
/// same address reads the same value in every wave of the group (none of them writes it meanwhile).
fn group_split(p: &Program, st: &Structured, cs: &crate::native::ComputeIo) -> crate::structure::Set<Value> {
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
        // Whether the waves can enter block `j` by different edges: something that decides
        // reaching a predecessor, or its branch, differs between them. A join there may then
        // bring each wave its own value. (Starting from none split, a loop counter compared
        // with a uniform bound stays alike.)
        let apart: Vec<bool> = (0..p.blocks.len())
            .map(|j| {
                preds[j].iter().any(|&q| {
                    let when = match st.exits[q] {
                        LaneExit::Branch { when, .. } => Some(when),
                        LaneExit::Indirect => return true,
                        _ => None,
                    };
                    std::iter::once(st.reach[q]).chain(when).any(|c| {
                        st.bools.support(c).iter().any(|a| !matches!(a, Atom::Uniform(v) if !split.contains(v)))
                    })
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
                    split.extend(inst.writes.iter().filter(|w| !matches!(w.0, Reg::V(_))).map(|w| w.1));
                }
            }
        }
        if split.len() == before {
            return split;
        }
    }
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
            let split = group_split(&q, &st, &cs);
            let scc = q.blocks[0]
                .insts
                .iter()
                .find(|i| i.name() == "s_cmp_eq_u32")
                .and_then(|i| i.write(Reg::Scc))
                .unwrap();
            let group_ok = group_blocks(&q, &st, &cs)[1];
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
        assert!(group_split(&q, &st, &cs).contains(&scc));
        assert!(!group_blocks(&q, &st, &cs)[1]);
        assert_eq!(split_branch(&q, &st, &[]), Some((0, LANE_SOURCE)));
    }
}

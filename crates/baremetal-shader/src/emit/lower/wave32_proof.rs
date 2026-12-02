//! C3.1 (#745): Static proof that a wave64 compute shader is safe for native wave32
//! (`Flow::Host`, no `console_cf`, no `halves` exchanges, 0 synthetic group barriers).
//! Switch `BAREMETAL_WAVE32_SAFE`: `off` (default), `1`/`allowlist`, `proved`, or `check`.

use std::collections::{HashMap, HashSet};

use super::super::{HostShader, container, wave};
use super::{atomic, reads_mask_as_data, scalar_constant, selects_by_lane_set};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::structure::{Atom, Bool, LaneExit, Structured};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) enum Mode { Off, Allowlist, Proved, Check }

pub(in crate::emit) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.get() { return m; }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(baremetal_core::switches::WAVE32_SAFE.var().ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

pub(super) fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "allowlist") => Mode::Allowlist,
        Some("proved" | "all") => Mode::Proved,
        Some("check") => Mode::Check,
        _ => Mode::Off,
    }
}

/// Individually proved wave64 compute shaders: `(code_len, md5, threads)` (#745, C3.1).
/// Every entry must also pass the live static proof [`prove`] at translation time.
const ALLOWLIST: &[(usize, u128, [u32; 3])] = &[
    // `59d5a7c9d0e8475c` (64x1x1, 0 LDS, 2 uniform v_readfirstlane_b32; 48 barriers -> 0)
    (8_512, 0x1b09_8b08_fa8c_7211_2003_6625_2264_4328, [64, 1, 1]),
    // Corpus-proved wave64 compute shaders (verified ok=true under `BAREMETAL_WAVE32_SAFE=check`):
    (3_136, 0xbd8a_bcc6_9bb0_19d1_c22a_92f7_e79b_1e08, [8, 8, 1]),
    (11_136, 0xd742_286d_ae81_3cf1_2d40_982c_d0ca_80bc, [64, 1, 1]),
    (6_592, 0x44d5_57f8_3dc3_af3d_3e4b_d6ae_6839_35de, [64, 1, 1]),
    (4_864, 0xb4a8_969c_489d_fecc_8867_5e39_8486_fcb9, [8, 8, 1]),
    (1_152, 0x8e44_0a15_21a2_7147_3108_9b77_219a_7e73, [64, 1, 1]),
    (1_216, 0x4b43_b480_dfdf_e20f_14f5_718d_3a2d_4ba3, [8, 8, 1]),
    (5_632, 0x22ff_058e_e33e_227f_13c5_5ce1_3632_7cb7, [64, 1, 1]),
    (576, 0xf12b_4149_78fa_c9f1_65b5_544f_c04c_ced3, [4, 4, 4]),
    (2_176, 0xd4d1_907d_23a8_ff76_adc1_bf9f_7c6b_6cd7, [64, 1, 1]),
];

fn is_allowlisted(native: &NativeProgram) -> bool {
    let StageIo::Cs(cs) = native.io else { return false };
    let len = native.code.len();
    if !ALLOWLIST.iter().any(|&(l, _, t)| l == len && t == cs.threads) { return false; }
    let digest = u128::from_be_bytes(container::md5(&native.code));
    ALLOWLIST.iter().any(|&(l, m, t)| l == len && t == cs.threads && m == digest)
}

pub(in crate::emit) fn selected(native: &NativeProgram, p: &Program, st: &Structured, wave32_host: bool, m: Mode) -> bool {
    if m == Mode::Off || !wave32_host || (m == Mode::Allowlist && !is_allowlisted(native)) {
        return false;
    }
    p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_readfirstlane_b32")
        && prove(native, p, st).is_ok()
}

pub(in crate::emit) fn contracts_match(base: &HostShader, w32: &HostShader) -> bool {
    base.stage == w32.stage
        && base.user_data == w32.user_data
        && base.samplers == w32.samplers
        && base.static_samplers == w32.static_samplers
        && base.root_cbvs == w32.root_cbvs
        && base.root_srvs == w32.root_srvs
        && base.root_uavs == w32.root_uavs
        && base.memory == w32.memory
        && base.memory_writes == w32.memory_writes
        && base.view_addresses == w32.view_addresses
        && base.heap == w32.heap
        && base.heap_writes == w32.heap_writes
        && base.view_marks == w32.view_marks
        && base.splits == w32.splits
        && base.table_entries == w32.table_entries
}

/// Statically proves a wave64 compute program has no cross-half dependence and produces
/// identical observable results when executed on native 32-lane host waves.
pub(crate) fn prove(native: &NativeProgram, p: &Program, st: &Structured) -> Result<(), &'static str> {
    if native.stage != HwStage::Cs || !native.wave64 { return Err("not wave64 compute"); }
    let StageIo::Cs(cs) = native.io else { return Err("missing compute IO"); };
    if cs.threads.iter().product::<u32>() <= 32 { return Err("group fits in wave32"); }
    if cs.lds_bytes() != 0 { return Err("uses LDS"); }
    if wave::has_sections(p) { return Err("has whole-wave section"); }
    if guards_use_non_lane_atoms(st) { return Err("uses opaque/split/constant mask"); }

    let mut def_site: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut phi_at: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, phi) in block.phis.iter().enumerate() { phi_at.insert(phi.value, (b, i)); }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes { def_site.insert(v, (b, i)); }
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        let structured_exit = matches!(st.exits[b], LaneExit::Branch { .. });
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if name.starts_with("ds_") { return Err("uses ds instruction"); }
            if name == "s_barrier" { return Err("uses s_barrier"); }
            if name.starts_with("s_getreg") || name.starts_with("s_sendmsg") { return Err("reads hw reg or sendmsg"); }
            if matches!(name, "image_sample" | "image_sample_o") { return Err("uses sample quad"); }
            if atomic(inst) { return Err("uses atomic"); }
            if name.starts_with("s_store_") || name.starts_with("s_buffer_store_") { return Err("uses scalar store"); }
            if matches!(name, "v_readlane_b32" | "v_writelane_b32")
                || name.contains("permute") || name.starts_with("v_permlane")
                || name.starts_with("v_mbcnt") || name.contains("addtid")
                || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
            {
                return Err("uses cross-lane op");
            }
            if reads_mask_as_data(st, inst) || selects_by_lane_set(st, inst, true) { return Err("reads lane mask"); }
            if matches!(name, "s_cbranch_vccz" | "s_cbranch_vccnz") { return Err("wave-wide vcc branch"); }
            if matches!(name, "s_cbranch_execz" | "s_cbranch_execnz") && matches!(st.exits[b], LaneExit::Indirect) { return Err("unstructured exec branch"); }
            if matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1") && !structured_exit && scc_from_lane_mask(p, st, &def_site, inst) {
                return Err("wave-wide mask SCC branch");
            }
            if name == "v_readfirstlane_b32" && !readfirstlane_uniform(p, st, &def_site, &phi_at, b, i, inst) {
                return Err("non-uniform v_readfirstlane_b32");
            }
        }
    }
    Ok(())
}

fn guards_use_non_lane_atoms(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e { LaneExit::Branch { when, .. } => Some(when), _ => None });
    st.guards.iter().flatten().flatten().copied().chain(whens).any(|g| {
        st.bools.support(g).iter().any(|a| matches!(a, Atom::Opaque(_) | Atom::Split(_) | Atom::Constant(_)))
    })
}

fn scc_from_lane_mask(p: &Program, st: &Structured, def_site: &HashMap<Value, (usize, usize)>, inst: &Inst) -> bool {
    let Some(scc) = inst.read(Reg::Scc) else { return false };
    let Some(&(db, di)) = def_site.get(&scc) else { return false };
    p.blocks[db].insts[di].writes.iter().any(|&(r, v)| matches!(r, Reg::S(_)) && st.masks.contains_key(&v))
}

fn readfirstlane_uniform(
    p: &Program, st: &Structured, def_site: &HashMap<Value, (usize, usize)>,
    phi_at: &HashMap<Value, (usize, usize)>, use_b: usize, use_i: usize, inst: &Inst,
) -> bool {
    let Fields::Valu(f) = &inst.fields else { return false };
    let (reg, val) = match f.src.first() {
        Some(Operand::Const(_) | Operand::Literal(_)) => return true,
        Some(&Operand::Scalar { code, .. }) => match inst.read(Reg::S(code)) { Some(v) => (Reg::S(code), v), None => return false },
        Some(&Operand::Vector { reg, .. }) => match inst.read(Reg::V(reg)) { Some(v) => (Reg::V(reg), v), None => return false },
        _ => return false,
    };
    let mut seen = HashSet::new();
    value_uniform(p, st, def_site, phi_at, reg, val, use_b, st.guards[use_b][use_i], &mut seen, 0)
}

fn is_mask_reg(r: Reg) -> bool {
    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1 || c == VCC || c == VCC + 1)
}

#[allow(clippy::too_many_arguments)]
fn value_uniform(
    p: &Program, st: &Structured, def_site: &HashMap<Value, (usize, usize)>, phi_at: &HashMap<Value, (usize, usize)>,
    reg: Reg, v: Value, use_b: usize, use_guard: Option<Bool>, seen: &mut HashSet<Value>, depth: u32,
) -> bool {
    if depth > 48 || is_mask_reg(reg) || st.masks.contains_key(&v) || st.highs.contains_key(&v) { return false; }
    if !seen.insert(v) { return true; }
    if let Some(&(b, i)) = phi_at.get(&v) {
        let phi = &p.blocks[b].phis[i];
        if !matches!(phi.reg, Reg::S(_)) { return false; }
        let uniform_preds = p.blocks[b].preds.iter().all(|&pred_b| match st.exits[pred_b] {
            LaneExit::Branch { when, .. } => st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))),
            LaneExit::Jump(_) => true,
            LaneExit::End | LaneExit::Indirect => false,
        });
        return uniform_preds && phi.args.iter().copied().filter(|&a| a != v)
            .all(|a| value_uniform(p, st, def_site, phi_at, phi.reg, a, use_b, use_guard, seen, depth + 1));
    }
    let Some(&(db, di)) = def_site.get(&v) else { return matches!(reg, Reg::S(_)); };
    let def = &p.blocks[db].insts[di];
    let name = def.name();
    match &def.fields {
        Fields::Sop { .. } => {
            if name.starts_with("s_getreg") || name.starts_with("s_sendmsg") || name.starts_with("s_setreg") { return false; }
            if def.read(Reg::Scc).is_some() && scc_from_lane_mask(p, st, def_site, def) { return false; }
            def.reads.iter().all(|&(r, rv)| r == Reg::Scc || value_uniform(p, st, def_site, phi_at, r, rv, use_b, use_guard, seen, depth + 1))
        }
        Fields::Smem { .. } => def.reads.iter().all(|&(r, rv)| value_uniform(p, st, def_site, phi_at, r, rv, use_b, use_guard, seen, depth + 1)),
        Fields::Valu(f) => {
            if f.dpp.is_some() || matches!(name, "v_readlane_b32" | "v_writelane_b32")
                || name.starts_with("v_mbcnt") || name.starts_with("v_permlane")
                || name.starts_with("v_cmp") || name.starts_with("v_cndmask") || name.contains("_co_ci_")
            {
                return false;
            }
            let dg = st.guards[db][di];
            if !((db == use_b && (dg.is_none() || dg == use_guard)) || (db == 0 && dg.is_none())) { return false; }
            if def.reads.iter().any(|&(r, _)| matches!(r, Reg::S(c) if c == VCC || c == VCC + 1)) { return false; }
            f.src.iter().all(|&op| {
                if scalar_constant(op).is_some() { return true; }
                match op {
                    Operand::Const(_) | Operand::Literal(_) => true,
                    Operand::Scalar { code, .. } if code == crate::gfx10::NULL => true,
                    Operand::Scalar { code, .. } => def.read(Reg::S(code)).is_some_and(|rv| value_uniform(p, st, def_site, phi_at, Reg::S(code), rv, use_b, use_guard, seen, depth + 1)),
                    Operand::Vector { reg, .. } => def.read(Reg::V(reg)).is_some_and(|rv| value_uniform(p, st, def_site, phi_at, Reg::V(reg), rv, use_b, use_guard, seen, depth + 1)),
                    _ => false,
                }
            })
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::Container;
    use crate::emit::{Options, emit_with};
    use crate::native::{ComputeIo, ResourceType, RootParam, RootType, UsedResource};
    use crate::{io, ir, resource, structure};

    fn make_cs(words: &[u32], lds_blocks: u32) -> (NativeProgram, Program, Structured) {
        let native = NativeProgram {
            stage: HwStage::Cs, wave64: true, vgprs: 4,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 1, slot: 1 },
            ],
            used: vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 1, slot: 1 }],
            io: StageIo::Cs(ComputeIo { rsrc2: (2 << 1) | (lds_blocks << 15), threads: [64, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        (native, p, st)
    }

    #[test]
    fn wave32_proof_accepts_uniform_first_lane_and_rejects_cross_lane_ops() {
        assert_eq!((parse_mode(None), parse_mode(Some("1")), parse_mode(Some("proved")), parse_mode(Some("check"))),
            (Mode::Off, Mode::Allowlist, Mode::Proved, Mode::Check));
        let ok_words = [
            0xBE84_0301, 0xBE85_0380, 0xF408_0202, 0xFA00_0000, 0xBF8C_C07F,
            0x7D82_0085, 0xBE8C_246A, 0xBF88_0007, 0x7E04_0C00, 0x7E04_5502,
            0x7E04_0F02, 0x7E20_0502, 0x4A06_0010, 0xE070_0000, 0x8002_0300, 0x88FE_0C7E, 0xBF81_0000,
        ];
        let (native, p, st) = make_cs(&ok_words, 0);
        assert_eq!(prove(&native, &p, &st), Ok(()));
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let mut empty = [0u8; 32];
        empty[..4].copy_from_slice(b"DXBC");
        empty[20] = 1;
        empty[24] = 32;
        let c = Container::parse(&empty).unwrap();
        let opts = Options { wave32_host: true, zero_copy_memory: true, ..Default::default() };
        TEST_MODE.set(Some(Mode::Off));
        let base = emit_with(&c, &native, &p, &st, &io, &res, opts).unwrap();
        TEST_MODE.set(Some(Mode::Proved));
        let w32 = emit_with(&c, &native, &p, &st, &io, &res, opts).unwrap();
        TEST_MODE.set(Some(Mode::Check));
        let chk = emit_with(&c, &native, &p, &st, &io, &res, opts).unwrap();
        TEST_MODE.set(None);
        assert!(contracts_match(&base, &w32));
        assert!(w32.dxil.len() < base.dxil.len());
        assert_eq!(chk.dxil, base.dxil);
        // Rejections: divergent v_readfirstlane(v0), LDS, s_barrier, v_mbcnt, s_getreg.
        assert!(prove(&make_cs(&[0x7E0C_0500, 0xBF81_0000], 0).0, &make_cs(&[0x7E0C_0500, 0xBF81_0000], 0).1, &make_cs(&[0x7E0C_0500, 0xBF81_0000], 0).2).is_err());
        let (n, p, st) = make_cs(&[0x7E04_0200, 0x7E20_0502, 0xBF81_0000], 1);
        assert_eq!(prove(&n, &p, &st), Err("uses LDS"));
        let (n, p, st) = make_cs(&[0xBF8A_0000, 0xBF81_0000], 0);
        assert_eq!(prove(&n, &p, &st), Err("uses s_barrier"));
        let (n, p, st) = make_cs(&[0xD765_0001, 0x0201_00C1, 0xBF81_0000], 0);
        assert_eq!(prove(&n, &p, &st), Err("uses cross-lane op"));
        let (n, p, st) = make_cs(&[0xB904_0000, 0xBF81_0000], 0);
        assert_eq!(prove(&n, &p, &st), Err("reads hw reg or sendmsg"));
    }
}

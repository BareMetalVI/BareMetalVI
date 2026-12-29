//! `BAREMETAL_SHADER_OPT` bit 32768: memory a console wave shares between its lanes keeps the
//! wave's order where the host runs the wave as two (#1235).
//!
//! The console runs a wave one instruction at a time: every lane has loaded before any lane
//! stores, and every lane has stored before any lane loads again. Two 32-lane host waves have no
//! such order between them. A program that loads a table and then overwrites it in place, each
//! lane reading what another lane will write, takes the new value in one half for the old one
//! (measured on an M4, macOS 27.2: `wave_memory_race_tests` in `baremetal-gpu`, a sum over the
//! group's 64 dwords stored back in place was wrong in 20 of 20 dispatches of 512 groups).
//! [`split_wave_barriers`](super::split_wave_barriers) has this rule for group memory; here it
//! is for memory reached through an address or a view.
//!
//! A group barrier goes before a store that follows a load, and before a load that follows a
//! store, since the last barrier, when the two may reach the same memory: both through the same
//! address registers' values, or the same descriptor's. Not when both name the same place by the
//! same values: a lane then reads and writes its own.
// shortcut: only in a group that is one console wave, and only in blocks every lane of it runs
// together ([`wave_blocks`](super::wave_blocks)); elsewhere the program runs as before. Two
// views of one memory count as two memories, a store after a store keeps no order, atomics are
// left out, and so is a place every lane names alike.

use super::{Lower, wave_blocks};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg};
use crate::native::StageIo;
use crate::structure::Set;
use std::collections::BTreeSet;

/// What an operand holds: register values, constants and literals, each tagged.
type Words = Vec<(u8, u32)>;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Access {
    /// 0 an address, 1 a buffer view, 2 a texture view.
    kind: u8,
    store: bool,
    /// The address registers or the descriptor; `None`: not known.
    base: Option<Words>,
    /// Where from the base on; `None`: the wave's own read, not a lane's.
    place: Option<Words>,
}

impl Access {
    fn meets(&self, other: &Access) -> bool {
        self.kind == other.kind
            && self.store != other.store
            && (self.base.is_none() || other.base.is_none() || self.base == other.base)
            && !(self.base == other.base && self.place.is_some() && self.place == other.place)
    }
}

/// `inst`'s operands as [`Words`], or `None` if one of them is not known.
fn words(inst: &Inst, operands: &[&Operand], more: &[u32]) -> Option<Words> {
    let mut out = Words::new();
    for op in operands {
        match **op {
            Operand::Scalar { code, dwords } => {
                for k in 0..dwords {
                    out.push((0, inst.read(Reg::S(code.checked_add(k)?))?.0));
                }
            }
            Operand::Vector { reg, dwords } => {
                for k in 0..dwords {
                    out.push((0, inst.read(Reg::V(reg.checked_add(k)?))?.0));
                }
            }
            Operand::Const(c) => out.push((1, u32::from(c))),
            Operand::Literal(l) => out.push((2, l)),
            Operand::Attr { .. } => return None,
        }
    }
    out.extend(more.iter().map(|&m| (3, m)));
    Some(out)
}

fn access(inst: &Inst) -> Option<Access> {
    let name = inst.name();
    let store = name.contains("_store");
    if !store && !name.contains("_load") {
        return None;
    }
    Some(match &inst.fields {
        Fields::Flat {
            addr,
            saddr,
            offset,
            lds: false,
            ..
        } => Access {
            kind: 0,
            store,
            base: saddr.as_ref().and_then(|s| words(inst, &[s], &[])),
            place: addr
                .as_ref()
                .and_then(|a| words(inst, &[a], &[*offset as u32])),
        },
        Fields::Buffer {
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            lds: false,
            ..
        } => Access {
            kind: 1,
            store,
            base: words(inst, &[rsrc], &[]),
            place: words(
                inst,
                &[addr, soffset],
                &[u32::from(*offset), u32::from(*offen), u32::from(*idxen)],
            ),
        },
        Fields::Image { addr, rsrc, .. } => Access {
            kind: 2,
            store,
            base: words(inst, &[rsrc], &[]),
            place: words(inst, &addr.iter().collect::<Vec<_>>(), &[]),
        },
        // The wave's own read: each half makes it by itself, at its own time.
        Fields::Smem { base, .. } if !store => Access {
            kind: u8::from(!matches!(base, Operand::Scalar { dwords: 2, .. })),
            store,
            base: words(inst, &[base], &[]),
            place: None,
        },
        _ => return None,
    })
}

/// Where a group of one console wave needs a group barrier to keep the wave's order in memory:
/// (block, instruction) to meet before. `uniform`: the blocks every lane runs together;
/// `have`: the barriers it gets already.
pub(super) fn barriers(
    p: &Program,
    uniform: &[bool],
    have: &Set<(usize, usize)>,
) -> Set<(usize, usize)> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out: Vec<BTreeSet<Access>> = vec![BTreeSet::new(); p.blocks.len()];
    loop {
        let mut at = Set::default();
        let mut changed = false;
        for &b in &order {
            let mut open: BTreeSet<Access> = p.blocks[b]
                .preds
                .iter()
                .flat_map(|&q| out[q].iter().cloned())
                .collect();
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.name() == "s_barrier" || have.contains(&(b, i)) {
                    open.clear();
                }
                let Some(access) = access(inst) else { continue };
                if uniform[b] && open.iter().any(|o| access.meets(o)) {
                    at.insert((b, i));
                    open.clear();
                }
                open.insert(access);
            }
            if have.contains(&(b, p.blocks[b].insts.len())) {
                open.clear();
            }
            // (joined to what was found before, so it only grows and the walk ends)
            let before = out[b].len();
            out[b].extend(open);
            changed |= out[b].len() != before;
        }
        if !changed {
            return at;
        }
    }
}

impl Lower<'_> {
    /// Adds the barriers of [`barriers`] to those of a wave64 compute group of one console wave
    /// that runs as two host waves.
    pub(super) fn order_wave_memory(&mut self) {
        let StageIo::Cs(cs) = self.x.native.io else {
            return;
        };
        let lanes = cs.threads.iter().product::<u32>();
        if !self.host32 || self.paired || !(33..=64).contains(&lanes) {
            return;
        }
        let uniform = wave_blocks(self.x.p, self.x.st);
        let more = barriers(self.x.p, &uniform, &self.split_barriers);
        self.split_barriers.extend(more);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const WAITCNT: u32 = 0xBF8C_3F70;
    /// `v_lshlrev_b32 v3, 2, v0`: the lane's own place.
    const OWN: u32 = 0x3406_0082;
    /// `v_sub_nc_u32 v1, 63, v0; v_lshlrev_b32 v1, 2, v1`: the place of lane `63 - i`.
    const OTHER: [u32; 2] = [0x4C02_00BF, 0x3402_0282];
    const LOAD_V2_AT_V1: [u32; 2] = [0xDC30_8000, 0x0202_0001];
    const LOAD_V2_AT_V3: [u32; 2] = [0xDC30_8000, 0x0202_0003];
    const STORE_V2_AT_V3: [u32; 2] = [0xDC70_8000, 0x0002_0203];
    /// The same store through `s[4:5]`.
    const STORE_V2_AT_V3_S4: [u32; 2] = [0xDC70_8000, 0x0004_0203];

    fn at(words: &[u32]) -> Vec<(usize, usize)> {
        let code: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let mut at: Vec<_> = barriers(&p, &wave_blocks(&p, &st), &Set::default())
            .into_iter()
            .collect();
        at.sort_unstable();
        at
    }

    fn program(parts: &[&[u32]]) -> Vec<u32> {
        let mut w: Vec<u32> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        w.push(S_ENDPGM);
        w
    }

    #[test]
    fn a_store_after_another_lanes_load_meets_first() {
        // OWN, OTHER (2), load, store: the store is instruction 4 (the wait is no instruction here).
        let w = program(&[&[OWN], &OTHER, &LOAD_V2_AT_V1, &[WAITCNT], &STORE_V2_AT_V3]);
        assert_eq!(at(&w), [(0, 4)]);
    }

    #[test]
    fn a_load_after_another_lanes_store_meets_first() {
        let w = program(&[&[OWN], &OTHER, &STORE_V2_AT_V3, &LOAD_V2_AT_V1, &[WAITCNT]]);
        assert_eq!(at(&w), [(0, 4)]);
    }

    #[test]
    fn a_lanes_own_dword_loaded_and_stored_needs_none() {
        let w = program(&[&[OWN], &LOAD_V2_AT_V3, &[WAITCNT], &STORE_V2_AT_V3]);
        assert_eq!(at(&w), []);
    }

    #[test]
    fn another_address_register_is_another_memory() {
        let w = program(&[
            &[OWN],
            &OTHER,
            &LOAD_V2_AT_V1,
            &[WAITCNT],
            &STORE_V2_AT_V3_S4,
        ]);
        assert_eq!(at(&w), []);
    }

    #[test]
    fn stores_after_stores_and_loads_after_loads_need_none() {
        let w = program(&[&[OWN], &OTHER, &LOAD_V2_AT_V1, &LOAD_V2_AT_V3, &[WAITCNT]]);
        assert_eq!(at(&w), []);
        let w = program(&[&[OWN], &STORE_V2_AT_V3, &STORE_V2_AT_V3]);
        assert_eq!(at(&w), []);
    }

    #[test]
    fn one_barrier_serves_every_load_before_it() {
        // Two loads of other lanes, then two stores: one meeting, before the first store.
        let w = program(&[
            &[OWN],
            &OTHER,
            &LOAD_V2_AT_V1,
            &LOAD_V2_AT_V1,
            &[WAITCNT],
            &STORE_V2_AT_V3,
            &STORE_V2_AT_V3,
        ]);
        assert_eq!(at(&w), [(0, 5)]);
    }

    #[test]
    fn a_barrier_it_has_already_starts_again() {
        let w = program(&[&[OWN], &OTHER, &LOAD_V2_AT_V1, &[WAITCNT], &STORE_V2_AT_V3]);
        let code: Vec<_> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let have: Set<_> = [(0, 4)].into_iter().collect();
        assert!(barriers(&p, &wave_blocks(&p, &st), &have).is_empty());
    }

    #[test]
    fn a_table_summed_in_a_loop_meets_before_the_store_behind_it() {
        let w = [
            OWN,
            0xBE88_0380, // s_mov_b32 s8, 0
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xDC30_8000,
            0x0202_0005, // header: global_load_dword v2, v5, s[2:3]
            WAITCNT,
            0x4A08_0504, // v_add_nc_u32 v4, v4, v2
            0x4A0A_0A84, // v_add_nc_u32 v5, 4, v5
            0x8008_8108, // s_add_u32 s8, s8, 1
            0xBF0A_C008, // s_cmp_lt_u32 s8, 64
            0xBF85_FFF8, // s_cbranch_scc1 header
            0x7E04_0304, // v_mov_b32 v2, v4
            0xDC70_8000,
            0x0002_0203, // global_store_dword v3, v2, s[2:3]
            S_ENDPGM,
        ];
        let got = at(&w);
        assert_eq!(got.len(), 1, "{got:?}");
        // In the block behind the loop, before its store (its second instruction).
        assert_eq!(got[0].1, 1);
        assert_ne!(got[0].0, 0);
    }
}

//! Infer a cube-array sample from its address. Both the cube and 2D array
//! image dimensions may carry this form. A cube face alone is inconclusive.
//! The inference is bounded to local reaching definitions.
//! For #1140 we infer that face + 8 * layer represents a packed cube-array coordinate.
//! Its low three bits select a face. Ordinary arrays with six layers per cube stay 2D.
use super::{Fields, Inst, Lower, Operand, Reg, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Unknown,
    Face,
    Eight,
    Scaled,
    Packed,
}

impl Lower<'_> {
    pub(super) fn packed_cube(&self, value: Value) -> bool {
        self.cube_part(value, 8) == Part::Packed
    }

    fn cube_part(&self, value: Value, depth: u8) -> Part {
        use Part::*;
        if depth == 0 {
            return Unknown;
        }
        let Some(i) = self.def_inst(value) else {
            return Unknown;
        };
        let trace = |o: Operand| match o {
            Operand::Literal(v) if v == 8.0f32.to_bits() => Eight,
            Operand::Vector { reg, dwords: 1 } => self.cube_input(i, Reg::V(reg), depth),
            Operand::Scalar { code, dwords: 1 } => self.cube_input(i, Reg::S(code), depth),
            _ => Unknown,
        };
        if i.name() == "s_mov_b32"
            && let Fields::Sop { src, .. } = &i.fields
            && let [a] = src.as_slice()
        {
            return trace(*a);
        }
        let Fields::Valu(f) = &i.fields else {
            return Unknown;
        };
        if f.dpp.is_some() || f.sdwa.is_some() || f.clamp || f.omod != 0 {
            return Unknown;
        }
        // Signs and absolute values on the direction change which face we get,
        // but the result is still an unmodified integer face number.
        if i.name() == "v_cubeid_f32" {
            return Face;
        }
        if f.neg != 0 || f.abs != 0 {
            return Unknown;
        }
        let pair = |a, b| match (a, b) {
            (Scaled, Face) | (Face, Scaled) => Packed,
            _ => Unknown,
        };
        let product = |a, b| {
            if trace(a) == Eight || trace(b) == Eight {
                Scaled
            } else {
                Unknown
            }
        };
        match (i.name(), &f.src[..]) {
            ("v_mov_b32", [a]) => trace(*a),
            ("v_add_f32", [a, b]) => pair(trace(*a), trace(*b)),
            ("v_mul_f32" | "v_mul_legacy_f32", [a, b]) => product(*a, *b),
            ("v_mac_f32" | "v_fmac_f32", [a, b, ..]) => {
                pair(product(*a, *b), f.dst.map_or(Unknown, trace))
            }
            (
                "v_fma_f32" | "v_mad_f32" | "v_fmamk_f32" | "v_fmaak_f32" | "v_madmk_f32"
                | "v_madak_f32",
                [a, b, c],
            ) => pair(product(*a, *b), trace(*c)),
            _ => Unknown,
        }
    }

    fn cube_input(&self, inst: &Inst, reg: Reg, depth: u8) -> Part {
        inst.read(reg)
            .map_or(Part::Unknown, |v| self.cube_part(v, depth - 1))
    }
}

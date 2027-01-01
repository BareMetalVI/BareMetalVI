//! The vertices of the triangle a ray query hit (`Field::TriangleVertex`). The host's structure does
//! not give them back, so they are read where its build read them: in the title's own index and vertex
//! buffers, which the host names per geometry (`emit::queries::Place`), decoded as
//! `baremetal-metal`'s `structures_kernels.rs` does (its formats are from WinMac, sahib453/WinMac,
//! GPL-3.0-or-later).

use super::Lower;
use crate::emit::bitcode::{Attr, Bin, Cast, V, pred};
use crate::emit::queries::{
    NO_PLACE, PLACE_PACKED, PLACE_QUANTISED, PLACE_SWAPPED, PLACE_TRANSFORM, PLACES_AT, SLOT_PLACES,
};

impl Lower<'_> {
    /// `a op k`.
    fn with(&mut self, op: Bin, a: V, k: u32) -> V {
        let k = self.s.m.i32(k);
        self.s.m.bin(self.cur, op, a, k)
    }

    /// `n` dwords of title memory, `at` bytes past `base` (its low and high dword).
    fn title_dwords(&mut self, base: [V; 2], at: V, n: u32) -> Vec<V> {
        let (lo, hi) = self.add64(base[0], base[1], at, false);
        let tail = self.memory_tail(lo, hi, 4 * n, false);
        let (h, off) = self.memory(lo, hi, 4 * n, false, None);
        self.wide_dwords(h, off, n, tail)
    }

    /// The vertex that a load from byte `slot` of the hit triangle's node reads, for a hit of
    /// structure `k` in `[instance, geometry, triangle]`. A lane without a hit may come here with
    /// any numbers and reads zeros or some title memory, never past the host's buffer.
    ///
    /// The title may write the buffers again after the build, as it does not know that a walk reads
    /// them: then a corner is a frame off.
    ///
    /// shortcut: every corner finds its triangle anew, about 20 loads; keep the triangle's indices
    /// between a hit's three loads if a program with many hits a frame comes to read them.
    pub(super) fn hit_vertex(
        &mut self,
        slot: V,
        k: u8,
        [instance, geometry, triangle]: [V; 3],
    ) -> Vec<V> {
        let int = |l: &mut Self, x: u32| l.s.m.i32(x);
        let add = |l: &mut Self, a: V, b: V| l.s.m.bin(l.cur, Bin::Add, a, b);
        let is = |l: &mut Self, a: V, k: u32| {
            let k = l.s.m.i32(k);
            l.s.m.cmp(l.cur, pred::EQ, a, k)
        };
        let zero = int(self, 0);

        // The three slots of a node pointer of kind 1, in the order `TRIANGLE_ORDER` gives them.
        let (one, two) = (int(self, 1), int(self, 2));
        let (second, third) = (is(self, slot, 36), is(self, slot, 24));
        let corner = self.s.m.select(self.cur, third, two, zero);
        let corner = self.s.m.select(self.cur, second, one, corner);

        let side = self.s.root_srv_handle(SLOT_PLACES + k);
        let at = int(self, PLACES_AT);
        let head = self.wide_dwords(side, at, 3, None);
        let (instances, places, bytes) = (head[0], head[1], head[2]);
        let within = |l: &mut Self, x: V, most: V, at: V| {
            let inside = l.s.m.cmp(l.cur, pred::IULT, x, most);
            let none = l.s.m.i32(NO_PLACE);
            l.s.m.select(l.cur, inside, at, none)
        };
        let at = self.with(Bin::Shl, instance, 2);
        let at = add(self, at, places);
        let at = add(self, at, bytes);
        let at = within(self, instance, instances, at);
        let first = self.raw_dword(side, at);
        let at = self.with(Bin::Shl, geometry, 4);
        let from = add(self, first, at);
        let at = add(self, places, from);
        let at = within(self, from, bytes, at);
        let place = self.wide_dwords(side, at, 4, None);
        let base = |l: &mut Self, k: usize| [place[k], l.with(Bin::And, place[k + 1], 0xFFFF)];
        let (ib, vb) = (base(self, 0), base(self, 2));
        let stride = self.with(Bin::LShr, place[3], 16);
        let flag = |l: &mut Self, bit: u64| {
            let x = l.with(Bin::And, place[1], (bit >> 32) as u32);
            let zero = l.s.m.i32(0);
            l.s.m.cmp(l.cur, pred::NE, x, zero)
        };

        // Where the corner's 16-bit index is in packed indices: a header, the block records, a dword a
        // triangle (its block and three places in it), the indices.
        let swapped = flag(self, PLACE_SWAPPED);
        let other = self.s.m.bin(self.cur, Bin::Sub, two, corner);
        let corner = self.s.m.select(self.cur, swapped, other, corner);
        let head = self.title_dwords(ib, zero, 2);
        let at = self.with(Bin::And, head[0], 0x1_FFFF);
        let at = self.with(Bin::Shl, at, 4);
        let triangles = self.with(Bin::Add, at, 12);
        let at = self.with(Bin::Shl, triangle, 2);
        let at = add(self, triangles, at);
        let packed = self.title_dwords(ib, at, 1)[0];
        let shift = self.with(Bin::Mul, corner, 7);
        let local = self.s.m.bin(self.cur, Bin::LShr, packed, shift);
        let local = self.with(Bin::And, local, 0x7F);
        let at = self.with(Bin::LShr, packed, 21);
        let at = self.with(Bin::Shl, at, 4);
        let at = self.with(Bin::Add, at, 12);
        let block = self.title_dwords(ib, at, 2);
        let high = self.with(Bin::Shl, block[0], 2);
        let high = self.with(Bin::And, high, 0x1_0000);
        let low = self.with(Bin::And, block[1], 0xFFFF);
        let start = self.s.m.bin(self.cur, Bin::Or, high, low);
        let index = add(self, start, local);
        let at = self.with(Bin::Shl, index, 1);
        let words = self.with(Bin::Shl, head[1], 2);
        let indices = add(self, triangles, words);
        let packed_at = add(self, indices, at);
        // And in plain ones.
        let at = self.with(Bin::Mul, triangle, 3);
        let at = add(self, at, corner);
        let plain_at = self.with(Bin::Shl, at, 1);
        let is_packed = flag(self, PLACE_PACKED);
        let at = self.s.m.select(self.cur, is_packed, packed_at, plain_at);
        let (lo, hi) = self.add64(ib[0], ib[1], at, false);
        let even = self.with(Bin::And, lo, !3);
        let word = self.title_dwords([even, hi], zero, 1)[0];
        let shift = self.with(Bin::And, lo, 2);
        let shift = self.with(Bin::Shl, shift, 3);
        let index = self.s.m.bin(self.cur, Bin::LShr, word, shift);
        let index = self.with(Bin::And, index, 0xFFFF);

        let quantised = flag(self, PLACE_QUANTISED);
        let header = int(self, 32);
        let header = self.s.m.select(self.cur, quantised, header, zero);
        let at = self.s.m.bin(self.cur, Bin::Mul, index, stride);
        let at = add(self, at, header);
        let raw = self.title_dwords(vb, at, 3);
        // 24, 24 and 16 bits, scaled and moved by the header, whose mode orders the axes.
        let guarded = self.begin_guarded(Some(quantised));
        let head = self.title_dwords(vb, zero, 7);
        let x = self.with(Bin::LShr, raw[0], 8);
        let y = self.with(Bin::And, raw[1], 0xFFFF);
        let y = self.with(Bin::Shl, y, 8);
        let low = self.with(Bin::And, raw[0], 0xFF);
        let y = self.s.m.bin(self.cur, Bin::Or, y, low);
        let z = self.with(Bin::LShr, raw[1], 16);
        let mut p = Vec::with_capacity(3);
        for (k, q) in [x, y, z].into_iter().enumerate() {
            let q = self.s.m.cast(self.cur, Cast::UiToFp, q, self.s.t.f32);
            let (offset, scale) = (self.as_float(head[k]), self.as_float(head[k + 4]));
            let q = self.s.m.bin(self.cur, Bin::Mul, q, scale);
            let q = self.s.m.bin(self.cur, Bin::Add, q, offset);
            p.push(self.as_int(q));
        }
        let (zyx, yzx) = (is(self, head[3], 0), is(self, head[3], 1));
        let mut turned = Vec::with_capacity(3);
        for (k, [a, b]) in [[2, 1], [1, 2], [0, 0]].into_iter().enumerate() {
            let x = self.s.m.select(self.cur, yzx, p[b], p[k]);
            let x = self.s.m.select(self.cur, zyx, p[a], x);
            turned.push((x, raw[k]));
        }
        let point = self.end_guarded(guarded, &turned);

        // A geometry matrix acts on decoded positions, in object space. Do not include
        // the instance transform. Only read a matrix for a place that has one.
        let moved = flag(self, PLACE_TRANSFORM);
        let guard = self.begin_guarded(Some(moved));
        let starts = add(self, places, bytes);
        let size = self.with(Bin::Shl, instances, 2);
        let offsets = add(self, starts, size);
        // One dword per 16-byte place. `from` is the place's relative byte offset.
        let field = self.with(Bin::LShr, from, 2);
        let address = add(self, offsets, field);
        let matrix = self.raw_dword(side, address);
        let p = [0, 1, 2].map(|i| self.as_float(point[i]));
        let mut result = Vec::with_capacity(3);
        for (i, &unchanged) in point.iter().enumerate() {
            let row = self.with(Bin::Add, matrix, 16 * i as u32);
            // Every row contains four aligned floats inside the same side buffer.
            let undefined = self.s.m.undef(self.s.t.i32);
            let mask = self.s.m.i8(15);
            let alignment = self.s.m.i32(16);
            let values = self.s.op(
                self.cur,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[side, row, undefined, mask, alignment],
            );
            let [a, b, c, d] = [0, 1, 2, 3].map(|k| self.s.m.extract(self.cur, values, k));
            let x = self.s.m.bin(self.cur, Bin::Mul, a, p[0]);
            let xy = self.fmad(b, p[1], x);
            let xyz = self.fmad(c, p[2], xy);
            let moved = self.s.m.bin(self.cur, Bin::Add, xyz, d);
            result.push((self.as_int(moved), unchanged));
        }
        self.end_guarded(guard, &result)
    }
}

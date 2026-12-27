//! Work on the texels round a thread's own, done once a texel in a pass of its own (`BAREMETAL_SPLIT_TAPS`).
//!
//! A filter that enlarges a picture reads the texels round each output pixel and works out the same
//! costly function of each: at twice the width and height every texel is worked on about 36 times.
//! [`Module::split_taps`] finds such a program by its shape: a group that reads one texture at four to
//! sixteen places on every way through, and derives from each texel alone, and from values the whole
//! dispatch has alike, what costs many instructions. It makes one of two programs of it. [`Part::Work`]
//! works the function out once for each texel, those one step outside the picture included, and stores
//! what the program goes on with. [`Part::Read`] is the program with that read back. [`Part::Check`]
//! works everything out as before too, and counts in the store's first dword what differs.
//!
//! Exact: the same instructions run on the same texels, and a loose product that could be fused into a
//! later sum is made again behind the read instead of being stored. No new control flow in either.
use super::reuse::map_operands;
use super::*;

/// The fewest instructions a texel's function has for a pass of its own to pay.
const LEAST_WORK: usize = 60;
/// The most instructions a value is made again with from the stored ones instead of being stored too.
const MOST_REMADE: usize = 4;

/// Which of the two programs is made.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Part {
    Work,
    Read,
    Check,
}

/// The store's bytes before the first texel: what [`Part::Check`] counts.
pub const HEAD: u32 = 16;

/// What a value depends on.
#[derive(Clone, Copy, PartialEq)]
enum Needs {
    /// Nothing: every thread of the dispatch has it alike.
    All,
    /// The thread, but no texel of the taps.
    Lane,
    /// The texel at this place alone.
    Tap(usize),
    /// More than one texel, or a texel and the thread.
    Mixed,
}

impl Module {
    fn op_name(&self, f: u32) -> &str {
        let name = &self.funcs[f as usize].name;
        name.strip_prefix("dx.op.").unwrap_or(name)
    }

    /// Whether `op` gives the same for the same operands, in every thread of the dispatch.
    fn fixed_result(&self, op: &Op) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let name = self.op_name(*f);
                match self.funcs[*f as usize].attr {
                    Some(Attr::ReadNone) => ![
                        "wave",
                        "quad",
                        "deriv",
                        "threadId",
                        "flattenedThreadId",
                        "groupId",
                    ]
                    .iter()
                    .any(|p| name.starts_with(p)),
                    Some(Attr::ReadOnly) => {
                        name.starts_with("cbufferLoad")
                            || args.get(1).is_some_and(|&h| self.read_only(h))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `i` only reads another lane's value: the wave's lanes stay together in the first block.
    fn reads_lanes(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(f, _) if self.op_name(*f).starts_with("waveReadLane"))
    }

    /// The texture and place of a two-dimensional read of the first mip.
    fn texel_read(&self, i: u32) -> Option<(V, [V; 2])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let plain = |v: &V| matches!(v, V::Const(c) if self.consts[*c as usize].1 == Const::Undef);
        (self.op_name(*f).starts_with("textureLoad")
            && self.read_only(args[1])
            && args[5..].iter().all(plain)
            && self.int_value(args[2]) == Some(0))
        .then(|| (args[1], [args[3], args[4]]))
    }

    /// What each instruction depends on, with the texels at `places` as taps.
    fn origins(&self, places: &[[V; 2]]) -> Vec<Needs> {
        let mut from = vec![Needs::Mixed; self.insts.len()];
        for &i in &self.blocks[0].body {
            let op = &self.insts[i as usize].op;
            let mut kind = if self.fixed_result(op) {
                Needs::All
            } else {
                Needs::Lane
            };
            for_each_operand(op, |v| {
                let V::Inst(j) = v else { return };
                kind = match (kind, from[j as usize]) {
                    (a, b) if a == b => a,
                    (Needs::All, b) => b,
                    (a, Needs::All) => a,
                    _ => Needs::Mixed,
                };
            });
            if kind == Needs::Lane
                && let Some((texture, at)) = self.texel_read(i)
                && let Some(k) = places.iter().position(|p| *p == at)
            {
                // The texture itself is the same for the whole dispatch.
                kind = match texture {
                    V::Inst(t) if from[t as usize] != Needs::All => Needs::Mixed,
                    _ => Needs::Tap(k),
                };
            }
            from[i as usize] = kind;
        }
        from
    }

    /// Makes `part` of a compute program that reads and works on texels as told above, with the texels'
    /// values in the raw buffer `store`. The dwords a texel takes, and the heap handles' textures read:
    /// `None` leaves the program as it was.
    pub(crate) fn split_taps(&mut self, part: Part, store: V) -> Option<(u32, Vec<V>)> {
        let live = self.live();
        let first = self.origins(&[]);
        let mut by_texture: Vec<(V, Vec<[V; 2]>)> = Vec::new();
        for &i in self.blocks[0]
            .body
            .iter()
            .filter(|&&i| live[i as usize] && first[i as usize] == Needs::Lane)
        {
            let Some((texture, at)) = self.texel_read(i) else {
                continue;
            };
            let n = by_texture
                .iter()
                .position(|t| t.0 == texture)
                .unwrap_or(by_texture.len());
            if n == by_texture.len() {
                by_texture.push((texture, Vec::new()));
            }
            if !by_texture[n].1.contains(&at) {
                by_texture[n].1.push(at);
            }
        }
        let places = by_texture
            .into_iter()
            .map(|t| t.1)
            .max_by_key(Vec::len)
            .filter(|p| (4..=16).contains(&p.len()))?;
        let from = self.origins(&places);
        let tap = |i: u32| match from.get(i as usize) {
            Some(Needs::Tap(k)) => Some(*k),
            _ => None,
        };
        let body = self.blocks[0].body.clone();
        let work: Vec<u32> = body
            .iter()
            .copied()
            .filter(|&i| live[i as usize] && tap(i).is_some())
            .collect();
        if !self.blocks[0].phis.is_empty() || work.len() < LEAST_WORK * places.len() {
            return None;
        }

        // The first part of what is no tap's moves up over the taps' work: it may do nothing but read.
        let mut late = vec![false; self.insts.len()];
        let mut reached = false;
        for &i in body.iter().filter(|&&i| live[i as usize]) {
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(j) = v
                    && (late[j as usize] || tap(j).is_some())
                {
                    late[i as usize] = true;
                }
            });
            if tap(i).is_some() {
                (reached, late[i as usize]) = (true, false);
            }
            if reached && self.rooted(i) && (late[i as usize] || !self.reads_lanes(i)) {
                return None;
            }
        }
        let (before, behind): (Vec<u32>, Vec<u32>) = body
            .iter()
            .copied()
            .filter(|&i| live[i as usize] && tap(i).is_none())
            .partition(|&i| !late[i as usize]);
        if places
            .iter()
            .flatten()
            .any(|v| matches!(v, V::Inst(i) if late[*i as usize]))
        {
            return None;
        }

        // The same work on another texel has the same name.
        let mut names: HashMap<String, u32> = HashMap::new();
        let mut same: Vec<u32> = (0..self.insts.len() as u32).collect();
        for &i in body.iter().filter(|&&i| {
            live[i as usize] && matches!(from[i as usize], Needs::All | Needs::Tap(_))
        }) {
            let mut op = self.insts[i as usize].op.clone();
            map_operands(&mut op, |v| {
                if let V::Inst(j) = v {
                    V::Inst(same[j as usize])
                } else {
                    v
                }
            });
            if tap(i).is_some()
                && self.texel_read(i).is_some()
                && let Op::Call(_, args) = &mut op
            {
                args.truncate(3);
            }
            same[i as usize] = *names
                .entry(format!(
                    "{} {} {op:?}",
                    self.insts[i as usize].ty.0,
                    self.loose.contains(&i)
                ))
                .or_insert(i);
        }

        // The values the rest of the program takes from the taps' work.
        let mut taken: Vec<u32> = Vec::new();
        {
            let mut take = |v: V| {
                if let V::Inst(j) = v
                    && tap(j).is_some()
                    && !taken.contains(&j)
                {
                    taken.push(j)
                }
            };
            behind
                .iter()
                .for_each(|&i| for_each_operand(&self.insts[i as usize].op, &mut take));
            for b in &self.blocks[1..] {
                b.phis
                    .iter()
                    .chain(&b.body)
                    .filter(|&&i| live[i as usize])
                    .for_each(|&i| for_each_operand(&self.insts[i as usize].op, &mut take));
            }
            for b in &self.blocks {
                if let Some(Term::CondBr(c, ..)) = b.term {
                    take(c);
                }
            }
        }
        // A loose product or quotient may be fused into a sum behind the read: its factors are stored.
        let fused = |i: u32| {
            self.loose.contains(&i)
                && matches!(
                    self.insts[i as usize].op,
                    Op::Bin(Bin::Mul | Bin::UDiv | Bin::SDiv, ..)
                )
        };
        let mut stored: Vec<u32> = Vec::new();
        let mut ends: Vec<u32> = taken.iter().map(|&i| same[i as usize]).collect();
        while let Some(i) = ends.pop() {
            if !fused(i) {
                if !stored.contains(&i) {
                    stored.push(i);
                }
                continue;
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(j) = v
                    && tap(j).is_some()
                {
                    ends.push(same[j as usize])
                }
            });
        }
        stored.sort_unstable();
        // One a few instructions make of others is worked out again instead.
        for n in (0..stored.len()).rev() {
            let one = stored.remove(n);
            let mut steps = 0;
            let mut ends = vec![one];
            while let Some(i) = ends.pop() {
                steps += if self.texel_read(i).is_some() {
                    MOST_REMADE + 1
                } else {
                    1
                };
                if steps > MOST_REMADE {
                    break;
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v
                        && tap(j).is_some()
                        && !stored.contains(&same[j as usize])
                    {
                        ends.push(same[j as usize]);
                    }
                });
            }
            if steps > MOST_REMADE {
                stored.insert(n, one);
            }
        }
        let known = |t: Ty| {
            matches!(
                self.types[t.0 as usize],
                TypeDef::Int(1 | 16 | 32) | TypeDef::Float | TypeDef::Half
            )
        };
        if stored.is_empty() || !stored.iter().all(|&i| known(self.insts[i as usize].ty)) {
            return None;
        }
        let mut textures: Vec<V> = Vec::new();
        for (t, _) in work.iter().filter_map(|&i| self.texel_read(i)) {
            if !textures.contains(&t) {
                textures.push(t);
            }
        }

        let words = stored.len() as u32;
        // The store's handle stands behind all of the first block.
        let mut handle = Vec::new();
        let mut ends = vec![store];
        while let Some(V::Inst(i)) = ends.pop() {
            handle.insert(0, i);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if matches!(v, V::Inst(_)) {
                    ends.push(v)
                }
            });
        }
        self.blocks[0].body = match part {
            Part::Read | Part::Check => before,
            Part::Work => before
                .into_iter()
                .filter(|&i| from[i as usize] == Needs::All)
                .collect(),
        };
        self.blocks[0].body.extend(handle);
        let (int, one) = (self.int(32), self.i32(1));
        // The textures' size with a texel more on each side, and the width as whole groups.
        let dims = self.named_struct("dx.types.Dimensions", vec![int; 4]);
        let ty = self.type_of(store);
        let ty = self.func_ty(dims, vec![int, ty, int]);
        let get = self.function("dx.op.getDimensions", ty, Some(Attr::ReadOnly), false);
        let (code, zero) = (self.i32(72), self.i32(0));
        let mut size = [None; 2];
        for &t in &textures {
            let d = self.call(0, get, vec![code, t, zero]);
            for (axis, size) in size.iter_mut().enumerate() {
                let x = self.extract(0, d, axis as u32);
                *size = Some(match *size {
                    Some(y) => {
                        let more = self.cmp(0, pred::IUGT, x, y);
                        self.select(0, more, x, y)
                    }
                    None => x,
                });
            }
        }
        let last = size.map(|x| self.bin(0, Bin::Add, x.expect("there are textures"), one));
        let (eight, whole, head) = (self.i32(8), self.i32(!7), self.i32(HEAD));
        let wide = self.bin(0, Bin::Add, last[0], eight);
        let wide = self.bin(0, Bin::And, wide, whole);
        let stride = self.i32(4 * words);
        let (undef, align) = (self.undef(int), self.i32(4));
        let at = |m: &mut Self, x: V, y: V| {
            let row = m.bin(0, Bin::Mul, y, wide);
            let cell = m.bin(0, Bin::Add, row, x);
            let at = m.bin(0, Bin::Mul, cell, stride);
            m.bin(0, Bin::Add, at, head)
        };

        if part == Part::Work {
            let ty = self.func_ty(int, vec![int, int]);
            let id = self.function("dx.op.threadId.i32", ty, Some(Attr::ReadNone), false);
            let code = self.i32(93);
            let own = [zero, one].map(|axis| self.call(0, id, vec![code, axis]));
            let minus = self.i32(!0);
            let place = own.map(|t| self.bin(0, Bin::Add, t, minus));
            let mut copies: HashMap<u32, V> = HashMap::new();
            for &i in work.iter().filter(|&&i| same[i as usize] == i) {
                let mut op = self.insts[i as usize].op.clone();
                if self.texel_read(i).is_some() {
                    if let Op::Call(_, args) = &mut op {
                        args[3..5].copy_from_slice(&place);
                    }
                } else {
                    map_operands(&mut op, |v| match v {
                        V::Inst(j) if tap(j).is_some() => copies[&same[j as usize]],
                        _ => v,
                    });
                }
                let copy = self.copy(i, op);
                copies.insert(i, copy);
            }
            let base = at(self, own[0], own[1]);
            let (void, byte) = (self.void(), self.int(8));
            let ty = self.type_of(store);
            let ty = self.func_ty(void, vec![int, ty, int, int, int, int, int, int, byte, int]);
            let put = self.function("dx.op.rawBufferStore.i32", ty, Some(Attr::NoUnwind), false);
            let code = self.i32(140);
            for (n, four) in stored.chunks(4).enumerate() {
                let mut values = [undef; 4];
                for (value, i) in values.iter_mut().zip(four) {
                    *value = self.as_word(copies[i]);
                }
                let (offset, mask) = (self.i32(16 * n as u32), self.i8((1 << four.len()) - 1));
                let offset = self.bin(0, Bin::Add, base, offset);
                self.call(
                    0,
                    put,
                    vec![
                        code, store, offset, undef, values[0], values[1], values[2], values[3],
                        mask, align,
                    ],
                );
            }
            self.blocks.truncate(1);
            self.blocks[0].term = Some(Term::Ret);
            return Some((words, textures));
        }

        // A place outside lies on the texel more there: every read outside gives the same.
        let byte = self.int(8);
        let ret = self.named_struct("dx.types.ResRet.i32", vec![int; 5]);
        let ty = self.type_of(store);
        let ty = self.func_ty(ret, vec![int, ty, int, int, byte, int]);
        let get = self.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
        let code = self.i32(139);
        let mut given: HashMap<(usize, u32), V> = HashMap::new();
        for (k, place) in places.iter().enumerate() {
            let mut inside = [zero; 2];
            for axis in 0..2 {
                let x = self.bin(0, Bin::Add, place[axis], one);
                let out = self.cmp(0, pred::IUGT, x, last[axis]);
                inside[axis] = self.select(0, out, last[axis], x);
            }
            let base = at(self, inside[0], inside[1]);
            for (n, four) in stored.chunks(4).enumerate() {
                let (offset, mask) = (self.i32(16 * n as u32), self.i8((1 << four.len()) - 1));
                let offset = self.bin(0, Bin::Add, base, offset);
                let r = self.call(0, get, vec![code, store, offset, undef, mask, align]);
                for (c, &i) in four.iter().enumerate() {
                    let word = self.extract(0, r, c as u32);
                    let value = self.word_as(word, self.insts[i as usize].ty);
                    given.insert((k, i), value);
                }
            }
        }
        let mut replaced: HashMap<V, V> = HashMap::new();
        for &i in &taken {
            let Needs::Tap(k) = from[i as usize] else {
                unreachable!("only a tap's values are taken")
            };
            // First what it is made of, down to the stored values.
            let mut wanted = vec![same[i as usize]];
            while let Some(&w) = wanted.last() {
                if given.contains_key(&(k, w)) {
                    wanted.pop();
                    continue;
                }
                let mut op = self.insts[w as usize].op.clone();
                let depth = wanted.len();
                for_each_operand(&op, |v| {
                    if let V::Inst(j) = v
                        && tap(j).is_some()
                        && !given.contains_key(&(k, same[j as usize]))
                    {
                        wanted.push(same[j as usize]);
                    }
                });
                if wanted.len() > depth {
                    continue;
                }
                map_operands(&mut op, |v| match v {
                    V::Inst(j) if tap(j).is_some() => given[&(k, same[j as usize])],
                    _ => v,
                });
                let value = self.copy(w, op);
                given.insert((k, w), value);
            }
            replaced.insert(V::Inst(i), given[&(k, same[i as usize])]);
        }
        self.blocks[0].body.extend(behind);
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].phis.len() + self.blocks[b].body.len() {
                let block = &self.blocks[b];
                let i = *block
                    .phis
                    .get(n)
                    .unwrap_or_else(|| &block.body[n - block.phis.len()]);
                map_operands(&mut self.insts[i as usize].op, |v| {
                    *replaced.get(&v).unwrap_or(&v)
                });
            }
            if let Some(Term::CondBr(c, ..)) = &mut self.blocks[b].term {
                *c = *replaced.get(c).unwrap_or(c);
            }
        }
        // Behind the replacing, or it would compare what was read with itself.
        if part == Part::Check {
            self.blocks[0].body.extend(&work);
            let mut differs = self.bool(false);
            for &j in &work {
                let Some(&read) = tap(j).and_then(|k| given.get(&(k, same[j as usize]))) else {
                    continue;
                };
                let (own, read) = (self.as_word(V::Inst(j)), self.as_word(read));
                let other = self.cmp(0, pred::NE, own, read);
                differs = self.bin(0, Bin::Or, differs, other);
            }
            let ty = self.type_of(store);
            let ty = self.func_ty(int, vec![int, ty, int, int, int, int, int]);
            let add = self.function("dx.op.atomicBinOp.i32", ty, Some(Attr::NoUnwind), false);
            let (code, more) = (self.i32(78), self.cast(0, Cast::ZExt, differs, int));
            self.call(0, add, vec![code, store, zero, zero, undef, undef, more]);
        }
        Some((words, textures))
    }

    /// Instruction `like` with the operands of `op`, at the end of the first block.
    fn copy(&mut self, like: u32, op: Op) -> V {
        let ty = self.insts[like as usize].ty;
        let v = self.push(0, ty, op);
        if self.loose.contains(&like) {
            self.loosen(v);
        }
        v
    }

    /// The bits of `v` as a 32-bit integer.
    fn as_word(&mut self, v: V) -> V {
        let (int, short) = (self.int(32), self.int(16));
        match self.types[self.type_of(v).0 as usize] {
            TypeDef::Int(32) => v,
            TypeDef::Float => self.cast(0, Cast::Bitcast, v, int),
            TypeDef::Half => {
                let bits = self.cast(0, Cast::Bitcast, v, short);
                self.cast(0, Cast::ZExt, bits, int)
            }
            _ => self.cast(0, Cast::ZExt, v, int),
        }
    }

    /// The value of type `ty` that [`Self::as_word`] made `word` of.
    fn word_as(&mut self, word: V, ty: Ty) -> V {
        let short = self.int(16);
        match self.types[ty.0 as usize] {
            TypeDef::Int(32) => word,
            TypeDef::Float => self.cast(0, Cast::Bitcast, word, ty),
            TypeDef::Half => {
                let bits = self.cast(0, Cast::Trunc, word, short);
                self.cast(0, Cast::Bitcast, bits, ty)
            }
            _ => self.cast(0, Cast::Trunc, word, ty),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::shader::Shader;
    use super::*;

    /// A program that reads a texture at four places round its pixel, takes `steps` products of each
    /// texel and stores their sum; `stores_first`: and stores something between the texels.
    fn filter(steps: usize, stores_first: bool) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let (u, zero, one) = (s.m.undef(s.t.i32), s.m.i32(0), s.m.i32(1));
        let [texture, buffer] = [(0, (2, 0x409)), (1, (11 | 0x1000, 0))].map(|(k, props)| {
            let k = s.m.i32(k);
            s.heap_handle(0, k, false, false, props)
        });
        // The thread's number as the lowering makes it: the wave's first, and the lane.
        let id = s.op(
            0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s.t.i32,
            96,
            &[],
        );
        let first = s.op(
            0,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            s.t.i32,
            118,
            &[id],
        );
        let lane = s.op(0, "waveGetLaneIndex", Attr::ReadNone, s.t.i32, 111, &[]);
        let id = s.m.bin(0, Bin::Add, first, lane);
        let (seven, three, mask, align) = (s.m.i32(7), s.m.i32(3), s.m.i8(1), s.m.i32(4));
        let (x, y) = (
            s.m.bin(0, Bin::And, id, seven),
            s.m.bin(0, Bin::LShr, id, three),
        );
        let (x1, y1) = (s.m.bin(0, Bin::Add, x, one), s.m.bin(0, Bin::Add, y, one));
        let mut sum = s.m.f32(0);
        for (x, y) in [(x, y), (x1, y), (x, y1), (x1, y1)] {
            let r = s.op(
                0,
                "textureLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                66,
                &[texture, zero, x, y, u, u, u, u],
            );
            let texel = s.m.extract(0, r, 0);
            let mut v = texel;
            for _ in 0..steps {
                v = s.m.bin(0, Bin::Mul, v, texel);
            }
            sum = s.m.bin(0, Bin::Add, sum, v);
            if stores_first {
                s.op(
                    0,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[buffer, id, u, id, u, u, u, mask, align],
                );
            }
        }
        let bits = s.m.cast(0, Cast::Bitcast, sum, s.t.i32);
        // The store is in a block of its own: what it reads comes from the join.
        let end = s.m.new_block();
        s.m.terminate(0, Term::Br(end));
        s.op(
            end,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[buffer, id, u, bits, u, u, u, mask, align],
        );
        s.m.terminate(end, Term::Ret);
        s
    }

    #[test]
    fn four_costly_texels_are_worked_out_in_a_pass_of_their_own() {
        for (part, loads, reads) in [(Part::Work, 1, 0), (Part::Read, 0, 4), (Part::Check, 4, 4)] {
            let mut s = filter(80, false);
            let store = s.root_uav_handle(63);
            let (words, textures) = s.m.split_taps(part, store).expect("a filter");
            assert_eq!((words, textures.len()), (1, 1), "{part:?}");
            assert!(s.m.values_dominate_uses(), "{part:?}");
            assert_eq!(
                s.m.written_calls("dx.op.textureLoad.f32"),
                loads,
                "{part:?}"
            );
            assert_eq!(s.m.written_calls("dx.op.rawBufferStore.i32"), 1, "{part:?}");
            assert_eq!(
                s.m.written_calls("dx.op.rawBufferLoad.i32"),
                reads,
                "{part:?}"
            );
        }
    }

    /// A product that could be fused into the sum behind the read is made there again.
    #[test]
    fn the_factors_of_a_loose_product_are_stored() {
        let mut s = filter(80, false);
        for i in 0..s.m.insts.len() as u32 {
            if matches!(s.m.insts[i as usize].op, Op::Bin(Bin::Mul, ..)) {
                s.m.loosen(V::Inst(i));
            }
        }
        let store = s.root_uav_handle(63);
        // Down to the texel itself. The first texel's sum with 0 is of that texel alone and stored whole.
        assert!(s.m.split_taps(Part::Read, store).is_some());
        assert_eq!(s.m.written_bin_ops(s.t.f32, Bin::Mul), 3 * 80);
    }

    #[test]
    fn other_programs_stay_as_they_are() {
        for (why, steps, stores) in [
            ("little work", 20, false),
            ("a store between the texels", 80, true),
        ] {
            let mut s = filter(steps, stores);
            let store = s.root_uav_handle(63);
            let size = s.m.size();
            assert_eq!(s.m.split_taps(Part::Read, store), None, "{why}");
            assert_eq!(s.m.size(), size, "{why}");
        }
    }
}

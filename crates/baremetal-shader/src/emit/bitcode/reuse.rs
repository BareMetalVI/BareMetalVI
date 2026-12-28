//! One instruction for one value: an instruction without an effect whose operands are those of an
//! earlier one that every path to it has run gives that one's result, and so does a read of a
//! table no shader writes ([`Module::reuse`]). The lowering looks a title address up in the page
//! table again in each block that reads through it; the driver's compiler cannot merge those
//! loads, as a store may stand between them. Exact: only values defined on every path are taken.
//!
//! Ported from WinMac (sahib453/WinMac), `emit/bitcode/opt.rs` (its `REUSE` and `TABLES` passes).

use super::*;

/// What makes two instructions without an effect the same value.
#[derive(PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
}

pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

impl Module {
    /// Merges equal values over the dominator tree; `tables`: handles of the raw buffers no shader
    /// writes, whose loads merge too. The instructions no longer read are not written
    /// ([`Module::live`]). Returns how many reads of `tables` were merged.
    pub fn reuse(&mut self, tables: &[V]) -> usize {
        let children = self.dominator_tree();
        let mut replaced: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut known: HashMap<Key, V> = HashMap::new();
        let mut reads = 0;
        enum Step {
            Enter(usize),
            Leave(Vec<Key>),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys) => {
                    for k in &keys {
                        known.remove(k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                // What an operand stands for is final: its definition dominates this use.
                map_operands(&mut self.insts[i as usize].op, |v| substitute(&replaced, v));
                let Some(key) = self.key(i, tables) else { continue };
                if let Some(&v) = known.get(&key) {
                    replaced[i as usize] = Some(v);
                    reads += usize::from(matches!(&key, Key::Call(_, args) if args.get(1).is_some_and(|h| tables.contains(h))));
                } else {
                    // Keys are made twice, not cloned: one for the map, one to forget it by.
                    added.extend(self.key(i, tables));
                    known.insert(key, V::Inst(i));
                }
            }
            steps.push(Step::Leave(added));
            steps.extend(children[b].iter().map(|&c| Step::Enter(c)));
        }
        // Phis last: a loop's reads values defined after it.
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].phis.len() {
                let i = self.blocks[b].phis[n];
                map_operands(&mut self.insts[i as usize].op, |v| substitute(&replaced, v));
            }
            if let Some(Term::CondBr(c, ..)) = &mut self.blocks[b].term {
                *c = substitute(&replaced, *c);
            }
        }
        reads
    }

    fn key(&self, i: u32, tables: &[V]) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => Key::Bin(*op as u8, *a, *b),
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                let func = &self.funcs[*f as usize];
                let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                let pure = match func.attr {
                    // What wave, quad and derivative operations give depends on where they run.
                    Some(Attr::ReadNone) => !["wave", "quad", "deriv"].iter().any(|p| name.starts_with(p)),
                    Some(Attr::ReadOnly) => name.starts_with("rawBufferLoad") && args.get(1).is_some_and(|h| tables.contains(h)),
                    _ => false,
                };
                if !pure {
                    return None;
                }
                Key::Call(*f, args.clone())
            }
            _ => return None,
        })
    }

    /// Each reached block's children in the dominator tree (Cooper, Harvey and Kennedy).
    fn dominator_tree(&self) -> Vec<Vec<usize>> {
        let n = self.blocks.len();
        let (mut seen, mut order) = (vec![false; n], Vec::new());
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(self.blocks[b].term).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    order.push(b);
                    stack.pop();
                }
            }
        }
        order.reverse();
        let mut number = vec![usize::MAX; n];
        let mut preds = vec![Vec::new(); n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in preds[b].iter().filter(|&&p| idom[p] != usize::MAX) {
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let mut x = p;
                    while x != new {
                        while number[x] > number[new] {
                            x = idom[x];
                        }
                        while number[new] > number[x] {
                            new = idom[new];
                        }
                    }
                }
                changed |= idom[b] != new;
                idom[b] = new;
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        children
    }
}

/// What `v` stands for: a replacement is never replaced itself (it was entered as a new value).
fn substitute(replaced: &[Option<V>], v: V) -> V {
    match v {
        V::Inst(i) => replaced[i as usize].unwrap_or(v),
        _ => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table read merges with one in a block above it, across a store, and never with one in a
    /// block beside it; a read of a buffer the shader writes stays.
    #[test]
    fn table_reads_merge_only_where_an_earlier_one_always_ran() {
        let mut m = Module::default();
        let (i32t, handle) = (m.int(32), m.int(32));
        let load_ty = m.func_ty(i32t, vec![i32t, handle, i32t]);
        let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let void = m.void();
        let store_ty = m.func_ty(void, vec![i32t, handle, i32t]);
        let store = m.function("dx.op.rawBufferStore.f32", store_ty, Some(Attr::NoUnwind), false);
        let (op, table, buffer, at) = (m.i32(139), m.i32(1), m.i32(2), m.i32(64));
        let blocks: [usize; 4] = std::array::from_fn(|_| m.new_block());
        let yes = m.cmp(blocks[0], pred::EQ, at, table);
        let read = |m: &mut Module, b: usize, h: V| {
            let v = m.call(b, load, vec![op, h, at]);
            m.call(b, store, vec![op, buffer, v]);
        };
        // Both arms read the table, then the join does twice; the buffer is read twice.
        for (b, h) in [(1, table), (2, table), (3, table), (3, table), (3, buffer), (3, buffer)] {
            read(&mut m, blocks[b], h);
        }
        m.terminate(blocks[0], Term::CondBr(yes, blocks[1], blocks[2]));
        m.terminate(blocks[1], Term::Br(blocks[3]));
        m.terminate(blocks[2], Term::Br(blocks[3]));
        m.terminate(blocks[3], Term::Ret);
        assert_eq!(m.written_calls("dx.op.rawBufferLoad.f32"), 6);
        assert_eq!(m.reuse(&[table]), 1, "the join's second read");
        assert_eq!(m.written_calls("dx.op.rawBufferLoad.f32"), 5);
        assert!(m.values_dominate_uses());
        // A read above the arms serves all of them.
        let above = m.call(blocks[0], load, vec![op, table, at]);
        m.call(blocks[0], store, vec![op, buffer, above]);
        assert_eq!(m.reuse(&[table]), 3 + 1, "the arms' and the join's (the dead one again)");
        assert_eq!(m.written_calls("dx.op.rawBufferLoad.f32"), 3);
        assert!(m.values_dominate_uses());
    }
}

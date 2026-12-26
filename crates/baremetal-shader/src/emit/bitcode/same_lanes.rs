//! `BAREMETAL_SHADER_OPT` bit 67108864 (#745): a mesh program's `v_readfirstlane_b32` without its
//! hand-over, where every lane is proven to hold the value already.
//!
//! A wave64 mesh program runs as two host waves, so `Lower::mesh_first_lane` hands the first
//! lane's value over through group-shared memory, between two group barriers. That is wasted where
//! the lanes cannot differ. The rule:
//!
//! **A read needs no hand-over if every thread of the console wave computes its source from nothing
//! but constants, root constants, the group's index, earlier first-lane reads and read-only memory
//! at addresses made of the same, and no branch on anything else chose between two values on the
//! way.**
//!
//! [`Module::same_in_wave`] proves it on the finished module, the code that runs, so a lane's
//! guard, a read within one host wave and a condition made from either count as what they are:
//! values of one lane or half. An instruction is marked only when all it depends on is marked, never
//! on trust, so the header phi of a loop is not, nor is anything that differs from pass to pass.
//! What is marked is therefore one value for the whole run of the wave, whichever lanes are on. A
//! read whose source is not marked keeps its hand-over, and a program that writes memory keeps them
//! all: what it reads could change between two lanes, and the barriers may be what orders its LDS.
//!
//! That lanes alike need no exchange is from WinMac (sahib453/WinMac, GPL-3.0-or-later),
//! `crates/winmac-shader/src/emit/lower/halves.rs`; the proof here is another one.
use super::*;

/// A first-lane read handed over to the whole console wave (`Lower::mesh_first_lane`).
pub(super) struct WaveRead {
    block: usize,
    /// The hand-over's instructions, of which only `first` is read after them, and the check's.
    insts: Vec<u32>,
    /// What each thread holds, and what the hand-over gives all of them.
    own: V,
    first: V,
    /// With the check on: whether a thread counts (`Lower::check_first_lane`).
    check: Option<V>,
}

impl Module {
    /// The instructions of `block` from `start` on give every thread the first lane's `own`, as
    /// `first`. `check`: the check's condition and its atomic.
    pub(crate) fn wave_read(&mut self, block: usize, start: usize, own: V, first: V, check: Option<[V; 2]>) {
        let mut insts = self.blocks[block].body[start..].to_vec();
        if let Some([_, V::Inst(atomic)]) = check {
            insts.push(atomic);
        }
        self.wave_reads.push(WaveRead { block, insts, own, first, check: check.map(|c| c[0]) });
    }

    /// Reads each hand-over's source straight from the thread's own value where all lanes hold the
    /// same one, and drops the hand-over; with the check on, keeps them all and checks those. How
    /// many first-lane reads are such, and how many are not.
    pub(crate) fn drop_same_lane_reads(&mut self) -> [usize; 2] {
        if self.wave_reads.is_empty() {
            return [0; 2];
        }
        let same = self.same_in_wave();
        let reads = std::mem::take(&mut self.wave_reads);
        let writes = self.blocks.iter().flat_map(|b| &b.body).any(|i| {
            self.writes_memory(*i) && !reads.iter().any(|r| r.insts.contains(i))
        });
        let mut instead = HashMap::new();
        let mut counts = [0; 2];
        for r in &reads {
            let proven = !writes && self.known(r.own, &same);
            counts[usize::from(!proven)] += 1;
            match r.check {
                Some(count) if !proven => {
                    instead.insert(count, self.bool(false));
                }
                None if proven => {
                    self.blocks[r.block].body.retain(|i| !r.insts.contains(i));
                    instead.insert(r.first, r.own);
                }
                _ => {}
            }
        }
        // A source can be an earlier read's result.
        let resolve = |mut v: V| {
            while let Some(&x) = instead.get(&v) {
                v = x;
            }
            v
        };
        for inst in &mut self.insts {
            inst.op = synchronized::remap_op(inst.op.clone(), &resolve);
        }
        for block in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut block.term {
                *c = resolve(*c);
            }
        }
        counts
    }

    /// Whether body instruction `i` writes memory another thread can read.
    fn writes_memory(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => ["Store", "atomic"].iter().any(|w| self.funcs[*f as usize].name.contains(w)),
            _ => false,
        }
    }

    /// Whether operand `v` is marked in `same`. An undefined value may differ from lane to lane.
    fn known(&self, v: V, same: &[bool]) -> bool {
        match v {
            V::Inst(i) => same[i as usize],
            V::Const(c) => self.consts[c as usize].1 != Const::Undef,
            V::Global(_) | V::Func(_) => false,
        }
    }

    /// Per instruction, whether every thread of a console wave gets one and the same value from it
    /// each time it runs (the rule above, for a program that writes no memory).
    fn same_in_wave(&self) -> Vec<bool> {
        let plan = self.plan();
        let mut preds = vec![Vec::new(); self.blocks.len()];
        let mut index = vec![usize::MAX; self.blocks.len()];
        for (n, &b) in plan.layout.iter().enumerate() {
            index[b] = n;
            for &q in successors(self.term(b)).iter() {
                preds[plan.to(q)].push(b);
            }
        }
        let idom = crate::ir::idoms_of(|b| &preds[b], &plan.layout, &index);
        let mut same = vec![false; self.insts.len()];
        for &b in &plan.layout {
            // Whether each thread comes to `b` by the same edge: every branch since the last block
            // that all ways to `b` share is on a marked value.
            let one_way = !self.blocks[b].phis.is_empty() && {
                let mut seen = vec![false; self.blocks.len()];
                let mut work = preds[b].clone();
                let mut all = true;
                while let Some(q) = work.pop() {
                    if std::mem::replace(&mut seen[q], true) {
                        continue;
                    }
                    all &= !matches!(self.term(q), Some(Term::CondBr(c, ..)) if !self.known(c, &same));
                    if q != idom[b] {
                        work.extend(&preds[q]);
                    }
                }
                all
            };
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let known = |v: &V| self.known(*v, &same);
                let one = match &self.insts[i as usize].op {
                    Op::Phi(from) => {
                        let mut from = from.iter().filter(|x| plan.edge(self, x.1, b)).map(|x| x.0);
                        let first = from.next();
                        first.is_some_and(|x| known(&x) && from.all(|y| y == x || one_way && known(&y)))
                    }
                    Op::Bin(_, x, y) | Op::Cmp(_, x, y) => known(x) && known(y),
                    Op::Cast(_, x) | Op::Extract(x, _) => known(x),
                    Op::Select(c, x, y) => known(c) && known(x) && known(y),
                    Op::Call(f, args) => self.one_result(*f, args, known),
                    // Group-shared memory.
                    _ => false,
                };
                same[i as usize] = one || self.wave_reads.iter().any(|r| r.first == V::Inst(i));
            }
        }
        same
    }

    /// Whether a call of `f` gives every thread the same result: a function of its operands alone,
    /// or a read of memory no shader writes, with `known` operands.
    fn one_result(&self, f: u32, args: &[V], known: impl Fn(&V) -> bool) -> bool {
        let name = self.funcs[f as usize].name.trim_start_matches("dx.op.");
        match name.split('.').next().unwrap_or(name) {
            "groupId" | "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle"
            | "cbufferLoadLegacy" | "waveReadLaneFirst" => args.iter().all(known),
            // A load's undefined operands are the ones it does not use.
            "rawBufferLoad" | "bufferLoad" => {
                self.read_only(args[1]) && args.iter().all(|x| known(x) || matches!(x, V::Const(_)))
            }
            _ => false,
        }
    }

    /// Whether handle `h` is annotated as a view shaders only read (no UAV bit in its properties).
    pub(super) fn read_only(&self, h: V) -> bool {
        let V::Inst(i) = h else { return false };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return false };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(p)) = args.get(2) else { return false };
        let Const::Aggregate(fields) = &self.consts[p as usize].1 else { return false };
        matches!(self.consts[fields[0] as usize].1, Const::Int(x) if x & 0x1000 == 0)
    }
}

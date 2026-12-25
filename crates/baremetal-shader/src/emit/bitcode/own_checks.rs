//! Programs that check their buffer reads themselves (`BAREMETAL_SHADER_OPT` bits 8192 and 4096, #745).
//!
//! A compute program that writes a typed buffer goes through the converter with range checks: every read through
//! a raw or structured view of the heap first asks whether its first dword lies in the view, and reads
//! nothing where it does not. The writes have no part in that, the texture unit checks them either way.
//! [`Module::own_checks`] makes such a program right without the converter's checks:
//!
//! - A read at a fixed offset, of a view at a fixed place in one of the title's tables, has none. The
//!   program names the view and the bytes it needs ([`FixedReads`]); the host looks at every dispatch
//!   whether the view bound there has them, and else runs the program with the converter's checks.
//! - Every other read asks what the converter asks, and gives 0 where the answer is no.
//!
//! Root views and user data are never checked, nor are they here.
//!
//! A vertex or mesh program that reads the title's memory has the converter's checks too: a page nothing is
//! mapped at is an empty view. With bit 4096 every read of such a program asks, those at fixed offsets as
//! well, so the host has nothing to look at before a draw. One at a fixed offset near its view's start
//! keeps its address, as in the programs without checks, and only what it gives is chosen: the large
//! programs run out of registers over the choice of addresses.
use super::*;
use crate::emit::FixedReads;
use crate::structure::Set;

/// The zeros the host shows an empty view as (`NativeHost::null_view`): a fixed read stays within them.
const NULL_VIEW: u32 = 1 << 14;

/// A raw (kind 11) or structured (12) view of the heap: its kind, the bytes of an element, and the
/// table (root parameter) and entry it is taken from, where that is fixed.
#[derive(Clone, Copy)]
struct View {
    kind: u32,
    stride: u32,
    entry: Option<(u8, u32)>,
}

impl Module {
    /// The 32-bit integers worked out of constants alone, by instruction.
    fn fixed_words(&self) -> Vec<Option<u32>> {
        let mut fixed: Vec<Option<u32>> = Vec::with_capacity(self.insts.len());
        for inst in &self.insts {
            let word = match inst.op {
                Op::Bin(op, a, b) if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => {
                    let of = |v| match v {
                        V::Inst(j) => fixed.get(j as usize).copied().flatten(),
                        _ => self.int_value(v).map(|x| x as u32),
                    };
                    of(a).zip(of(b)).and_then(|(a, b)| match op {
                        Bin::Add => Some(a.wrapping_add(b)),
                        Bin::Mul => Some(a.wrapping_mul(b)),
                        Bin::And => Some(a & b),
                        Bin::Or => Some(a | b),
                        Bin::Shl => a.checked_shl(b),
                        Bin::LShr => a.checked_shr(b),
                        _ => None,
                    })
                }
                _ => None,
            };
            fixed.push(word);
        }
        fixed
    }

    /// The buffer views `written` makes, `None` for one of a root parameter. `None` where the converter
    /// checks nothing (a compute program that writes no typed buffer), or more than reads through raw and
    /// structured views.
    fn checked_views(
        &self,
        written: &[u32],
        entries: Option<&Map<V, (u8, u32)>>,
    ) -> Option<HashMap<V, Option<View>>> {
        let (mut views, mut typed_write) = (HashMap::new(), false);
        for &i in written {
            let Some(("annotateHandle", _, &[handle, V::Const(props)])) = self.dx_op(V::Inst(i))
            else {
                continue;
            };
            let Const::Aggregate(props) = &self.consts[props as usize].1 else {
                return None;
            };
            let [kind, stride] = [props[0], props[1]].map(|k| self.int_value(V::Const(k)));
            let (kind, stride) = (kind? as u32, stride? as u32);
            let heap = match self.dx_op(handle)? {
                ("createHandleFromHeap", _, args) => Some(args[0]),
                _ => None,
            };
            // The kinds as `annotateHandle` has them, 0x1000 for a view that is written.
            match (kind & 0xFF, kind & 0x1000 != 0) {
                (10, true) => typed_write = true,
                (1..=9, true) => {}
                (_, true) => return None,
                (13, _) if heap.is_some() => return None,
                (kind @ (11 | 12), _) => {
                    let view = heap.map(|index| {
                        // (`Shader::heap_handle` keeps the index in the heap.)
                        let entry = match self.inst_op(index) {
                            Some(&Op::Select(_, _, index)) => {
                                entries.and_then(|e| e.get(&index)).copied()
                            }
                            _ => None,
                        };
                        View {
                            kind,
                            stride,
                            entry,
                        }
                    });
                    views.insert(V::Inst(i), view);
                }
                _ => {}
            }
        }
        (typed_write || entries.is_none()).then_some(views)
    }

    /// The notes above: the fixed reads the host answers for. `entries` are the heap indices of what lies
    /// at a fixed place in a table, `None` for a program of a draw, which leaves the host no read to
    /// answer for. `None` for a program this has nothing to do in.
    pub(crate) fn own_checks(
        &mut self,
        entries: Option<&Map<V, (u8, u32)>>,
    ) -> Option<Vec<FixedReads>> {
        let plan = self.plan();
        let written: Vec<u32> = plan
            .layout
            .iter()
            .flat_map(|&b| &self.blocks[b].body)
            .copied()
            .filter(|&i| plan.live[i as usize])
            .collect();
        let views = self.checked_views(&written, entries)?;
        let fixed = self.fixed_words();
        let word = |v: V| match v {
            V::Inst(j) => fixed[j as usize],
            _ => self.int_value(v).map(|x| x as u32),
        };
        let mut need: std::collections::BTreeMap<(u8, u32), u32> =
            std::collections::BTreeMap::new();
        let mut checked: HashMap<u32, (V, View, bool)> = HashMap::new();
        for &i in &written {
            let Some((name, 139, args)) = self.dx_op(V::Inst(i)) else {
                continue;
            };
            let &[handle, at, element, mask, _] = args else {
                return None;
            };
            let Some(view) = *views.get(&handle)? else {
                continue;
            };
            if name != "rawBufferLoad.f32" || view.stride % 4 != 0 {
                return None;
            }
            let first = match view.kind {
                11 => word(at).map(|at| at / 4),
                _ => word(at)
                    .zip(word(element))
                    .map(|(at, e)| at.wrapping_mul(view.stride / 4).wrapping_add(e / 4)),
            };
            let dwords = (self.int_value(mask)? & 15).count_ones();
            let near = first.filter(|&x| x < NULL_VIEW / 4 && 4 * (x + dwords) <= NULL_VIEW);
            match (near, view.entry) {
                (Some(first), Some(entry)) => {
                    let need = need.entry(entry).or_default();
                    *need = (*need).max(4 * first + 4);
                }
                _ => {
                    checked.insert(i, (handle, view, near.is_some() && entries.is_none()));
                }
            }
        }
        if need.is_empty() && checked.is_empty() {
            return None;
        }
        self.check_reads(&plan.layout, &checked);
        Some(
            need.into_iter()
                .map(|((slot, entry), bytes)| FixedReads { slot, entry, bytes })
                .collect(),
        )
    }

    /// Lets each read of `checked` (with its view) read its view's first dword where its own lies past
    /// the end, unless it is told to keep its address, and give 0. `blocks`: those written, each after
    /// what leads to it.
    fn check_reads(&mut self, blocks: &[usize], checked: &HashMap<u32, (V, View, bool)>) {
        let viewed: Set<V> = checked.values().map(|x| x.0).collect();
        let (zero, two, i32t) = (self.i32(0), self.i32(2), self.int(32));
        // Each view's memory as a raw view, with how many dwords it has, and whether each read lies in it.
        let mut raw: HashMap<V, (V, V)> = HashMap::new();
        let mut inside: HashMap<V, V> = HashMap::new();
        for &b in blocks {
            for i in std::mem::take(&mut self.blocks[b].body) {
                let Inst { ty, op } = self.insts[i as usize].clone();
                match op {
                    Op::Call(load, mut args) if checked.contains_key(&i) => {
                        let (handle, view, near) = checked[&i];
                        let (memory, dwords) = raw[&handle];
                        let first = if view.kind == 11 {
                            self.bin(b, Bin::LShr, args[2], two)
                        } else {
                            let stride = self.i32(view.stride / 4);
                            let (row, element) = (
                                self.bin(b, Bin::Mul, args[2], stride),
                                self.bin(b, Bin::LShr, args[3], two),
                            );
                            self.bin(b, Bin::Add, row, element)
                        };
                        let lies = self.cmp(b, pred::IULT, first, dwords);
                        let at = if near {
                            first
                        } else {
                            self.select(b, lies, first, zero)
                        };
                        (args[1], args[2], args[3]) =
                            (memory, self.bin(b, Bin::Shl, at, two), self.undef(i32t));
                        self.insts[i as usize].op = Op::Call(load, args);
                        inside.insert(V::Inst(i), lies);
                    }
                    Op::Extract(read, 0..=3) if inside.contains_key(&read) => {
                        let (x, none) = (
                            self.push(b, ty, op),
                            if ty == i32t { zero } else { self.f32(0) },
                        );
                        self.insts[i as usize].op = Op::Select(inside[&read], x, none);
                    }
                    _ => {}
                }
                self.blocks[b].body.push(i);
                if viewed.contains(&V::Inst(i)) {
                    let Op::Call(annotate, mut args) = self.insts[i as usize].op.clone() else {
                        unreachable!()
                    };
                    let (props, eleven) = (self.type_of(args[2]), self.i32(11));
                    args[2] = self.aggregate(props, &[eleven, zero]);
                    let memory = self.call(b, V::Func(annotate), args);
                    let dims = self.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let get = self.func_ty(dims, vec![i32t, ty, i32t]);
                    self.ptr(get);
                    let get =
                        self.function("dx.op.getDimensions", get, Some(Attr::ReadOnly), false);
                    let code = self.i32(72);
                    let size = self.call(b, get, vec![code, memory, zero]);
                    let bytes = self.extract(b, size, 0);
                    raw.insert(V::Inst(i), (memory, self.bin(b, Bin::LShr, bytes, two)));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    const THREADS: usize = 64;
    /// The root parameter of the one table, whose first entry is the heap's third.
    const SLOT: u8 = 5;
    const FIRST: u32 = 2;

    /// A program whose lanes add up what they read of four views, and write that through a view of
    /// kind `output`. Entry 0 is raw and entry 1 has elements of 12 bytes, both read at fixed offsets; 2
    /// and 3 are the same again, read at the lane's own.
    fn program(output: u32) -> Shader {
        let mut s = Shader::new(false);
        let (b, i32t, void) = (s.entry, s.t.i32, s.t.void);
        let [zero, two, four, five] = [0, 2, 4, 5].map(|k| s.m.i32(k));
        let undef = s.m.undef(i32t);
        let lane = s.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let view = |s: &mut Shader, entry: u32, props| {
            let (table, k) = (s.m.i32(32 * FIRST), s.m.i32(32 * entry));
            let at = s.m.bin(b, Bin::Add, table, k);
            let index = s.m.bin(b, Bin::LShr, at, five);
            s.table_views.insert(index, (SLOT, entry));
            s.heap_handle(b, index, false, false, props)
        };
        let mut sum = zero;
        for (entry, kind, stride) in [(0, 11, 0), (1, 12, 12), (2, 11, 0), (3, 12, 12)] {
            let h = view(&mut s, entry, (kind, stride));
            for dwords in 1..=4u32 {
                let (k, row) = (s.m.i32(8 * dwords), s.m.i32(dwords));
                let (at, element) = match (entry, kind) {
                    (0, _) => (s.m.bin(b, Bin::Add, k, four), undef),
                    (1, _) => (row, four),
                    (_, 11) => {
                        let at = s.m.bin(b, Bin::Shl, lane, two);
                        (s.m.bin(b, Bin::Add, at, k), undef)
                    }
                    _ => (s.m.bin(b, Bin::Add, lane, row), four),
                };
                let mask = s.m.i8((1 << dwords) - 1);
                let ret = s.t.res_ret;
                let read = s.op(
                    b,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    ret,
                    139,
                    &[h, at, element, mask, four],
                );
                for k in 0..dwords {
                    let x = s.m.extract(b, read, k);
                    let x = s.m.cast(b, Cast::Bitcast, x, i32t);
                    sum = s.m.bin(b, Bin::Add, sum, x);
                }
            }
        }
        let h = view(&mut s, 4, (output | 0x1000, 0));
        let (at, mask) = (s.m.bin(b, Bin::Shl, lane, two), s.m.i8(1));
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[h, at, undef, sum, undef, undef, undef, mask, four],
        );
        s.m.terminate(b, Term::Ret);
        s
    }

    /// The words of the converter's checks without them, whatever the lengths of the views read at the
    /// lanes' offsets, where the others are as long as the program asks or show the host's zeros.
    #[test]
    fn unchecked_reads_give_what_checked_ones_give() {
        let mut s = program(10);
        let mut today = s.m.test_program();
        let need = s.m.own_checks(Some(&s.table_views)).unwrap();
        // Dword 9 of the raw view and dword 4 * 3 + 1 of the structured one are the last read first.
        let want = [(0, 40), (1, 56)].map(|(entry, bytes)| FixedReads {
            slot: SLOT,
            entry,
            bytes,
        });
        assert_eq!(need, want);
        let mut own = s.m.test_program();
        let input: Vec<u32> = (0..1000u32)
            .map(|x| x.wrapping_mul(0x9E37_79B9) | 1)
            .collect();
        let (mut differ, zeros) = (0, 5000);
        for bytes in (0..=80).step_by(4).chain([252, 256, 260, 780, 784, 1000]) {
            for [raw, structured] in [[(40, 40), (90, 56)], [(41, 43), (95, 800)], [(zeros, 0); 2]]
            {
                let views = vec![
                    (700, 4),
                    (710, 4),
                    raw,
                    structured,
                    (150, bytes),
                    (460, bytes),
                ];
                (today.views, today.checked, own.views) = (views.clone(), true, views);
                let [want, got] = [&today, &own].map(|p| p.run(THREADS, &input, false).output);
                assert_eq!(want, got, "{bytes} bytes");
                today.checked = false;
                differ += usize::from(today.run(THREADS, &input, false).output != want);
            }
        }
        assert!(differ > 60, "the checks count here: {differ}");
    }

    /// The converter's checks stay where they are for more than such reads, and there are none in a
    /// program that writes no buffer.
    #[test]
    fn a_program_is_left_alone_where_the_checks_are_not_for_its_reads() {
        for output in [11, 12, 2] {
            let mut s = program(output);
            let size = s.m.size();
            assert_eq!(s.m.own_checks(Some(&s.table_views)), None, "kind {output}");
            assert_eq!(s.m.size(), size);
        }
    }

    /// A program of a draw checks all of its reads, so any of the views may be empty or end inside a
    /// read, and a page of title memory may be missing. No read starts outside its view but those at
    /// fixed offsets near its start.
    #[test]
    fn a_program_of_a_draw_checks_every_read() {
        let mut s = program(2);
        // Beside the reads above, four dwords at a title address as the lowering reads them: in the view
        // of the address's page, at its low half less the page's start. The lanes from 32 on ask for a
        // page nothing is mapped at: the null view, from 0 on.
        let (b, i32t, void, ret) = (s.entry, s.t.i32, s.t.void, s.t.res_ret);
        let [page, null, low, start, zero, two, four, half] =
            [7, 8, 0x9345_0000, 0x9344_FFF0, 0, 2, 4, 32].map(|k| s.m.i32(k));
        let (undef, all) = (s.m.undef(i32t), s.m.i8(15));
        let thread = "flattenedThreadIdInGroup.i32";
        let lane = s.op(b, thread, Attr::ReadNone, i32t, 96, &[]);
        let mapped = s.m.cmp(b, pred::IULT, lane, half);
        let index = s.m.select(b, mapped, page, null);
        let start = s.m.select(b, mapped, start, zero);
        let at = s.m.bin(b, Bin::Shl, lane, two);
        let at = s.m.bin(b, Bin::Add, at, low);
        let at = s.m.bin(b, Bin::Sub, at, start);
        let h = s.heap_handle(b, index, false, true, (11, 0));
        let args = [h, at, undef, all, four];
        let read = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &args);
        // And four at a fixed offset, too far for an address past the view's end.
        let far = s.heap_handle(b, page, false, true, (11, 0));
        let past = s.m.i32(NULL_VIEW);
        let args = [far, past, undef, all, four];
        let far = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &args);
        for k in 0..4 {
            let [x, y] = [read, far].map(|v| s.m.extract(b, v, k));
            let [x, y] = [x, y].map(|v| s.m.cast(b, Cast::Bitcast, v, i32t));
            let x = s.m.bin(b, Bin::Add, x, y);
            let (name, column) = ("storeVertexOutput.i32", s.m.i8(k as u8));
            let args = [zero, zero, column, x, lane];
            s.op(b, name, Attr::NoUnwind, void, 171, &args);
        }
        let mut today = s.m.test_program();
        assert_eq!(s.m.own_checks(None), Some(Vec::new()));
        let mut own = s.m.test_program();
        let input: Vec<u32> = (0..1000u32)
            .map(|x| x.wrapping_mul(0x9E37_79B9) | 1)
            .collect();
        for bytes in 0..=160 {
            // (An empty view shows the host's zeros, here past the input.)
            let view = |start, bytes| (if bytes == 0 { 5000 } else { start }, bytes);
            let views = vec![
                (700, 4),
                (710, 4),
                view(40, bytes),
                view(90, bytes + 7),
                view(150, bytes),
                view(460, bytes),
                (0, 0),
                view(600, bytes),
                view(0, 0),
            ];
            (today.views, today.checked, own.views) = (views.clone(), true, views.clone());
            let run = |p: &crate::emit::bitcode::TestProgram| p.run(THREADS, &input, false);
            let (want, got) = (run(&today), run(&own));
            assert_eq!(want.output, got.output, "{bytes} bytes");
            assert_eq!(want.vertices, got.vertices, "{bytes} bytes");
            let lies = |&at: &usize| {
                let near: [&[usize]; 4] = [&[], &[], &[3, 5, 7, 9], &[4, 7, 10, 13]];
                views.iter().enumerate().any(|(k, &(start, bytes))| {
                    (start..start + 1.max(bytes as usize / 4)).contains(&at)
                        || near
                            .get(k)
                            .is_some_and(|n| n.iter().any(|x| start + x == at))
                })
            };
            assert!(got.reads.iter().all(lies), "{bytes} bytes");
            today.checked = false;
            assert_ne!(run(&today).output, want.output, "the checks count");
        }
    }
}

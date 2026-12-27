//! Programs that check their buffer reads themselves (`BAREMETAL_SHADER_OPT` bits 8192 and 4096, #745).
//!
//! A compute program that writes a buffer goes through the converter with range checks: every read through
//! a raw or structured view of the heap first asks whether its first dword lies in the view, and reads
//! nothing where it does not. Writes to typed buffers have no part in that, the texture unit checks them
//! either way. [`Module::own_checks`] makes such a program right without the converter's checks:
//!
//! - A read at a fixed offset, of a view at a fixed place in one of the title's tables, has none. The
//!   program names the view and the bytes it needs ([`FixedReads`]); the host looks at every dispatch
//!   whether the view bound there has them, and else runs the program with the converter's checks.
//! - Every other read asks what the converter asks, and gives 0 where the answer is no.
//! - So does every atomic through a raw or structured view. Past the end the converter's does nothing and
//!   gives 0; ours adds 0 to the view's first dword, or what else changes nothing there, and gives 0.
//!   (An empty view's first dword is one of the host's zeros, and stays one.) The converter asks about the
//!   atomic's first byte, in 32 bits, ours about its dword: a dword that the view's end cuts, and a row
//!   whose place is past 4 GiB, are outside here too.
//!
//! A store or an exchange has no operand that changes nothing: a program with one through such a view keeps
//! the converter's checks.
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

/// The zeros the host shows an empty view as (`NativeHost::null_view`): a fixed read stays within them.
const NULL_VIEW: u32 = 1 << 14;

/// The operands by which the atomics 0 to 7 change nothing: add, and, or, xor, and the signed and
/// unsigned minimum and maximum.
const NOTHING: [u32; 8] = [0, !0, 0, 0, i32::MAX as u32, 1 << 31, !0, 0];

/// A raw (kind 11) or structured (12) view of the heap: its kind, the bytes of an element, whether the
/// program can write through it, and, where it cannot, the table (root parameter) and entry it is taken
/// from, if that is fixed.
#[derive(Clone, Copy)]
struct View {
    kind: u32,
    stride: u32,
    written: bool,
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
    /// checks nothing (a compute program that writes no buffer), or more than reads and atomics through raw
    /// and structured views (in a draw: than reads).
    fn checked_views(
        &self,
        written: &[u32],
        entries: Option<&Map<V, (u8, u32)>>,
    ) -> Option<HashMap<V, Option<View>>> {
        let (mut views, mut writes) = (HashMap::new(), false);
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
                (10, true) => writes = true,
                (1..=9, true) => {}
                (13, _) if heap.is_some() => return None,
                (kind @ (11 | 12), written) if !written || heap.is_some() && entries.is_some() => {
                    writes |= written;
                    let view = heap.map(|index| {
                        // (`Shader::heap_handle` keeps the index in the heap.)
                        let entry = match self.inst_op(index) {
                            Some(&Op::Select(_, _, index)) if !written => {
                                entries.and_then(|e| e.get(&index)).copied()
                            }
                            _ => None,
                        };
                        View {
                            kind,
                            stride,
                            written,
                            entry,
                        }
                    });
                    views.insert(V::Inst(i), view);
                }
                (_, true) => return None,
                _ => {}
            }
        }
        (writes || entries.is_none()).then_some(views)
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
            .flat_map(|&b| self.blocks[b].phis.iter().chain(&self.blocks[b].body))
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
            let (handle, at, element, mask) = match self.dx_op(V::Inst(i)) {
                Some(("rawBufferLoad.f32", _, &[handle, at, element, mask, _])) => {
                    (handle, at, element, mask)
                }
                Some(("atomicBinOp.i32", _, &[handle, op, ..]))
                    if views.contains_key(&handle) && (0..8).contains(&self.int_value(op)?) =>
                {
                    let view = views[&handle].filter(|v| v.stride % 4 == 0)?;
                    checked.insert(i, (handle, view, false));
                    continue;
                }
                other => {
                    // (Nothing else may be done with a view the program writes through.)
                    let mut fine = !matches!(other, Some((_, 139, _)));
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        fine &= !matches!(views.get(&v), Some(Some(View { written: true, .. })));
                    });
                    if fine {
                        continue;
                    }
                    return None;
                }
            };
            let Some(view) = *views.get(&handle)? else {
                continue;
            };
            if view.stride % 4 != 0 {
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
    /// the end, unless it is told to keep its address, and give 0. An atomic changes nothing there and
    /// gives 0. `blocks`: those written, each after what leads to it.
    fn check_reads(&mut self, blocks: &[usize], checked: &HashMap<u32, (V, View, bool)>) {
        let viewed: HashMap<V, bool> = checked.values().map(|x| (x.0, x.1.written)).collect();
        let (zero, two, i32t) = (self.i32(0), self.i32(2), self.int(32));
        // Each view's memory as a raw view, with how many dwords it has, and whether each read lies in it.
        let mut raw: HashMap<V, (V, V)> = HashMap::new();
        let mut inside: HashMap<V, V> = HashMap::new();
        for &b in blocks {
            for i in std::mem::take(&mut self.blocks[b].body) {
                let Inst { ty, op } = self.insts[i as usize].clone();
                match op {
                    Op::Call(access, mut args) if checked.contains_key(&i) => {
                        let (handle, view, near) = checked[&i];
                        let (memory, dwords) = raw[&handle];
                        // (An atomic, the one with a value, names its operation before the place.)
                        let atomic = args.len() == 7;
                        let k = 2 + usize::from(atomic);
                        let first = if view.kind == 11 {
                            self.bin(b, Bin::LShr, args[k], two)
                        } else {
                            let stride = self.i32(view.stride / 4);
                            let (row, element) = (
                                self.bin(b, Bin::Mul, args[k], stride),
                                self.bin(b, Bin::LShr, args[k + 1], two),
                            );
                            self.bin(b, Bin::Add, row, element)
                        };
                        let lies = self.cmp(b, pred::IULT, first, dwords);
                        let at = if near {
                            first
                        } else {
                            self.select(b, lies, first, zero)
                        };
                        (args[1], args[k], args[k + 1]) =
                            (memory, self.bin(b, Bin::Shl, at, two), self.undef(i32t));
                        self.insts[i as usize].op = if atomic {
                            let op = self.int_value(args[2]).unwrap() as usize;
                            let nothing = self.i32(NOTHING[op]);
                            args[6] = self.select(b, lies, args[6], nothing);
                            let was = self.push(b, ty, Op::Call(access, args));
                            Op::Select(lies, was, zero)
                        } else {
                            inside.insert(V::Inst(i), lies);
                            Op::Call(access, args)
                        };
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
                if let Some(&written) = viewed.get(&V::Inst(i)) {
                    let Op::Call(annotate, mut args) = self.insts[i as usize].op.clone() else {
                        unreachable!()
                    };
                    let kind = self.i32(if written { 0x100B } else { 11 });
                    args[2] = self.aggregate(self.type_of(args[2]), &[kind, zero]);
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

    /// Adds to `s` the atomics `ops` through a raw view and through one with elements of 8 bytes, which
    /// also read there, each at a fixed place and at the lane's own. What they give goes to columns.
    fn atomics(s: &mut Shader, ops: std::ops::Range<u32>) {
        let (b, i32t, void, ret) = (s.entry, s.t.i32, s.t.void, s.t.res_ret);
        let [zero, one, two, four] = [0, 1, 2, 4].map(|k| s.m.i32(k));
        let undef = s.m.undef(i32t);
        let thread = "flattenedThreadIdInGroup.i32";
        let lane = s.op(b, thread, Attr::ReadNone, i32t, 96, &[]);
        let mut column = 0;
        for (entry, kind, stride) in [(5, 0x100B, 0), (6, 0x100C, 8)] {
            let index = s.m.i32(FIRST + entry);
            let h = s.heap_handle(b, index, false, false, (kind, stride));
            for op in ops.clone() {
                let places = if stride == 0 {
                    let at = s.m.bin(b, Bin::Shl, lane, two);
                    [(s.m.i32(4 * op), undef), (at, undef)]
                } else {
                    [
                        (s.m.i32(op), four),
                        (s.m.bin(b, Bin::LShr, lane, one), zero),
                    ]
                };
                let (code, all) = (s.m.i32(op), s.m.i8(1));
                let k = s.m.i32(0x5555_5555 << (op % 2));
                let value = s.m.bin(b, Bin::Mul, lane, k);
                for (at, element) in places {
                    let (add, load) = ("atomicBinOp.i32", "rawBufferLoad.f32");
                    let args = [h, code, at, element, undef, value];
                    let was = s.op(b, add, Attr::NoUnwind, i32t, 78, &args);
                    let args = [h, at, element, all, four];
                    let now = s.op(b, load, Attr::ReadOnly, ret, 139, &args);
                    let now = s.m.extract(b, now, 0);
                    let now = s.m.cast(b, Cast::Bitcast, now, i32t);
                    for x in [was, now] {
                        let (store, k) = ("storeVertexOutput.i32", s.m.i8(column));
                        s.op(
                            b,
                            store,
                            Attr::NoUnwind,
                            void,
                            171,
                            &[zero, zero, k, x, lane],
                        );
                        column += 1;
                    }
                }
            }
        }
    }

    /// Past the end of its view an atomic changes nothing and gives 0, as with the converter's checks,
    /// and so does a read of a view the program writes. The host has none of them to look at.
    #[test]
    fn an_atomic_past_the_end_changes_nothing() {
        let mut s = program(2);
        atomics(&mut s, 0..8);
        let mut today = s.m.test_program();
        let need = s.m.own_checks(Some(&s.table_views)).unwrap();
        assert_eq!(need.iter().map(|r| r.entry).collect::<Vec<_>>(), [0, 1]);
        let mut own = s.m.test_program();
        let input: Vec<u32> = (0..1000u32)
            .map(|x| x.wrapping_mul(0x9E37_79B9) | 1)
            .collect();
        for bytes in (0..=300).step_by(4) {
            // (An empty view shows the host's zeros, here past the input.)
            let view = |start| (if bytes == 0 { 5000 } else { start }, bytes);
            let read = [
                (700, 4),
                (710, 4),
                (40, 256),
                (90, 800),
                (150, 780),
                (460, 0),
            ];
            let views = [&read[..], &[(500, 0), view(600), view(800)]].concat();
            (today.views, today.checked, own.views) = (views.clone(), true, views);
            let run = |p: &crate::emit::bitcode::TestProgram| {
                let mut out = p.run(THREADS, &input, false);
                out.memory.retain(|_, x| *x != 0);
                (out.output, out.vertices, out.memory)
            };
            let want = run(&today);
            assert!(want == run(&own), "{bytes} bytes");
            today.checked = false;
            assert_eq!(
                run(&today).2 == want.2,
                bytes >= 256,
                "{bytes} bytes: the checks count"
            );
        }
    }

    /// The converter's checks stay where they are for more than such reads and atomics, and there are
    /// none in a program that writes no buffer.
    #[test]
    fn a_program_is_left_alone_where_the_checks_are_not_for_its_reads() {
        for (output, ops) in [(11, 0..0), (12, 0..0), (2, 0..0), (2, 8..9), (10, 7..9)] {
            let mut s = program(output);
            if !ops.is_empty() {
                atomics(&mut s, ops.clone());
            }
            let size = s.m.size();
            assert_eq!(
                s.m.own_checks(Some(&s.table_views)),
                None,
                "kind {output}, {ops:?}"
            );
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

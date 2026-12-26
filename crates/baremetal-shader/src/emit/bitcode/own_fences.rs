//! Which of the translator's own group barriers need no fence of device and texture memory
//! (`BAREMETAL_SHADER_OPT` bit 8, `Lower::own_barrier`).
//!
//! Such a fence orders what lanes do to memory before the barrier with what others do after it. One
//! fence on the way between two accesses is enough, so a barrier fences group memory alone where no
//! way through the program leads from an access over it to another access, one of them a write,
//! without a fence that stays. What was ordered before still is.
//!
//! Neither address, lane nor view is looked at: any two may be the same, a view bound for reading
//! only and one that is written too. An atomic, a call not known here and a handle of unknown kind
//! read and write; round a loop, what follows a barrier also comes before it. The title's own
//! barriers are never changed.
use super::*;

/// What an instruction is to the order of memory.
#[derive(Clone, Copy, PartialEq)]
enum Step {
    Read,
    Write,
    Fence,
}

impl Module {
    /// The barrier just emitted in `block` is the translator's own and fences writable views too.
    pub(crate) fn mark_own_fence(&mut self, block: usize) {
        self.own_fences.extend(self.blocks[block].body.last());
    }

    /// The accesses of views in `block` and its barriers with a fence, by their place.
    fn memory_steps(&self, block: usize, handle: Ty) -> Vec<(u32, Step)> {
        self.blocks[block]
            .body
            .iter()
            .filter_map(|&i| {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    return None;
                };
                let name = self.funcs[*f as usize].name.as_str();
                match name {
                    "dx.op.annotateHandle" | "dx.op.getDimensions" => None,
                    "dx.op.barrier" => self
                        .int_value(args[1])
                        .is_some_and(|mode| mode & 3 == 3)
                        .then_some((i, Step::Fence)),
                    _ => {
                        let mut views = args
                            .iter()
                            .filter(|&&v| self.type_of(v) == handle)
                            .peekable();
                        views.peek()?;
                        let writes = !name.contains("Load") && views.any(|&v| !self.read_only(v));
                        Some((i, if writes { Step::Write } else { Step::Read }))
                    }
                }
            })
            .collect()
    }

    /// Takes the fence of writable views off the marked barriers that are not needed for the order of
    /// any two accesses, in the finished program. How many lost it.
    pub(crate) fn drop_own_fences(&mut self, handle: Ty) -> usize {
        let marked: std::collections::HashSet<u32> =
            std::mem::take(&mut self.own_fences).into_iter().collect();
        if marked.is_empty() {
            return 0;
        }
        let mut steps: Vec<_> = (0..self.blocks.len())
            .map(|b| self.memory_steps(b, handle))
            .collect();
        let next: Vec<Vec<usize>> = self
            .blocks
            .iter()
            .map(|b| successors(b.term).to_vec())
            .collect();
        let mut back = vec![Vec::new(); next.len()];
        for (b, to) in next.iter().enumerate() {
            for &t in to {
                back[t].push(b);
            }
        }
        let mut free = Vec::new();
        for b in 0..steps.len() {
            for (i, _) in steps[b]
                .clone()
                .into_iter()
                .filter(|(i, _)| marked.contains(i))
            {
                let n = steps[b]
                    .iter()
                    .position(|s| s.0 == i)
                    .expect("not taken yet");
                // Whether something is touched, and written, between the barrier and the next fence that way.
                let meets = |ways: &[Vec<usize>], forward: bool| {
                    let (mut touched, mut written) = (false, false);
                    let mut seen = vec![false; ways.len()];
                    let mut work = vec![(
                        b,
                        if forward {
                            &steps[b][n + 1..]
                        } else {
                            &steps[b][..n]
                        },
                    )];
                    while let Some((q, part)) = work.pop() {
                        // (round a loop to the barrier itself: past it, as it may go)
                        let fence = |s: &&(u32, Step)| s.1 == Step::Fence && s.0 != i;
                        let count = if forward {
                            part.iter().take_while(|s| !fence(s)).count()
                        } else {
                            part.iter().rev().take_while(|s| !fence(s)).count()
                        };
                        let open = if forward {
                            &part[..count]
                        } else {
                            &part[part.len() - count..]
                        };
                        touched |= open.iter().any(|s| s.0 != i);
                        written |= open.iter().any(|s| s.1 == Step::Write);
                        if count == part.len() {
                            for &w in &ways[q] {
                                if !std::mem::replace(&mut seen[w], true) {
                                    work.push((w, &steps[w][..]));
                                }
                            }
                        }
                    }
                    (touched, written)
                };
                let (before, after) = (meets(&back, false), meets(&next, true));
                if !(before.0 && after.1 || before.1 && after.0) {
                    steps[b].remove(n);
                    free.push(i);
                }
            }
        }
        for &i in &free {
            let Op::Call(_, args) = &self.insts[i as usize].op else {
                unreachable!("a barrier")
            };
            let mode = self.int_value(args[1]).expect("a barrier's mode") as u32 & !2;
            let mode = self.i32(mode);
            let Op::Call(_, args) = &mut self.insts[i as usize].op else {
                unreachable!("a barrier")
            };
            args[1] = mode;
        }
        free.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::shader::Shader;
    use super::*;

    #[derive(Clone, Copy)]
    enum Do {
        Load(usize),
        Store(usize),
        Atomic(usize),
        Unknown,
        Ours,
        Title,
    }
    use Do::*;

    /// The barrier modes of a program that does `ops`, with every barrier of ours marked, all of it in a loop
    /// or not. Views 0 and 1 are writable buffers, 2 a writable texture, 3 a buffer for reading only.
    fn modes(ops: &[Do], cyclic: bool) -> Vec<i64> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let (raw, u, zero) = ((11 | 0x1000, 0), s.m.undef(s.t.i32), s.m.i32(0));
        let views = [raw, raw, (2 | 0x1000, 0x409), (11, 0)];
        let h: Vec<V> = (0..)
            .zip(views)
            .map(|(k, props)| {
                let k = s.m.i32(k);
                s.heap_handle(0, k, false, false, props)
            })
            .collect();
        let bare = s.m.undef(s.t.handle);
        let (body, end) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(0, Term::Br(body));
        let (mask, align, mode) = (s.m.i8(1), s.m.i32(4), s.m.i32(11));
        let mut last = zero;
        for &op in ops {
            match op {
                Load(k) => {
                    let r = s.op(
                        body,
                        "rawBufferLoad.i32",
                        Attr::ReadOnly,
                        s.t.res_ret_i32,
                        139,
                        &[h[k], zero, u, mask, align],
                    );
                    last = s.m.extract(body, r, 0);
                }
                Store(2) => {
                    s.op(
                        body,
                        "textureStore.i32",
                        Attr::NoUnwind,
                        s.t.void,
                        67,
                        &[h[2], zero, zero, u, last, last, last, last, mask],
                    );
                }
                Store(k) => {
                    s.op(
                        body,
                        "rawBufferStore.i32",
                        Attr::NoUnwind,
                        s.t.void,
                        140,
                        &[h[k], zero, u, last, u, u, u, mask, align],
                    );
                }
                Atomic(k) => {
                    last = s.op(
                        body,
                        "atomicBinOp.i32",
                        Attr::NoUnwind,
                        s.t.i32,
                        78,
                        &[h[k], zero, zero, u, u, last],
                    );
                }
                Unknown => {
                    last = s.op(
                        body,
                        "atomicBinOp.i32",
                        Attr::NoUnwind,
                        s.t.i32,
                        78,
                        &[bare, zero, zero, u, u, last],
                    );
                }
                Ours | Title => {
                    s.op(body, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
                    if matches!(op, Ours) {
                        s.m.mark_own_fence(body);
                    }
                }
            }
        }
        let more = s.m.cmp(body, pred::EQ, last, zero);
        s.m.terminate(
            body,
            if cyclic {
                Term::CondBr(more, body, end)
            } else {
                Term::Br(end)
            },
        );
        s.m.terminate(end, Term::Ret);
        let handle = s.t.handle;
        let dropped = s.m.drop_own_fences(handle);
        let modes = s.m.written_barrier_modes();
        assert_eq!(dropped, modes.iter().filter(|&&m| m == 9).count());
        modes
    }

    #[test]
    fn a_fence_goes_where_nothing_is_written_or_nothing_touched_on_one_side() {
        assert_eq!(modes(&[Ours, Store(0), Atomic(1)], false), [9]);
        assert_eq!(modes(&[Store(0), Atomic(1), Ours], false), [9]);
        assert_eq!(modes(&[Load(0), Ours, Load(0)], true), [9]);
    }

    #[test]
    fn a_fence_stays_where_two_accesses_may_meet() {
        for (why, before, after) in [
            ("one view, addresses and lanes unknown", Store(0), Load(0)),
            ("written over", Store(0), Store(0)),
            ("read, then written", Load(0), Store(0)),
            ("two views of one memory", Store(0), Load(1)),
            ("two views of one memory, both written", Store(0), Store(1)),
            ("a texture and a buffer in one memory", Store(2), Load(0)),
            (
                "written, then read through a view for reading",
                Store(0),
                Load(3),
            ),
            (
                "read through a view for reading, then written",
                Load(3),
                Store(0),
            ),
            ("an atomic before", Atomic(0), Load(1)),
            ("an atomic after", Load(0), Atomic(1)),
            ("a handle of unknown kind", Unknown, Load(0)),
        ] {
            assert_eq!(modes(&[before, Ours, after], false), [11], "{why}");
        }
    }

    #[test]
    fn one_fence_of_several_stays_on_the_way_to_a_write() {
        assert_eq!(
            modes(
                &[Load(3), Ours, Load(3), Ours, Load(3), Ours, Store(0)],
                false
            ),
            [9, 9, 11]
        );
        assert_eq!(
            modes(&[Store(0), Ours, Load(3), Ours, Load(3)], false),
            [11, 9]
        );
        assert_eq!(
            modes(&[Load(0), Ours, Store(0), Ours, Load(0)], false),
            [11, 11]
        );
        assert_eq!(
            modes(&[Load(3), Ours, Title, Store(0)], false),
            [9, 11],
            "the title's orders them"
        );
        assert_eq!(
            modes(&[Load(3), Title, Load(3), Ours, Store(0)], false),
            [11, 11]
        );
    }

    /// Barriers of ours: one after a read, one on each side of a branch that has it, one before the write
    /// where the sides meet. Their modes in that order; `turned`: a write first and a read last.
    fn branch(sides: [bool; 2], last: bool, turned: bool) -> Vec<i64> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let (u, zero, k) = (s.m.undef(s.t.i32), s.m.i32(0), s.m.i32(5));
        let h = s.heap_handle(0, k, false, false, (11 | 0x1000, 0));
        let (mask, align, mode) = (s.m.i8(1), s.m.i32(4), s.m.i32(11));
        let access = |s: &mut Shader, b: usize, write: bool| {
            if write {
                s.op(
                    b,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[h, zero, u, zero, u, u, u, mask, align],
                );
            } else {
                s.op(
                    b,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    s.t.res_ret_i32,
                    139,
                    &[h, zero, u, mask, align],
                );
            }
        };
        let ours = |s: &mut Shader, b: usize| {
            s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
            s.m.mark_own_fence(b);
        };
        let (left, right, join) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        access(&mut s, 0, turned);
        ours(&mut s, 0);
        let lane = s.op(
            0,
            "threadIdInGroup.i32",
            Attr::ReadNone,
            s.t.i32,
            95,
            &[zero],
        );
        let on = s.m.cmp(0, pred::EQ, lane, zero);
        s.m.terminate(0, Term::CondBr(on, left, right));
        for (b, has) in [left, right].into_iter().zip(sides) {
            if has {
                ours(&mut s, b);
            }
            s.m.terminate(b, Term::Br(join));
        }
        if last {
            ours(&mut s, join);
        }
        access(&mut s, join, !turned);
        s.m.terminate(join, Term::Ret);
        let handle = s.t.handle;
        s.m.drop_own_fences(handle);
        // (the read's result is not used, so all calls are looked at, not the written ones)
        s.m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&i| match &s.m.insts[i as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.barrier" => {
                    s.m.int_value(args[1])
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_side_of_a_branch_without_a_fence_is_a_way_without_one() {
        for turned in [false, true] {
            assert_eq!(
                branch([true, false], false, turned),
                [11, 9],
                "the other side has only the first"
            );
            assert_eq!(branch([false, true], false, turned), [11, 9]);
            assert_eq!(
                branch([true, true], false, turned),
                [9, 11, 11],
                "a fence on both sides"
            );
            assert_eq!(
                branch([true, false], true, turned),
                [9, 9, 11],
                "the last orders all"
            );
        }
    }

    /// The group part (1 + 8) stays on every barrier, and all of the title's.
    #[test]
    fn only_the_device_part_goes_and_only_from_ours() {
        assert_eq!(modes(&[Title, Ours, Title, Ours], false), [11, 9, 11, 9]);
        assert_eq!(modes(&[Title, Store(0), Ours, Title], true), [11, 9, 11]);
    }

    #[test]
    fn round_a_loop_a_fence_stays() {
        for op in [Store(0), Atomic(0)] {
            // The way from the access back to itself crosses this one barrier only.
            assert_eq!(modes(&[Ours, op], false), [9]);
            assert_eq!(modes(&[Ours, op], true), [11]);
            assert_eq!(modes(&[Ours, Load(3), Ours, op], true), [11, 11]);
        }
        assert_eq!(modes(&[Ours, Ours, Store(0)], true), [9, 11]);
    }
}

//! Passes beside the passes ahead of them that they need nothing from (`BAREMETAL_EXACT_FENCES`).
//! Every pass of a submission waits until the one before it has ended. Here it waits only for those
//! that write what it uses or use what it writes, by a fence of each. What a pass uses is what
//! `exact_order` finds for its commands.

use super::super::command_verify::PrepMode;
use super::super::list::Named;
use super::exact_order::{Access, Reach, Uses, stages, unnamed};
use super::*;

#[cfg(target_os = "macos")]
#[path = "vertex_wait_trace.rs"]
pub(in crate::native) mod vertex_wait_trace;

/// A pass that uses more than this waits for all before it and holds back all behind it: to name so
/// much takes the submit thread longer than the chip gains by it.
const MOST: usize = 256;

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    /// A test's own setting.
    pub(in crate::native) static FORCED: Cell<Option<PrepMode>> = const { Cell::new(None) };
    /// How many passes of the last submission do not wait for the one before them.
    pub(in crate::native) static LEFT: Cell<usize> = const { Cell::new(0) };
}

#[cfg(target_os = "macos")]
pub(super) static LAUNCH: std::sync::LazyLock<PrepMode> =
    std::sync::LazyLock::new(|| PrepMode::read(&baremetal_core::switches::EXACT_FENCES));

fn mode() -> PrepMode {
    #[cfg(all(test, target_os = "macos"))]
    if let Some(mode) = FORCED.get() {
        return mode;
    }
    #[cfg(target_os = "macos")]
    return exact_order::now(super::super::ab::Switch::ExactFences, *LAUNCH);
    #[cfg(not(target_os = "macos"))]
    PrepMode::Off
}

/// Whether a pass writes a value that another queue or the title itself may wait for (`list.rs`,
/// `write_value`): it says that all work before it has ended.
fn signals<B: GraphicsBackend>(cmds: &[&Cmd<B>]) -> bool {
    cmds.iter()
        .any(|cmd| matches!(cmd, Cmd::Fill { len, .. } if *len <= 8))
}

#[derive(Default)]
pub(super) struct ExactFences {
    uses: Uses<u128>,
    accesses: Vec<Access>,
}

/// The commands of a submission as `execute` cut them into groups, with what stands between them.
pub(super) struct Cut<'a, B: GraphicsBackend> {
    pub cmds: &'a [&'a Cmd<B>],
    pub slots: &'a [PrepSlot<B>],
    pub barriers: &'a [BarrierBefore],
    pub groups: &'a [Group],
    pub pre: &'a [Vec<TwinCopy<B>>],
    pub named: &'a [(usize, &'a Arc<[Named]>)],
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// The groups each group waits for; `None` where each is to wait for the one before it.
    pub(super) fn exact_fences(&self, cut: &Cut<'_, B>) -> Option<Vec<Vec<usize>>> {
        let mode = mode();
        if mode == PrepMode::Off {
            return None;
        }
        #[cfg(target_os = "macos")]
        let _timer = Timer::new(Metric::ExactFences);
        let ExactFences { uses, accesses } = &mut *self.exact_fences.borrow_mut();
        uses.clear();
        let aliases = self.memory.has_va_aliases();
        let mut waits = Vec::with_capacity(cut.groups.len());
        // For each group from group `base` on, a bit for itself and for each it comes after.
        let (mut base, mut after) = (0, Vec::<u128>::new());
        // What all groups from here on come after.
        let mut ahead = 0;
        for (j, group) in cut.groups.iter().enumerate() {
            let (a, b) = group.span();
            let bit = 1 << after.len();
            if cut.barriers[a] == BarrierBefore::Required {
                ahead = bit - 1;
            }
            accesses.clear();
            let alone = after.len() == 127 || !self.group_uses(cut, a, b, aliases, accesses);
            let mut before = ahead;
            if alone || signals(&cut.cmds[a..b]) {
                before = bit - 1;
            }
            if !alone {
                uses.add(accesses, |shared| {
                    before |= shared;
                    bit
                });
            }
            // The latest first: what one of them comes after needs no fence of its own.
            let (mut own, mut covered) = (Vec::new(), bit);
            for (i, reached) in after.iter().enumerate().rev() {
                if before & !covered & 1 << i != 0 {
                    own.push(base + i);
                    covered |= reached;
                }
            }
            after.push(covered);
            waits.push(own);
            if alone || j + 1 == cut.groups.len() {
                if mode == PrepMode::Verify {
                    let groups = &cut.groups[base..=j];
                    let found = self.check_fences(cut.cmds, groups, &after, cut.named, aliases);
                    #[cfg(target_os = "macos")]
                    for (metric, n) in [Metric::ExactFencesMissing, Metric::ExactFencesUnseen]
                        .into_iter()
                        .zip(found)
                    {
                        frame_time::count(metric, n);
                    }
                    #[cfg(not(target_os = "macos"))]
                    let _ = found;
                }
                // It stands for all before it.
                (base, ahead) = (j, 1);
                after.clear();
                after.push(1);
                uses.clear();
            }
        }
        Some(waits)
    }

    /// Adds what the group of commands `a` to `b` uses to `out`. False if it may use anything, or
    /// too much to name: then it is to stand alone.
    fn group_uses(
        &self,
        cut: &Cut<'_, B>,
        a: usize,
        b: usize,
        aliases: bool,
        out: &mut Vec<Access>,
    ) -> bool {
        if cut.barriers[a + 1..b].contains(&BarrierBefore::Required) {
            return false;
        }
        // The programs alone tell most of those that use too much, without a look at the heaps.
        let (mut any, mut most) = ([false; 2], 0);
        for cmd in &cut.cmds[a..b] {
            let Some(stages) = stages(cmd) else {
                return false;
            };
            for stage in stages.into_iter().flatten() {
                most += stage.1.bounded.len();
                for (any, unnamed) in any.iter_mut().zip(unnamed(stage)) {
                    *any |= unnamed.is_some();
                }
            }
            if any == [true; 2] || most > MOST {
                return false;
            }
        }
        for (twin, ..) in cut.pre.get(a).into_iter().flatten() {
            self.whole(&twin.depth, true, out);
            for plane in &twin.planes {
                self.whole(&plane.texture, true, out);
            }
        }
        self.targets_of(cut.cmds[a], out);
        for (cmd, slot) in cut.cmds[a..b].iter().zip(&cut.slots[a..b]) {
            // The further records of an `ExecuteIndirect` use what its first does.
            if slot.extra_buffer().is_some() {
                continue;
            }
            let from = out.len();
            self.uses_of(cmd, aliases, out);
            for (reach, _) in &out[from..] {
                any[0] |= *reach == Reach::AnyTexture;
                any[1] |= *reach == Reach::AnyBuffer;
            }
            if any == [true; 2] || out.len() > MOST {
                return false;
            }
        }
        true
    }

    /// `verify`: whether these `groups` of the submission's `cmds` come `after` each other as the
    /// title's barriers between their commands ask for ([`Self::check_barriers`]).
    pub(super) fn check_fences(
        &self,
        cmds: &[&Cmd<B>],
        groups: &[Group],
        after: &[u128],
        named: &[(usize, &Arc<[Named]>)],
        aliases: bool,
    ) -> [u64; 2] {
        // `D3D12_BARRIER_ACCESS`: what a command writes by, and what it reads by.
        let access = [
            0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000,
            0x1 | 0x2 | 0x4 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000,
        ];
        let first = groups[0].span().0;
        let of: Vec<u128> = groups
            .iter()
            .enumerate()
            .flat_map(|(n, group)| {
                let (a, b) = group.span();
                std::iter::repeat_n(1 << n, b - a)
            })
            .collect();
        let kept = |i: usize, before| before & !after[of[i].trailing_zeros() as usize] == 0;
        let cmds = &cmds[first..first + of.len()];
        self.check_barriers(cmds, first, named, aliases, access, &of, kept)
    }

    /// Tells the backend what each of the `passes` it is about to get waits for. `first`: the
    /// first pass of each group.
    pub(super) fn order_passes(
        &self,
        waits: Option<Vec<Vec<usize>>>,
        first: &[usize],
        passes: &[Pass<'_, B>],
        _cut: &Cut<'_, B>,
    ) {
        #[cfg(target_os = "macos")]
        if vertex_wait_trace::enabled() {
            self.trace_vertex_wait(_cut, first, passes);
        }
        let Some(waits) = waits else { return };
        let waits = by_pass(&waits, first, passes.len());
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::ExactFencesLeft, left_out(&waits) as u64);
        #[cfg(all(test, target_os = "macos"))]
        LEFT.set(left_out(&waits));
        if mode() == PrepMode::On {
            self.backend.order_passes(waits);
        }
    }
}

/// How many passes do not wait for the one before them.
fn left_out(waits: &[Vec<usize>]) -> usize {
    let after = waits.iter().skip(1).enumerate();
    after.filter(|(before, own)| !own.contains(before)).count()
}

/// What groups wait for, as passes: the `first` one of each group, and those behind it, are its own.
/// A group can have none, as a clear that a later pass does (`fold_clears`).
fn by_pass(waits: &[Vec<usize>], first: &[usize], passes: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(passes);
    // What stands for the end of each group: its last pass, or what one without a pass waits for.
    let mut ends: Vec<Vec<usize>> = Vec::with_capacity(waits.len());
    for (n, groups) in waits.iter().enumerate() {
        let mut before = Vec::new();
        for &pass in groups.iter().flat_map(|&g| &ends[g]) {
            if !before.contains(&pass) {
                before.push(pass);
            }
        }
        let end = first.get(n + 1).copied().unwrap_or(passes);
        if first[n] == end {
            ends.push(before);
            continue;
        }
        out.push(before);
        out.extend((first[n] + 1..end).map(|pass| vec![pass - 1]));
        ends.push(vec![end - 1]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_without_a_pass_hands_on_what_it_waits_for() {
        // Five groups: a pass, two passes, none, one, and one that waits for the third and fourth.
        let groups: [&[usize]; 5] = [&[], &[0], &[1, 0], &[2], &[3, 2]];
        let passes = by_pass(&groups.map(<[_]>::to_vec), &[0, 1, 3, 3, 4], 5);
        let want: [&[usize]; 5] = [&[], &[0], &[1], &[2, 0], &[3, 2, 0]];
        assert_eq!(passes, want);
        assert_eq!(left_out(&passes), 0);
        assert_eq!(left_out(&[vec![], vec![], vec![0], vec![2]]), 2);
    }
}

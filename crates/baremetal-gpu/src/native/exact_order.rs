//! Compute work beside the work ahead of it that it needs nothing from (`BAREMETAL_EXACT_ORDER`).
//! The title cuts a compute pass into waves with its barriers, and each wave waits until the one
//! before it has ended. Here it waits only for the waves that write what it uses or use what it
//! writes. Waves that need nothing of each other run together as one step, and one barrier stands
//! between two steps.
//!
//! What nothing here can name counts as anything of its kind: such a read waits for every write
//! before it. A wave stays whole and in its order, since the title said what may overlap in it.

use super::super::command_verify::PrepMode;
use super::super::descriptor_trace::pixel_access;
use super::super::list::{Named, View};
use super::*;
use baremetal_core::fast_hash::{FxHashMap, FxHasher};
use std::hash::Hasher;

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    /// A test's own setting.
    pub(in crate::native) static FORCED: Cell<Option<PrepMode>> = const { Cell::new(None) };
    /// The waits the last submission left out.
    pub(in crate::native) static LEFT: Cell<usize> = const { Cell::new(0) };
}

#[cfg(target_os = "macos")]
static LAUNCH: std::sync::LazyLock<PrepMode> =
    std::sync::LazyLock::new(|| PrepMode::read(&baremetal_core::switches::EXACT_ORDER));

fn mode() -> PrepMode {
    #[cfg(all(test, target_os = "macos"))]
    if let Some(mode) = FORCED.get() {
        return mode;
    }
    #[cfg(target_os = "macos")]
    return now(super::super::ab::Switch::ExactOrder, *LAUNCH);
    #[cfg(not(target_os = "macos"))]
    PrepMode::Off
}

/// What a switch says now in a run started with it as `launch`.
#[cfg(target_os = "macos")]
pub(super) fn now(switch: super::super::ab::Switch, launch: PrepMode) -> PrepMode {
    match (switch.enabled(launch != PrepMode::Off), launch) {
        (false, _) => PrepMode::Off,
        (true, PrepMode::Verify) => PrepMode::Verify,
        (true, _) => PrepMode::On,
    }
}

/// Whether the title's barriers are kept with what they name, for `verify`.
pub(crate) fn names() -> bool {
    #[cfg(target_os = "macos")]
    return [*LAUNCH, *super::exact_fences::LAUNCH].contains(&PrepMode::Verify);
    #[cfg(not(target_os = "macos"))]
    false
}

/// What a command reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Reach {
    /// All of a texture, by the identity of its memory.
    Texture(usize),
    /// A buffer's bytes, from the first up to the second.
    Bytes(u64, u64),
    AnyTexture,
    AnyBuffer,
}

impl Reach {
    fn is_buffer(self) -> bool {
        matches!(self, Self::Bytes(..) | Self::AnyBuffer)
    }

    /// Whether both can be the same memory.
    fn meets(self, other: Self) -> bool {
        match (self, other) {
            (Self::Texture(a), Self::Texture(b)) => a == b,
            (Self::Bytes(a, b), Self::Bytes(c, d)) => a < d && c < b,
            _ => self.is_buffer() == other.is_buffer(),
        }
    }
}

/// A thing used, and whether it is written.
pub(super) type Access = (Reach, bool);

const ANYWHERE: [Access; 2] = [(Reach::AnyTexture, true), (Reach::AnyBuffer, true)];

/// The binding of a shader stage, if it has one, and what it takes from the heaps.
pub(super) type Stage<'a> = (Option<&'a Binding>, &'a StageHeapAccess);

/// The shader stages of `cmd`; `None` where nothing is known of them.
pub(super) fn stages<B: DescriptorBackend>(cmd: &Cmd<B>) -> Option<[Option<Stage<'_>>; 2]> {
    let b = match cmd {
        Cmd::Dispatch { pso, .. } => pso.binding.as_ref()?,
        Cmd::Draw { binding, .. } => binding.as_deref().filter(|b| !b.split_mesh)?,
        _ => return Some([None; 2]),
    };
    let pixel = match cmd {
        Cmd::Draw { .. } => pixel_access(b).map(|access| (b.ps.as_deref(), access)),
        _ => None,
    };
    Some([Some((Some(b), &b.heap_access)), pixel])
}

/// Whether a stage reads (`false`) or also writes (`true`) textures, and buffers, that only the
/// chip finds.
pub(super) fn unnamed((b, access): Stage<'_>) -> [Option<bool>; 2] {
    let pairs = |e: &StageHeapElem| {
        matches!(
            e,
            StageHeapElem::Pairs { .. } | StageHeapElem::RootPair { .. }
        )
    };
    let memory = |b: &Binding| b.memory && !access.bounded.iter().any(pairs);
    if access.unbounded_writes || b.is_some_and(|b| b.atomic_locks || memory(b)) {
        return [Some(true); 2];
    }
    let reads =
        |any: fn(&Binding) -> bool| (access.unbounded && b.is_none_or(any)).then_some(false);
    [
        reads(|b| b.unbounded_textures),
        reads(|b| b.unbounded_buffers),
    ]
}

/// When things were used: the last of the steps, or all of the passes ([`super::exact_fences`]).
pub(super) trait When: Copy + Default {
    fn and(self, other: Self) -> Self;
}

impl When for u32 {
    fn and(self, other: Self) -> Self {
        self.max(other)
    }
}

impl When for u128 {
    fn and(self, other: Self) -> Self {
        self | other
    }
}

/// When something was written, and read.
#[derive(Clone, Copy, Default)]
struct Last<W> {
    write: W,
    read: W,
}

impl<W: When> Last<W> {
    /// What a new access comes after.
    fn before(self, writes: bool) -> W {
        if writes {
            self.write.and(self.read)
        } else {
            self.write
        }
    }

    fn note(&mut self, when: W, writes: bool) {
        let last = if writes {
            &mut self.write
        } else {
            &mut self.read
        };
        *last = last.and(when);
    }
}

/// What was used so far, and when.
#[derive(Default)]
pub(super) struct Uses<W> {
    /// Where each named thing stands in `objects`.
    at: FxHashMap<Reach, usize>,
    /// Its uses, and the others that share bytes with it.
    objects: Vec<(Last<W>, Vec<usize>)>,
    ranges: Vec<(u64, u64, usize)>,
    /// What nothing names, and everything; textures, then buffers.
    any: [Last<W>; 2],
    all: [Last<W>; 2],
}

impl<W: When> Uses<W> {
    pub(super) fn clear(&mut self) {
        self.at.clear();
        self.objects.clear();
        self.ranges.clear();
        (self.any, self.all) = Default::default();
    }

    /// Adds `accesses` at the time that `when` makes of all they come after, and returns it.
    pub(super) fn add(&mut self, accesses: &[Access], when: impl FnOnce(W) -> W) -> W {
        let found: Vec<_> = accesses
            .iter()
            .map(|&(reach, writes)| (self.object(reach), usize::from(reach.is_buffer()), writes))
            .collect();
        let mut before = W::default();
        for &(object, kind, writes) in &found {
            before = before.and(match object {
                Some(n) => {
                    let (last, shared) = &self.objects[n];
                    let shared = shared.iter().map(|&s| self.objects[s].0);
                    let used = shared.chain([*last, self.any[kind]]);
                    used.map(|last| last.before(writes))
                        .fold(W::default(), W::and)
                }
                None => self.all[kind].before(writes),
            });
        }
        let when = when(before);
        for (object, kind, writes) in found {
            self.all[kind].note(when, writes);
            match object {
                Some(n) => self.objects[n].0.note(when, writes),
                None => self.any[kind].note(when, writes),
            }
        }
        when
    }

    /// Where a named thing stands in `objects`, from now on if it is new.
    fn object(&mut self, reach: Reach) -> Option<usize> {
        if matches!(reach, Reach::AnyTexture | Reach::AnyBuffer) {
            return None;
        }
        let new = self.objects.len();
        let at = *self.at.entry(reach).or_insert(new);
        if at == new {
            let mut shared = Vec::new();
            if let Reach::Bytes(start, end) = reach {
                for &(from, to, other) in &self.ranges {
                    if start < to && from < end {
                        shared.push(other);
                        self.objects[other].1.push(new);
                    }
                }
                self.ranges.push((start, end, new));
            }
            self.objects.push((Last::default(), shared));
        }
        Some(at)
    }
}

/// The steps of one pass, given wave by wave.
#[derive(Default)]
struct Steps {
    uses: Uses<u32>,
    /// The steps so far, and how many of them all that comes now waits for.
    count: u32,
    wall: u32,
}

impl Steps {
    fn clear(&mut self) {
        self.uses.clear();
        (self.count, self.wall) = (0, 0);
    }

    /// The step of the next wave, from 1 on.
    fn wave(&mut self, accesses: &[Access]) -> u32 {
        let wall = self.wall;
        let step = self.uses.add(accesses, |before| before.max(wall) + 1);
        self.count = self.count.max(step);
        step
    }
}

/// Puts commands of a pass that are in these steps together, step by step, each in its old order,
/// and gives each command after the first the barrier in front of it.
fn regroup<T, S>(of: &mut [u32], cmds: &mut [T], slots: &mut [S], barriers: &mut [BarrierBefore]) {
    let mut order: Vec<usize> = (0..of.len()).collect();
    order.sort_by_key(|&i| of[i]);
    let mut to = vec![0; of.len()];
    for (new, old) in order.into_iter().enumerate() {
        to[old] = new;
    }
    for i in 0..to.len() {
        while to[i] != i {
            let there = to[i];
            cmds.swap(i, there);
            slots.swap(i, there);
            to.swap(i, there);
        }
    }
    of.sort_unstable();
    // The strongest of them all: any two waves may now stand on either side.
    let between = barriers[1..]
        .iter()
        .fold(BarrierBefore::None, |all, &b| all.and(b));
    for (i, steps) in of.windows(2).enumerate() {
        barriers[i + 1] = if steps[0] == steps[1] {
            BarrierBefore::None
        } else {
            between
        };
    }
}

/// How often a pass is passed over once a look at it left out less than a wait for so many
/// accesses: most passes are chains, and naming what they use takes longer than their waits do.
pub(super) const PASSED_OVER: u8 = 63;
const ACCESSES_A_WAIT: usize = 128;
/// Shapes of passes noted at most.
const SHAPES: usize = 4096;

#[derive(Default)]
pub(super) struct ExactOrder {
    steps: Steps,
    accesses: Vec<Access>,
    /// How often a pass of these programs and barriers is still passed over.
    poor: FxHashMap<u64, u8>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Orders the compute passes of a submission: its commands, with their slots and barriers.
    /// `named`: what the title's barriers name, by the command each stands in front of.
    pub(super) fn exact_order(
        &self,
        cmds: &mut [&Cmd<B>],
        prep: &mut arena::PrepArena<B>,
        named: &[(usize, &Arc<[Named]>)],
    ) {
        let mode = mode();
        if mode == PrepMode::Off {
            return;
        }
        #[cfg(target_os = "macos")]
        let _timer = Timer::new(Metric::ExactOrder);
        let ExactOrder {
            steps,
            accesses,
            poor,
        } = &mut *self.exact_order.borrow_mut();
        // Asked once: all ranges of a pass must be compared by the same addresses.
        let aliases = self.memory.has_va_aliases();
        let mut left_out = 0;
        for group in &prep.groups {
            let &Group::Compute(a, b) = group else {
                continue;
            };
            let barriers = &mut prep.cmd_barriers;
            let waves = 1 + barriers[a + 1..b].iter().filter(|b| b.is_set()).count();
            if waves == 1 {
                continue;
            }
            let mut shape = FxHasher::default();
            for (cmd, barrier) in cmds[a..b].iter().zip(&barriers[a..b]) {
                let Cmd::Dispatch { pso, .. } = cmd else {
                    unreachable!()
                };
                shape.write_usize(Rc::as_ptr(pso) as usize + usize::from(barrier.is_set()));
            }
            let shape = shape.finish();
            if mode == PrepMode::On
                && let Some(turns @ 1..) = poor.get_mut(&shape)
            {
                *turns -= 1;
                continue;
            }
            steps.clear();
            let mut of = Vec::with_capacity(b - a);
            let (mut k, mut used) = (a, 0);
            while k < b {
                let rest = barriers[k + 1..b].iter();
                let end = k + 1 + rest.take_while(|b| !b.is_set()).count();
                if k > a && barriers[k] == BarrierBefore::Required {
                    steps.wall = steps.count;
                }
                accesses.clear();
                for (cmd, slot) in cmds[k..end].iter().zip(&prep.slots[k..end]) {
                    // The further records of an `ExecuteIndirect` use what its first does.
                    if slot.extra_buffer().is_none() {
                        self.uses_of(cmd, aliases, accesses);
                    }
                }
                used += accesses.len();
                let step = steps.wave(accesses);
                of.resize(end - a, step);
                k = end;
            }
            let left = waves - steps.count as usize;
            if used > left * ACCESSES_A_WAIT {
                if poor.len() == SHAPES {
                    poor.clear();
                }
                poor.insert(shape, PASSED_OVER);
            }
            left_out += left;
            if mode == PrepMode::Verify {
                self.check_steps(&cmds[a..b], a, &of, named, aliases);
                continue;
            }
            if left == 0 {
                continue;
            }
            let (cmds, slots) = (&mut cmds[a..b], &mut prep.slots[a..b]);
            regroup(&mut of, cmds, slots, &mut barriers[a..b]);
        }
        #[cfg(all(test, target_os = "macos"))]
        LEFT.set(left_out);
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::ExactOrderLeft, left_out as u64);
        #[cfg(not(target_os = "macos"))]
        let _ = left_out;
    }

    /// Adds what a draw writes as its targets to `out`: the same for all draws of a pass.
    pub(super) fn targets_of(&self, cmd: &Cmd<B>, out: &mut Vec<Access>) {
        if let Cmd::Draw { targets, .. } = cmd {
            for target in targets.color.iter().chain(&targets.depth) {
                self.whole(target, true, out);
            }
        }
    }

    /// Adds what command `cmd` reads and writes to `out`, but for a draw's targets. `aliases`:
    /// title memory may be mapped at more than one address.
    pub(super) fn uses_of(&self, cmd: &Cmd<B>, aliases: bool, out: &mut Vec<Access>) {
        self.command_uses::<false>(cmd, aliases, out, None);
    }

    /// With a table observer, stop before the pixel stage and report unresolved entries.
    pub(super) fn command_uses<const TRACE: bool>(
        &self,
        cmd: &Cmd<B>,
        aliases: bool,
        out: &mut Vec<Access>,
        mut early: Option<&mut dyn FnMut(&StageHeapElem)>,
    ) {
        let bytes = |at: u64, len: usize, writes: bool| {
            self.bytes(at, len as u64, aliases).map(|r| (r, writes))
        };
        let records = |first: &Option<u64>, count: &Option<(u64, u32)>, more: &(u32, u32)| {
            let len = more.0 as usize * more.1.saturating_sub(1) as usize;
            let len = len + indirect_size(cmd) as usize;
            let first = first.and_then(|at| bytes(at, len, false));
            first
                .into_iter()
                .chain(count.and_then(|(at, _)| bytes(at, 4, false)))
        };
        let (root, heaps) = match cmd {
            Cmd::Dispatch {
                groups,
                indirect: None,
                ..
            } if groups.contains(&0) => return,
            Cmd::Dispatch {
                root,
                heaps,
                indirect,
                count,
                records: more,
                ..
            } => {
                out.extend(records(indirect, count, more));
                (root, heaps)
            }
            Cmd::Draw {
                root,
                heaps,
                vertex,
                index,
                call,
                indirect,
                count,
                records: more,
                ..
            } => {
                out.extend(records(indirect, count, more));
                if !matches!(call, DrawCall::Mesh { .. }) {
                    let streams = vertex.iter().map(|&(_, at, len, _)| (at, len));
                    let streams = streams.chain(index.map(|(at, len, _)| (at, len)));
                    out.extend(streams.filter_map(|(at, len)| bytes(at, len as usize, false)));
                }
                (root, heaps)
            }
            Cmd::Copy { dst, src, len } => {
                out.extend(bytes(*src, *len, false));
                out.extend(bytes(*dst, *len, true));
                return;
            }
            Cmd::Fill { dst, len, .. } => {
                out.extend(bytes(*dst, *len, true));
                return;
            }
            Cmd::CopyTexture { src, dst, .. } => {
                self.whole(src, false, out);
                self.whole(dst, true, out);
                return;
            }
            Cmd::CopyBufferToTexture { src, len, dst, .. } => {
                out.extend(bytes(*src, *len, false));
                self.whole(dst, true, out);
                return;
            }
            Cmd::CopyTextureToBuffer { src, dst, len, .. } => {
                self.whole(src, false, out);
                out.extend(bytes(*dst, *len, true));
                return;
            }
            Cmd::Clear {
                color,
                depth,
                rects,
            } => {
                let color = color.iter().map(|(t, _)| t);
                for target in color.chain(depth.iter().map(|(t, ..)| t)) {
                    self.whole(target, true, out);
                }
                // The backend clears rectangles by way of textures of its own.
                out.extend(rects.as_ref().map(|_| (Reach::Texture(0), true)));
                return;
            }
            Cmd::Barrier(..) => return,
            #[cfg(target_os = "macos")]
            Cmd::Ambient { .. } | Cmd::Upscale { .. } | Cmd::Structures(_) => {
                out.extend(ANYWHERE);
                return;
            }
        };
        match stages(cmd) {
            Some(stages) => {
                for (b, access) in stages.into_iter().flatten() {
                    self.stage_uses::<TRACE>((b, access), root, heaps, aliases, out, &mut early);
                    if early.is_some() {
                        break;
                    }
                }
            }
            None => out.extend(ANYWHERE),
        }
    }

    /// Adds all of `texture` to `out`.
    pub(super) fn whole(&self, texture: &B::Texture, writes: bool, out: &mut Vec<Access>) {
        match self.backend.texture_id(texture) {
            Some(id) => out.push((Reach::Texture(id), writes)),
            // It shares the memory of a buffer.
            None => out.extend(ANYWHERE.map(|(reach, _)| (reach, writes))),
        }
    }

    /// Adds what a stage uses by its root arguments and the heaps.
    fn stage_uses<const TRACE: bool>(
        &self,
        (b, access): Stage<'_>,
        root: &[Option<Root<B>>],
        heaps: &HeapPair<B>,
        aliases: bool,
        out: &mut Vec<Access>,
        early: &mut Option<&mut dyn FnMut(&StageHeapElem)>,
    ) {
        let unnamed = unnamed((b, access));
        let kinds = [Reach::AnyTexture, Reach::AnyBuffer];
        out.extend(
            kinds
                .into_iter()
                .zip(unnamed)
                .filter_map(|(r, w)| Some((r, w?))),
        );
        if unnamed == [Some(true); 2] && early.is_none() {
            return;
        }
        for &(slot, view) in b.map_or(&[][..], |b| &b.views) {
            // The host's own table, and ray structures, which only passes of their own write.
            #[cfg(target_os = "macos")]
            let own =
                b.is_some_and(|b| super::super::rt::structure_of(&b.user_data, slot).is_some());
            #[cfg(not(target_os = "macos"))]
            let own = false;
            use baremetal_shader::emit::{VIEW_ENTRIES, VIEW_STRIDES};
            if own || matches!(slot, VIEW_ENTRIES | VIEW_STRIDES) {
                continue;
            }
            match (view, root.get(usize::from(slot))) {
                (View::Cbv, Some(Some(Root::View(at)))) => {
                    out.extend(self.bytes(*at, 65536, aliases).map(|r| (r, false)));
                }
                (view, _) => out.push((Reach::AnyBuffer, view == View::Uav)),
            }
        }
        for elem in &access.bounded {
            let (entry, writes) = match *elem {
                StageHeapElem::Pairs { writes } | StageHeapElem::RootPair { writes, .. } => {
                    if let Some(report) = early {
                        report(elem);
                    }
                    out.push((Reach::AnyBuffer, writes));
                    continue;
                }
                StageHeapElem::Table {
                    slot,
                    offset,
                    writes,
                } => match root.get(usize::from(slot)) {
                    Some(Some(Root::Table(h, at))) if h.kind == HeapKind::Resource => {
                        (Some((h, at + offset as usize)), writes)
                    }
                    _ => (None, writes),
                },
                StageHeapElem::Fixed { index, writes } => {
                    (heaps.0.as_ref().map(|h| (h, index as usize)), writes)
                }
            };
            let shown = entry.map(|(h, index)| self.shown(h, index, aliases, !TRACE));
            if let Some(report) = early
                && !matches!(
                    shown,
                    Some(Shows::Nothing | Shows::This(Reach::Texture(_) | Reach::Bytes(..)))
                )
            {
                report(elem);
            }
            match shown {
                Some(Shows::Nothing) => {}
                Some(Shows::This(reach)) => out.push((reach, writes)),
                Some(Shows::Unknown) | None => out.extend(ANYWHERE.map(|(r, _)| (r, writes))),
            }
        }
    }

    /// What entry `index` of a resource heap shows the shaders of this submission.
    fn shown(&self, h: &NativeHeap<B>, index: usize, aliases: bool, check: bool) -> Shows {
        if index >= h.count {
            return Shows::Unknown;
        }
        // The GPU writes the entry before the pass starts, from the title's own descriptor.
        let claimed = h.guest.borrow().claimed_range(index);
        if let Some((at, len)) = claimed {
            return self
                .bytes(at, len, aliases)
                .map_or(Shows::Nothing, Shows::This);
        }
        // The words decide between the kinds: notes on what the entry showed before can outlive it.
        let Some([gpu, texture, size]) = self.backend.argument_words(&h.heap, index) else {
            return Shows::Unknown;
        };
        if gpu == 0 {
            return match self.backend.entry_texture_id(&h.heap, h.owner(index)) {
                _ if texture == 0 => Shows::Nothing,
                Some(id) => Shows::This(Reach::Texture(id)),
                None => Shows::This(Reach::AnyTexture),
            };
        }
        if size == 0 {
            return Shows::Nothing;
        }
        let titled = h.title_views.borrow().get(&index).map(|v| (v.0, v.1));
        if check
            && names()
            && let Some((at, len)) = titled
        {
            self.check_noted(at, len, gpu);
        }
        let spanned = || {
            let ((start, len), _) = *h.spanned.borrow().get(&index)?;
            Some((start as u64, len as u64))
        };
        Shows::This(
            titled
                .or_else(spanned)
                .and_then(|(at, len)| self.bytes(at, len, aliases))
                .unwrap_or(Reach::AnyBuffer),
        )
    }

    /// `len` bytes of title memory from `at` on, if any. With `aliases` they are told by the memory
    /// itself, not by the address it is used at.
    fn bytes(&self, at: u64, len: u64, aliases: bool) -> Option<Reach> {
        let at = if aliases {
            let mapped = self.memory.with_linear_mapping(at, len, |_, ptr, _| ptr);
            match mapped {
                Some(ptr) => ptr as u64,
                None => return Some(Reach::AnyBuffer),
            }
        } else {
            at
        };
        (len != 0).then(|| Reach::Bytes(at, at.saturating_add(len)))
    }

    /// `verify`: whether the title's barriers inside a pass agree with the steps `of` its commands,
    /// the first of which is command `first` of the submission, and with what they were seen to use.
    pub(super) fn check_steps(
        &self,
        cmds: &[&Cmd<B>],
        first: usize,
        of: &[u32],
        named: &[(usize, &Arc<[Named]>)],
        aliases: bool,
    ) -> [u64; 2] {
        // `D3D12_BARRIER_ACCESS`: what a dispatch writes by, and what it reads by.
        let access = [0x10, 0x2 | 0x80 | 0x200];
        let kept = |i: usize, before| of[i] > before;
        let found = self.check_barriers(cmds, first, named, aliases, access, of, kept);
        #[cfg(target_os = "macos")]
        for (metric, n) in [Metric::ExactOrderMissing, Metric::ExactOrderUnseen]
            .into_iter()
            .zip(found)
        {
            frame_time::count(metric, n);
        }
        found
    }

    /// `verify`: how many of the title's barriers between `cmds`, the first of which is command
    /// `first` of the submission, a new order does not keep, and how many say of a resource that it
    /// is now written, or read, by `access` while no command was seen to do so. `of`: when each
    /// command runs; `kept`: whether one runs after all that ran then.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_barriers<W: When>(
        &self,
        cmds: &[&Cmd<B>],
        first: usize,
        named: &[(usize, &Arc<[Named]>)],
        aliases: bool,
        [written, read]: [u32; 2],
        of: &[W],
        kept: impl Fn(usize, W) -> bool,
    ) -> [u64; 2] {
        let inside = |at: usize| at.checked_sub(first).filter(|&at| at <= cmds.len());
        let named: Vec<_> = named
            .iter()
            .filter_map(|&(at, names)| Some((inside(at)?, names)))
            .collect();
        if named.is_empty() {
            return [0; 2];
        }
        let uses: Vec<Vec<Access>> = cmds
            .iter()
            .map(|cmd| {
                let mut uses = Vec::new();
                self.targets_of(cmd, &mut uses);
                self.uses_of(cmd, aliases, &mut uses);
                uses
            })
            .collect();
        // Where the title last named a resource, and what it is used for from there on.
        let mut since: FxHashMap<usize, (usize, u32)> = FxHashMap::default();
        let mut found = [0; 2];
        for (at, name) in named
            .iter()
            .flat_map(|&(at, names)| names.iter().map(move |n| (at, n)))
        {
            let memory = self.memory_of(name.resource, aliases);
            let using = |i: usize, writes: bool| {
                let met =
                    |&(reach, w): &Access| w == writes && memory.iter().any(|m| m.meets(reach));
                uses[i].iter().any(met)
            };
            if memory.is_empty() {
                continue;
            }
            if name.orders {
                let mut last = Last::default();
                for (i, &step) in of[..at].iter().enumerate() {
                    for writes in [false, true] {
                        if using(i, writes) {
                            last.note(step, writes);
                        }
                    }
                }
                let early = (at..cmds.len()).find(|&i| {
                    [false, true]
                        .iter()
                        .any(|&w| using(i, w) && !kept(i, last.before(w)))
                });
                if let Some(i) = early {
                    found[0] += 1;
                    disagrees("a barrier is not kept", cmds, at, i, name);
                }
            }
            if let Some((from, access)) = since.insert(name.resource, (at, name.after))
                && from < at
                && access & (written | read) != 0
                && !(from..at).any(|i| {
                    access & written != 0 && using(i, true) || access & read != 0 && using(i, false)
                })
            {
                found[1] += 1;
                disagrees("a use was not seen", cmds, from, at - 1, name);
            }
        }
        found
    }

    /// The memory of a title resource; of a depth texture, with that of its writable twin.
    fn memory_of(&self, resource: usize, aliases: bool) -> Vec<Reach> {
        match self.resources.borrow().get(&resource) {
            Some(&Res::Buffer(at, len)) => self.bytes(at, len, aliases).into_iter().collect(),
            Some(Res::Texture(texture)) => {
                let twin = self.twins.borrow().get(&resource).cloned().flatten();
                let planes = twin.iter().flat_map(|t| &t.planes).map(|p| &p.texture);
                [texture]
                    .into_iter()
                    .chain(planes)
                    .filter_map(|t| self.backend.texture_id(t))
                    .map(Reach::Texture)
                    .collect()
            }
            None => Vec::new(),
        }
    }

    /// `verify`: whether the range noted for a heap entry is the one it shows, at `gpu`.
    fn check_noted(&self, at: u64, len: u64, gpu: u64) {
        if let Ok(ResolvedView {
            buf,
            ptr,
            span: None,
            own: None,
        }) = self.resolve_view(at, len)
            && self.backend.gpu_address(&buf, ptr) != gpu
        {
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::ExactOrderStale, 1);
        }
    }
}

/// Names the first of what `verify` finds, with the programs from command `from` to `to`.
fn disagrees<B: GraphicsBackend>(
    what: &str,
    cmds: &[&Cmd<B>],
    from: usize,
    to: usize,
    name: &Named,
) {
    static TOLD: AtomicUsize = AtomicUsize::new(0);
    if TOLD.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    let programs: Vec<_> = cmds[from..=to]
        .iter()
        .filter_map(|cmd| match cmd {
            Cmd::Dispatch { pso, .. } => pso.binding.as_ref().map(|b| &*b.name),
            _ => None,
        })
        .take(8)
        .collect();
    tracing::warn!(from, to, ?name, ?programs, "exact order: {what}");
}

/// What an entry of a descriptor heap shows.
enum Shows {
    Nothing,
    This(Reach),
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;
    use Reach::*;

    /// The steps of waves with these accesses; `None`: a wall in front of the next one.
    fn steps(waves: &[Option<&[Access]>]) -> Vec<u32> {
        let mut steps = Steps::default();
        let mut of = Vec::new();
        for wave in waves {
            match wave {
                Some(accesses) => of.push(steps.wave(accesses)),
                None => steps.wall = steps.count,
            }
        }
        of
    }

    const R: bool = false;
    const W: bool = true;

    #[test]
    fn a_wave_comes_after_those_it_shares_memory_with_and_beside_the_others() {
        let (a, b, c) = (Texture(1), Texture(2), Texture(3));
        // Two chains the title wrote one after the other.
        let chains = [
            Some(&[(a, W)][..]),
            Some(&[(b, W)]),
            Some(&[(a, R), (c, W)]),
            Some(&[(b, R)]),
            Some(&[(c, R)]),
        ];
        assert_eq!(steps(&chains), [1, 1, 2, 2, 3]);
        // Reads overlap; a write waits for what reads the old contents, and for the last write.
        let again = [
            Some(&[(a, R)][..]),
            Some(&[(a, R)]),
            Some(&[(a, W)]),
            Some(&[(a, W)]),
        ];
        assert_eq!(steps(&again), [1, 1, 2, 3]);
        // Nothing passes a wall, needed or not.
        let wall = [
            Some(&[(a, W)][..]),
            Some(&[(b, W)]),
            None,
            Some(&[(c, W)]),
            Some(&[]),
        ];
        assert_eq!(steps(&wall), [1, 1, 2, 2]);
    }

    #[test]
    fn buffers_that_share_a_byte_are_ordered_however_they_are_viewed() {
        let (low, high) = (Bytes(0x1000, 0x2000), Bytes(0x2000, 0x3000));
        let (middle, all) = (Bytes(0x1ff0, 0x2010), Bytes(0, 0x1_0000));
        // The order they are first seen in does not matter.
        assert_eq!(
            steps(&[
                Some(&[(low, W)]),
                Some(&[(high, W)]),
                Some(&[(middle, R)]),
                Some(&[(low, W)]),
                Some(&[(high, R)]),
                Some(&[(all, W)]),
            ]),
            [1, 1, 2, 3, 2, 4]
        );
        assert_eq!(
            steps(&[Some(&[(all, R)]), Some(&[(low, W)]), Some(&[(high, W)])]),
            [1, 2, 2]
        );
        // An indirect record and a count are reads of their few bytes.
        let (args, count) = (Bytes(0x2f00, 0x2f0c), Bytes(0x2f10, 0x2f14));
        assert_eq!(
            steps(&[
                Some(&[(high, W)]),
                Some(&[(args, R)]),
                Some(&[(Bytes(0x2f0c, 0x2f10), W)]),
                Some(&[(count, W)]),
                Some(&[(count, R)]),
            ]),
            [1, 2, 2, 2, 3]
        );
    }

    #[test]
    fn what_nothing_names_waits_for_all_of_its_kind_and_all_of_its_kind_for_it() {
        let (texture, buffer) = (Texture(1), Bytes(0, 16));
        assert_eq!(
            steps(&[
                Some(&[(texture, W)]),
                Some(&[(AnyBuffer, R)]),
                Some(&[(buffer, W)]),
                Some(&[(AnyBuffer, R)]),
                Some(&[(AnyTexture, R)]),
                Some(&[(Texture(2), W)]),
                Some(&[(texture, R)]),
            ]),
            [1, 1, 2, 3, 2, 3, 2]
        );
        // A dispatch that may write anywhere stands alone.
        assert_eq!(
            steps(&[
                Some(&[(texture, R)]),
                Some(&ANYWHERE),
                Some(&[(buffer, R)]),
                Some(&[(texture, R)]),
                Some(&ANYWHERE),
            ]),
            [1, 2, 3, 3, 4]
        );
    }

    /// Against the definition, over random waves: accesses that clash stand in rising steps, and a
    /// wave above the first step clashes with one right below it.
    #[test]
    fn every_clash_is_ordered_and_no_wave_comes_later_than_it_must() {
        let clash = |(a, writes): Access, (b, also): Access| {
            (writes || also)
                && match (a, b) {
                    (Texture(a), Texture(b)) => a == b,
                    (Bytes(a, b), Bytes(c, d)) => a < d && c < b,
                    _ => a.is_buffer() == b.is_buffer(),
                }
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut reused = Steps::default();
        for _ in 0..400 {
            let waves: Vec<Vec<Access>> = (0..12)
                .map(|_| {
                    (0..below(5))
                        .map(|_| {
                            let from = below(40);
                            let reach = match below(20) {
                                0 => AnyTexture,
                                1 => AnyBuffer,
                                2..=9 => Texture(below(9) as usize),
                                _ => Bytes(from, from + 1 + below(6)),
                            };
                            (reach, below(3) == 0)
                        })
                        .collect()
                })
                .collect();
            reused.clear();
            let of: Vec<_> = waves.iter().map(|wave| reused.wave(wave)).collect();
            assert_eq!(reused.count, *of.iter().max().unwrap());
            let clashes = |i: usize, j: usize| {
                waves[i]
                    .iter()
                    .any(|&a| waves[j].iter().any(|&b| clash(a, b)))
            };
            for j in 0..waves.len() {
                let needs = |i: &usize| clashes(*i, j);
                let highest = (0..j).filter(needs).map(|i| of[i]).max().unwrap_or(0);
                assert_eq!(of[j], highest + 1, "wave {j} of {waves:?}");
            }
        }
    }

    #[test]
    fn commands_move_by_steps_and_the_strongest_barrier_stands_between_them() {
        use BarrierBefore::{None, Plain, PlainBuffers, Required, Title, TitleBuffers};
        let check = |of: &[u32], barriers: &[BarrierBefore], want: (&[usize], &[BarrierBefore])| {
            let mut of = of.to_vec();
            let mut cmds: Vec<_> = (0..of.len()).collect();
            let mut slots: Vec<_> = (0..of.len()).map(|i| i.to_string()).collect();
            let mut barriers = barriers.to_vec();
            regroup(&mut of, &mut cmds, &mut slots, &mut barriers);
            assert_eq!((&cmds[..], &barriers[..]), want);
            assert!(
                cmds.iter().map(usize::to_string).eq(slots),
                "slots moved along"
            );
        };
        // Waves of two, one, two and one command; the first keeps its place and its barrier.
        check(
            &[1, 1, 2, 1, 1, 2],
            &[Required, None, Plain, PlainBuffers, None, Plain],
            (
                &[0, 1, 3, 4, 2, 5],
                &[Required, None, None, None, Plain, None],
            ),
        );
        // A buffer becomes an indirect argument somewhere: it may be at any step now.
        check(
            &[1, 2, 1, 3, 2],
            &[None, Plain, TitleBuffers, Plain, Plain],
            (&[0, 2, 1, 4, 3], &[None, None, Title, None, Title]),
        );
        check(
            &[1, 2, 1],
            &[Title, PlainBuffers, PlainBuffers],
            (&[0, 2, 1], &[Title, None, PlainBuffers]),
        );
    }
}

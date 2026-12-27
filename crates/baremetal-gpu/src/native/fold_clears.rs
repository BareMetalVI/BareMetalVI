//! Clears done by the pass that draws next (`BAREMETAL_RENDER_FOLD_CLEARS`, #526). A clear of a
//! whole target is a render pass of its own, which stores the target for the next pass to load
//! again. Here the next pass that draws into the target clears it instead, as it loads it.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/list/metal.rs,
//! which holds a clear back until a pass opens on its target and runs it first when any other work
//! comes before that. Here other work may come in between, if it can't reach the target.

use super::super::command_verify::PrepMode;
use super::super::descriptor_trace::pixel_access;
use super::*;
use baremetal_backend::resources::{RenderPipelineDesc, StencilOp};

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    /// A test's own setting.
    pub(in crate::native) static FORCED: Cell<Option<PrepMode>> = const { Cell::new(None) };
}

/// Off with `BAREMETAL_FENCE_ON_BARRIER`: there a clear's pass can be the one that waits for the
/// title's barrier, for the passes after it too.
fn mode() -> PrepMode {
    #[cfg(all(test, target_os = "macos"))]
    if let Some(mode) = FORCED.get() {
        return mode;
    }
    #[cfg(target_os = "macos")]
    {
        use baremetal_core::{switch_on, switches};
        static LAUNCH: std::sync::LazyLock<PrepMode> =
            std::sync::LazyLock::new(|| PrepMode::read(&switches::RENDER_FOLD_CLEARS));
        let on = super::super::ab::Switch::FoldClears.enabled(*LAUNCH != PrepMode::Off);
        if on && !switch_on!(switches::FENCE_ON_BARRIER) {
            let verify = *LAUNCH == PrepMode::Verify;
            return if verify { *LAUNCH } else { PrepMode::On };
        }
    }
    PrepMode::Off
}

/// The depth and stencil planes in [`writes`], after a bit for each colour target.
const DEPTH: u16 = 1 << 8;
const STENCIL: u16 = 1 << 9;

/// The planes of its targets a pipeline can change. `outputs`: its pixel shader's
/// ([`state::pixel_targets`]).
pub(in crate::native) fn writes(desc: &RenderPipelineDesc<'_>, outputs: &[(u32, u8)]) -> u16 {
    let color = outputs
        .iter()
        .filter(|&&(at, mask)| {
            desc.color_state
                .get(at as usize)
                .is_some_and(|s| s.write_mask & mask != 0)
        })
        .fold(0, |bits, (at, _)| bits | 1 << at);
    let depth = desc.depth_test.is_some_and(|(write, _)| write);
    let stencil = desc.stencil.is_some_and(|s| {
        [(s.write_mask, s.front), (s.back_masks.1, s.back)]
            .iter()
            .any(|(mask, f)| *mask != 0 && [f.fail, f.depth_fail, f.pass] != [StencilOp::Keep; 3])
    });
    color | if depth { DEPTH } else { 0 } | if stencil { STENCIL } else { 0 }
}

/// A clear that needs no pass of its own.
pub(super) struct Fold {
    /// Its command.
    pub(super) clear: usize,
    /// It keeps its pass all the same, with a wrong value: the picture shows whatever sees the
    /// target too early. Both ways in one submission would mean drawing everything twice.
    pub(super) verify: bool,
    /// The first command of the pass that does it, and which attachment of that pass it clears
    /// (the depth target comes after the colour targets).
    pass: usize,
    attachment: usize,
}

/// Gives the pass that starts at command `first` the clears it does, or the wrong value it writes.
pub(super) fn apply<B: GraphicsBackend>(
    folds: &[Fold],
    first: usize,
    cmds: &[&Cmd<B>],
    pass: &mut RenderPass<'_, B>,
) {
    for fold in folds {
        if fold.clear == first {
            for target in &mut pass.color {
                target.clear = Some([1000.0, 0.0, 1000.0, 1.0]);
            }
            if let Some(target) = &mut pass.depth {
                target.clear = target.clear.map(|depth| (1.0 - depth) / 2.0);
                target.clear_stencil = target.clear_stencil.map(|stencil| !stencil);
            }
        } else if fold.pass == first {
            let Cmd::Clear { color, depth, .. } = cmds[fold.clear] else {
                unreachable!()
            };
            if let Some((_, value)) = color {
                pass.color[fold.attachment].clear = Some(*value);
            }
            if let (Some((_, depth, stencil)), Some(target)) = (depth, &mut pass.depth) {
                (target.clear, target.clear_stencil) = (*depth, *stencil);
            }
        }
    }
}

/// How a shader may get at a texture through the resource heap.
#[derive(PartialEq)]
enum Reach {
    Not,
    /// At an index nothing says.
    Unknown,
    /// Through an entry that shows it.
    Named,
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// The clears of a submission that a later pass of it does. `pre`: the copies made before each
    /// command ([`Self::twin_copies_before`]). `barriers`: the barrier in front of each.
    pub(super) fn fold_clears(
        &self,
        cmds: &[&Cmd<B>],
        groups: &[Group],
        pre: &[Vec<TwinCopy<B>>],
        barriers: &mut [BarrierBefore],
    ) -> Vec<Fold> {
        if mode() == PrepMode::Off {
            return Vec::new();
        }
        let folds: Vec<_> = (0..groups.len())
            .filter_map(|n| self.fold_clear(cmds, &groups[n..], pre))
            .collect();
        // Such a clear has no pass to tell its barrier (`BAREMETAL_CHECK_EARLY` asks): what comes
        // next does.
        for fold in folds.iter().filter(|f| !f.verify) {
            let before = std::mem::take(&mut barriers[fold.clear]);
            barriers[fold.clear + 1] = barriers[fold.clear + 1].and(before);
        }
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(
            baremetal_metal::frame_time::Metric::ClearsFolded,
            folds.len() as u64,
        );
        folds
    }

    /// Who does the clear `groups` starts with, if it is one: the first later pass that attaches
    /// the target. Nothing before that pass, nor the pass itself, may see that it was late.
    fn fold_clear(
        &self,
        cmds: &[&Cmd<B>],
        groups: &[Group],
        pre: &[Vec<TwinCopy<B>>],
    ) -> Option<Fold> {
        let (&Group::Clear(clear), later) = groups.split_first()? else {
            return None;
        };
        let Cmd::Clear {
            color,
            depth,
            rects: None,
        } = cmds[clear]
        else {
            return None;
        };
        let (target, planes) = match (color, depth) {
            (Some((t, _)), None) => (t, None),
            (None, Some((t, d, s))) => (t, Some(d.map_or(0, |_| DEPTH) | s.map_or(0, |_| STENCIL))),
            _ => return None,
        };
        let id = self.backend.texture_id(target)?;
        let is = |t: &Rc<B::Texture>| self.backend.texture_id(t) == Some(id);
        // Looked for first: many clears have no such pass, and all that follows takes longer.
        let (first, end, targets) =
            later
                .iter()
                .find_map(|group| match (group.span(), cmds[group.span().0]) {
                    ((first, end), Cmd::Draw { targets, .. }) => targets
                        .color
                        .iter()
                        .chain(&targets.depth)
                        .any(is)
                        .then_some((first, end, targets)),
                    _ => None,
                })?;
        let attachments: Vec<&B::Texture> = targets
            .color
            .iter()
            .chain(&targets.depth)
            .map(|t| &**t)
            .collect();
        let attachment = self.backend.clearable_attachment(target, &attachments)?;
        let copied =
            |(t, ..): &TwinCopy<B>| is(&t.depth) || t.planes.iter().any(|p| is(&p.texture));
        if pre
            .iter()
            .take(first + 1)
            .skip(clear + 1)
            .flatten()
            .any(copied)
            || cmds[clear + 1..first].iter().any(|cmd| self.uses(cmd, id))
        {
            return None;
        }
        // A draw that reads the target would find the values of before the clear. At an index
        // nothing says, D3D12 lets it read no plane that it also writes.
        let cleared = planes.unwrap_or(1 << attachment);
        let blind = |cmd: &&Cmd<B>| match cmd {
            Cmd::Draw {
                root,
                binding: Some(b),
                heaps,
                ..
            } => match self.reach(Some(b), root, heaps, id) {
                Reach::Not => true,
                Reach::Unknown => b.writes & cleared == cleared,
                Reach::Named => false,
            },
            _ => false,
        };
        cmds[first..end].iter().all(blind).then_some(Fold {
            clear,
            verify: mode() == PrepMode::Verify,
            pass: first,
            attachment,
        })
    }

    /// Whether `cmd` may read or write texture `id`, in any mip or slice; for a draw, through its
    /// shaders.
    fn uses(&self, cmd: &Cmd<B>, id: usize) -> bool {
        let is = |t: &Rc<B::Texture>| self.backend.texture_id(t) == Some(id);
        match cmd {
            Cmd::Dispatch {
                root, pso, heaps, ..
            } => self.reach(pso.binding.as_ref(), root, heaps, id) != Reach::Not,
            Cmd::Draw {
                root,
                binding,
                heaps,
                ..
            } => self.reach(binding.as_deref(), root, heaps, id) != Reach::Not,
            Cmd::Clear { color, depth, .. } => {
                color.as_ref().is_some_and(|c| is(&c.0)) || depth.as_ref().is_some_and(|d| is(&d.0))
            }
            Cmd::CopyTexture { src, dst, .. } => is(src) || is(dst),
            Cmd::CopyBufferToTexture { dst: t, .. } | Cmd::CopyTextureToBuffer { src: t, .. } => {
                is(t)
            }
            // Title memory: a texture with an id has its own.
            Cmd::Copy { .. } | Cmd::Fill { .. } | Cmd::Barrier(..) => false,
            // They look their textures up when they run.
            #[cfg(target_os = "macos")]
            Cmd::Ambient { .. } | Cmd::Upscale { .. } => true,
            // Reads geometry, writes structures.
            #[cfg(target_os = "macos")]
            Cmd::Structures(_) => false,
        }
    }

    fn reach(
        &self,
        binding: Option<&Binding>,
        root: &[Option<Root<B>>],
        heaps: &HeapPair<B>,
        id: usize,
    ) -> Reach {
        let Some(b) = binding else {
            return Reach::Unknown;
        };
        let pixel = pixel_access(b);
        // Textures at indices a shader computes, or of mesh passes the binding doesn't describe.
        let mut unknown = b.split_mesh
            || b.effective_unbounded_textures()
            || pixel.is_some_and(|a| a.unbounded)
                && b.ps
                    .as_ref()
                    .is_none_or(|p| p.effective_unbounded_textures());
        for elem in [Some(&b.heap_access), pixel]
            .into_iter()
            .flatten()
            .flat_map(|a| &a.bounded)
        {
            let entry = match *elem {
                StageHeapElem::Table { slot, offset, .. } => match root.get(usize::from(slot)) {
                    Some(Some(Root::Table(h, at))) if h.kind == HeapKind::Resource => {
                        Some((h, at + offset as usize))
                    }
                    _ => None,
                },
                StageHeapElem::Fixed { index, .. } => heaps.0.as_ref().map(|h| (h, index as usize)),
                // Views of buffers.
                StageHeapElem::Pairs { .. } | StageHeapElem::RootPair { .. } => continue,
            };
            match entry {
                Some((h, index))
                    if self.backend.entry_texture_id(&h.heap, h.owner(index)) == Some(id) =>
                {
                    return Reach::Named;
                }
                Some(_) => {}
                None => unknown = true,
            }
        }
        if unknown { Reach::Unknown } else { Reach::Not }
    }
}

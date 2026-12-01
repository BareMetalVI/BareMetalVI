//! Folding a whole-target clear into the load action of the render pass that follows it
//! (`BAREMETAL_RENDER_FOLD_CLEARS`, off by default; B2.1, #745).
//!
//! A clear of a render target that the next draw pass of the same submission also draws into costs
//! a render pass with no draws: about 59 of them a frame, 2.45 ms of GPU (B1.1). Metal clears the
//! same pixels in that pass's load action instead, which the backend already honours
//! (`ColorTarget::clear`, `DepthTarget::clear`/`clear_stencil`). [`fold`] decides it on the kept
//! commands and their groups alone, [`patch`] fills the clear into the pass the host built.

use super::host::Group;
use super::list::Cmd;
use baremetal_backend::resources::{GraphicsBackend, RenderPass};
use std::rc::Rc;

/// Whether a whole-target clear folds into the load action of the pass after it.
pub(super) fn on() -> bool {
    let on = baremetal_core::switches::RENDER_FOLD_CLEARS.on();
    #[cfg(target_os = "macos")]
    let on = super::ab::Switch::FoldClears.enabled(on);
    on
}

/// The textures `cmd` clears (its colour target and its depth target, `None` where it has none),
/// and whether it clears rectangles rather than the whole target.
///
/// A rectangle clear, the staged whole-rect clear of an unordered access view included
/// (`glue::clear_unordered`), is never folded: a load action clears every pixel.
fn cleared<B: GraphicsBackend>(cmd: &Cmd<B>) -> Option<([Option<&Rc<B::Texture>>; 2], bool)> {
    match cmd {
        Cmd::Clear {
            color,
            depth,
            rects,
        } => Some((
            [
                color.as_ref().map(|(texture, _)| texture),
                depth.as_ref().map(|(texture, _, _)| texture),
            ],
            rects.is_some(),
        )),
        _ => None,
    }
}

/// The render targets `cmd` draws into.
fn drawn<B: GraphicsBackend>(cmd: &Cmd<B>) -> Option<(&[Rc<B::Texture>], Option<&Rc<B::Texture>>)> {
    match cmd {
        Cmd::Draw { targets, .. } => Some((&targets.color, targets.depth.as_ref())),
        _ => None,
    }
}

/// `groups`, with each clear directly before a draw pass on the same targets folded into that
/// pass as `Group::ClearedRender`, and how many clears folded.
///
/// A clear folds only when it clears whole targets, `cut` lets it and the draws start together (a
/// pass ending between them, a dropped command and a twin copy all set `cut`), every target it
/// clears is a target of the draws, and no clear between it and the draws writes one of its
/// textures: of two clears of a texture only the last folds, since a load action clears the whole
/// target. A clear that does not fold stays `Group::Clear`, in its place before the pass.
pub(super) fn fold<B: GraphicsBackend>(
    cmds: &[&Cmd<B>],
    cut: &[bool],
    groups: Vec<Group>,
) -> (Vec<Group>, u64) {
    let mut out: Vec<Group> = Vec::with_capacity(groups.len());
    let mut folded = 0u64;
    for group in groups {
        let Group::Render(a, b) = group else {
            out.push(group);
            continue;
        };
        let (color, depth) = drawn(cmds[a]).expect("a render group starts with a draw");
        // The clears directly before this pass in the group order: nothing else sits between.
        let mut start = out.len();
        while start > 0 && matches!(out[start - 1], Group::Clear(_)) {
            start -= 1;
        }
        let run: Vec<usize> = (start..out.len())
            .map(|at| match out[at] {
                Group::Clear(k) => k,
                _ => unreachable!(),
            })
            .collect();
        // Textures a clear nearer the pass writes: only the last clear of a texture folds.
        let mut claimed: Vec<&Rc<B::Texture>> = Vec::new();
        let mut clears: Vec<usize> = Vec::new();
        for &k in run.iter().rev() {
            let Some((targets, rects)) = cleared(cmds[k]) else {
                unreachable!()
            };
            let fits = !cut[a]
                && !rects
                && !cut[k]
                && targets
                    .iter()
                    .flatten()
                    .all(|t| !claimed.iter().any(|c| Rc::ptr_eq(c, t)))
                && targets[0].is_none_or(|t| color.iter().any(|x| Rc::ptr_eq(x, t)))
                && targets[1].is_none_or(|t| depth.is_some_and(|x| Rc::ptr_eq(x, t)));
            if fits {
                clears.push(k);
                folded += 1;
            }
            claimed.extend(targets.iter().flatten().copied());
        }
        if clears.is_empty() {
            out.push(Group::Render(a, b));
            continue;
        }
        clears.sort_unstable();
        out.truncate(start);
        // The clears that stay keep their order, ahead of the pass they did not join.
        for k in run {
            if !clears.contains(&k) {
                out.push(Group::Clear(k));
            }
        }
        out.push(Group::ClearedRender { clears, a, b });
    }
    (out, folded)
}

/// Fills the load actions of a folded pass: each of `clears` clears its own targets through the
/// pass's attachments, and the pass keeps the earliest folded clear's barrier as well as its own.
pub(super) fn patch<B: GraphicsBackend>(
    pass: &mut RenderPass<'_, B>,
    clears: &[usize],
    cmds: &[&Cmd<B>],
    cmd_barriers: &[bool],
) {
    for &k in clears {
        let Cmd::Clear { color, depth, .. } = cmds[k] else {
            continue;
        };
        if let Some((texture, value)) = color {
            for target in &mut pass.color {
                if std::ptr::eq(target.texture, &**texture) {
                    target.clear = Some(*value);
                }
            }
        }
        if let Some((texture, depth, stencil)) = depth
            && let Some(target) = &mut pass.depth
            && std::ptr::eq(target.texture, &**texture)
        {
            target.clear = *depth;
            target.clear_stencil = *stencil;
        }
    }
    if let Some(k) = clears.iter().min() {
        pass.barrier_before |= cmd_barriers[*k];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::list::Targets;
    use crate::native::vertex_tests::Capture;
    use baremetal_backend::resources::{
        ClearRect, ColorTarget, DepthTarget, DrawCall, DrawState, Format, RenderPass, TextureDesc,
        Topology,
    };

    /// A target of a clear or a draw.
    type Tex = TextureDesc;

    fn tex() -> Rc<Tex> {
        Rc::new(TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
    }

    fn clear(
        color: Option<&Rc<Tex>>,
        depth: Option<&Rc<Tex>>,
        whole: bool,
        stencil: Option<u8>,
    ) -> Cmd<Capture> {
        Cmd::Clear {
            color: color.map(|t| (Rc::clone(t), [1.0, 0.0, 0.0, 1.0])),
            depth: depth.map(|t| (Rc::clone(t), Some(1.0), stencil)),
            rects: (!whole).then(|| {
                Rc::from(
                    &[ClearRect {
                        left: 0,
                        top: 0,
                        right: 4,
                        bottom: 4,
                    }][..],
                )
            }),
        }
    }

    /// A whole-target clear of `color` and/or `depth`.
    fn whole(color: Option<&Rc<Tex>>, depth: Option<&Rc<Tex>>) -> Cmd<Capture> {
        clear(color, depth, true, None)
    }

    fn draw(color: &[Rc<Tex>], depth: Option<&Rc<Tex>>) -> Cmd<Capture> {
        Cmd::Draw {
            pso: Rc::new(()),
            binding: None,
            topology: Topology::Triangles,
            root: Vec::new(),
            heaps: (None, None),
            targets: Targets {
                color: color.to_vec(),
                depth: depth.map(Rc::clone),
            },
            vertex: Vec::new(),
            index: None,
            state: DrawState::default(),
            call: DrawCall::Rects,
            indirect: None,
            count: None,
            records: (0, 1),
        }
    }

    /// The groups in words, for one readable assertion: `clear0` and `clears0in1..2`.
    fn shape(groups: &[Group]) -> String {
        let one = |g: &Group| match g {
            Group::Clear(k) => format!("clear{k}"),
            Group::Render(a, b) => format!("render{a}..{b}"),
            Group::ClearedRender { clears, a, b } => format!(
                "clears{}in{a}..{b}",
                clears
                    .iter()
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            Group::Compute(..) => "compute".to_string(),
            Group::Blit(..) => "blit".to_string(),
            #[cfg(target_os = "macos")]
            Group::Ambient(..) => "ambient".to_string(),
        };
        groups.iter().map(one).collect::<Vec<_>>().join(" ")
    }

    /// [`fold`] over `cmds`.
    fn folded(cmds: &[Cmd<Capture>], cut: &[bool], groups: &[Group]) -> (Vec<Group>, u64) {
        let cmds: Vec<&Cmd<Capture>> = cmds.iter().collect();
        fold(&cmds, cut, groups.to_vec())
    }

    /// A pass that draws into `color` and `depth` with no clear set on either.
    fn pass<'a>(color: &[&'a Tex], depth: Option<&'a Tex>) -> RenderPass<'a, Capture> {
        RenderPass {
            color: color
                .iter()
                .map(|&texture| ColorTarget {
                    texture,
                    clear: None,
                })
                .collect(),
            depth: depth.map(|texture| DepthTarget {
                texture,
                clear: None,
                clear_stencil: None,
            }),
            draws: Vec::new(),
            barrier_before: false,
        }
    }

    #[test]
    fn a_colour_clear_of_a_drawn_target_folds_into_its_pass() {
        let x = tex();
        let cmds = [whole(Some(&x), None), draw(&[Rc::clone(&x)], None)];
        let (groups, n) = folded(
            &cmds,
            &[false, false],
            &[Group::Clear(0), Group::Render(1, 2)],
        );
        assert_eq!(shape(&groups), "clears0in1..2");
        assert_eq!(n, 1);
    }

    #[test]
    fn a_clear_of_another_target_stays_its_own_pass_before_the_draws() {
        let (x, y) = (tex(), tex());
        let cmds = [whole(Some(&x), None), draw(&[Rc::clone(&y)], None)];
        let (groups, n) = folded(
            &cmds,
            &[false, false],
            &[Group::Clear(0), Group::Render(1, 2)],
        );
        assert_eq!(shape(&groups), "clear0 render1..2");
        assert_eq!(n, 0);
    }

    #[test]
    fn a_rect_clear_never_folds() {
        let x = tex();
        let cmds = [
            clear(Some(&x), None, false, None),
            draw(&[Rc::clone(&x)], None),
        ];
        let (groups, n) = folded(
            &cmds,
            &[false, false],
            &[Group::Clear(0), Group::Render(1, 2)],
        );
        assert_eq!(shape(&groups), "clear0 render1..2");
        assert_eq!(n, 0);
    }

    #[test]
    fn a_cut_before_the_draws_or_the_clear_stops_the_fold() {
        let x = tex();
        let cmds = [whole(Some(&x), None), draw(&[Rc::clone(&x)], None)];
        for cut in [[false, true], [true, false]] {
            let (groups, n) = folded(&cmds, &cut, &[Group::Clear(0), Group::Render(1, 2)]);
            assert_eq!(shape(&groups), "clear0 render1..2", "cut {cut:?}");
            assert_eq!(n, 0, "cut {cut:?}");
        }
    }

    #[test]
    fn a_clear_of_a_target_the_draws_do_not_use_stays_out_of_the_pass() {
        let (color, depth) = (tex(), tex());
        let cmds = [
            whole(Some(&color), Some(&depth)),
            draw(&[Rc::clone(&color)], None),
        ];
        let (groups, n) = folded(
            &cmds,
            &[false, false],
            &[Group::Clear(0), Group::Render(1, 2)],
        );
        assert_eq!(
            shape(&groups),
            "clear0 render1..2",
            "the depth plane would not be cleared"
        );
        assert_eq!(n, 0);

        let cmds = [
            whole(Some(&color), Some(&depth)),
            draw(&[Rc::clone(&color)], Some(&depth)),
        ];
        let (groups, n) = folded(
            &cmds,
            &[false, false],
            &[Group::Clear(0), Group::Render(1, 2)],
        );
        assert_eq!(shape(&groups), "clears0in1..2");
        assert_eq!(n, 1);
    }

    #[test]
    fn the_clears_fill_the_planes_they_clear_and_the_first_one_s_barrier() {
        let (color, depth) = (tex(), tex());
        // A colour clear and a depth clear of the same pass, neither of the other's plane.
        let cmds = [whole(Some(&color), None), whole(None, Some(&depth))];
        let mut pass = pass(&[&color], Some(&depth));
        patch(
            &mut pass,
            &[0, 1],
            &cmds.iter().collect::<Vec<_>>(),
            &[true, false],
        );
        let value = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(pass.color[0].clear, Some(value), "the colour plane");
        let target = pass.depth.as_ref().expect("a depth attachment");
        assert_eq!((target.clear, target.clear_stencil), (Some(1.0), None));
        assert!(
            pass.barrier_before,
            "the first folded clear's barrier reached the pass"
        );
    }

    #[test]
    fn a_stencil_clear_sets_the_stencil_plane_only() {
        let depth = tex();
        let cmds = [Cmd::Clear {
            color: None,
            depth: Some((Rc::clone(&depth), None, Some(9))),
            rects: None,
        }];
        let mut pass = pass(&[], Some(&depth));
        patch(&mut pass, &[0], &[&cmds[0]], &[false]);
        let target = pass.depth.as_ref().expect("a depth attachment");
        assert_eq!((target.clear, target.clear_stencil), (None, Some(9)));
        assert!(!pass.barrier_before);
    }

    #[test]
    fn of_two_clears_of_one_texture_only_the_last_folds() {
        let x = tex();
        let cmds = [
            whole(Some(&x), None),
            whole(Some(&x), None),
            draw(&[Rc::clone(&x)], None),
        ];
        let (groups, n) = folded(
            &cmds,
            &[false, false, false],
            &[Group::Clear(0), Group::Clear(1), Group::Render(2, 3)],
        );
        assert_eq!(shape(&groups), "clear0 clears1in2..3");
        assert_eq!(n, 1);
    }
}

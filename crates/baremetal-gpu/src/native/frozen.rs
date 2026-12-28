//! What a submission's passes are made of once its commands are prepared ([`Parts`]), and the one
//! place that makes them ([`Parts::build`]).
//!
//! `execute` makes them itself. With `BAREMETAL_ENCODE_SUBMISSION` it goes on without them: the parts
//! are frozen ([`Frozen`]), and the encode thread makes the passes when it comes to them
//! (`GraphicsBackend::submit_passes_later`). That thread only looks at the parts: an `Rc`'s count and
//! what is in a cell belong to the submitting thread, and the host it does not know at all. So what
//! takes a look into the host's tables is decided before ([`NativeHost::choose`]), nothing in the
//! parts changes while they are away, and they come back to be dropped ([`NativeHost::take_back`]).

use super::super::{
    ab, light_layers, list::Named, metalfx, value_writes, vertex_stride, whole_wires,
};
use super::arena::{Lists, PassSlabs, PrepArena, ReusableVec};
use super::exact_fences::{Cut, vertex_wait_trace};
use super::fold_clears::{self, Fold};
use super::*;
use std::any::Any;
use std::sync::Mutex;

/// The submissions that can be away at once: two pictures of the title's. The next waits for the
/// oldest of them.
pub(super) const MOST: usize = 16;

/// A submission's commands, prepared and cut into groups, and what was decided about their passes.
pub(super) struct Parts<'a, B: GraphicsBackend> {
    pub(super) cmds: Vec<&'a Cmd<B>>,
    pub(super) prep: PrepArena<B>,
    /// The twin copies before each command; empty if there are none.
    pub(super) pre: Vec<Vec<TwinCopy<B>>>,
    pub(super) chosen: Chosen<B>,
}

/// What making the passes would have to ask the host.
pub(super) struct Chosen<B: GraphicsBackend> {
    folds: Vec<Fold>,
    /// The dispatches that run the second form of their program, by command.
    second: Vec<(usize, Rc<ComputePso<B>>)>,
    strides: Rc<vertex_stride::Forms<B::RenderPipeline>>,
    layers: Option<Rc<light_layers::Forms<B::RenderPipeline>>>,
    wires: Option<Rc<light_layers::Forms<B::RenderPipeline>>>,
    /// By group, as the two below: one that is not here has no pass.
    ambient: Vec<(usize, AmbientPass<Rc<B::Texture>>)>,
    upscale: Vec<(usize, UpscalePass<Rc<B::Texture>>)>,
    structures: Vec<(usize, Rc<dyn Any>)>,
    title_upscale: Vec<(usize, TitleUpscale<B>)>,
    track_hazards: bool,
    va_aliases: bool,
    guest_descriptors: bool,
}

fn of<T>(made: &[(usize, T)], group: usize) -> Option<&T> {
    made.iter().find(|(n, _)| *n == group).map(|(_, made)| made)
}

/// The heaps a command runs with: its preparation's in place of a resource heap the title did not
/// bind.
fn heaps_of<'p, B: GraphicsBackend>(prep: &'p Prep<B>, bound: &'p HeapPair<B>) -> Heaps<'p, B> {
    match &prep.heap {
        Some(m) => Heaps {
            resource: Some(&m.heap),
            ..heaps(bound)
        },
        None => heaps(bound),
    }
}

impl<B: GraphicsBackend> Parts<'_, B> {
    pub(super) fn cut<'c>(&'c self, named: &'c [(usize, &'c Arc<[Named]>)]) -> Cut<'c, B> {
        Cut {
            cmds: &self.cmds,
            slots: &self.prep.slots,
            barriers: &self.prep.cmd_barriers,
            groups: &self.prep.groups,
            pre: &self.pre,
            named,
        }
    }

    /// By group: whether twin copies come before it, in a pass of their own, and whether it is a pass.
    fn outline(&self) -> impl Iterator<Item = [bool; 2]> + '_ {
        let chosen = &self.chosen;
        self.prep.groups.iter().enumerate().map(move |(n, group)| {
            let first = group.span().0;
            let made = match group {
                Group::Ambient(_) => of(&chosen.ambient, n).is_some(),
                Group::Upscale(_) => of(&chosen.upscale, n).is_some(),
                Group::Structures(_) => of(&chosen.structures, n).is_some(),
                _ => !chosen.folds.iter().any(|f| f.clear == first && !f.verify),
            };
            [self.pre.get(first).is_some_and(|c| !c.is_empty()), made]
        })
    }

    /// How many passes [`Self::build`] makes.
    pub(super) fn passes(&self) -> usize {
        self.outline().flatten().filter(|&is| is).count()
    }

    /// Of a submission that failed so: gives each twin whose copy never ran back to the side newer
    /// before its first such copy, so a later use copies again (#20). A lost write with no copy
    /// before it costs at most a needless copy. `late`: commands since then may have gone by the copy.
    /// A twin one of them wrote stays as it is.
    pub(super) fn not_copied(&self, f: &SubmitFailure, late: bool) {
        let mut back: Vec<&Rc<Twin<B>>> = vec![];
        let mut pass = 0;
        for (group, [copies, made]) in self.prep.groups.iter().zip(self.outline()) {
            if copies && !(f.committed && !f.refused.contains(&pass)) {
                for (t, _, was) in &self.pre[group.span().0] {
                    if !back.iter().any(|b| Rc::ptr_eq(b, t)) {
                        if !late || t.newer.get() == twin::BOTH {
                            t.newer.set(*was);
                        }
                        back.push(t);
                    }
                }
            }
            pass += usize::from(copies) + usize::from(made);
        }
    }

    /// Whether the encode thread can make all of these passes.
    fn can_go(&self) -> bool {
        !vertex_wait_trace::enabled()
            && self.prep.groups.iter().all(|group| match group {
                Group::Ambient(_) | Group::Upscale(_) | Group::TitleUpscale(_) => false,
                Group::Clear(k) => !matches!(self.cmds[*k], Cmd::Clear { rects: Some(_), .. }),
                _ => true,
            })
    }

    /// The heaps the passes name, each once.
    fn heaps(&self) -> Vec<&B::Heap> {
        let mut out: Vec<&B::Heap> = Vec::new();
        for (cmd, slot) in self.cmds.iter().zip(&self.prep.slots) {
            if let Cmd::Dispatch { heaps: h, .. } | Cmd::Draw { heaps: h, .. } = cmd {
                let Heaps { resource, sampler } = heaps_of(&self.prep.preps[slot.prep], h);
                for heap in [resource, sampler].into_iter().flatten() {
                    if !out.iter().any(|h| std::ptr::eq(*h, heap)) {
                        out.push(heap);
                    }
                }
            }
        }
        out
    }

    /// The fills among the passes, in order.
    fn fills(&self) -> impl Iterator<Item = BlitOp<'_, B>> {
        let blits = self.prep.groups.iter().filter_map(|group| match group {
            Group::Blit(a, b) => Some(*a..*b),
            _ => None,
        });
        blits.flatten().filter_map(|k| self.fill(k))
    }

    /// The `n`th buffer of command `k`, a copy.
    fn copied(&self, k: usize, n: usize) -> (&B::Buffer, *const u8) {
        let first = self.prep.preps[self.prep.slots[k].prep].blit.0;
        let (buffer, at) = &self.prep.prep_blit[first + n];
        (buffer, *at)
    }

    fn fill(&self, k: usize) -> Option<BlitOp<'_, B>> {
        let Cmd::Fill { len, value, .. } = self.cmds[k] else {
            return None;
        };
        Some(BlitOp::Fill {
            dst: self.copied(k, 0),
            len: *len,
            value: *value,
        })
    }

    fn blit(&self, k: usize) -> BlitOp<'_, B> {
        match self.cmds[k] {
            Cmd::Copy { len, .. } => BlitOp::Copy {
                src: self.copied(k, 0),
                dst: self.copied(k, 1),
                len: *len,
            },
            Cmd::CopyTexture {
                src,
                src_mip,
                src_slice,
                src_origin,
                size,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
            } => BlitOp::CopyTexture {
                src,
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst,
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Cmd::CopyBufferToTexture {
                len,
                row_pitch,
                slice_pitch,
                size,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
                ..
            } => BlitOp::CopyBufferToTexture {
                src: self.copied(k, 0),
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
                size: *size,
                dst,
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Cmd::CopyTextureToBuffer {
                src,
                src_mip,
                src_slice,
                src_origin,
                size,
                len,
                row_pitch,
                slice_pitch,
                ..
            } => BlitOp::CopyTextureToBuffer {
                src,
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: self.copied(k, 0),
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
            },
            _ => self.fill(k).expect("no other command is in a blit pass"),
        }
    }

    /// Makes the passes and gives them to `run`, with the first pass of each group. `buffers` start
    /// with those of `prep_bufs`.
    pub(super) fn build<R>(
        &self,
        buffers: &[&B::Buffer],
        lists: &mut Lists,
        slabs: &mut PassSlabs,
        run: impl FnOnce(&[Pass<'_, B>], &[usize]) -> R,
    ) -> R {
        let cmds = &self.cmds;
        let PrepArena {
            prep_vertex,
            preps,
            root_bytes,
            root_spans,
            slots,
            heap_ranges,
            root_cbv_reads,
            cmd_barriers,
            groups,
            ..
        } = &self.prep;
        let chosen = &self.chosen;
        let (guest_descriptors, va_aliases) = (chosen.guest_descriptors, chosen.va_aliases);
        let Lists {
            compute_spans,
            root_views,
            root_view_spans,
            dispatches: dispatch_slab,
            draws: draw_slab,
            streams: stream_slab,
        } = lists;
        compute_spans.clear();
        root_views.clear();
        root_view_spans.clear();
        // The argument blocks of a preparation: its own, and the pixel stage's.
        let blocks = |prep: usize| {
            let (start, end, pixel_end) = root_spans[prep];
            (
                &root_bytes[start..end],
                pixel_end.map(|pixel_end| &root_bytes[end..pixel_end]),
            )
        };
        if chosen.track_hazards {
            for (cmd, slot) in cmds.iter().zip(slots.iter()) {
                let binding = match cmd {
                    Cmd::Dispatch { pso, .. } => pso.binding.as_ref(),
                    _ => None,
                };
                let start = root_views.len();
                let known = binding.is_some_and(|b| {
                    b.heap_access
                        .bound_root_pairs_into(blocks(slot.prep).0, root_views)
                });
                root_view_spans.push(known.then_some((start, root_views.len())));
            }
        }
        // Single flat `dispatches` slab replaces `Vec<Vec<Dispatch>>`.
        let mut dispatches: Vec<Dispatch<'_, B>> = dispatch_slab.take_as();
        compute_spans.reserve(groups.len());
        let mut second = chosen.second.iter().peekable();
        for g in groups.iter() {
            let start = dispatches.len();
            if let Group::Compute(..) | Group::TitleUpscale(_) = g {
                for k in g.span().0..g.span().1 {
                    let Cmd::Dispatch {
                        pso,
                        heaps: h,
                        groups: g_cnt,
                        ..
                    } = cmds[k]
                    else {
                        unreachable!()
                    };
                    let entry = &slots[k];
                    let prep = &preps[entry.prep];
                    let views = root_view_spans.get(k).copied().flatten();
                    // Both forms bind what the first does.
                    let second = second.next_if(|(at, _)| *at == k).map(|(_, second)| second);
                    dispatches.push(Dispatch {
                        pipeline: &second.unwrap_or(pso).pso,
                        root: blocks(entry.prep).0,
                        resources: &buffers[prep.bufs.0..prep.bufs.1],
                        heaps: heaps_of(prep, h),
                        heap_access: HeapAccess {
                            all_stages: prep.heap_all_stages,
                            all_writes: prep.heap_all_writes,
                            ranges: &heap_ranges[prep.heap_ranges.0..prep.heap_ranges.1],
                            ranges_complete: prep.heap_ranges_complete,
                            guest_descriptors,
                            buffer_only: pso.binding.as_ref().is_some_and(|b| b.buffer_only),
                            unbounded_buffers: pso
                                .binding
                                .as_ref()
                                .map_or(prep.heap_all_stages != 0, |b| {
                                    prep.heap_all_stages != 0 && b.effective_unbounded_buffers()
                                }),
                            va_aliases,
                            untracked_resources: prep.untracked_resources,
                            root_cbv_reads: &root_cbv_reads
                                [prep.root_cbv_reads.0..prep.root_cbv_reads.1],
                        },
                        root_heap_views: views.map(|(start, end)| &root_views[start..end]),
                        groups: *g_cnt,
                        threads_per_group: pso.threads,
                        indirect: entry.indirect(prep.indirect.as_ref()),
                        count: entry.count(prep.count.as_ref()),
                        barrier_before: cmd_barriers[k],
                    });
                }
            }
            compute_spans.push((start, dispatches.len()));
        }
        // Every draw of the submission; the passes take theirs from it in order.
        let mut streams: Vec<(usize, &B::Buffer, *const u8, Option<u32>)> = stream_slab.take_as();
        let vertex = prep_vertex.iter();
        streams.extend(vertex.map(|(slot, buffer, at, stride)| (*slot, &**buffer, *at, *stride)));
        let mut draws: Vec<Draw<'_, B>> = draw_slab.take_as();
        for (k, &cmd) in cmds.iter().enumerate() {
            let Cmd::Draw {
                pso,
                binding,
                topology,
                heaps: h,
                state,
                call,
                ..
            } = cmd
            else {
                continue;
            };
            let entry = &slots[k];
            let prep = &preps[entry.prep];
            let (root, fragment_root) = blocks(entry.prep);
            let vertex = &streams[prep.vertex.0..prep.vertex.1];
            let strides = vertex.iter().any(|v| v.3.is_some());
            draws.push(Draw {
                pipeline: vertex_stride::form(&chosen.strides, pso, strides),
                topology: *topology,
                state: *state,
                root,
                fragment_root,
                object_root: None,
                heaps: heaps_of(prep, h),
                heap_access: HeapAccess {
                    all_stages: prep.heap_all_stages,
                    all_writes: prep.heap_all_writes,
                    ranges: &heap_ranges[prep.heap_ranges.0..prep.heap_ranges.1],
                    ranges_complete: prep.heap_ranges_complete,
                    guest_descriptors,
                    buffer_only: false,
                    unbounded_buffers: binding.as_ref().map_or(prep.heap_all_stages != 0, |b| {
                        let vs_unbounded = (prep.heap_all_stages & STAGE_FIRST) != 0
                            && b.effective_unbounded_buffers();
                        let ps_unbounded = (prep.heap_all_stages & STAGE_FRAGMENT) != 0
                            && b.ps
                                .as_ref()
                                .is_none_or(|ps| ps.effective_unbounded_buffers());
                        vs_unbounded || ps_unbounded
                    }),
                    va_aliases,
                    untracked_resources: prep.untracked_resources,
                    root_cbv_reads: &root_cbv_reads[prep.root_cbv_reads.0..prep.root_cbv_reads.1],
                },
                resources: &buffers[prep.bufs.0..prep.bufs.1],
                vertex_buffers: vertex,
                index_buffer: prep.index.as_ref().map(|(b, p)| (&**b, *p)),
                call: *call,
                indirect: entry.indirect(prep.indirect.as_ref()),
                count: entry.count(prep.count.as_ref()),
            });
        }
        let mut left = &mut draws[..];
        let mut first_pass = Vec::with_capacity(groups.len());
        let mut passes: Vec<Pass<'_, B>> = slabs.passes.take_as();
        for ((n, g), [copies, made]) in groups.iter().enumerate().zip(self.outline()) {
            let first = g.span().0;
            first_pass.push(passes.len());
            if copies {
                let mut ops = slabs.take_blits::<B>();
                let copies = self.pre[first].iter();
                ops.extend(copies.flat_map(|(t, to_depth, _)| t.copy(*to_depth)));
                passes.push(Pass::Blit(ops));
            }
            if !made {
                continue;
            }
            const IS: &str = "it is a pass";
            passes.push(match g {
                Group::Ambient(_) => Pass::Ambient(of(&chosen.ambient, n).expect(IS)),
                Group::Upscale(_) => Pass::Upscale(of(&chosen.upscale, n).expect(IS)),
                Group::Structures(_) => Pass::Structures(&**of(&chosen.structures, n).expect(IS)),
                Group::Compute(..) => {
                    let (s, e) = compute_spans[n];
                    Pass::Compute(&dispatches[s..e])
                }
                Group::TitleUpscale(_) => {
                    let (s, e) = compute_spans[n];
                    Pass::TitleUpscale(of(&chosen.title_upscale, n).expect(IS), &dispatches[s..e])
                }
                Group::Blit(a, b) => {
                    let mut ops = slabs.take_blits::<B>();
                    ops.extend((*a..*b).map(|k| self.blit(k)));
                    Pass::Blit(ops)
                }
                Group::Clear(k) => match cmds[*k] {
                    Cmd::Clear {
                        color: Some((target, color)),
                        rects: Some(rects),
                        ..
                    } => Pass::ClearColorRects {
                        target,
                        color: *color,
                        rects,
                    },
                    Cmd::Clear { color, depth, .. } => {
                        let color_targets = if let Some((t, c)) = color {
                            let mut v = slabs.take_colors::<B>();
                            v.push(ColorTarget {
                                texture: &**t,
                                clear: Some(*c),
                            });
                            v
                        } else {
                            Vec::new()
                        };
                        Pass::Render(RenderPass {
                            color: color_targets,
                            depth: depth.as_ref().map(|(t, d, s)| DepthTarget {
                                texture: &**t,
                                clear: *d,
                                clear_stencil: *s,
                            }),
                            draws: &[],
                            barrier_before: cmd_barriers[*k].is_set(),
                        })
                    }
                    _ => unreachable!(),
                },
                Group::Render(a, b) => {
                    let Cmd::Draw {
                        targets: Targets { color, depth },
                        ..
                    } = cmds[*a]
                    else {
                        unreachable!()
                    };
                    let color_targets = if color.is_empty() {
                        Vec::new()
                    } else {
                        let mut v = slabs.take_colors::<B>();
                        v.extend(color.iter().map(|t| ColorTarget {
                            texture: &**t,
                            clear: None,
                        }));
                        v
                    };
                    let (draws, rest) = std::mem::take(&mut left).split_at_mut(b - a);
                    left = rest;
                    if color.is_empty() && depth.is_none() {
                        if let Some(layers) = &chosen.layers {
                            light_layers::spread(layers, draws);
                        }
                    } else if let Some(wires) = &chosen.wires {
                        whole_wires::widen(wires, draws);
                    }
                    Pass::Render(RenderPass {
                        color: color_targets,
                        depth: depth.as_ref().map(|t| DepthTarget {
                            texture: &**t,
                            clear: None,
                            clear_stencil: None,
                        }),
                        draws,
                        barrier_before: cmd_barriers[*a].is_set(),
                    })
                }
            });
            if let Some(Pass::Render(pass)) = passes.last_mut() {
                fold_clears::apply(&chosen.folds, first, cmds, pass);
            }
        }
        debug_assert_eq!(passes.len(), self.passes());
        let ran = run(&passes, &first_pass);
        // Right away, so that the next submission finds their capacities.
        slabs.recycle_passes(passes);
        // Only their lengths are forgotten: what `ran` keeps a reader of stays readable.
        dispatch_slab.put_from(dispatches);
        draw_slab.put_from(draws);
        stream_slab.put_from(streams);
        ran
    }
}

/// A submission on its way to the encode thread.
struct Frozen<B: GraphicsBackend> {
    parts: Parts<'static, B>,
    /// What the commands lie in.
    _lists: (Vec<Rc<NativeList<B>>>, Rc<value_writes::Fills<B>>),
    /// Why passes were refused where they were made last.
    told: Mutex<Option<SubmitFailure>>,
}

impl<B: GraphicsBackend> Frozen<B> {
    /// Makes the passes for `run`, on whichever thread.
    fn make(&self, run: &mut dyn FnMut(&[Pass<'_, B>]) -> Option<SubmitFailure>) {
        thread_local! {
            static SLABS: RefCell<(Lists, PassSlabs, ReusableVec)> = RefCell::default();
        }
        let mut slabs = SLABS.take();
        let (lists, pass, slab) = &mut slabs;
        let mut buffers: Vec<&B::Buffer> = slab.take_as();
        buffers.extend(self.parts.prep.prep_bufs.iter().map(|b| &**b));
        let told = self
            .parts
            .build(&buffers, lists, pass, |passes, _| run(passes));
        slab.put_from(buffers);
        SLABS.set(slabs);
        *self.told.lock().unwrap_or_else(|e| e.into_inner()) = told;
    }
}

/// The submitting thread's hold on a [`Frozen`] submission. The encode thread has the other until it
/// has encoded it, so what is in it is let go of here alone. None once it is [`Self::back`].
pub(super) struct Away<B: GraphicsBackend>(Option<Arc<Frozen<B>>>);

#[cfg(test)]
thread_local! {
    /// Called when this thread is about to wait for a submission.
    pub(super) static WAITING: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
}

impl<B: GraphicsBackend> Away<B> {
    fn is_back(&mut self) -> bool {
        self.0.as_mut().is_none_or(|f| Arc::get_mut(f).is_some())
    }

    /// Waits until nobody else has it.
    fn wait(&mut self) {
        #[cfg(test)]
        if !self.is_back()
            && let Some(waiting) = WAITING.take()
        {
            waiting();
        }
        baremetal_metal::gfx::wait_handed_off(|| self.is_back());
    }

    /// The submission, once nobody else has it.
    fn back(mut self) -> Frozen<B> {
        self.wait();
        let frozen = self.0.take().and_then(Arc::into_inner);
        frozen.expect("nobody else has it")
    }
}

impl<B: GraphicsBackend> Drop for Away<B> {
    /// For a panic, or the end of the host: what is read must not go.
    fn drop(&mut self) {
        self.wait();
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Decides what making the passes of these commands would have to ask the host.
    pub(super) fn choose(
        &self,
        cmds: &[&Cmd<B>],
        prep: &PrepArena<B>,
        folds: Vec<Fold>,
    ) -> Chosen<B> {
        // `BAREMETAL_SHADER_OPT_B`: one form for the whole submission.
        let second_forms = self.second_forms.borrow();
        let second_on = ab::Switch::ShaderOptB.enabled(!second_forms.is_empty());
        let pick = ab::pick();
        let mut second = Vec::new();
        for (k, (cmd, slot)) in cmds.iter().zip(&prep.slots).enumerate() {
            let Cmd::Dispatch {
                pso, root, heaps, ..
            } = cmd
            else {
                continue;
            };
            if pso.binding.as_ref().is_some_and(|b| b.every_way) {
                frame_time::count(Metric::EveryWayDispatches, 1);
            }
            let form = second_forms.get(&(Rc::as_ptr(pso) as usize));
            if let Some(form) = form.filter(|_| second_on)
                && pick.takes(form.program, form.place)
                && form.fits(
                    self,
                    prep.preps[slot.prep].heap.as_ref().or(heaps.0.as_ref()),
                    root,
                )
            {
                second.push((k, form.pso.clone()));
            }
        }
        frame_time::count(Metric::SecondForm, second.len() as u64);

        let groups = || prep.groups.iter().enumerate();
        let ambient = groups().filter_map(|(n, group)| {
            let Group::Ambient(k) = group else {
                return None;
            };
            let Cmd::Ambient { request, root, sky } = cmds[*k] else {
                unreachable!()
            };
            let image = match sky {
                Some(sky) => sky.clone(),
                None => {
                    let image = request
                        .output
                        .and_then(|at| self.ambient_image(root, at, true));
                    let Some(texture) = image else {
                        super::super::ambient::warn_missing(request.stage);
                        return None;
                    };
                    texture
                }
            };
            let depth = request
                .depth
                .and_then(|at| self.ambient_image(root, at, false));
            let pass = AmbientPass {
                stage: request.stage,
                image,
                depth,
                constants: request.constants,
                gather: true,
            };
            Some((n, pass))
        });
        let ambient = ambient.collect();
        let scaling = metalfx::on();
        let upscale = groups().filter_map(|(n, group)| {
            let Group::Upscale(k) = group else {
                return None;
            };
            let Cmd::Upscale {
                constants,
                inputs,
                root,
            } = cmds[*k]
            else {
                unreachable!()
            };
            let image = |root: &_, at, write| self.ambient_image(root, at, write);
            let pass = scaling.then(|| metalfx::pass(*constants, inputs, root, image));
            Some((n, pass.flatten()?))
        });
        let upscale = upscale.collect();
        // In the order `prep` made them, one for each group.
        let mut made = self.structures.take().into_iter();
        let structures = groups().filter(|(_, group)| matches!(group, Group::Structures(_)));
        let structures = structures.filter_map(|(n, _)| Some((n, made.next()??)));
        let structures = structures.collect();
        let title_upscale = groups().filter_map(|(n, group)| match group {
            Group::TitleUpscale(k) => Some((n, self.title_upscale(cmds[*k], &cmds[..*k]))),
            _ => None,
        });
        let title_upscale = title_upscale.collect();
        Chosen {
            folds,
            second,
            strides: self.met_strides.borrow().forms.clone(),
            layers: self.light_layers.borrow().forms(),
            wires: self.whole_wires.borrow().forms(),
            ambient,
            upscale,
            structures,
            title_upscale,
            track_hazards: baremetal_metal::gfx::track_compute_hazards(),
            va_aliases: self.memory.has_va_aliases(),
            guest_descriptors: self.guest_mode == PrepMode::On,
        }
    }

    /// Whether the encode thread can make the passes of `parts`. `fenced`: their order is told to the
    /// backend with the passes.
    pub(super) fn can_submit_later(&self, parts: &Parts<'_, B>, fenced: bool) -> bool {
        let passes = parts.passes();
        if passes == 0 || !self.backend.takes_passes_later(passes) {
            return false;
        }
        let can = !fenced && parts.can_go();
        frame_time::count(Metric::FrozenNot, u64::from(!can));
        can
    }

    /// Submits `parts` with their passes still to be made, on the encode thread. The commands lie in
    /// `lists` and `fills`. The parts come back where nothing of them was committed.
    pub(super) fn submit_later<'a>(
        &self,
        queue: &B::Queue,
        parts: Parts<'a, B>,
        lists: (&[Rc<NativeList<B>>], &Rc<value_writes::Fills<B>>),
        waits: &[(&B::Fence, u64)],
        signals: &[(&B::Fence, u64)],
    ) -> (Result<(), SubmitFailure>, Option<Parts<'a, B>>) {
        // SAFETY: only the lifetime changes, and the commands stay with the parts, below.
        let parts = unsafe { std::mem::transmute::<Parts<'a, B>, Parts<'static, B>>(parts) };
        // Not `Send`, as the parts are not: the encode thread keeps to what the module says.
        #[allow(clippy::arc_with_non_send_sync)]
        let frozen = Arc::new(Frozen {
            parts,
            _lists: (lists.0.to_vec(), lists.1.clone()),
            told: Mutex::default(),
        });
        let theirs = frozen.clone();
        // Before the backend has the other, so that a panic waits too.
        let away = Away(Some(frozen));
        let parts = &away.0.as_ref().expect("made above").parts;
        let later = LaterPasses {
            waits,
            signals,
            passes: parts.passes(),
            heaps: &parts.heaps(),
            fills: parts.fills().collect(),
            structures: &(parts.chosen.structures.iter())
                .map(|(_, made)| &**made)
                .collect::<Vec<_>>(),
            make: Box::new(move |run| theirs.make(run)),
        };
        // SAFETY: `away` keeps the parts as they are until the backend has let go of `make`.
        let submitted = unsafe { self.backend.submit_passes_later(queue, later) };
        if submitted.as_ref().is_err_and(|f| !f.committed) {
            return (submitted, Some(away.back().parts));
        }
        self.held.borrow_mut().away.push_back(away);
        (submitted, None)
    }

    /// How many submissions are away.
    #[cfg(test)]
    pub(in crate::native) fn away(&self) -> usize {
        self.held.borrow().away.len()
    }

    /// Takes back the submissions the encode thread is through with, oldest first, and waits for the
    /// oldest where [`MOST`] are away.
    pub(super) fn take_back(&self) {
        loop {
            let mut held = self.held.borrow_mut();
            let full = held.away.len() >= MOST;
            let Some(oldest) = held.away.front_mut() else {
                return;
            };
            let wait = !oldest.is_back();
            if wait && !full {
                return;
            }
            let away = held.away.pop_front().expect("looked at above");
            drop(held);
            let wait = wait.then(|| Timer::new(Metric::FrozenWait));
            let Frozen {
                parts,
                _lists: lists,
                told,
            } = away.back();
            drop(wait);
            // Both as in `HeldSubmissions::let_go`.
            let back = Timer::new(Metric::EncodeDrawsBack);
            if let Some(f) = told.into_inner().unwrap_or_else(|e| e.into_inner()) {
                frame_time::count(Metric::FrozenLate, 1);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("native host drops work: passes the encode thread could not encode (first time; each at debug level): {f}"));
                tracing::debug!("native host drops passes the encode thread could not encode: {f}");
                parts.not_copied(&f, true);
            }
            self.held.borrow_mut().empty(parts);
            drop(back);
            let _time = Timer::new(Metric::EncodeDrawsLists);
            drop(lists);
        }
    }
}

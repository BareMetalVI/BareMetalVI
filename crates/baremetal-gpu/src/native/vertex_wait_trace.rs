//! Would the early render stages need a wait? No completion timestamps here: keep every
//! earlier pass of the submission live. The incoming work at its boundary is unknown.
use super::*;

#[cfg(test)]
thread_local! {
    pub(in crate::native) static CAPTURE: RefCell<Option<Vec<Metric>>> = const { RefCell::new(None) };
}

pub(in crate::native) fn enabled() -> bool {
    #[cfg(test)]
    if CAPTURE.with_borrow(Option::is_some) {
        return true;
    }
    frame_time::vertex_wait()
}

fn count(metric: Metric, n: u64) {
    #[cfg(test)]
    if CAPTURE.with_borrow_mut(|capture| {
        if let Some(metrics) = capture {
            metrics.extend(std::iter::repeat_n(metric, n as usize));
            return true;
        }
        false
    }) {
        return;
    }
    frame_time::count(metric, n);
}

fn unknown((reach, _): &Access) -> bool {
    matches!(reach, Reach::AnyTexture | Reach::AnyBuffer)
}

// Uses combines bits by OR. Keep proven hazards separate from possible ones.
fn remember(history: &mut Uses<u128>, all: &mut Vec<Access>) {
    let mut wild = Vec::new();
    all.retain(|access| {
        if unknown(access) {
            wild.push(*access);
            false
        } else {
            true
        }
    });
    history.add(all, |_| 1);
    history.add(&wild, |_| 2);
    all.clear();
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn trace_vertex_wait(
        &self,
        cut: &Cut<'_, B>,
        first: &[usize],
        passes: &[Pass<'_, B>],
    ) {
        let aliases = self.memory.has_va_aliases();
        let mut history = Uses::<u128>::default();
        let (mut all, mut early) = (Vec::new(), Vec::new());
        for (i, group) in cut.groups.iter().enumerate() {
            let (a, b) = group.span();
            let mut p = first[i];
            if let Some(copies) = cut.pre.get(a).filter(|c| !c.is_empty()) {
                for (twin, to_depth, _) in copies {
                    self.whole(&twin.depth, *to_depth, &mut all);
                    for plane in &twin.planes {
                        self.whole(&plane.texture, !*to_depth, &mut all);
                    }
                }
                remember(&mut history, &mut all);
                p += 1;
            }
            if p == first.get(i + 1).copied().unwrap_or(passes.len()) {
                continue; // folded clear or omitted pass
            }
            let cmds = &cut.cmds[a..b];
            if let Pass::Render(pass) = &passes[p] {
                early.clear();
                for target in &pass.color {
                    self.whole(target.texture, target.clear.is_some(), &mut early);
                }
                if let Some(depth) = &pass.depth {
                    // Both planes share an identity. A partial clear also preserves a plane.
                    let clears = depth.clear.is_some() || depth.clear_stencil.is_some();
                    self.whole(depth.texture, clears, &mut early);
                }
                let mut causes = [false; 8];
                for cmd in cmds {
                    if let Some([Some((Some(binding), access)), _]) = stages(cmd) {
                        causes[0] |= access.unbounded_writes
                            || (access.unbounded && binding.unbounded_textures);
                        causes[1] |= access.unbounded_writes
                            || (access.unbounded && binding.unbounded_buffers);
                        causes[6] |= binding.view_addresses;
                        causes[7] |= binding.sampler_words;
                    }
                    let mut report = |elem: &StageHeapElem| {
                        causes[match elem {
                            StageHeapElem::Pairs { .. } => 2,
                            StageHeapElem::RootPair { .. } => 3,
                            StageHeapElem::Table { .. } => 4,
                            StageHeapElem::Fixed { .. } => 5,
                        }] = true;
                    };
                    self.command_uses::<true>(cmd, aliases, &mut early, Some(&mut report));
                }
                for (hit, metric) in causes.into_iter().zip([
                    Metric::VertexWaitBindlessTextures,
                    Metric::VertexWaitBindlessBuffers,
                    Metric::VertexWaitPairs,
                    Metric::VertexWaitRootPair,
                    Metric::VertexWaitTable,
                    Metric::VertexWaitFixed,
                    Metric::VertexWaitViewAddresses,
                    Metric::VertexWaitSamplerWords,
                ]) {
                    if hit {
                        count(metric, 1);
                    }
                }
                // A zero timestamp queries without publishing this pass's own accesses.
                let unresolved = causes.contains(&true) || early.iter().any(unknown);
                early.retain(|access| !unknown(access));
                let mut shared = 0;
                history.add(&early, |before| {
                    shared = before;
                    0
                });
                if shared & 1 != 0 {
                    count(Metric::VertexWaitNeeded, 1);
                } else {
                    let previous = p.checked_sub(1).and_then(|n| match &passes[n] {
                        Pass::Compute(_) => Some(Metric::VertexWaitFreeCompute),
                        Pass::Blit(_) => Some(Metric::VertexWaitFreeCopy),
                        Pass::Render(_) | Pass::ClearColorRects { .. } => {
                            Some(Metric::VertexWaitFreeRender)
                        }
                        _ => None,
                    });
                    if let Some(kind) = previous.filter(|_| !unresolved && shared == 0) {
                        count(Metric::VertexWaitFree, 1);
                        count(Metric::VertexWaitFreeDraws, pass.draws.len() as u64);
                        count(kind, 1);
                    } else {
                        count(Metric::VertexWaitUnknown, 1);
                    }
                }
            }
            self.targets_of(cmds[0], &mut all);
            for cmd in cmds {
                self.command_uses::<true>(cmd, aliases, &mut all, None);
                if let Some(stages) = stages(cmd)
                    && stages
                        .into_iter()
                        .flatten()
                        .any(|(b, _)| b.is_some_and(|b| b.view_addresses || b.sampler_words))
                {
                    all.push((Reach::AnyBuffer, false));
                }
            }
            remember(&mut history, &mut all);
        }
    }
}

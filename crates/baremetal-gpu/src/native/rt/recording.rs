//! Record ray builds without the title lock. Pending draws retain their insertion
//! positions, so a build appended here precedes only draws recorded after it.
//! The submit worker takes a recording whole and reset retires it whole. Only
//! then is the list the sole owner of its structures' Rc during recording.
//! Inline submissions can share that Rc and must keep using the title lock.

use super::{Cmd, StructureOp, This, join, last_structures};
use crate::native::command_verify::PrepMode;
use crate::native::glue::{self, MetalList};
use crate::native::list_local;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

fn requested(value: Option<&str>) -> PrepMode {
    match value {
        Some("structures") => PrepMode::On,
        Some("verify") => PrepMode::Verify,
        _ => PrepMode::Off,
    }
}

static MODE: OnceLock<PrepMode> = OnceLock::new();

pub(super) fn begin(list: This) -> Previous {
    let mode =
        *MODE.get_or_init(|| requested(baremetal_core::switches::LIST_LOCAL.var().ok().as_deref()));
    begin_in(list, mode)
}

// Carry the decision across the builder call, including nested calls and worker startup.
pub struct Previous(Path);

enum Path {
    Locked(Option<usize>),
    Local(Option<Place>),
    Verify(Option<Place>, Option<usize>),
}

fn begin_in(list: This, mode: PrepMode) -> Previous {
    if mode != PrepMode::Off && list_local::enabled() && glue::submit_worker_exists() {
        if mode == PrepMode::On {
            return Previous(Path::Local(
                glue::with_plain_list_inner(list, |l| last(l)).flatten(),
            ));
        }
        let pair = verify_locked(list, last, |l, local| {
            (local, last_structures(&l.list.cmds))
        });
        if let Some((local, locked)) = pair {
            return Previous(Path::Verify(local, locked));
        }
        SKIPPED.fetch_add(1, Relaxed);
        return Previous(Path::Locked(None));
    }
    if mode != PrepMode::Off {
        FALLBACK.fetch_add(1, Relaxed);
    }
    Previous(Path::Locked(
        glue::with_list(list, |_, l| last_structures(&l.list.cmds)).flatten(),
    ))
}

// Materializing pending draws can shift an index between begin and finish.
// Their insertion cannot change a structure's ordinal within its segment.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Place {
    segment: usize,
    ordinal: usize,
}

fn place(l: &MetalList) -> Place {
    Place {
        segment: l.done.len(),
        ordinal: l
            .list
            .cmds
            .iter()
            .filter(|c| matches!(c, Cmd::Structures(_)))
            .count(),
    }
}

fn last(l: &MetalList) -> Option<Place> {
    let at = last_structures(&l.list.cmds)?;
    let pending = (at + 1..=l.list.cmds.len()).any(|pos| l.fast.has_cmd_at(l.done.len(), pos));
    (!pending).then(|| place(l))
}

fn destination(l: &MetalList, after: Option<Place>) -> Option<usize> {
    let after = after?;
    if place(l) != after {
        return None;
    }
    l.list
        .cmds
        .iter()
        .rposition(|c| matches!(c, Cmd::Structures(_)))
}

fn agrees(l: &MetalList, local: Option<Place>, locked: Option<usize>) -> bool {
    let reference = locked.filter(|&at| matches!(l.list.cmds.get(at), Some(Cmd::Structures(_))));
    destination(l, local) == reference
}

pub(super) fn finish(list: This, previous: Previous, ops: Vec<StructureOp>) {
    match previous.0 {
        Path::Locked(at) => {
            glue::with_list(list, |_, l| join(&mut l.list.cmds, at, ops));
        }
        Path::Local(after) => {
            let recorded = glue::with_plain_list_inner(list, |l| {
                let at = destination(l, after);
                join(&mut l.list.cmds, at, ops);
            });
            if recorded.is_some() {
                RECORDED.fetch_add(1, Relaxed);
            } else {
                SKIPPED.fetch_add(1, Relaxed);
            }
        }
        Path::Verify(local, locked) => {
            let same = verify_locked(
                list,
                |_| (),
                |l, ()| {
                    // A segment cut or another batch intervened during the builder call.
                    // Ordinary pending draws only shift command indices.
                    if local.is_some_and(|before| before != place(l)) {
                        RACED.fetch_add(1, Relaxed);
                    }
                    let same = agrees(l, local, locked);
                    join(&mut l.list.cmds, locked, ops);
                    same
                },
            );
            if let Some(same) = same {
                COMPARED.fetch_add(1, Relaxed);
                MISMATCH.fetch_add(u64::from(!same), Relaxed);
            } else {
                SKIPPED.fetch_add(1, Relaxed);
            }
        }
    }
}

static RECORDED: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static RACED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);

// As in with_list, take the title lock first. Inspect the pending and materialized
// commands under the same list guard so the two views cannot race. Measure only
// the time to enter with_title, excluding list locking and materialization.
fn verify_locked<A, R>(
    list: This,
    pending: impl FnOnce(&MetalList) -> A,
    reference: impl FnOnce(&mut MetalList, A) -> R,
) -> Option<R> {
    if list.is_null() {
        return None;
    }
    let start = Instant::now();
    glue::with_title(|t| {
        WAIT_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        let mut l = crate::list::native(list)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = pending(&l);
        list_local::materialize(t, &mut l);
        let out = reference(&mut l, before);
        list_local::dematerialize_state(t, &mut l);
        out
    })
}

/// Report once at shutdown. Verification always records the locked result.
pub fn log_recording() {
    let Some(&mode) = MODE.get().filter(|&&m| m != PrepMode::Off) else {
        return;
    };
    let recorded = RECORDED.load(Relaxed);
    let compared = COMPARED.load(Relaxed);
    let mismatch = MISMATCH.load(Relaxed);
    let raced = RACED.load(Relaxed);
    let skipped = SKIPPED.load(Relaxed);
    let covered = if mode == PrepMode::Verify {
        compared
    } else {
        recorded
    };
    tracing::warn!(
        ?mode,
        recorded,
        compared,
        fallback = FALLBACK.load(Relaxed),
        raced,
        skipped,
        mismatch,
        wait_us = WAIT_NS.load(Relaxed) / 1000,
        valid = covered > 0 && mismatch == 0 && skipped == 0 && raced == 0,
        "ray structure recording"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn mark(n: u64) -> Vec<StructureOp> {
        vec![StructureOp::End(n)]
    }

    #[test]
    fn only_explicit_experiments_change_recording() {
        for value in [
            None,
            Some("0"),
            Some("1"),
            Some("on"),
            Some("off"),
            Some(""),
        ] {
            assert_eq!(requested(value), PrepMode::Off);
        }
        assert_eq!(requested(Some("structures")), PrepMode::On);
        assert_eq!(requested(Some("verify")), PrepMode::Verify);
    }

    #[test]
    fn startup_between_halves_keeps_the_locked_answer() {
        let list = crate::list::new_for_native_test();
        assert!(!glue::submit_worker_exists());
        let before = begin_in(list, PrepMode::On);
        let verify = begin_in(list, PrepMode::Verify);
        assert!(!glue::submit_worker_exists());
        let paths = glue::production_paths();
        assert!(paths.workers().0);
        assert!(matches!(before.0, Path::Locked(_)));
        assert!(matches!(verify.0, Path::Locked(_)));
        assert!(matches!(begin_in(list, PrepMode::Off).0, Path::Locked(_)));
        assert!(matches!(begin_in(list, PrepMode::On).0, Path::Local(_)));
        drop(paths);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn neither_half_needs_the_title_lock() {
        let paths = glue::production_paths();
        assert!(paths.workers().0);
        let list = crate::list::new_for_native_test();
        let (held, is_held) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let _guard = glue::lock_for_test();
            held.send(()).unwrap();
            released.recv_timeout(Duration::from_secs(5))
        });
        is_held.recv().unwrap();
        for n in 1..=2 {
            finish(list, begin_in(list, PrepMode::On), mark(n));
        }
        release
            .send(())
            .expect("recording waited for the title lock");
        holder.join().unwrap().unwrap();
        glue::with_plain_list_inner(list, |l| {
            let [Cmd::Structures(ops)] = &l.list.cmds[..] else {
                panic!("expected a single batch")
            };
            assert_eq!(**ops, [StructureOp::End(1), StructureOp::End(2)]);
        })
        .unwrap();
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn verification_detects_the_wrong_batch_and_an_unexpected_append() {
        let mut l = MetalList::default();
        for n in 1..=2 {
            join(&mut l.list.cmds, None, mark(n));
        }
        let local = last(&l);
        assert!(agrees(&l, local, Some(1)));
        assert!(!agrees(&l, local, Some(0)));
        assert!(!agrees(&l, local, None));
        assert!(!agrees(&l, None, Some(1)));
        let cut = l.list.cut();
        l.done.push((cut, Vec::new()));
        for n in 3..=4 {
            join(&mut l.list.cmds, None, mark(n));
        }
        assert_eq!(destination(&l, local), None);
    }

    #[test]
    fn verify_reports_a_displaced_batch() {
        let list = crate::list::new_for_native_test();
        let races = RACED.load(Relaxed);
        finish(list, Previous(Path::Locked(None)), mark(1));
        let local = glue::with_plain_list_inner(list, |l| last(l)).unwrap();
        finish(list, Previous(Path::Locked(None)), mark(2));
        finish(list, Previous(Path::Verify(local, Some(0))), mark(3));
        assert_eq!(RACED.load(Relaxed), races + 1);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn verify_counts_a_planted_difference_and_uses_the_locked_result_once() {
        let list = crate::list::new_for_native_test();
        let mismatches = MISMATCH.load(Relaxed);
        finish(list, Previous(Path::Locked(None)), mark(1));
        finish(list, Previous(Path::Verify(None, Some(0))), mark(2));
        assert_eq!(MISMATCH.load(Relaxed), mismatches + 1);
        glue::with_list(list, |_, l| {
            let [Cmd::Structures(ops)] = &l.list.cmds[..] else {
                panic!("the locked result joins the first batch")
            };
            assert_eq!(**ops, [StructureOp::End(1), StructureOp::End(2)]);
        })
        .unwrap();
        crate::list::free_for_native_test(list);
    }

    fn sequence(mode: PrepMode, pipeline: This) -> Vec<String> {
        let list = crate::list::new_for_native_test();
        glue::set_pipeline(list, pipeline);
        glue::dispatch(list, 1, 1, 1);
        finish(list, begin_in(list, mode), mark(1));
        glue::barrier(list);
        let after = begin_in(list, mode);
        glue::dispatch(list, 2, 1, 1);
        finish(list, after, mark(2));
        finish(list, begin_in(list, mode), mark(3));
        let after = begin_in(list, mode);
        // Materializing the dispatches moves both batches.
        glue::with_list(list, |_, l| assert_eq!(l.list.cmds.len(), 5)).unwrap();
        finish(list, after, mark(4));
        let result = glue::with_title(|t| {
            let l = crate::list::native(list).lock().unwrap();
            let segments = list_local::build_segments(t, &l);
            assert_eq!(segments.len(), 1);
            segments[0]
                .0
                .cmds
                .iter()
                .map(|cmd| match cmd {
                    Cmd::Dispatch { groups, .. } => format!("dispatch {}", groups[0]),
                    Cmd::Barrier(..) => "barrier".to_owned(),
                    Cmd::Structures(ops) => format!("{ops:?}"),
                    _ => panic!("unexpected command"),
                })
                .collect()
        })
        .unwrap();
        glue::reset_list(list);
        glue::with_plain_list_inner(list, |l| assert!(l.list.cmds.is_empty())).unwrap();
        crate::list::free_for_native_test(list);
        result
    }

    #[test]
    fn dispatches_and_barriers_keep_the_locked_order() {
        glue::with_title(|_| ()).expect("a native host for the command order test");
        let paths = glue::production_paths();
        assert!(paths.workers().0);
        let dxil = include_bytes!("../../../../baremetal-metal/tests/affine.dxil");
        let pipeline = crate::pipeline::test_compute(b"structure order");
        glue::install_compute_pipeline(pipeline as usize, dxil, [64, 1, 1]).unwrap();
        let reference = sequence(PrepMode::Off, pipeline);
        assert_eq!(
            reference,
            [
                "dispatch 1",
                "[End(1), End(2)]",
                "barrier",
                "dispatch 2",
                "[End(3), End(4)]"
            ]
        );
        assert_eq!(sequence(PrepMode::On, pipeline), reference);
        let before = (COMPARED.load(Relaxed), MISMATCH.load(Relaxed));
        assert_eq!(sequence(PrepMode::Verify, pipeline), reference);
        assert_eq!(COMPARED.load(Relaxed), before.0 + 4);
        assert_eq!(MISMATCH.load(Relaxed), before.1);
        glue::pipeline_released(pipeline);
    }
}

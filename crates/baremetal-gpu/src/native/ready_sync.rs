use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, OnceLock},
};

use baremetal_metal::frame_time::{self, Metric};

use super::host::ReadyDependencies;

type Record = [u8; 12];
pub(super) type MarkedSlots = Arc<HashMap<usize, Record>>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::DESCRIPTOR_READY_SYNC
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    })
}

#[derive(Default)]
struct Run {
    last_audit: Option<u64>,
    disabled: bool,
}

impl Run {
    fn audit(&mut self, frame: u64) -> bool {
        let due = self
            .last_audit
            .is_none_or(|last| frame < last || frame - last >= 8);
        if due {
            self.last_audit = Some(frame);
        }
        // Scan every ready piece of the audit frame.
        self.last_audit == Some(frame)
    }
}

static RUN: std::sync::Mutex<Run> = std::sync::Mutex::new(Run {
    last_audit: None,
    disabled: false,
});

struct Segment {
    heap: u64,
    marked: MarkedSlots,
    synced: HashMap<usize, ReadyDependencies>,
    checking: bool,
    full_scan: bool,
    compared: u64,
    reused: u64,
    differences: u64,
}

thread_local! {
    static SEGMENT: RefCell<Option<Segment>> = const { RefCell::new(None) };
}

pub(super) struct Scope(Option<Segment>);

impl Scope {
    pub(super) fn begin(heap: u64, marked: MarkedSlots, frame: u64) -> Option<Self> {
        let mut run = RUN.lock().unwrap_or_else(|error| error.into_inner());
        if run.disabled {
            return None;
        }
        let full_scan = run.audit(frame);
        Some(Self::enter(
            heap,
            marked,
            mode() == Mode::Check || full_scan,
            full_scan,
        ))
    }

    fn enter(heap: u64, marked: MarkedSlots, checking: bool, full_scan: bool) -> Self {
        Self(SEGMENT.replace(Some(Segment {
            heap,
            marked,
            synced: HashMap::new(),
            checking,
            full_scan,
            compared: 0,
            reused: 0,
            differences: 0,
        })))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let segment = SEGMENT.replace(self.0.take()).expect("live ready piece");
        if segment.reused != 0 {
            frame_time::count(Metric::DescriptorReadyReuses, segment.reused);
        }
        if segment.compared != 0 {
            tracing::info!(
                compared = segment.compared,
                differences = segment.differences,
                audit = segment.full_scan,
                "descriptor ready sync"
            );
        }
    }
}

fn for_heap(heap: u64, condition: impl FnOnce(&Segment) -> bool) -> bool {
    (cfg!(test) || mode() != Mode::Off)
        && SEGMENT.with_borrow(|segment| {
            segment
                .as_ref()
                .filter(|s| s.heap == heap)
                .is_some_and(condition)
        })
}

pub(super) fn active(heap: u64) -> bool {
    for_heap(heap, |segment| !segment.marked.is_empty())
}

pub(super) fn audit_reads() -> bool {
    SEGMENT.with_borrow(|segment| segment.as_ref().is_some_and(|s| s.checking))
}

pub(super) fn full_scan(heap: u64) -> bool {
    for_heap(heap, |segment| segment.full_scan)
}

pub(super) fn disable() {
    RUN.lock()
        .unwrap_or_else(|error| error.into_inner())
        .disabled = true;
    super::descriptor_stores::disarm();
    SEGMENT.with_borrow_mut(|segment| {
        if let Some(segment) = segment {
            segment.marked = Arc::default();
        }
    });
}

pub(super) fn invalidate(heap: u64, first: usize, end: usize) {
    SEGMENT.with_borrow_mut(|segment| {
        if let Some(segment) = segment.as_mut().filter(|s| s.heap == heap) {
            if end == first.saturating_add(1) {
                segment.synced.remove(&first);
            } else {
                segment
                    .synced
                    .retain(|index, _| !(first..end).contains(index));
            }
        }
    });
}

pub(super) fn completed(heap: u64, index: usize, record: Record, dependencies: ReadyDependencies) {
    SEGMENT.with_borrow_mut(|segment| {
        if let Some(segment) = segment.as_mut().filter(|s| s.heap == heap)
            && segment.marked.get(&index) == Some(&record)
        {
            segment.synced.insert(index, dependencies);
        }
    });
}

/// Reuse requires an exact match to the live record and the dependencies.
pub(super) fn current(
    index: usize,
    record: Record,
    dependencies: ReadyDependencies,
    ordered: impl FnOnce() -> bool,
    constant: impl FnOnce() -> bool,
) -> bool {
    let mut mismatch = false;
    let current = SEGMENT.with_borrow_mut(|segment| {
        let Some(segment) = segment else {
            return ordered();
        };
        let Some(marked) = segment.marked.get(&index) else {
            return ordered();
        };
        if *marked != record {
            segment.synced.remove(&index);
            return ordered();
        }
        if segment.synced.get(&index) != Some(&dependencies) {
            let result = ordered();
            if result && constant() {
                segment.synced.insert(index, dependencies);
            }
            return result;
        }
        if segment.checking {
            segment.compared += 1;
            let result = ordered();
            if !result {
                segment.differences += 1;
                mismatch = true;
            }
            result
        } else {
            segment.reused += 1;
            true
        }
    });
    if mismatch {
        tracing::warn!(
            index,
            "descriptor ready sync disabled after ordered mismatch"
        );
        disable();
    }
    current
}

#[cfg(test)]
pub(super) fn check_scope(heap: u64, marked: MarkedSlots) -> Scope {
    Scope::enter(heap, marked, true, false)
}

#[cfg(test)]
pub(super) fn check_counts() -> (u64, u64) {
    SEGMENT.with_borrow(|segment| {
        let s = segment.as_ref().unwrap();
        (s.compared, s.differences)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_a_marked_slot_once_and_rechecks_on_invalidations() {
        let dependencies = ReadyDependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let mark = [7; 12];
        {
            let _piece = Scope::enter(32, Arc::new([(0, mark)].into()), false, false);
            assert!(current(0, mark, dependencies, || true, || true));
            assert!(current(
                0,
                mark,
                dependencies,
                || panic!("ordered fallback"),
                || false
            ));
            invalidate(32, 0, 1);
            assert!(!current(0, mark, dependencies, || false, || true));
            assert!(current(0, mark, dependencies, || true, || true));
            assert!(!current(0, [8; 12], dependencies, || false, || true));
        }
        let _piece = Scope::enter(32, Arc::new([(0, mark)].into()), false, false);
        assert!(!current(0, mark, dependencies, || false, || true));
    }

    #[test]
    fn audits_initial_and_eighth_frames_for_every_piece() {
        let mut run = Run::default();
        assert!(run.audit(13));
        assert!(run.audit(13));
        assert!(!run.audit(14));
        assert!(!run.audit(20));
        assert!(run.audit(21));
        assert!(run.audit(1));
    }
}

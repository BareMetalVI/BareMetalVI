//! `BAREMETAL_TRACE_DISPATCH_VIEWS` (#920): what one dispatch could legally write.
//!
//! The arm64 builder-on fault (#920) lands on a damaged object whose writer no device call
//! reports: every builder program binds `memory = true` and reaches title addresses through the
//! page table, so the question a faulting run needs answered per dispatch is *which* guest
//! ranges were bound — the root views the dispatch's root slots name, and the heap entries its
//! translated stage may dereference. With the trace on, each dispatch logs them: every root
//! slot holding a view as `r<slot><kind>=<address> pool <id>+<offset>` (or `unmapped`), and every
//! heap entry the dispatch's ranges name as `t<index>=<address>+<len>`, ` (w)` when its range
//! writes. A fault's damaged address can then be diffed against the log: inside a bound view,
//! the dispatches that bound it could have written it; outside every one, this dispatch did
//! not. Reachability, not culpability — a bound view says the dispatch *could* reach there,
//! never that it did (the view of iatsiuk's per-dispatch prototype, #920 run 10, which runs 12
//! and 15 sharpened: the damaged objects sat in pools 6 and 1).
//!
//! A root view is an address the shader computes from: no extent is declared for it anywhere,
//! so the line gives the address and the pool mapping it resolves to, not a length. The heap
//! entries carry the lengths the host mirrored. The trace is off by default, and off nothing is
//! formatted or logged: both gates ([`mode`] and [`wanted`]) are read before the first
//! `format!`, and every token is built after them.

use super::entries::Entries;
use super::list::{Binding, NativeHeap, Root, TitleView, View};
use super::memory::PoolTable;
use baremetal_backend::backend::HeapRange;
use baremetal_backend::resources::GraphicsBackend;
use std::rc::Rc;
use std::sync::OnceLock;

/// The dispatches `BAREMETAL_TRACE_DISPATCH_VIEWS` logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `1`: every dispatch.
    All,
    /// `memory`: only dispatches of programs that reach title memory through the page table —
    /// the builder's class, #920's writer candidates.
    Memory,
}

/// What the switch names: `unset`, `off`, `0` or empty, nothing; `1`, every dispatch; `memory`,
/// only page-table programs' dispatches. Any other value warns once and reads as off, so a typo
/// cannot flood the log half-on.
pub(crate) fn parse(value: Option<&str>) -> Option<Mode> {
    match value {
        None | Some("off") | Some("0") | Some("") => None,
        Some("1") => Some(Mode::All),
        Some("memory") => Some(Mode::Memory),
        Some(value) => {
            tracing::warn!(value, "BAREMETAL_TRACE_DISPATCH_VIEWS is not 1 or memory; nothing is logged");
            None
        }
    }
}

/// The mode the process runs with, read once. Tests override it on their thread alone.
pub(crate) fn mode() -> Option<Mode> {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.with(|t| *t.borrow()) {
        return Some(mode);
    }
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| parse(baremetal_core::switches::TRACE_DISPATCH_VIEWS.var().ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    /// The mode [`mode`] reports on this thread, when a test forces it.
    static TEST_MODE: std::cell::RefCell<Option<Mode>> = const { std::cell::RefCell::new(None) };
}

/// Whether `mode` logs a dispatch whose pipeline's binding is `binding`: `Mode::Memory` skips
/// programs that do not read title memory through the page table, which takes the pipeline's
/// own binding and the untranslated (`None`) kind alike.
pub(crate) fn wanted(mode: Mode, binding: Option<&Binding>) -> bool {
    match mode {
        Mode::All => true,
        Mode::Memory => binding.is_some_and(|b| b.memory),
    }
}

/// One root slot's view: `r<slot><kind>=<address> pool <id>+<offset>` when the address resolves
/// into a pool, `r<slot><kind>=<address> unmapped` when it does not. The kind letter is the
/// binding's view of that slot (c: CBV, s: SRV, u: UAV); a slot the binding does not name is
/// `x`: an address a page-table program computes from, which no view kind describes.
pub(crate) fn root_token(slot: usize, kind: char, address: u64, mapped: Option<(usize, usize)>) -> String {
    match mapped {
        Some((pool, offset)) => format!("r{slot}{kind}={address:#x} pool {pool}+{offset:#x}"),
        None => format!("r{slot}{kind}={address:#x} unmapped"),
    }
}

/// The kind letter of root slot `slot`: the binding's [`View`] of it, `x` when it has none.
pub(crate) fn kind(views: &[(u8, View)], slot: usize) -> char {
    match views.iter().find(|&&(s, _)| usize::from(s) == slot) {
        Some((_, View::Cbv)) => 'c',
        Some((_, View::Srv)) => 's',
        Some((_, View::Uav)) => 'u',
        None => 'x',
    }
}

/// One heap entry a dispatch's range names: `t<index>=<address>+<len>`, ` (w)` when the range
/// writes through it.
pub(crate) fn table_token(index: usize, address: u64, len: u64, writes: bool) -> String {
    format!("t{index}={address:#x}+{len:#x}{}", if writes { " (w)" } else { "" })
}

/// Every heap entry `ranges` names, in order, and how many of them have no mirrored view: the
/// tokens of [`table_token`] joined by spaces, and the count of `start..end` indices missing
/// from `views` (an entry the title never bound).
pub(crate) fn table_entries(views: &Entries<TitleView>, ranges: &[HeapRange]) -> (String, usize) {
    let mut tokens = Vec::new();
    let mut non_title = 0;
    for r in ranges {
        for index in r.start..r.end {
            match views.get(&index) {
                Some(&(address, len, _)) => tokens.push(table_token(index, address, len, r.writes)),
                None => non_title += 1,
            }
        }
    }
    (tokens.join(" "), non_title)
}

/// Logs what the dispatch being prepped binds: one line while the switch is on. `heap` is the
/// heap its heap ranges' entries index (the resource heap the stage was given, as
/// `push_stage_heap_ranges` saw it); `ranges` are this command's entries of it.
pub(crate) fn dispatch<B: GraphicsBackend>(
    memory: &PoolTable,
    submission: u64,
    root: &[Option<Root<B>>],
    binding: Option<&Binding>,
    groups: &[usize; 3],
    heap: Option<&Rc<NativeHeap<B>>>,
    ranges: &[HeapRange],
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    let Some(mode) = mode() else { return; };
    if !wanted(mode, binding) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let (pipeline, is_memory, views) = match binding {
        Some(b) => (&*b.name, b.memory, b.views.as_slice()),
        None => ("untranslated", false, &[][..]),
    };
    let root_views = root
        .iter()
        .enumerate()
        .filter_map(|(slot, r)| match r {
            Some(Root::View(a)) => Some(root_token(
                slot,
                kind(views, slot),
                *a,
                memory.resolve(*a, 1).map(|(pool, ptr)| (pool.id, ptr as usize - pool.base)),
            )),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");
    let (table_views, non_title) = match heap {
        Some(h) => {
            let views = h.title_views.borrow();
            table_entries(&views, ranges)
        }
        None => (String::new(), 0),
    };
    tracing::info!(
        dispatch = N.fetch_add(1, Ordering::Relaxed),
        submission,
        pipeline,
        groups = ?groups,
        memory = is_memory,
        root = %root_views,
        table = %table_views,
        non_title,
        "dispatch bound views"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_off_by_default() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("1")), Some(Mode::All));
        assert_eq!(parse(Some("memory")), Some(Mode::Memory));
        assert_eq!(parse(Some("junk")), None);
        assert_eq!(parse(Some("2")), None);
    }

    #[test]
    fn mode_reads_unset_as_off() {
        // No test sets the variable; the thread override below is not set either.
        assert_eq!(mode(), None);
    }

    /// Runs `run` with the trace forced to `m` on this thread alone.
    fn with_mode(m: Mode, run: impl FnOnce()) {
        TEST_MODE.with(|t| *t.borrow_mut() = Some(m));
        run();
        TEST_MODE.with(|t| *t.borrow_mut() = None);
    }

    #[test]
    fn memory_mode_takes_only_page_table_programs() {
        let mut binding = Binding::default();
        assert!(!wanted(Mode::Memory, None));
        assert!(!wanted(Mode::Memory, Some(&binding)));
        assert!(wanted(Mode::All, None));
        assert!(wanted(Mode::All, Some(&binding)));
        binding.memory = true;
        assert!(wanted(Mode::Memory, Some(&binding)));
        assert!(wanted(Mode::All, Some(&binding)));
    }

    #[test]
    fn root_tokens_carry_the_pool_offset() {
        assert_eq!(root_token(2, 'u', 0x2f480, Some((6, 0x3480))), "r2u=0x2f480 pool 6+0x3480");
        assert_eq!(root_token(5, 'x', 0x2f000, None), "r5x=0x2f000 unmapped");
    }

    #[test]
    fn kinds_follow_the_binding() {
        assert_eq!(kind(&[(0, View::Cbv)], 0), 'c');
        assert_eq!(kind(&[(1, View::Srv)], 1), 's');
        assert_eq!(kind(&[(2, View::Uav)], 2), 'u');
        assert_eq!(kind(&[(0, View::Srv)], 2), 'x');
        assert_eq!(kind(&[], 0), 'x');
    }

    #[test]
    fn table_tokens_carry_the_length_and_the_write_flag() {
        assert_eq!(table_token(12, 0x2f000, 0x1000, false), "t12=0x2f000+0x1000");
        assert_eq!(table_token(13, 0x30000, 0x2000, true), "t13=0x30000+0x2000 (w)");
    }

    #[test]
    fn table_entries_join_the_ranges_and_count_the_unbound() {
        let mut views = Entries::new(8, false);
        views.insert(0, (0x2f000, 0x1000, None));
        views.insert(5, (0x30000, 0x2000, None));
        let ranges = &[
            HeapRange { start: 0, end: 3, writes: false, fragment: false },
            HeapRange { start: 5, end: 6, writes: true, fragment: false },
        ];
        assert_eq!(
            table_entries(&views, ranges),
            ("t0=0x2f000+0x1000 t5=0x30000+0x2000 (w)".to_string(), 2)
        );
        assert_eq!(table_entries(&views, &[]), (String::new(), 0));
    }

    #[test]
    fn with_mode_overrides_the_thread_alone() {
        with_mode(Mode::All, || assert_eq!(mode(), Some(Mode::All)));
        with_mode(Mode::Memory, || assert_eq!(mode(), Some(Mode::Memory)));
        assert_eq!(mode(), None);
    }
}

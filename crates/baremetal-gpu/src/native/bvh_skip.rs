//! `BAREMETAL_BVH_SKIP`: the title's own ray-structure builder leaves out what it does every frame,
//! its top levels and its updates of meshes that move, while every program that traces rays does so
//! through Metal's structures (`BAREMETAL_RAY_QUERIES`). Nothing reads the title's then.
//!
//! Its full builds of meshes, its copies and its answers about sizes stay, so it can take up the rest
//! again at any time: a top level is built anew every frame, and an update starts from the positions
//! of its frame. It does so for good once a program that still walks in software is dispatched, and
//! the dispatches of such programs are left out until whole frames have been built again.
//!
//! `verify` leaves nothing out. It counts the builds that `1` would leave out (`bvh_skip`), the
//! dispatches of programs that walk in software (`bvh_skip_walks`), and the draws and dispatches
//! that are given one of those structures: by the builder itself (`bvh_skip_own`, which shows that
//! the look finds them) and by any other program (`bvh_skip_readers`, named once each). A view of a
//! structure counts where the program can read memory by the address in it. A program whose rays are
//! queries has such views for the Metal structures they stand for: one that could also read them is
//! counted by itself (`bvh_skip_query_views`) and named.
// shortcut: what a program reads at an address in its data is not seen; the code of those named for
// their queries has to be read for that, as it was for those that sort and shade hits.

use super::command_verify::PrepMode;
use super::host::{DescriptorBackend, EntryView, NativeHost};
use super::list::{Binding, Cmd, Root};
use super::{ab, bvh_copy_trace, glue, rt, shaders};
use crate::object::This;
use baremetal_backend::resources::HeapKind;
use baremetal_backend::structures::ALLOW_UPDATE;
use baremetal_metal::frame_time::{Metric, count};
use baremetal_shader::RootType;
use baremetal_shader::emit::UserData;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The D3D12 build flag of an update.
const PERFORM_UPDATE: u32 = 0x20;
/// Presents after which a structure that is not built any more is forgotten (`verify`): more than the
/// title has frames in flight, as each of them may have its own.
const FORGOTTEN: u64 = 8;

/// A build description as the title's builder takes it: destination, inputs (level, flags, count,
/// layout, descriptions), source, scratch, how many sizes are asked for, and more.
type Description = [u32; 20];

/// As at launch; the switch means something only where rays are queries and the builder runs.
fn mode() -> PrepMode {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    static MODE: OnceLock<PrepMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if shaders::queries_on() && shaders::builder_runs() {
            PrepMode::read(&baremetal_core::switches::BVH_SKIP)
        } else {
            PrepMode::Off
        }
    })
}

/// Whether the run was started with `1`: only then may a schedule switch it.
pub(super) fn at_launch() -> bool {
    mode() == PrepMode::On
}

/// What is remembered of the builds left out, by presents.
struct State {
    /// A program that walks the title's structures in software was dispatched.
    needed: AtomicBool,
    /// One more than the present after which a build was last left out; 0 for none.
    last: AtomicU64,
}

static STATE: State = State {
    needed: AtomicBool::new(false),
    last: AtomicU64::new(0),
};

impl State {
    /// Whether a build that is recorded after present `now` is left out.
    fn leaves_out(&self, now: u64) -> bool {
        let leaves_out = !self.needed.load(Relaxed);
        if leaves_out {
            self.last.store(now + 1, Relaxed);
        }
        leaves_out
    }

    /// A program that walks in software is dispatched after present `now`: whether that has to
    /// wait, as the frames just before it lack builds.
    fn waits(&self, now: u64) -> bool {
        if !self.needed.swap(true, Relaxed) {
            tracing::warn!(
                "bvh skip: a program walks the title's ray structures in software, so they are all built from now on"
            );
        }
        let last = self.last.load(Relaxed);
        last != 0 && now <= last + 1
    }
}

/// Whether `d` is work of every frame: a top level built anew, or a bottom level updated where it
/// stands. A build whose size the title asks for is not.
fn every_frame(d: &Description) -> bool {
    let (top, flags) = (d[2] == 0, d[3]);
    d[12] == 0
        && if top {
            flags & (ALLOW_UPDATE | PERFORM_UPDATE) == 0
        } else {
            flags & PERFORM_UPDATE != 0 && d[8..10] == d[..2]
        }
}

/// The descriptions of a call of the title's builder that it still gets; `None` for all of them,
/// where the title has them.
pub fn kept(descriptions: u32, at: u64) -> Option<Vec<Description>> {
    let verify = mode() == PrepMode::Verify;
    if !verify && !ab::Switch::BvhSkip.enabled(at_launch()) || descriptions > rt::MOST_DESCRIPTIONS
    {
        return None;
    }
    let mut all = vec![[0; 20]; descriptions as usize];
    if at == 0 || !rt::read_into(at, &mut all) {
        return None;
    }
    let out = all.iter().filter(|d| every_frame(d)).count();
    let now = glue::presents();
    if verify {
        note(&all, now);
    } else if out == 0 || !STATE.leaves_out(now) {
        return None;
    }
    count(Metric::BvhSkip, out as u64);
    all.retain(|d| !every_frame(d));
    (!verify).then_some(all)
}

/// Whether a dispatch of `pipeline` is left out: its program walks in software what was not built.
pub(super) fn waits(pipeline: This, builder: bool) -> bool {
    let verify = match mode() {
        PrepMode::Off => return false,
        mode => mode == PrepMode::Verify,
    };
    if builder {
        if verify && let Some(program) = crate::pipeline::compute_shader(pipeline) {
            lock(&BUILDERS).insert(program.hash.clone());
        }
        return false;
    }
    if !crate::pipeline::walks_in_software(pipeline) {
        return false;
    }
    count(Metric::BvhSkipWalks, 1);
    !verify && STATE.waits(glue::presents())
}

/// `verify`: the structures that `1` would leave out: their bytes and the present they were last
/// built after, by title address.
static LEFT_OUT: Mutex<BTreeMap<u64, (u64, u64)>> = Mutex::new(BTreeMap::new());
/// `verify`: the builder's programs, by hash.
static BUILDERS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn note(all: &[Description], now: u64) {
    let mut left_out = lock(&LEFT_OUT);
    left_out.retain(|_, &mut (_, built)| built + FORGOTTEN > now);
    for d in all.iter().filter(|d| every_frame(d)) {
        let at = rt::quad(d, 0);
        // Its header holds its size once it was built a first time.
        let bytes = match rt::read::<2>(at) {
            Some([_, size]) if left_out.contains_key(&at) => bvh_copy_trace::header_size(size),
            _ => bvh_copy_trace::header_size(0),
        };
        left_out.insert(at, (bytes, now));
    }
}

/// Whether one of `structures` has bytes in `[at, at + bytes)`.
fn meets(structures: &BTreeMap<u64, (u64, u64)>, at: u64, bytes: u64) -> bool {
    let before = structures.range(..at.saturating_add(bytes)).next_back();
    before.is_some_and(|(&start, &(size, _))| start + size > at)
}

/// Whether the pipeline of `name` (its shaders' stages and hashes) is one of the title's builder.
fn is_builders(name: &str) -> bool {
    lock(&BUILDERS)
        .iter()
        .any(|hash| name.contains(hash.as_str()))
}

/// How a ray query's program that also reads memory by address is given a structure.
const QUERY: &str = "its own query's view";

/// Counts a reader and names it the first time.
fn reader(program: &str, how: &'static str, at: u64) {
    static NAMED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let queries = how == QUERY;
    let metric = if queries {
        Metric::BvhSkipQueryViews
    } else {
        Metric::BvhSkipReaders
    };
    count(metric, 1);
    if !lock(&NAMED).insert(format!("{program} {how}")) {
        return;
    }
    if queries {
        tracing::warn!(
            program,
            at = format_args!("{at:#x}"),
            "bvh skip: a ray query's program can read memory by address, its code must not read the structure"
        );
    } else {
        tracing::warn!(
            program,
            how,
            at = format_args!("{at:#x}"),
            "bvh skip: something is given a structure that 1 would leave out"
        );
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// `verify`: counts the programs of draw or dispatch `c` that are given a structure that `1`
    /// leaves out, and a copy from one.
    pub(super) fn count_structure_readers(&self, c: &Cmd<B>) {
        if mode() != PrepMode::Verify {
            return;
        }
        for (program, how, at) in self.structure_readers(c, &lock(&LEFT_OUT)) {
            if is_builders(program) {
                count(Metric::BvhSkipOwn, 1);
            } else {
                reader(program, how, at);
            }
        }
    }

    /// What of `c` is given one of `structures`: its name, how, and at which address.
    fn structure_readers<'c>(
        &self,
        c: &'c Cmd<B>,
        structures: &BTreeMap<u64, (u64, u64)>,
    ) -> Vec<(&'c str, &'static str, u64)> {
        let (root, binding) = match c {
            Cmd::Draw { root, binding, .. } => (root, binding.as_deref()),
            Cmd::Dispatch { root, pso, .. } => (root, pso.binding.as_ref()),
            Cmd::Copy { src, len, .. } if meets(structures, *src, *len as u64) => {
                return vec![("no program", "a copy", *src)];
            }
            _ => return Vec::new(),
        };
        let programs = binding
            .into_iter()
            .chain(binding.and_then(|b| b.ps.as_deref()));
        programs
            .filter_map(|b| {
                self.given(root, b, structures)
                    .map(|(how, at)| (&*b.name, how, at))
            })
            .collect()
    }

    /// How program `b` is given one of `structures` under `root`, and at which address.
    fn given(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        structures: &BTreeMap<u64, (u64, u64)>,
    ) -> Option<(&'static str, u64)> {
        let by_address = b
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Descriptor);
        for slot in b
            .views
            .iter()
            .map(|v| v.0)
            .chain(by_address.map(|u| u.slot))
        {
            if let Some(Some(Root::View(at))) = root.get(usize::from(slot))
                && meets(structures, *at, 1)
            {
                return Some(("a root view", *at));
            }
        }
        let dwords = Self::step(HeapKind::Resource) as u32 / 4;
        let mut own = None;
        for &(slot, entries) in &b.table_entries {
            for entry in 0..entries {
                let (table, dword) = (usize::from(slot), entry as u32 * dwords);
                if let Some(at) = self.structure_address(root, table, dword) {
                    if !(b.memory && b.view_addresses) || !meets(structures, at, 1) {
                        continue;
                    }
                    // A query's own view names the Metal structure that is bound for it.
                    let query = |u: &UserData| {
                        rt::structure_slot(u).is_some() && (u.slot, u.dword) == (slot, dword)
                    };
                    if !b.user_data.iter().any(query) {
                        return Some(("a view of it", at));
                    }
                    own = own.or(Some((QUERY, at)));
                } else if let Some(EntryView::Buffer { addr, size, .. }) =
                    self.entry_view(root, table, entry as u64)
                    && meets(structures, addr, u64::from(size))
                {
                    return Some(("a buffer view", addr));
                }
            }
        }
        own
    }
}

#[cfg(test)]
thread_local! {
    /// The mode on this thread.
    pub(super) static TEST_MODE: std::cell::Cell<Option<PrepMode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use crate::native::list::{ComputePso, View};
    use crate::pipeline::{compute_shader, test_compute, test_compute_container};

    const TOP: u32 = 0;
    const BOTTOM: u32 = 1;

    /// A build at `at` with `flags`, from the structure at `source`.
    fn build(at: u32, level: u32, flags: u32, source: u32) -> Description {
        let mut d = [0; 20];
        (d[0], d[2], d[3], d[8]) = (at, level, flags, source);
        d
    }

    /// The only test that uses the state of the process.
    #[test]
    fn the_titles_builder_keeps_what_is_not_work_of_every_frame() {
        let sized = |mut d: Description| {
            d[12] = 1;
            d
        };
        let every = [
            build(0x100, TOP, 0, 0),
            build(0x200, TOP, 4, 0),
            build(0x300, BOTTOM, PERFORM_UPDATE | ALLOW_UPDATE, 0x300),
        ];
        let stay = [
            build(0x400, BOTTOM, ALLOW_UPDATE, 0),
            build(0x500, BOTTOM, PERFORM_UPDATE, 0x400),
            build(0x600, TOP, ALLOW_UPDATE, 0),
            build(0x600, TOP, PERFORM_UPDATE, 0x600),
            sized(every[0]),
            sized(every[2]),
        ];
        let call = [
            every[0], stay[0], every[1], stay[1], every[2], stay[2], stay[3], stay[4], stay[5],
        ];
        let kept = |d: &[Description]| kept(d.len() as u32, d.as_ptr() as u64);
        for mode in [PrepMode::Off, PrepMode::Verify] {
            TEST_MODE.set(Some(mode));
            assert_eq!(kept(&call), None);
        }
        assert!(lock(&LEFT_OUT).keys().copied().eq([0x100, 0x200, 0x300]));
        TEST_MODE.set(Some(PrepMode::On));
        assert_eq!(kept(&call).as_deref(), Some(&stay[..]));
        assert_eq!(kept(&every), Some(Vec::new()));
        assert_eq!(
            kept(&stay),
            None,
            "nothing to leave out: the title's own array is passed on"
        );

        // image_bvh64_intersect_ray v[12:15], v[0:11], s[8:11] behind a descriptor made in code: no
        // walk that a query could stand for.
        let code = [
            0xBE88_0380,
            0xBE89_0B81,
            0xBE8A_03C1,
            0xBE8B_03FF,
            0x8900_03FF,
            0xF19C_9F01,
            0x0002_0C00,
            0xBF81_0000,
        ];
        let program = test_compute(&test_compute_container(&code, &[], 5));
        assert!(!waits(program, false), "not translated yet");
        let name = format!("{:?}", compute_shader(program).unwrap());
        assert!(
            !waits(program, true) && !is_builders(&name),
            "noted by the check only"
        );
        TEST_MODE.set(Some(PrepMode::Verify));
        assert!(!waits(program, true) && is_builders(&name), "{name}");
        TEST_MODE.set(Some(PrepMode::On));
        compute_shader(program).unwrap().native().unwrap();
        // Known only with BAREMETAL_RAY_QUERIES and BAREMETAL_METAL_RT set, as in one of the suites.
        assert_eq!(waits(program, false), shaders::queries_on());
        assert_eq!(
            kept(&call).is_none(),
            shaders::queries_on(),
            "everything is built again"
        );
        TEST_MODE.set(None);
    }

    #[test]
    fn a_software_walk_waits_for_whole_frames_and_ends_the_leaving_out() {
        let state = || State {
            needed: AtomicBool::new(false),
            last: AtomicU64::new(0),
        };
        assert!(!state().waits(7), "nothing was left out");
        let s = state();
        assert!(s.leaves_out(0) && s.leaves_out(1));
        assert_eq!(
            [1, 2, 3, 4].map(|now| s.waits(now)),
            [true, true, true, false]
        );
        assert!(!s.leaves_out(4));
    }

    #[test]
    fn a_program_that_is_given_a_structure_is_found() {
        const AT: u64 = 0x1_0000;
        let h = NativeHost::new(Recording::default());
        let records = [[0u32; 8]; 4];
        let start = records.as_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
        let null = std::ptr::null();
        for (entry, at) in [(0, AT), (3, AT * 2)] {
            let mut view = [0u32; 10];
            (view[1], view[4]) = (11, at as u32);
            crate::descriptor::create_srv(null, null, &view, start + 32 * entry);
        }
        for (entry, at) in [(1, AT as u32 + 0x200), (2, 0x100)] {
            crate::descriptor::create_cbv(null, &[at, 0, 256, 0], start + 32 * entry);
        }
        let structures = BTreeMap::from([(AT, (1024, 0))]);
        let table = |at, entries, user_data, by_address| {
            let b = Binding {
                table_entries: vec![(1, entries)],
                user_data,
                memory: by_address,
                view_addresses: by_address,
                ..Binding::default()
            };
            h.given(
                &[None, Some(Root::Table(heap.clone(), at))],
                &b,
                &structures,
            )
            .map(|(how, _)| how)
        };
        let query = UserData {
            index: 0,
            slot: 1,
            root: RootType::Other(0x4c41_0105),
            dword: 0,
        };
        assert_eq!(table(0, 1, Vec::new(), true), Some("a view of it"));
        assert_eq!(table(0, 1, Vec::new(), false), None, "in reach, never read");
        assert_eq!(table(0, 1, vec![query], false), None);
        assert_eq!(table(0, 1, vec![query], true), Some(QUERY));
        let both = table(0, 2, vec![query], true);
        assert_eq!(both, Some("a buffer view"), "the reader for certain");
        assert_eq!(table(1, 1, Vec::new(), true), Some("a buffer view"));
        assert_eq!(table(2, 2, Vec::new(), true), None);
        let reads = |c: &Cmd<Recording>| {
            h.structure_readers(c, &structures)
                .iter()
                .map(|r| (r.0.to_owned(), r.1, r.2))
                .collect::<Vec<_>>()
        };
        for (at, found) in [
            (0, vec![("compute 0123".to_owned(), "a view of it", AT)]),
            (3, Vec::new()),
        ] {
            let binding = Binding {
                name: "compute 0123".into(),
                table_entries: vec![(0, 1)],
                memory: true,
                view_addresses: true,
                ..Binding::default()
            };
            let dispatch = Cmd::Dispatch {
                pso: ComputePso {
                    pso: (),
                    threads: [1; 3],
                    binding: Some(binding),
                }
                .into(),
                root: vec![Some(Root::Table(heap.clone(), at))],
                heaps: (None, None),
                groups: [1; 3],
                threads: [u32::MAX; 3],
                indirect: None,
                count: None,
                records: (0, 1),
            };
            assert_eq!(reads(&dispatch), found);
        }
        assert_eq!(
            reads(&Cmd::Copy {
                dst: 0,
                src: AT - 4,
                len: 8
            })
            .len(),
            1
        );
        assert_eq!(
            reads(&Cmd::Copy {
                dst: AT,
                src: AT - 8,
                len: 8
            })
            .len(),
            0
        );
        let root = |at, views| {
            let b = Binding {
                views,
                ..Binding::default()
            };
            h.given(&[Some(Root::View(at))], &b, &structures)
                .map(|(how, _)| how)
        };
        assert_eq!(root(AT + 1023, vec![(0, View::Srv)]), Some("a root view"));
        assert_eq!(root(AT + 1024, vec![(0, View::Srv)]), None);
        assert_eq!(root(AT, Vec::new()), None, "set for another program");
    }
}

//! `BAREMETAL_EXACT_ORDER` on whole submissions, as the backend gets them. No GPU.

use super::super::super::list::{Named, View};
use super::super::exact_order::{FORCED, PASSED_OVER};
use super::*;
use BarrierBefore::{None as Beside, Required, Title};

#[path = "exact_fences_tests.rs"]
mod exact_fences_tests;

/// Title memory: the same pool at two addresses.
const VA: u64 = 0x7000_0000;
const ALIAS: u64 = 0x7800_0000;
/// Entry `i` of the heap shows 256 bytes, `i` times this far into the pool.
const APART: u64 = 0x1000;
/// This entry shows what entry 0 does, at the other address.
const ALIASED: usize = 14;
const EMPTY: usize = 15;

struct Scene {
    host: NativeHost<Recording>,
    heap: Rc<NativeHeap<Recording>>,
    pool: PoolInfo,
    _memory: Vec<u8>,
    _records: Box<[[u32; 8]; 16]>,
}

impl Scene {
    fn new() -> Self {
        Self::translated(PrepMode::Off)
    }

    /// `by_gpu`: whether the GPU makes its descriptors from the title's.
    fn translated(by_gpu: PrepMode) -> Self {
        // Room for 64 KiB of constants behind the entries' bytes.
        let memory = vec![0u8; 0x2_0000];
        let records = Box::new([[0u32; 8]; 16]);
        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = by_gpu;
        host.backend.accept_guest.set(true);
        host.backend.capture_passes.set(true);
        let pool = PoolInfo {
            id: 1,
            base: memory.as_ptr() as usize,
            len: memory.len(),
            memory_entry: None,
        };
        host.memory.mapped(VA as usize, pool.len, &pool, 0);
        let start = records.as_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, 16).unwrap();
        for i in 0..ALIASED {
            let at = VA + APART * i as u64;
            show(start + 32 * i as u64, at, by_gpu == PrepMode::On);
        }
        Scene {
            host,
            heap,
            pool,
            _memory: memory,
            _records: records,
        }
    }

    /// The commands of the submission's first pass.
    fn first_pass(
        &self,
        mode: PrepMode,
        lists: &[&NativeList<Recording>],
    ) -> Vec<CapturedDispatch> {
        FORCED.set(Some(mode));
        let queue = self.host.backend.create_queue().unwrap();
        self.host.execute(&queue, lists, &[], &[]).unwrap();
        FORCED.set(None);
        let passes = self.host.backend.captured_passes.take();
        let Some(CapturedPass::Compute(all)) = passes.into_iter().next() else {
            panic!("no compute pass")
        };
        all
    }

    /// Whether the submission's commands come in this order, with these barriers: each as it is
    /// without the switch, everything it takes along. The first keeps its barrier.
    #[track_caller]
    fn check(&self, lists: &[&NativeList<Recording>], order: &[(usize, BarrierBefore)]) {
        let off = self.first_pass(PrepMode::Off, lists);
        assert_eq!(
            self.first_pass(PrepMode::Verify, lists),
            off,
            "`verify` changes nothing"
        );
        let mut want: Vec<_> = order
            .iter()
            .map(|&(i, barrier_before)| CapturedDispatch {
                barrier_before,
                ..off[i].clone()
            })
            .collect();
        want[0].barrier_before = off[0].barrier_before;
        self.forget();
        assert_eq!(self.first_pass(PrepMode::On, lists), want);
    }

    /// Forgets which passes gained nothing: they are known by where their programs are, and the
    /// next one may be where a dropped one was.
    fn forget(&self) {
        self.host.exact_order.take();
    }

    /// Binds `pso` with the entry `to` in table 0 and `from` in table 1.
    fn bind(
        &self,
        l: &mut NativeList<Recording>,
        pso: &Rc<ComputePso<Recording>>,
        to: usize,
        from: usize,
    ) {
        l.set_heaps(Some(&self.heap), None);
        l.set_compute_pipeline(pso);
        l.set_compute_root_table(0, &self.heap, to);
        l.set_compute_root_table(1, &self.heap, from);
    }

    /// A dispatch of [`copy`] from one entry to another.
    fn copy(&self, l: &mut NativeList<Recording>, to: usize, from: usize) {
        self.bind(l, &pso(copy()), to, from);
        l.dispatch(1, 1, 1).unwrap();
    }
}

/// Makes the descriptor at `handle` an unordered access view of 256 bytes at `address`.
fn show(handle: u64, address: u64, by_gpu: bool) {
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    let view = crate::descriptor::View::Placed(true, resource, view);
    crate::descriptor::record_with_guest(handle, view, by_gpu);
}

fn pso(binding: Binding) -> Rc<ComputePso<Recording>> {
    Rc::new(ComputePso {
        pso: (),
        threads: [1; 3],
        binding: Some(binding),
    })
}

/// A program that writes the entry of table 0 and reads that of table 1.
fn copy() -> Binding {
    let table = |slot, writes| StageHeapElem::Table {
        slot,
        offset: 0,
        writes,
    };
    bounded(vec![table(0, true), table(1, false)])
}

fn bounded(bounded: Vec<StageHeapElem>) -> Binding {
    Binding {
        heap_access: StageHeapAccess {
            unbounded: false,
            unbounded_writes: false,
            bounded,
        },
        ..Binding::default()
    }
}

/// Two chains the title wrote one after the other, whoever translates the descriptors.
#[test]
fn a_dispatch_moves_up_to_those_it_needs_nothing_from() {
    for by_gpu in [PrepMode::Off, PrepMode::On] {
        let s = Scene::translated(by_gpu);
        let mut l = NativeList::default();
        for (to, from) in [(0, 1), (2, 0), (3, 1), (4, 3)] {
            s.copy(&mut l, to, from);
            l.barrier_of(Title);
        }
        s.check(&[&l], &[(0, Beside), (2, Beside), (1, Title), (3, Beside)]);
        let claimed = s.heap.guest.borrow().claimed_range(0);
        assert_eq!(claimed, (by_gpu == PrepMode::On).then_some((VA, 256)));
    }
}

/// The title's upscaler is a pass of its own with `BAREMETAL_FSR4`, in its place, and brings its own
/// dispatch for what FSR 4 cannot make. Without the switch nothing is cut.
#[test]
fn the_titles_upscaler_is_a_pass_of_its_own() {
    use super::super::title_upscale::FORCED as FSR4;
    let s = Scene::new();
    let mut l = NativeList::default();
    s.copy(&mut l, 0, 1);
    l.barrier_of(Title);
    let role = Some(crate::native::frame_inputs::Role::Upscale);
    s.bind(&mut l, &pso(Binding { role, ..copy() }), 2, 0);
    l.dispatch(1, 1, 1).unwrap();
    l.barrier_of(Title);
    s.copy(&mut l, 3, 2);
    let passes = |asked| {
        FSR4.set(asked);
        let queue = s.host.backend.create_queue().unwrap();
        s.host.execute(&queue, &[&l], &[], &[]).unwrap();
        FSR4.set(None);
        s.host.backend.captured_passes.take()
    };
    let off = passes(None);
    let [CapturedPass::Compute(all)] = &off[..] else {
        panic!("one pass: {off:?}")
    };
    for (asked, why) in [((true, false), "no colour"), ((false, false), "")] {
        let on = passes(Some(asked));
        let [CapturedPass::Compute(a), CapturedPass::TitleUpscale(Some(said), b), CapturedPass::Compute(c)] = &on[..] else {
            panic!("three passes: {on:?}")
        };
        assert_eq!(*said, why);
        let same = |found: &[CapturedDispatch], of: &CapturedDispatch| {
            // A pass of its own waits by itself.
            matches!(found, [one] if CapturedDispatch { barrier_before: of.barrier_before, ..one.clone() } == *of)
        };
        assert!(same(a, &all[0]) && same(b, &all[1]) && same(c, &all[2]), "{on:?} for {all:?}");
    }
}

/// The same bytes at another address are the same bytes.
#[test]
fn a_dispatch_waits_for_a_write_at_another_address_of_the_memory() {
    let s = Scene::new();
    show(s.heap.start + 32 * ALIASED as u64, ALIAS, false);
    s.host.memory.mapped(ALIAS as usize, s.pool.len, &s.pool, 0);
    let mut l = NativeList::default();
    for (to, from) in [(0, 1), (2, ALIASED), (3, 1)] {
        s.copy(&mut l, to, from);
        l.barrier_of(Title);
    }
    s.check(&[&l], &[(0, Beside), (2, Beside), (1, Title)]);
}

/// The records and the count of an `ExecuteIndirect` are read; its further records move with it.
#[test]
fn indirect_records_are_read_and_stay_together() {
    let s = Scene::new();
    let indirect = |l: &mut NativeList<Recording>| {
        s.bind(l, &pso(copy()), 5, 1);
        let (first, count) = (VA + 2 * APART, VA + 3 * APART);
        l.indirect_records(first, 16, 3, Some(count), |l, record, count| {
            let (at, index) = count.unwrap();
            l.dispatch_indirect_counted(record, at, index)
        })
        .unwrap();
    };
    let mut l = NativeList::default();
    s.copy(&mut l, 0, 1);
    l.barrier_of(Title);
    s.copy(&mut l, 4, 0);
    l.barrier_of(Title);
    indirect(&mut l);
    s.check(
        &[&l],
        &[
            (0, Beside),
            (2, Beside),
            (3, Beside),
            (4, Beside),
            (1, Title),
        ],
    );
    // One that waits for what writes its records, then its count.
    for written in [2, 3] {
        let mut l = NativeList::default();
        s.copy(&mut l, written, 1);
        l.barrier_of(Title);
        indirect(&mut l);
        l.barrier_of(Title);
        s.copy(&mut l, 4, 1);
        s.check(
            &[&l],
            &[
                (0, Beside),
                (4, Beside),
                (1, Title),
                (2, Beside),
                (3, Beside),
            ],
        );
    }
}

/// What a program is known to use, and what it may.
#[test]
fn a_dispatch_waits_for_whatever_it_may_use() {
    let s = Scene::new();
    let table = |offset| StageHeapElem::Table {
        slot: 1,
        offset,
        writes: false,
    };
    let any = |textures, buffers, writes| Binding {
        heap_access: StageHeapAccess {
            unbounded: true,
            unbounded_writes: writes,
            bounded: Vec::new(),
        },
        unbounded_textures: textures,
        unbounded_buffers: buffers,
        ..Binding::default()
    };
    let view = |view| Binding {
        views: vec![(2, view)],
        ..bounded(Vec::new())
    };
    let constants = view(View::Cbv);
    let fixed = |index| {
        bounded(vec![StageHeapElem::Fixed {
            index,
            writes: false,
        }])
    };
    let near = VA + 3 * APART;
    // Behind a write of entry 0's bytes: a program, its root view, and whether it waits.
    let entry = |offset: usize| bounded(vec![table(offset as u32)]);
    let cases = [
        ("the entry of a table", entry(0), 0, true),
        ("another entry of it", entry(1), 0, false),
        ("an empty entry", entry(EMPTY), 0, false),
        ("an entry past the heap", entry(EMPTY + 1), 0, true),
        ("a fixed entry", fixed(0), 0, true),
        ("another fixed entry", fixed(1), 0, false),
        ("constants elsewhere", constants.clone(), near, false),
        ("constants there", constants, VA, true),
        ("a root view", view(View::Srv), near, true),
        ("any buffer", any(false, true, false), 0, true),
        ("any texture", any(true, false, false), 0, false),
        ("anything", any(false, false, true), 0, true),
    ];
    for (what, binding, at, waits) in cases {
        let mut l = NativeList::default();
        s.copy(&mut l, 0, 2);
        l.barrier_of(Title);
        s.bind(&mut l, &pso(binding), 4, 0);
        l.set_compute_root_view(2, at);
        l.dispatch(1, 1, 1).unwrap();
        s.forget();
        let got = s.first_pass(PrepMode::On, &[&l]);
        let barrier = if waits { Title } else { Beside };
        assert_eq!(got[1].barrier_before, barrier, "{what}");
    }
}

/// A pass that gained nothing is passed over for a while, then looked at again.
#[test]
fn a_pass_that_gains_nothing_is_looked_at_again_later() {
    let s = Scene::new();
    let program = pso(copy());
    let second_from = |from| {
        let mut l = NativeList::default();
        for (to, from) in [(0, 1), (2, from)] {
            s.bind(&mut l, &program, to, from);
            l.dispatch(1, 1, 1).unwrap();
            l.barrier_of(Title);
        }
        s.first_pass(PrepMode::On, &[&l])[1].barrier_before
    };
    assert_eq!(second_from(0), Title);
    for _ in 0..PASSED_OVER {
        assert_eq!(second_from(1), Title);
    }
    assert_eq!(second_from(1), Beside);
}

/// Nothing passes the end of a list.
#[test]
fn the_ends_of_a_list_are_kept() {
    let s = Scene::new();
    let [mut a, mut b] = [NativeList::default(), NativeList::default()];
    s.copy(&mut a, 0, 1);
    for (to, from) in [(2, 1), (3, 2), (4, 1)] {
        s.copy(&mut b, to, from);
        b.barrier_of(Title);
    }
    s.check(
        &[&a, &b],
        &[(0, Beside), (1, Required), (3, Beside), (2, Required)],
    );
}

/// `verify` finds a wait that is missing, and a use the title names that nobody saw.
#[test]
fn the_titles_barriers_tell_what_is_missing() {
    const WRITTEN: u32 = 0x10;
    const READ: u32 = 0x80;
    let s = Scene::new();
    for i in 0..4 {
        s.host
            .register_buffer(0x100 + i, VA + APART * i as u64, 256);
    }
    let name = |i: usize, before, after| Named {
        resource: 0x100 + i,
        before,
        after,
        orders: true,
    };
    let mut l = NativeList::default();
    s.copy(&mut l, 0, 1);
    s.copy(&mut l, 2, 0);
    s.copy(&mut l, 0, 1);
    s.first_pass(PrepMode::Off, &[&l]);
    let cmds: Vec<_> = l.cmds.iter().collect();
    let check = |of: &[u32], at: usize, names: &[Named]| {
        let names = [
            (5, &Arc::from([name(0, 0, WRITTEN)])),
            (5 + at, &Arc::from(names)),
        ];
        s.host.check_steps(&cmds, 5, of, &names, false)
    };
    let handed = [name(0, WRITTEN, READ)];
    assert_eq!(check(&[1, 2, 3], 1, &handed), [0, 0]);
    // The read beside the write, then the next write beside the read.
    assert_eq!(check(&[1, 1, 2], 1, &handed), [1, 0]);
    assert_eq!(check(&[1, 2, 2], 2, &handed), [1, 0]);
    // The title says that something wrote entry 3's buffer.
    let other = [name(3, READ, WRITTEN)];
    let twice = [
        (5, &Arc::from(other)),
        (7, &Arc::from([name(3, WRITTEN, READ)])),
    ];
    assert_eq!(
        s.host.check_steps(&cmds, 5, &[1, 2, 3], &twice, false),
        [0, 1]
    );
}

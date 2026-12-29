//! Prepare the union of table ranges at Close. Only numbers cross the recording lock.
//! The submitter still resolves the first reference to each heap and reads all slot memory.
use super::*;
use std::sync::OnceLock;

fn parse(value: &str) -> (PrepMode, bool) {
    let runs = PrepMode::from_value(if value == "on" { "1" } else { value });
    (runs, matches!(value, "on" | "verify"))
}

pub(crate) fn mode() -> (PrepMode, bool) {
    #[cfg(test)]
    if tests::ACTIVE.get() {
        return (PrepMode::On, true);
    }
    static MODE: OnceLock<(PrepMode, bool)> = OnceLock::new();
    *MODE.get_or_init(|| parse(&baremetal_core::switches::SLOT_RUNS.value()))
}

pub(super) struct Heap {
    id: usize,
    at: usize,
    slot: usize,
    before: usize,
    words: Vec<(u32, u64, u64)>,
}

#[derive(Default)]
pub(in crate::native) struct Plan {
    pub(in crate::native) slow: usize,
    pub(in crate::native) fast: usize,
    heaps: Vec<Heap>,
    picks: Vec<usize>,
    check: Vec<usize>,
}

#[derive(Default)]
pub(in crate::native) struct Builder {
    plan: Plan,
    scratch: Vec<Wanted>,
    typed: Option<TypedReads>,
    at: usize,
}

pub(in crate::native) fn build(
    slow: usize,
    fast: usize,
    record: impl FnOnce(&mut Builder) -> Option<()>,
) -> Option<Arc<Plan>> {
    thread_local! {
        static BUILDER: RefCell<Builder> = RefCell::default();
    }
    BUILDER.with_borrow_mut(|b| {
        let ok = record(b);
        let mut plan = std::mem::take(&mut b.plan);
        plan.slow = slow;
        plan.fast = fast;
        for (h, w) in plan.heaps.iter_mut().zip(&mut b.scratch) {
            w.sort();
            h.words = w
                .list
                .iter()
                .map(|&(i, bits)| (i, bits, w.typed[i as usize]))
                .collect();
            w.clear();
        }
        ok.map(|()| Arc::new(plan))
    })
}

type Args<'a, B> = (&'a [Option<Root<B>>], Option<&'a Binding>);

fn args<B: GraphicsBackend>(cmd: &Cmd<B>) -> Option<Args<'_, B>> {
    match cmd {
        Cmd::Dispatch { root, pso, .. } => Some((root, pso.binding.as_ref())),
        Cmd::Draw { root, binding, .. } => Some((root, binding.as_deref())),
        _ => None,
    }
}

pub(super) fn picks(binding: Option<&Binding>) -> bool {
    binding.is_some_and(|b| b.picks_written.as_ref().is_none_or(|v| !v.is_empty()))
}

impl Builder {
    pub(in crate::native) fn slow<B: DescriptorBackend>(&mut self, at: usize, cmd: &Cmd<B>) {
        let Some((root, binding)) = args(cmd) else {
            return;
        };
        let check = matches!(cmd, Cmd::Draw { targets, .. } if targets.color.is_empty() && targets.depth.is_none());
        self.command(at, binding, check);
        for (slot, entry) in root.iter().enumerate() {
            if let Some(Root::Table(heap, first)) = entry {
                self.table(slot, heap, *first, binding);
            }
        }
    }

    pub(in crate::native) fn command(&mut self, at: usize, binding: Option<&Binding>, check: bool) {
        self.at = at;
        self.typed = binding.map(|b| TypedReads::of(Some(b)));
        if check {
            self.plan.check.push(at);
        }
        if picks(binding) {
            self.plan.picks.push(at);
        }
    }

    pub(in crate::native) fn table<B: DescriptorBackend>(
        &mut self,
        slot: usize,
        heap: &NativeHeap<B>,
        first: usize,
        binding: Option<&Binding>,
    ) {
        let span = NativeHost::table_span(heap, slot, first, binding);
        if span.is_empty() {
            return;
        }
        let id = std::ptr::from_ref(heap) as usize;
        let heaps = &mut self.plan.heaps;
        let i = heaps.iter().position(|h| h.id == id).unwrap_or_else(|| {
            let i = heaps.len();
            let before = self.plan.picks.len();
            heaps.push(Heap {
                id,
                at: self.at,
                slot,
                before,
                words: Vec::new(),
            });
            if i == self.scratch.len() {
                self.scratch.push(Wanted::default());
            }
            self.scratch[i].fit(heap.count);
            i
        });
        let typed = self
            .typed
            .as_ref()
            .map_or(TypedPromote::All, |reads| reads.table(slot, first));
        self.scratch[i].add(span, typed);
    }
}

impl Heap {
    fn find<'a, B: GraphicsBackend>(
        &self,
        list: &'a NativeList<B>,
    ) -> Option<&'a Rc<NativeHeap<B>>> {
        match args(list.cmds.get(self.at)?)?.0.get(self.slot)? {
            Some(Root::Table(h, _)) if Rc::as_ptr(h) as usize == self.id => Some(h),
            _ => None,
        }
    }

    pub(super) fn merge(&self, wanted: &mut Wanted) {
        for &(i, bits, typed) in &self.words {
            let i = i as usize;
            wanted.slots[i] |= bits;
            wanted.typed[i] |= typed;
            wanted.words[i / 64] |= 1 << (i % 64);
        }
    }
}

impl Plan {
    pub(super) fn fits<B: DescriptorBackend>(
        &self,
        host: &NativeHost<B>,
        list: &NativeList<B>,
    ) -> bool {
        // Resolution can drop commands. Check before making any change to the submission.
        !self.heaps.is_empty()
            && list.cmds.len() == self.fast + self.slow
            && self.check.iter().all(|&at| {
                matches!(&list.cmds[at],
                Cmd::Draw { targets, pso, .. } if !targets.color.is_empty() ||
                    targets.depth.is_some() || host.backend.render_pipeline_targetless(pso))
            })
            && self.heaps.iter().all(|h| h.find(list).is_some())
    }

    // Keep pick reads before the first heap of the same command, including across heap changes.
    pub(super) fn visit<B: GraphicsBackend>(
        &self,
        list: &NativeList<B>,
        mut heap: impl FnMut(&Rc<NativeHeap<B>>, &Heap),
        mut pick: impl FnMut(usize, Args<'_, B>),
    ) {
        let mut next = 0;
        let mut through = |i, end| {
            for &at in &self.picks[next..end] {
                pick(i, args(&list.cmds[at]).expect("recorded draw or dispatch"));
            }
            next = end;
        };
        for (i, h) in self.heaps.iter().enumerate() {
            through(i, h.before);
            heap(h.find(list).expect("checked by fits"), h);
        }
        through(self.heaps.len(), self.picks.len());
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::direct_vsharp::tests::{
        DirectRecording, cbv_vsharp, write_guest_slot,
    };
    use super::super::tests::World;
    use super::*;
    use crate::native::list_local::slot_plan_tests::{close, local_dispatch, submitted};
    use crate::native::title::{TitleList, Wait};

    thread_local! {
        pub(super) static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    fn with_plans(f: impl FnOnce()) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE.set(false);
            }
        }
        let _reset = Reset;
        ACTIVE.set(true);
        f();
    }

    type List = NativeList<DirectRecording>;

    fn closed(list: List) -> TitleList<DirectRecording> {
        let mut l = TitleList::default();
        l.list = list;
        close(&mut l);
        l
    }

    #[test]
    fn only_on_and_verify_plan_slots() {
        for v in ["off", "", "0", "1", "2", "verify", "invalid"] {
            assert_eq!(parse(v), (PrepMode::from_value(v), v == "verify"));
        }
        assert_eq!(parse("on"), (PrepMode::On, true));
    }

    fn compare(w: &World, list: &List) {
        w.host.check_slot_plan(list);
    }

    #[test]
    fn slots_match_for_compute_and_draw_bindings() {
        let w = World::new((PrepMode::On, true));
        let other = World::new((PrepMode::On, true));
        let masks = |bits| Some(std::array::from_fn(|i| if i == 0 { bits } else { 0 }));
        let pixel = |mask| {
            Rc::new(Binding {
                table_entries: vec![(0, 79), (17, 30)],
                typed_buffers: true,
                typed_buf_masks: mask,
                ..Binding::default()
            })
        };
        let mut list = List::default();
        for binding in [
            None,
            Some(Binding::default()),
            Some(Binding {
                typed_buffers: true,
                ..Binding::default()
            }),
            Some(Binding {
                typed_buffers: true,
                typed_buf_masks: masks(5),
                ..Binding::default()
            }),
            Some(Binding {
                typed_buf_masks: masks(2),
                ps: Some(pixel(masks(9))),
                ..Binding::default()
            }),
            Some(Binding {
                typed_buf_masks: masks(0),
                ps: Some(pixel(None)),
                picks_written: None,
                ..Binding::default()
            }),
            Some(Binding {
                picks_written: Some(vec![(0, 1, None)]),
                ..Binding::default()
            }),
        ] {
            list.set_compute_pipeline(&Rc::new(ComputePso {
                pso: (),
                threads: [1; 3],
                binding: binding.clone(),
            }));
            list.set_compute_root_table(0, &w.heap, 63);
            list.set_compute_root_view(1, 0);
            list.set_compute_root_constants(2, &[1, 2]);
            list.set_compute_root_table(17, &other.heap, 190);
            list.set_compute_root_table(18, &other.heap, other.heap.count);
            list.dispatch(1, 1, 1).unwrap();
            list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
            list.set_graphics_binding(binding.map(Rc::new));
            list.set_graphics_root_table(0, &other.heap, 61);
            list.set_graphics_root_table(17, &w.heap, 80);
            list.set_render_targets(&[Rc::new(1)], None);
            list.draw_instanced(3, 1, 0, 0).unwrap();
            let l = closed(list.cut());
            compare(&w, &submitted(&l, l.list.snapshot()));
        }
    }

    #[test]
    fn local_and_ordinary_commands_interleave_in_heap_order() {
        let w = World::new((PrepMode::On, true));
        let other = World::new((PrepMode::On, true));
        let mut l = TitleList::default();
        l.list = w.list(&[(0, 1, None), (64, 24, Some(1))]);
        let local = other.list(&[(41, 31, Some(7))]);
        local_dispatch(&mut l, &local.cmds[0]);
        close(&mut l);
        let mut merged = l.list.snapshot();
        merged.cmds.insert(1, local.cmds[0].clone());
        compare(&w, &submitted(&l, merged));
        let shorter = submitted(&l, l.list.snapshot());
        assert!(!shorter.slot_plan.as_ref().unwrap().fits(&w.host, &shorter));
    }

    #[test]
    fn growth_after_close_walks_the_new_table_and_reset_forgets_the_plan() {
        let w = World::new((PrepMode::On, true));
        let mut l = closed(w.list(&[(5, 1, None)]));
        l.list.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(Binding {
                table_entries: vec![(0, 100)],
                ..Binding::default()
            }),
        }));
        l.list.dispatch(1, 1, 1).unwrap();
        let grown = submitted(&l, l.list.snapshot());
        assert!(grown.slot_plan.is_none());
        with_plans(|| w.host.execute(&(), &[&grown], &[], &[]).unwrap());
        assert!(
            w.host.slots.wanted.borrow()[0]
                .1
                .list
                .iter()
                .any(|&(i, bits)| i == 1 && bits & (1 << 36) != 0)
        );
        close(&mut l);
        compare(&w, &submitted(&l, l.list.snapshot()));
        l.reset();
        l.list = w.list(&[(10, 1, None), (15, 1, None)]);
        assert!(submitted(&l, l.list.snapshot()).slot_plan.is_none());
        close(&mut l);
        l.wait(Wait {
            address: 0,
            bytes: 4,
            comparison: 0,
            reference: 0,
            mask: 0,
        });
        assert_eq!(l.done.len(), 1);
        l.list = w.list(&[(40, 35, None)]);
        assert!(submitted(&l, l.list.snapshot()).slot_plan.is_none());
        close(&mut l);
        let mut segment = submitted(&l, l.list.snapshot());
        compare(&w, &segment);
        segment.reset();
        assert!(segment.slot_plan.is_none());
    }

    #[test]
    fn a_replaced_heap_or_missing_target_prevents_use() {
        let w = World::new((PrepMode::On, true));
        let other = World::new((PrepMode::On, true));
        let mut list = w.list(&[(0, 8, None)]);
        let l = closed(list.snapshot());
        let replaced = submitted(&l, other.list(&[(0, 8, None)]));
        assert!(
            !replaced
                .slot_plan
                .as_ref()
                .unwrap()
                .fits(&w.host, &replaced)
        );
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_root_table(0, &w.heap, 45);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        let l = closed(list);
        let missing = submitted(&l, l.list.snapshot());
        assert!(!missing.slot_plan.as_ref().unwrap().fits(&w.host, &missing));
    }

    #[test]
    fn per_command_cover_forces_the_walk() {
        let mut w = World::new((PrepMode::On, true));
        w.host.slots.again.mode = PrepMode::On;
        let l = closed(w.list(&[(5, 33, None)]));
        let list = submitted(&l, l.list.snapshot());
        let before = FALLBACK.load(Ordering::Relaxed);
        with_plans(|| w.host.execute(&(), &[&list], &[], &[]).unwrap());
        assert_eq!(FALLBACK.load(Ordering::Relaxed), before + 1);
        assert_eq!(
            w.host.slots.wanted.borrow()[0].1.list,
            [(0, ((1u64 << 33) - 1) << 5)]
        );
    }

    #[test]
    fn two_submissions_read_the_current_slot_contents() {
        let mut w = World::new((PrepMode::On, true));
        let l = closed(w.list(&[(1, 1, None)]));
        let base = w.host.memory.mappings().1[0].0 as u64;
        let before = PLANNED.load(Ordering::Relaxed);
        with_plans(|| {
            for generation in 1..=2 {
                let v = cbv_vsharp(base + u64::from(generation) * 256, 256);
                write_guest_slot(&mut w.records[1], u32::MAX, generation, v);
                let submitted = submitted(&l, l.list.snapshot());
                w.host.execute(&(), &[&submitted], &[], &[]).unwrap();
                assert_eq!(w.shown(1).0.0, w.entry_of(v));
            }
        });
        assert_eq!(PLANNED.load(Ordering::Relaxed), before + 2);
    }

    #[test]
    fn verify_detects_a_missing_word_and_uses_the_walk() {
        let w = World::new((PrepMode::Verify, true));
        let l = closed(w.list(&[(9, 1, None)]));
        let mut list = submitted(&l, l.list.snapshot());
        drop(l);
        compare(&w, &list);
        let plan = Arc::get_mut(list.slot_plan.as_mut().unwrap()).unwrap();
        plan.heaps[0].words.clear();
        let before = MISMATCH.load(Ordering::Relaxed);
        with_plans(|| w.host.execute(&(), &[&list], &[], &[]).unwrap());
        assert_eq!(MISMATCH.load(Ordering::Relaxed), before + 1);
        assert_eq!(w.host.slots.differs.get(), 1);
        assert_eq!(w.host.slots.wanted.borrow()[0].1.list, [(0, 65535 << 9)]);
    }
}

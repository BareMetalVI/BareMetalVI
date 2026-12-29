//! `BAREMETAL_HELD_ARRIVE`: a list that waits is looked at for the textures its constants name once its waits hold,
//! right before it goes. Without it each submission looks at every list that waits ([`Title::scan_held`]), and what is
//! written for one after the last of these looks is not seen.
//!
//! shortcut: the look holds `TITLE` on the thread whose pump lets the list go, the timer's or one of the title's too;
//! hand it to the submit thread if `lock_wait` shows it.
//! shortcut: a texture from title memory that only a waiting list names may be given up after `HEAP_READ_KEEP`
//! submissions, and is made again here; stamp the names of waiting lists if they wait that long.
use super::*;
use crate::hold::HoldKind;
use crate::native::{ab, title::read_title};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Scans lists that waited on several threads. False: it has not, and the caller does it.
pub(in crate::native) type Split<B> = fn(&Title<B>, &[Rc<NativeList<B>>], &mut HeapDrawScan<B>) -> bool;

/// View slots by address, and what is in them.
type Slots = BTreeMap<u64, [u8; 32]>;

fn mode() -> FastMode {
    static LAUNCH: OnceLock<FastMode> = OnceLock::new();
    let launch = *LAUNCH.get_or_init(|| FastMode::read(&baremetal_core::switches::HELD_ARRIVE));
    if !ab::Switch::HeldArrive.enabled(launch != FastMode::Off) {
        FastMode::Off
    } else if launch == FastMode::Verify {
        FastMode::Verify
    } else {
        FastMode::On
    }
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Whether this submission leaves the lists that wait to [`Self::look_on_release`].
    pub(super) fn leave_held(&mut self) -> bool {
        let mode = mode();
        self.held_unseen = mode != FastMode::Off;
        if self.held_unseen {
            let left = self.held.segments().filter(|l| l.has_heap_work()).count();
            ft::count(Metric::HeldArriveSaved, left as u64);
        }
        if mode == FastMode::On {
            self.held_scanned.clear();
        }
        mode == FastMode::On
    }

    fn scan_released(&self, lists: &[Rc<NativeList<B>>], scan: &mut HeapDrawScan<B>) {
        if !self.held_split.is_some_and(|split| split(self, lists, scan)) {
            lists.iter().for_each(|l| scan.visit_native_list(self, l));
        }
    }

    /// The waits of `lists` hold and they go next: makes the textures their draws name now, and uploads the new ones.
    /// `kept` adds up what the looks of one pump take, the longest that a list which could go has waited for them.
    pub(in crate::native) fn look_on_release(&mut self, lists: &[Rc<NativeList<B>>], kept: &mut Duration) {
        let mut began = Instant::now();
        let mut scan = self.take_bake_scan_scratch(scan_fast_mode() == FastMode::On);
        self.scan_released(lists, &mut scan);
        let first = (mode() == FastMode::Verify).then(|| {
            let aside = Instant::now();
            let slots = self.slots_found(&scan);
            began += aside.elapsed();
            slots
        });
        self.finish_heap_draw_scan(scan);
        // The sync of a submission has taken those of its own lists. The mark is what the ensure step left.
        let mark = self.sync_serial.saturating_add(1);
        let mut new: Vec<usize> =
            self.unloaded.iter().copied().filter(|key| self.heap_read.get(key) == Some(&mark)).collect();
        if !new.is_empty() {
            // Not over what a dispatch before these lists writes.
            for key in self.host.gpu_written_now() {
                let owner = self.owner_of(key);
                let owner = self.sharing_object(owner).unwrap_or(owner);
                new.retain(|&k| k != owner);
            }
            self.load_now(new);
        }
        let took = began.elapsed();
        *kept += took;
        ft::count(Metric::HeldArrive, took.as_nanos() as u64);
        ft::count(Metric::HeldArriveLooks, 1);
        ft::count(Metric::HeldArriveLists, lists.len() as u64);
        ft::maximum(Metric::HeldArriveWaitUs, kept.as_micros() as u64);
        if let Some(first) = first {
            ft::count(Metric::HeldArriveDiffers, self.check_look(lists, &first));
        }
    }

    fn slots_found(&self, scan: &HeapDrawScan<B>) -> Slots {
        let parts = [&scan.draws, &scan.dispatches];
        let found = parts.into_iter().flat_map(|p| &p.heaps).filter_map(|s| Some((s.heap.as_ref()?, &s.indices)));
        found.flat_map(|(heap, indices)| indices.iter().map(|&index| self.slot(heap, index))).collect()
    }

    /// `verify`, right before `lists` go: how many slots a scan of their commands on this thread names that the look
    /// did not name, or not with what is in them now, and the other way round.
    fn check_look(&self, lists: &[Rc<NativeList<B>>], first: &Slots) -> u64 {
        let differ = |look: &Slots| -> Vec<u64> {
            let mut scan = HeapDrawScan::new_fast(self.host.memory(), true);
            lists.iter().for_each(|l| scan.visit_native_list(self, l));
            let now = self.slots_found(&scan);
            let unlike = now.iter().filter(|(at, slot)| look.get(at) != Some(slot)).map(|(&at, _)| at);
            unlike.chain(look.keys().copied().filter(|at| !now.contains_key(at))).collect()
        };
        let slots = differ(first);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if !slots.is_empty() && LOGGED.fetch_add(1, Relaxed) < 16 {
            // Two that agree now: the title wrote in between. Else the scans find different things.
            let mut again = HeapDrawScan::new_fast(self.host.memory(), true);
            self.scan_released(lists, &mut again);
            let again = differ(&self.slots_found(&again)).len();
            let named = slots.iter().filter(|at| first.contains_key(at)).count();
            tracing::warn!(
                lists = lists.len(), slots = slots.len(), named, again,
                "BAREMETAL_HELD_ARRIVE=verify: the look at lists that go differs from a scan right before, first at view slot {:#x}",
                slots[0]
            );
        }
        slots.len() as u64
    }

    /// `verify`, after a pump: a list whose waits hold has gone.
    pub(in crate::native) fn check_none_ready(&mut self) {
        if self.held_unseen && mode() == FastMode::Verify {
            let late = self.left_ready();
            ft::count(Metric::HeldArriveMissed, late);
        }
    }

    /// The lists that wait although their waits hold, and did so at the last call: before that, their value may have
    /// come in the last moment.
    fn left_ready(&mut self) -> u64 {
        let memory = self.host.memory();
        let (before, when) = &self.held_ready;
        let (mut ready, mut late) = (Vec::new(), 0);
        for head in self.held.holds(&|at, bytes| read_title(&memory, at, bytes)) {
            if matches!(&head.kind, HoldKind::Value(unmet) if unmet.is_empty()) {
                late += u64::from(before.contains(&head.queue) && head.held_for >= when.elapsed());
                ready.push(head.queue);
            }
        }
        self.held_ready = (ready, Instant::now());
        late
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording;
    use crate::native::list::{Binding, ComputePso, View as RootView};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use crate::native::title::Wait;

    #[test]
    fn timer_release_first_shows_a_resting_picture() {
        let mut f = crate::native::host::mirror_tests::CoveredCopies::new();
        let (key, record) = f.resting_picture();
        let mut slots = [0u32; 32 * 8];
        let t = &mut f.title;
        let heap = t.host.heap(HeapKind::Resource, slots.as_mut_ptr() as u64, 32).unwrap();
        slots[6 * 8..7 * 8].copy_from_slice(&record);
        let va = f.memory.as_ptr() as u64;
        let binding = Binding { heap: true, views: vec![(0, RootView::Cbv)], ..Binding::default() };
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(binding) }));
        list.set_compute_root_view(0, va + 0x4000);
        list.dispatch(1, 1, 1).unwrap();
        f.memory[0x4000 / 4] = 5;
        let wait = Wait { address: va + 0x8000, bytes: 8, comparison: 7, reference: 1, mask: u64::MAX };
        f.memory[0x8000 / 4..0x8000 / 4 + 2].fill(0);
        t.keep_heap_draw_sources(std::iter::once(&list));
        t.sync_dirty();
        t.load_woken();
        t.submit_synced(1, vec![(list, vec![wait])]);
        t.woken_late();
        assert!(!t.held.is_empty() && !heap.shows_texture(key));
        t.held_unseen = true;
        f.memory[0x4000 / 4] = 6;
        f.memory[0x8000 / 4] = 1;
        t.pump();
        assert!(t.held.is_empty() && heap.shows_texture(key));
        f.check_picture(key);
    }

    /// A list finds what the title wrote for it up to its value: the texture that its constants name by then is made and
    /// filled when it goes, and not one that they named before. Without the look neither is. `verify` tells a look that
    /// came too early, and a list that is left although its value is there.
    #[test]
    fn a_list_that_waited_has_the_texture_it_names_last() {
        for look in [false, true] {
            let leak = |words: usize| Box::leak(vec![0u32; words].into_boxed_slice()).as_mut_ptr();
            let memory = std::sync::Arc::new(PoolTable::default());
            let mut t = Title::new(Recording::default(), memory.clone());
            let (pool, va) = (leak(0x4000), 0x4_0000_0000);
            let info = PoolInfo { id: 1, base: pool as usize, len: 0x1_0000, memory_entry: None };
            memory.pool_created(&info);
            memory.mapped(va, 0x1_0000, &info, 0);
            // SAFETY: a word of the leaked pool.
            let put = |at: usize, value: u32| unsafe { pool.add(at / 4).write_volatile(value) };
            let heap = t.host.heap(HeapKind::Resource, leak(32 * 8) as u64, 32).unwrap();
            let [before, last] = [(5, 0x8000), (6, 0xc000)].map(|(slot, at)| {
                let linear = baremetal_formats::texture::Swizzle::LINEAR.0;
                let texture = crate::resource::test_texture_at(va as u64 + at, (16, 16), 1, 28, linear, 0);
                t.texture_created(texture as usize, crate::resource::texture_info(texture).unwrap());
                crate::descriptor::record(heap.start + 32 * slot, View::Shader(texture as usize, None));
                texture as usize
            });

            let binding = Binding { heap: true, views: vec![(0, RootView::Cbv)], ..Binding::default() };
            let mut list = NativeList::default();
            list.set_heaps(Some(&heap), None);
            list.set_compute_pipeline(&Rc::new(ComputePso { pso: (), threads: [1; 3], binding: Some(binding) }));
            list.set_compute_root_view(0, va as u64 + 0x1000);
            list.dispatch(1, 1, 1).unwrap();
            put(0x1000, 5);
            let wait = Wait { address: va as u64, bytes: 8, comparison: 7, reference: 1, mask: u64::MAX };
            t.submit_synced(1, vec![(list, vec![wait])]);
            t.held_unseen = look;

            let waiting: Vec<_> = t.held.segments().cloned().collect();
            assert_eq!(waiting.len(), 1);
            let mut scan = HeapDrawScan::new_fast(memory.clone(), true);
            t.scan_released(&waiting, &mut scan);
            let early = t.slots_found(&scan);
            assert_eq!(t.check_look(&waiting, &early), 0);
            put(0x1000, 6);
            assert_eq!(t.check_look(&waiting, &early), 2, "one is named, one is not any more");

            assert_eq!(t.left_ready(), 0);
            put(0, 1);
            assert_eq!(t.left_ready(), 0, "the value may have come just now");
            assert_eq!(t.left_ready(), 1);
            t.pump();
            assert!(t.held.is_empty());
            assert_eq!(t.left_ready(), 0);
            assert_eq!([before, last].map(|key| t.uploads_of(key)), [0, u64::from(look)]);
            assert_eq!([5, 6].map(|slot| heap.shows_at(slot)), [None, look.then_some(last)]);
        }
    }
}

//! The buffers over title ranges whose pages are scattered in the pools ([`NativeHost::span`]),
//! found by address (`BAREMETAL_SPAN_INDEX`).
//!
//! The title keeps a view of each in its heap for as long as the memory stays mapped, so a drive
//! gathers them: 249 at its start, 4,779 after 15 minutes. Every look for the one that shows a view,
//! hundreds a picture, went through all of them, and so did every submission, for those that nothing
//! shows any more and those the title has mapped differently.

use super::super::interval_index::IntervalIndex;
use super::super::memory::PoolTable;
use super::{CacheMap, DescriptorBackend, GraphicsBackend, NativeHeap, NativeHost, PrepMode};
#[cfg(target_os = "macos")]
use super::{Metric, frame_time};
use super::{Span, SpanRef};
use std::cmp::Reverse;
use std::collections::HashMap;

/// [`Span::generation`] of a span whose range the title has mapped differently.
pub(super) const REMAPPED: u64 = u64::MAX;

type Range = (usize, usize);

/// All of them, by start and length.
pub(super) struct Spans<B: GraphicsBackend> {
    all: HashMap<Range, Span<B>>,
    by_address: IntervalIndex<Range>,
    /// The buffers replaced or let go since [`Self::take_gone`].
    gone: Vec<SpanRef>,
    /// [`NativeHost::spans_made`] when those that nothing shows were last looked for.
    pub(super) pruned: u64,
}

impl<B: GraphicsBackend> Default for Spans<B> {
    fn default() -> Self {
        Self {
            all: HashMap::new(),
            by_address: IntervalIndex::new(),
            gone: Vec::new(),
            pruned: 0,
        }
    }
}

impl<B: GraphicsBackend> std::ops::Deref for Spans<B> {
    type Target = HashMap<Range, Span<B>>;
    fn deref(&self) -> &Self::Target {
        &self.all
    }
}

impl<B: GraphicsBackend> Spans<B> {
    pub(super) fn get_mut(&mut self, range: &Range) -> Option<&mut Span<B>> {
        self.all.get_mut(range)
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = (&Range, &mut Span<B>)> {
        self.all.iter_mut()
    }

    pub(super) fn insert(&mut self, range: Range, mut span: Span<B>) -> Option<Span<B>> {
        let (start, end) = (range.0 as u64, (range.0 + range.1) as u64);
        span.place = match self.all.get(&range) {
            Some(old) => old.place,
            None => self.by_address.insert(start, end, range),
        };
        let old = self.all.insert(range, span);
        self.gone.extend(old.iter().map(|old| (range, old.version)));
        old
    }

    pub(super) fn remove(&mut self, range: &Range) -> Option<Span<B>> {
        let old = self.all.remove(range)?;
        self.by_address.remove(old.place);
        self.gone.push((*range, old.version));
        Some(old)
    }

    /// The longest over all of `[at, end)`; of several the one that starts first.
    pub(super) fn longest(&self, at: usize, end: usize) -> Option<Range> {
        let mut longest = None;
        self.by_address
            .for_each_overlapping(&[(at, at.saturating_add(1))], |(start, len)| {
                if end <= start + len {
                    longest = longest.max(Some((len, Reverse(start))));
                }
            });
        longest.map(|(len, Reverse(start))| (start, len))
    }

    /// Those over `changed` whose range is mapped differently in `generation`. The others stay as they
    /// are: [`NativeHost::span_current`] knows.
    pub(super) fn remapped(
        &mut self,
        changed: &[Range],
        memory: &PoolTable,
        generation: u64,
    ) -> Vec<Range> {
        let mut over = Vec::new();
        self.by_address
            .for_each_overlapping(changed, |range| over.push(range));
        over.sort_unstable();
        over.dedup();
        over.retain(|range| {
            let span = self
                .all
                .get_mut(range)
                .expect("only spans are in the index");
            !span.check(*range, memory, generation)
        });
        over
    }

    /// The buffers that are no longer their range's, with those of the `remapped` ones.
    pub(super) fn take_gone(&mut self, remapped: &[Range]) -> Vec<SpanRef> {
        let mut gone = std::mem::take(&mut self.gone);
        gone.extend(
            remapped
                .iter()
                .map(|range| (*range, self.all[range].version)),
        );
        gone
    }
}

impl<B: GraphicsBackend> Span<B> {
    /// Whether its `range` is still mapped as it shows it, which it notes.
    pub(super) fn check(&mut self, range: Range, memory: &PoolTable, generation: u64) -> bool {
        let same = self.generation == generation
            || memory.covering(range.0, range.0 + range.1) == self.layout;
        self.generation = if same { generation } else { REMAPPED };
        same
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn spans_indexed(&self) -> bool {
        let on = self.span_index != PrepMode::Off;
        #[cfg(target_os = "macos")]
        let on = super::super::ab::Switch::SpanIndex.enabled(on);
        on
    }

    /// Whether `span` shows its range as it is mapped in `generation`: looked at since, or not among
    /// those that [`Self::refresh_spans`] found mapped differently.
    pub(super) fn span_current(&self, span: &Span<B>, generation: u64) -> bool {
        span.generation == generation
            || span.generation != REMAPPED && self.span_generation.get() == generation
    }

    /// The span that shows all of `[at, end)`, if there is one: the longest, without the index any.
    pub(super) fn span_over(&self, spans: &Spans<B>, at: usize, end: usize) -> Option<Range> {
        let over = |range: &&Range| range.0 <= at && end <= range.0 + range.1;
        let any = || spans.keys().find(over).copied();
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::SpanLooks, 1);
        if !self.spans_indexed() {
            return any();
        }
        let found = spans.longest(at, end);
        if self.span_index == PrepMode::Verify {
            let longest = |&(start, len): &Range| (len, Reverse(start));
            let walked = spans.keys().filter(over).copied().max_by_key(longest);
            if walked != found {
                self.spans_differ(1, "the longest over a view");
            }
            #[cfg(target_os = "macos")]
            frame_time::count(Metric::SpanOther, u64::from(any() != found));
        }
        found
    }

    /// The spans over `changed` that the title has mapped differently.
    pub(super) fn spans_remapped(&self, changed: &[Range], generation: u64) -> Vec<Range> {
        let mut spans = self.spans.borrow_mut();
        let remapped = spans.remapped(changed, &self.memory, generation);
        if self.span_index == PrepMode::Verify {
            let missed = |(range, span): &(&Range, &Span<B>)| {
                span.generation != REMAPPED
                    && self.memory.covering(range.0, range.0 + range.1) != span.layout
            };
            let missed = spans.iter().filter(missed).count();
            // Else the title has mapped more since.
            if missed != 0 && self.memory.generation() == generation {
                self.spans_differ(missed, "those mapped differently");
            }
        }
        remapped
    }

    /// Adds the entries of `heap` that show a buffer in `gone`; without that, those that show one
    /// that is not in `versions`.
    pub(super) fn entries_of_gone_spans(
        &self,
        heap: &NativeHeap<B>,
        gone: Option<&Vec<SpanRef>>,
        versions: &CacheMap<Range, u64>,
        entries: &mut Vec<usize>,
    ) {
        let mut spanned = heap.spanned.borrow_mut();
        if let Some(gone) = gone {
            spanned.take(gone, entries);
            if self.span_index != PrepMode::Verify {
                return;
            }
        }
        let found = entries.len();
        spanned.collect_stale(versions, entries);
        if gone.is_some() && entries.len() != found {
            self.spans_differ(entries.len() - found, "the entries that show one gone");
        }
    }

    fn spans_differ(&self, n: usize, what: &str) {
        self.span_differs.set(self.span_differs.get() + n as u64);
        #[cfg(target_os = "macos")]
        frame_time::count(Metric::SpanDiffers, n as u64);
        if self.span_differs.get() <= 64 {
            tracing::warn!("BAREMETAL_SPAN_INDEX: a walk over all spans finds {n} other: {what}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::mirror_tests::Recording;
    use super::super::{HeapKind, IDLE_SPANS, SPAN_REFRESH_TRIED};
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use std::rc::Rc;
    use std::time::Instant;

    const PAGE: usize = 1 << 16;
    const VA: usize = 0x23_4560_0000;

    struct World {
        host: NativeHost<Recording>,
        records: Vec<u32>,
        heap: Rc<NativeHeap<Recording>>,
        pool: PoolInfo,
        /// The view in each slot.
        views: Vec<Option<(usize, usize)>>,
    }

    impl World {
        /// `pages` of the title, each on a page of the pool that is no neighbour of the next one's.
        fn new(mode: PrepMode, pages: usize, slots: usize) -> Self {
            let mut host = NativeHost::new(Recording::default());
            host.span_index = mode;
            let records = vec![0u32; 8 * slots];
            let start = records.as_ptr() as u64;
            let heap = host.heap(HeapKind::Resource, start, slots).unwrap();
            let pool = PoolInfo {
                id: 11,
                base: 0x1000_4000,
                len: 2 * pages * PAGE,
                memory_entry: None,
            };
            let world = Self {
                host,
                records,
                heap,
                pool,
                views: vec![None; slots],
            };
            for page in 0..pages {
                world.map(page, 2 * (pages - page) - 1);
            }
            world
        }

        fn map(&self, page: usize, place: usize) {
            let memory = self.host.memory();
            memory.mapped(VA + page * PAGE, PAGE, &self.pool, place * PAGE);
        }

        fn view(&mut self, slot: usize, at: usize, len: usize) {
            let mut resource = [0u32; 14];
            resource[0] = 1;
            let mut view = [0u32; 16];
            (view[1], view[6], view[8]) = (1, len as u32 / 4, 1);
            (view[10], view[11]) = (at as u32, (at >> 32) as u32);
            let record = self.records.as_ptr() as u64 + 32 * slot as u64;
            crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, record);
            let _ = self.host.mirror(record);
            self.views[slot] = Some((at, len));
        }

        fn submit(&self) {
            self.host.execute(&(), &[], &[], &[]).unwrap();
        }

        /// What each slot shows: the bytes and, through a span, the pages. A span that a slot shows
        /// is the current one of its range and holds the whole view.
        fn shown(&self) -> Vec<(usize, Option<Vec<(usize, usize, usize, usize)>>)> {
            let (spans, spanned) = (self.host.spans.borrow(), self.heap.spanned.borrow());
            let entries = self.heap.heap.borrow();
            let shows = |(slot, view): (usize, &Option<(usize, usize)>)| {
                let Some((at, len)) = *view else {
                    return (0, None);
                };
                // Without its first page a view shows nothing, or zeros if a longer span holds it.
                if self.host.memory.covering(at, at + 1).is_empty() {
                    return (0, None);
                }
                let pages = spanned.get(&slot).map(|(range, version)| {
                    let (start, end) = (range.0, range.0 + range.1);
                    let span = &spans[range];
                    assert_eq!(span.version, *version, "slot {slot} shows one replaced");
                    assert_eq!(span.layout, self.host.memory.covering(start, end));
                    assert!(start <= at && at + len <= end);
                    assert_eq!(entries[&slot].0, span.base as usize + (at - start));
                    self.host.memory.covering(at, at + len)
                });
                (entries.get(&slot).map_or(0, |e| e.1 as usize), pages)
            };
            self.views.iter().enumerate().map(shows).collect()
        }

        fn idle(&self) -> usize {
            let spanned = self.heap.spanned.borrow();
            let shown: std::collections::HashSet<_> = spanned.live_span_keys().collect();
            let spans = self.host.spans.borrow();
            spans.keys().filter(|k| !shown.contains(k)).count()
        }
    }

    /// The title maps, unmaps and writes views, some inside others, and reads ranges that no slot
    /// shows: with the index every slot shows the same pages as without, and no walk over all spans
    /// finds one that the index did not.
    #[test]
    fn slots_show_the_same_with_and_without_the_index() {
        const PAGES: usize = 1024;
        const SLOTS: usize = 400;
        let mut seed = 1u64;
        let mut random = |below: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % below
        };
        let modes = [PrepMode::Off, PrepMode::On, PrepMode::Verify];
        let mut worlds = modes.map(|mode| World::new(mode, PAGES, SLOTS));
        let (mut most, mut tidied) = (0, 0);
        for step in 0..400 {
            for _ in 0..random(8) {
                let (page, place, mapped) = (random(PAGES), random(2 * PAGES), random(3) > 0);
                for w in &worlds {
                    match mapped {
                        true => w.map(page, place),
                        false => w.host.memory().unmapped(VA + page * PAGE, PAGE),
                    }
                }
            }
            for n in 0..if step == 0 { SLOTS } else { random(8) } {
                let pages = if random(50) == 0 { 40 } else { 1 + random(5) };
                let at = VA + random(PAGES - pages) * PAGE + 256 * random(200);
                let slot = if step == 0 { n } else { random(SLOTS) };
                let in_slot = step == 0 || random(3) > 0;
                for w in &mut worlds {
                    match in_slot {
                        true => w.view(slot, at, pages * PAGE),
                        false => drop(w.host.span(at as u64, (pages * PAGE) as u64)),
                    }
                }
            }
            let tidy = {
                let (host, spans) = (&worlds[1].host, worlds[1].host.spans.borrow());
                spans.len() > IDLE_SPANS
                    && host.spans_made.get() - spans.pruned >= IDLE_SPANS as u64
            };
            worlds.iter().for_each(World::submit);
            let [walk, index, verify] = [0, 1, 2].map(|i| worlds[i].shown());
            for slot in 0..SLOTS {
                let view = worlds[0].views[slot];
                assert_eq!(
                    walk[slot], index[slot],
                    "step {step}, slot {slot} of {view:x?}"
                );
                assert_eq!(
                    walk[slot], verify[slot],
                    "step {step}, slot {slot} of {view:x?}"
                );
            }
            if tidy {
                // Those of this submission are not idle yet.
                assert!(worlds[1].idle() <= IDLE_SPANS + 8, "step {step}");
                tidied += 1;
            }
            most = most.max(worlds[1].host.spans.borrow().len());
        }
        assert_eq!(worlds[2].host.span_differs.get(), 0);
        assert!(
            most > 150 && tidied > 5,
            "{most} spans, {tidied} times tidied"
        );
    }

    /// 5,000 of them, as after a drive of 15 minutes: the same answers, and the time of each look
    /// (with `--nocapture`).
    #[test]
    fn the_time_of_a_look_among_5000_spans() {
        const SPANS: usize = 5_000;
        let mut w = World::new(PrepMode::Off, 4 * SPANS + 1, SPANS);
        let view = |k: usize| (VA + 4 * k * PAGE + 256, 2 * PAGE);
        for k in 0..SPANS {
            w.view(k, view(k).0, view(k).1);
        }
        w.submit();
        assert_eq!(w.host.spans.borrow().len(), SPANS);
        let mut place = 0;
        let [walk, index] = [PrepMode::Off, PrepMode::On].map(|mode| {
            w.host.span_index = mode;
            let median = |what: &mut dyn FnMut(usize)| {
                let mut took: Vec<_> = (0..51)
                    .map(|n| {
                        // Something else has used the caches meanwhile.
                        std::hint::black_box(vec![1u8; 8 << 20]);
                        let started = Instant::now();
                        what(n);
                        started.elapsed().as_secs_f64() * 1e6
                    })
                    .collect();
                took.sort_by(f64::total_cmp);
                took[took.len() / 2]
            };
            let mut found = Vec::new();
            let looks = median(&mut |n| {
                for k in (n..SPANS).step_by(SPANS / 50) {
                    let (at, len) = view(k);
                    found.push(w.host.span(at as u64, len as u64).unwrap().2.0);
                }
            });
            let quiet = median(&mut |_| w.host.refresh_spans());
            // The last page is in no view; the first one of a view is.
            let elsewhere = median(&mut |n| {
                w.map(4 * SPANS, n);
                w.host.refresh_spans();
            });
            SPAN_REFRESH_TRIED.with(|tried| tried.set(0));
            let inside = median(&mut |n| {
                place += 2;
                w.map(4 * (97 * n + 3), place);
                w.host.refresh_spans();
            });
            assert_eq!(SPAN_REFRESH_TRIED.with(|tried| tried.get()), 51);
            println!(
                "{mode:?}: {:.2} us a look, {quiet:.1} us a submission, {elsewhere:.1} with a mapping elsewhere, {inside:.1} with one in a view",
                looks / 50.0
            );
            (found, w.shown())
        });
        assert_eq!(walk.0, index.0);
        let all = |shown: &Vec<(usize, _)>| shown.iter().all(|(len, _)| *len == 2 * PAGE);
        assert!(all(&walk.1) && all(&index.1));
    }
}

//! A submission's list scan on several threads (`BAREMETAL_SYNC_NAMED_THREADS`): the submit thread
//! holds `TITLE` and scans too, so nothing has to be read again to be trusted. It finds what
//! [`HeapDrawScan::visit`] finds in its fast mode; `verify` runs both, and counts what this one
//! lacked that a shader declares ([`compare`]). For [`held_first`] each thread notes what it reads,
//! and the submit thread adds the notes up. Lists that waited are scanned the same way when they go
//! ([`held_arrive`]), by whichever thread lets them.
//!
//! `BAREMETAL_SYNC_NAMED_AHEAD` has all [`SYNC_THREADS`] scan, with the helpers woken when the
//! submission begins ([`wake_ahead`]).
use super::super::{SYNC_THREADS, helpers, switch};
use super::*;
use crate::native::{
    ab,
    descriptors::{Decoded, decode},
    glue::{self, Lists, MetalList, MetalTitle},
    host::{NativeHost, read_volatile_16, table_declared_count},
    list_local::{self, HeapDraw, HeapRoot},
};
use baremetal_metal::metal::Metal;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Recorded commands a thread takes at a time.
const CHUNK: usize = 128;

type Heap = NativeHeap<Metal>;
/// What `found_sorted_by_work` gives: each heap's indices, for draws and for dispatches.
type Sorted = [Vec<(u64, Vec<usize>)>; 2];

/// Threads that scan, the submit thread among them (0: today's scan), and whether today's scan
/// runs too.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(in crate::native) struct Mode {
    pub threads: usize,
    pub verify: bool,
}

impl Mode {
    const OFF: Self = Self {
        threads: 0,
        verify: false,
    };

    fn parse(value: &str) -> Self {
        match value.trim() {
            "verify" => Self {
                threads: SYNC_THREADS,
                verify: true,
            },
            n => Self {
                threads: n.parse().map_or(0, |n: usize| n.min(SYNC_THREADS)),
                verify: false,
            },
        }
    }

    /// The value this run was started with.
    pub fn launch() -> Self {
        static LAUNCH: OnceLock<Mode> = OnceLock::new();
        *LAUNCH.get_or_init(|| Self::parse(&baremetal_core::switches::SYNC_NAMED_THREADS.value()))
    }

    pub fn now() -> Self {
        let launch = Self::launch();
        if !ab::Switch::SyncNamedThreads.enabled(launch != Self::OFF) {
            Self::OFF
        } else if ahead() {
            Self { threads: SYNC_THREADS, ..launch }
        } else {
            launch
        }
    }
}

fn ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| baremetal_core::switches::SYNC_NAMED_AHEAD.on());
    ab::Switch::SyncNamedAhead.enabled(on)
}

/// Wakes the helpers at the start of a submission of `lists`, if its scan will share these out.
pub(in crate::native) fn wake_ahead(lists: &Lists<'_>) {
    let Some((lists, _)) = wanted(lists, scan_fast_mode()).filter(|_| ahead()) else { return };
    if lists.iter().map(|l| list_local::fast_len(l)).sum::<usize>() > CHUNK {
        ft::count(Metric::SyncNamedAhead, 1);
        helpers::wake_ahead();
    }
}

/// The lists that are scanned.
#[derive(Clone, Copy)]
enum Of<'a> {
    Recorded(&'a [&'a MetalList]),
    /// Those that waited, and the heaps by whose places their tables' heaps are numbered.
    Held(&'a [Rc<NativeList<Metal>>], &'a [Rc<Heap>]),
}

impl<'a> Of<'a> {
    fn lens(self) -> Vec<usize> {
        match self {
            Self::Recorded(lists) => lists.iter().map(|l| list_local::fast_len(l)).collect(),
            Self::Held(lists, _) => lists.iter().map(|l| l.cmds.len()).collect(),
        }
    }

    fn draws(self, list: usize, range: std::ops::Range<usize>, visit: impl FnMut(&HeapDraw<'a>)) {
        match self {
            Self::Recorded(lists) => list_local::heap_draws(lists[list], range, visit),
            Self::Held(lists, heaps) => list_local::held_draws(&lists[list], range, heaps, visit),
        }
    }

    fn readable(self, title: &MetalTitle) -> Vec<Vec<bool>> {
        match self {
            Self::Recorded(lists) => lists
                .iter()
                .map(|l| list_local::heaps_readable(title, l))
                .collect(),
            Self::Held(lists, heaps) => {
                let heaps = heaps.iter().map(|h| title.host.records_readable_heap(h));
                vec![heaps.collect(); lists.len()]
            }
        }
    }

    fn heap(self, title: &MetalTitle, list: usize, at: u32) -> Rc<Heap> {
        match self {
            Self::Recorded(lists) => list_local::fast_heap(title, lists[list], at),
            Self::Held(lists, _) => list_local::held_heap(&lists[list], at),
        }
    }
}

/// How far a scan reads.
#[derive(Clone, Copy, PartialEq)]
enum Reach {
    /// As today's scan: at least 16 entries of a table, also where the shader declares fewer.
    Play,
    /// `verify`: what a shader declares, but not its root constant buffers, whose length is not known here.
    Declared,
    /// `verify`: these too, [`CBV_BYTES`] long.
    DeclaredAndRoots,
}

/// What the threads read, gathered by the thread that has them scan.
struct Shared<'a> {
    lists: Of<'a>,
    reach: Reach,
    host: &'a NativeHost<Metal>,
    resources: &'a Resources<Metal>,
    memory: &'a PoolTable,
    /// By list and number of a table's heap: whether its records are read in place.
    readable: Vec<Vec<bool>>,
    guest: bool,
    index_sources: bool,
    wide: bool,
    /// Whether to note what is read (`BAREMETAL_BAKE_HELD_FIRST`).
    noted: bool,
}
// SAFETY: made and dropped in `scan_on`, whose caller holds `TITLE` and does the same work or
// waits. The threads read bindings, heap bounds, root arguments and buffer ranges. They clone and
// drop no `Rc` and touch no `Cell` (`host` only goes to calls told the readability).
unsafe impl Sync for Shared<'_> {}

impl Shared<'_> {
    /// Not for a heap the host has let go of: it has no number.
    fn readable(&self, list: usize, heap: u32) -> bool {
        self.readable[list].get(heap as usize) == Some(&true)
    }
}

/// The candidate entries of one heap for one kind of work. `list` and `heap` say where the heap
/// is ([`Of::heap`]): its `Rc` stays on the thread that asked.
struct Found<'a> {
    list: usize,
    heap: u32,
    start: u64,
    count: usize,
    dispatch: bool,
    name: &'a str,
    draws: u64,
    indices: Vec<usize>,
    bits: Vec<u64>,
}

/// What a thread read, for [`HeapDrawScan::noted`].
#[derive(Default)]
struct Notes {
    /// By list and interned heap, which say where the heap is, and by its first slot's address.
    entries: Vec<(usize, u32, u64, held_first::Read)>,
    words: Vec<(u64, Option<[u8; 4]>)>,
    bufs: Vec<BufRec>,
}

impl Notes {
    fn of(&mut self, list: usize, heap: u32, start: u64) -> &mut held_first::Read {
        let known = self.entries.iter().rposition(|e| e.2 == start);
        let at = known.unwrap_or_else(|| {
            self.entries.push((list, heap, start, Default::default()));
            self.entries.len() - 1
        });
        &mut self.entries[at].3
    }
}

/// What a thread has read for one kind of work in this submission.
#[derive(Default)]
struct Seen {
    slots: HashMap<(u64, u64), ScannedTableSlots>,
    /// Spans past 64 slots.
    tables: HashSet<(u64, u64, usize, usize, u64)>,
    buffers: HashSet<(u64, u64, usize)>,
    words: HashSet<(u64, u64)>,
}

/// Title memory, read in place: `TITLE` keeps it mapped.
#[derive(Default)]
struct Reader {
    tlb: PoolTlb,
    buf: Vec<u8>,
}

impl Reader {
    fn word(&mut self, memory: &PoolTable, at: u64) -> Option<[u8; 4]> {
        let mut word = [0; 4];
        match self.tlb.resolve_linear(memory, at, 4) {
            // SAFETY: mapped until its pool is let go of, under `TITLE`.
            Some((_, ptr)) => Some(unsafe { ptr.cast::<[u8; 4]>().read_volatile() }),
            None => read_title_bytes(memory, at, &mut word).then_some(word),
        }
    }

    fn buffer(
        &mut self,
        memory: &PoolTable,
        out: &mut Found<'_>,
        (at, len, root): (u64, usize, bool),
        notes: Option<&mut Notes>,
    ) {
        let (count, indices, bits) = (out.count, &mut out.indices, &mut out.bits);
        let hash = if let Some((_, ptr)) = self.tlb.resolve_linear(memory, at, len as u64) {
            if notes.is_none() {
                return scan_ptr_words(ptr, len, count, indices, bits);
            }
            scan_ptr_words_and_fast_hash(ptr, len, count, indices, bits)
        } else {
            let n = read_buffer(memory, &mut self.buf, at, len, root);
            scan_slice_words(&self.buf[..n], count, indices, bits);
            HeldHashMode::Fast.bytes(&self.buf[..n])
        };
        if let Some(notes) = notes {
            notes.bufs.push(BufRec {
                addr: at,
                len,
                fallback: root,
                hash,
                src: "split",
                pool: None,
            });
        }
    }
}

/// Decoded views by ticket, kept between submissions as `HeapDrawScan` keeps them: `bound` ones
/// name a registered resource and hold while `epoch` does ([`drop_old_views`]).
#[derive(Default)]
struct Views {
    fixed: HashMap<u64, CachedViewBuf>,
    bound: HashMap<u64, CachedViewBuf>,
    epoch: u64,
}

impl Views {
    fn get(&self, record: &[u8; 12]) -> Option<CachedViewBuf> {
        let ticket = vvie_ticket(record)?;
        self.fixed
            .get(&ticket)
            .or_else(|| self.bound.get(&ticket))
            .copied()
    }

    /// Decodes `records` under one lock of the view table.
    fn decode(
        &mut self,
        s: &Shared<'_>,
        records: &mut Vec<(usize, [u8; 12])>,
        out: &mut Vec<(usize, CachedViewBuf)>,
    ) {
        if records.is_empty() {
            return;
        }
        let views = crate::descriptor::view_records();
        for (k, record) in records.drain(..) {
            let (Some(ticket), Ok(view)) = (vvie_ticket(&record), views.get(record)) else {
                continue;
            };
            let decoded = decode_view::<Metal>(view, s.resources);
            let cache = if view_buf_cache_is_static(view) {
                &mut self.fixed
            } else {
                &mut self.bound
            };
            cache.insert(ticket, decoded);
            out.push((k, decoded));
        }
    }
}

fn direct(s: &Shared<'_>, heap: &Heap, i: usize, readable: bool) -> Option<CachedViewBuf> {
    read_direct_guest_buf(s.host, heap, i, Some(readable))
        .map(|(addr, size, cbv)| guest_buffer(addr, size, cbv))
}

fn direct_in(slot: &[u8; 32]) -> Option<CachedViewBuf> {
    direct_slot_buf(slot).map(|(addr, size, cbv)| guest_buffer(addr, size, cbv))
}

fn guest_buffer(addr: u64, size: u32, cbv: bool) -> CachedViewBuf {
    if cbv {
        CachedViewBuf::Constant(addr, size)
    } else {
        CachedViewBuf::Buffer {
            addr,
            size,
            srv: true,
        }
    }
}

/// What a thread keeps from chunk to chunk; the views, and the room of the rest, for longer.
#[derive(Default)]
struct Scratch {
    read: Reader,
    views: Views,
    raw: HashMap<(u64, usize), Option<(u64, u32, bool)>>,
    seen: [Seen; 2],
    notes: Option<Notes>,
    noted_words: HashSet<u64>,
    /// Empty bit sets of finished [`Found`]s.
    bits: Vec<Vec<u64>>,
    heads: Vec<(usize, [u8; 12], u32)>,
    misses: Vec<(usize, [u8; 12])>,
    decoded: Vec<(usize, CachedViewBuf)>,
}

impl Scratch {
    fn begin(&mut self, s: &Shared<'_>) {
        self.notes = s.noted.then(Notes::default);
        self.noted_words.clear();
        let views = &mut self.views;
        drop_old_views(&mut views.bound, &mut views.epoch);
        if self.views.fixed.len() > 65_536 {
            self.views.fixed.clear();
        }
        self.raw.clear();
        for seen in &mut self.seen {
            seen.slots
                .values_mut()
                .for_each(ScannedTableSlots::clear_reuse);
            seen.tables.clear();
            seen.buffers.clear();
            seen.words.clear();
        }
    }

    fn visit<'a>(
        &mut self,
        s: &Shared<'a>,
        list: usize,
        d: &HeapDraw<'a>,
        found: &mut Vec<Found<'a>>,
    ) {
        let b = d.binding;
        let same = |f: &Found<'_>| f.start == d.heap.start && f.dispatch == d.dispatch;
        let at = found.iter().position(same).unwrap_or_else(|| {
            let mut bits = self.bits.pop().unwrap_or_default();
            bits.resize(d.heap.count.div_ceil(64).max(bits.len()), 0);
            found.push(Found {
                list,
                heap: d.heap_slot,
                start: d.heap.start,
                count: d.heap.count,
                dispatch: d.dispatch,
                name: &b.name,
                draws: 0,
                indices: Vec::new(),
                bits,
            });
            found.len() - 1
        });
        let out = &mut found[at];
        out.draws += 1;
        if s.index_sources && b.bake_meta().has_tex_idx {
            self.index_words(s, list, d, out);
        }
        for (slot, root) in d.roots() {
            match root {
                HeapRoot::Constants(words) => {
                    for &w in words {
                        push_bit_index(w as usize, &mut out.indices, &mut out.bits, out.count);
                    }
                }
                HeapRoot::View(at) if s.reach != Reach::Declared && is_root_cbv(b, slot) => {
                    self.buffer(s, out, at, CBV_BYTES, true);
                }
                HeapRoot::Table(h, heap, first) if heap.kind == HeapKind::Resource => {
                    self.table(s, b, out, slot, heap, first, (list, h));
                }
                _ => {}
            }
        }
    }

    /// The raw buffer view in entry `entry` of root table `slot`, by its record alone (the checked
    /// guest words do not count here), and whether it is a constant buffer.
    fn raw_view(
        &mut self,
        s: &Shared<'_>,
        list: usize,
        d: &HeapDraw<'_>,
        slot: u8,
        entry: u32,
    ) -> Option<(u64, u32, bool)> {
        let HeapRoot::Table(h, heap, first) = d.root(usize::from(slot))? else {
            return None;
        };
        let i = first.checked_add(entry as usize)?;
        if heap.kind != HeapKind::Resource || i >= heap.count {
            return None;
        }
        if let Some(&known) = self.raw.get(&(heap.start, i)) {
            return known;
        }
        let (readable, at) = (s.readable(list, h), heap.start + i as u64 * 32);
        // SAFETY: `i` is inside the heap, whose whole range is readable where `readable` says so.
        let slot = unsafe { load_slot(at, readable) };
        if let Some(notes) = &mut self.notes {
            notes.of(list, h, heap.start).slot(i, &slot);
        }
        let record = slot[..12].try_into().expect("12 bytes");
        let view = if is_direct_guest(&record) {
            direct_in(&slot).or_else(|| direct(s, heap, i, readable))
        } else {
            self.views.get(&record).or_else(|| {
                self.misses.clear();
                self.decoded.clear();
                self.misses.push((0, record));
                self.views.decode(s, &mut self.misses, &mut self.decoded);
                self.decoded.pop().map(|(_, view)| view)
            })
        };
        let raw = match view {
            Some(CachedViewBuf::Constant(addr, size)) => Some((addr, size, true)),
            Some(CachedViewBuf::Buffer {
                addr,
                size,
                srv: true,
            }) => Some((addr, size, false)),
            _ => None,
        }
        .filter(|&(addr, size, _)| addr != 0 && size != 0);
        self.raw.insert((heap.start, i), raw);
        raw
    }

    fn index_words(&mut self, s: &Shared<'_>, list: usize, d: &HeapDraw<'_>, out: &mut Found<'_>) {
        let word_at = |addr: u64, size: u32, offset: u32| {
            (offset.checked_add(4)? <= size).then(|| addr.checked_add(u64::from(offset)))?
        };
        for (_, source) in texture_index_sources(d.binding).filter(|(_, i)| !i.wide || s.wide) {
            let base = match source.base_view {
                None => match d.root(usize::from(source.constants)) {
                    Some(HeapRoot::Constants(words)) => words.get(source.dword as usize).copied(),
                    _ => None,
                },
                Some((slot, entry)) => self
                    .raw_view(s, list, d, slot, entry)
                    .and_then(|(addr, size, _)| word_at(addr, size, source.dword.checked_mul(4)?))
                    .and_then(|at| self.word(s, at))
                    .map(u32::from_le_bytes),
            };
            let Some(base) = base else { continue };
            let Some((addr, size, false)) = self.raw_view(s, list, d, source.table, source.entry)
            else {
                continue;
            };
            for i in texture_index_slots(source) {
                let offset = (base & i.mask).wrapping_add(i.byte_offset);
                let Some(at) = word_at(addr, size, offset) else {
                    break;
                };
                if self.seen[usize::from(d.dispatch)]
                    .words
                    .insert((out.start, at))
                    && let Some(word) = self.word(s, at)
                {
                    push_bit_index(
                        texture_index(word),
                        &mut out.indices,
                        &mut out.bits,
                        out.count,
                    );
                }
            }
        }
    }

    fn word(&mut self, s: &Shared<'_>, at: u64) -> Option<[u8; 4]> {
        let word = self.read.word(s.memory, at);
        if let Some(notes) = &mut self.notes
            && self.noted_words.insert(at)
        {
            notes.words.push((at, word));
        }
        word
    }

    fn buffer(&mut self, s: &Shared<'_>, out: &mut Found<'_>, at: u64, len: usize, root: bool) {
        let seen = &mut self.seen[usize::from(out.dispatch)].buffers;
        if at != 0 && len != 0 && seen.insert((out.start, at, len)) {
            let notes = self.notes.as_mut();
            self.read.buffer(s.memory, out, (at, len, root), notes);
        }
    }

    /// The entries of the table at `first` in `heap` that a shader reads a buffer from, those this
    /// thread has not scanned yet.
    #[allow(clippy::too_many_arguments)]
    fn table(
        &mut self,
        s: &Shared<'_>,
        b: &Binding,
        out: &mut Found<'_>,
        slot: usize,
        heap: &Heap,
        first: usize,
        (list, h): (usize, u32),
    ) {
        let readable = s.readable(list, h);
        let end = match s.reach {
            Reach::Play => table_span_end(b, slot, first, heap),
            _ => (first + table_declared_count(slot, Some(b)).unwrap_or(0)).min(heap.count),
        };
        let span = end.saturating_sub(first);
        let sbuf = ps_sbuf_mask_for_slot(b, slot, span);
        let seen = &mut self.seen[usize::from(out.dispatch)];
        let need = if span <= 64 {
            let all = if span == 64 {
                u64::MAX
            } else {
                (1 << span) - 1
            };
            let masks = b.bake_meta().bake_buf_masks.filter(|_| slot < 16);
            let want = masks.map_or(all, |m| m[slot] & all);
            if want == 0 {
                return;
            }
            let slots = seen.slots.entry((out.start, heap.start)).or_default();
            slots.claim_span(first, end, want, sbuf & want)
        } else if seen
            .tables
            .insert((out.start, heap.start, first, end, sbuf))
        {
            u64::MAX
        } else {
            0
        };
        if need == 0 {
            return;
        }
        let mut read = self.notes.as_mut().map(|n| n.of(list, h, heap.start));
        self.heads.clear();
        self.misses.clear();
        self.decoded.clear();
        let offsets = (0..span).filter(|&k| k >= 64 || need >> k & 1 != 0);
        let handle = |k: usize| heap.start + (first + k) as u64 * 32;
        if readable {
            for k in offsets {
                // SAFETY: the heap's whole range is readable, and `first + k < end <= heap.count`.
                let head = unsafe { read_volatile_16(handle(k) as *const u8) };
                if let Some(read) = &mut read {
                    read.entry(first + k, head);
                }
                if let Some((record, check)) = vvie_head(head) {
                    self.heads.push((k, record, check));
                }
            }
            // Pairs with the writer's Release between a slot's payload and its head.
            std::sync::atomic::fence(Ordering::Acquire);
            for &(k, record, check) in &self.heads {
                if (s.guest || is_direct_guest(&record))
                    && check != 0
                    // SAFETY: as above, for the slot's second half; the fence has run.
                    && let Some((addr, size, cbv)) =
                        unsafe { decode_guest_buf_body(handle(k), &record[4..12], check, true) }
                {
                    let size = size.min(u64::from(u32::MAX)) as u32;
                    self.decoded.push((k, guest_buffer(addr, size, cbv)));
                } else if is_direct_guest(&record) {
                    // SAFETY: as above.
                    let slot = unsafe { load_slot(handle(k), true) };
                    if let Some(read) = &mut read {
                        read.slot(first + k, &slot);
                    }
                    self.decoded.extend(direct_in(&slot).map(|view| (k, view)));
                } else if let Some(view) = self.views.get(&record) {
                    self.decoded.push((k, view));
                } else {
                    self.misses.push((k, record));
                }
            }
        } else {
            for k in offsets {
                // SAFETY: read through the kernel.
                let slot = unsafe { load_slot(handle(k), false) };
                if let Some(read) = &mut read {
                    read.slot(first + k, &slot);
                }
                let record = slot[..12].try_into().expect("12 bytes");
                if is_direct_guest(&record) {
                    let view = direct_in(&slot).or_else(|| direct(s, heap, first + k, false));
                    self.decoded.extend(view.map(|view| (k, view)));
                } else if let Some(view) = self.views.get(&record) {
                    self.decoded.push((k, view));
                } else {
                    self.misses.push((k, record));
                }
            }
        }
        self.views.decode(s, &mut self.misses, &mut self.decoded);
        let mut decoded = std::mem::take(&mut self.decoded);
        for (k, view) in decoded.drain(..) {
            match view {
                CachedViewBuf::Constant(at, size) => {
                    self.buffer(s, out, at, (size as usize).min(CBV_BYTES), false);
                }
                CachedViewBuf::Buffer { addr, size, .. }
                    if size as usize <= SBUF_BYTES && is_sbuf_offset(b, slot, k, sbuf) =>
                {
                    self.buffer(s, out, addr, size as usize, false);
                }
                _ => {}
            }
        }
        self.decoded = decoded;
    }
}

fn lock<T>(of: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

/// Scans the recorded commands of `lists` into `scan` on `threads` threads, this one among them.
/// The caller holds `TITLE`. Segments recorded under it (`NativeList`) are left to the caller.
pub(in crate::native) fn scan(
    title: &MetalTitle,
    lists: &[&MetalList],
    scan: &mut HeapDrawScan<Metal>,
    threads: usize,
) {
    scan_on(title, Of::Recorded(lists), scan, threads, Reach::Play);
}

/// Scans `lists`, which waited, the same way. False: they are left to the caller, where [`wanted`]
/// would leave a submission's.
pub(in crate::native) fn scan_released(
    title: &MetalTitle,
    lists: &[Rc<NativeList<Metal>>],
    scan: &mut HeapDrawScan<Metal>,
) -> bool {
    let threads = Mode::now().threads;
    let on = threads > 0 && scan.fast && heap_draw_trace_spec().is_none();
    if on {
        scan_waited(title, lists, scan, threads);
    }
    on
}

/// [`scan`] for lists that waited.
pub(in crate::native) fn scan_waited(
    title: &MetalTitle,
    lists: &[Rc<NativeList<Metal>>],
    scan: &mut HeapDrawScan<Metal>,
    threads: usize,
) {
    scan_on(title, Of::Held(lists, &resource_heaps(title)), scan, threads, Reach::Play);
}

/// The heaps by whose places [`Of::Held`] numbers those of tables.
fn resource_heaps(title: &MetalTitle) -> Vec<Rc<Heap>> {
    let starts = title.host.heap_ranges().into_iter().map(|(start, _)| start as u64);
    let heaps = starts.filter_map(|start| Some(title.host.heap_at(start)?.0));
    heaps.filter(|h| h.kind == HeapKind::Resource).collect()
}

fn scan_on(
    title: &MetalTitle,
    lists: Of<'_>,
    scan: &mut HeapDrawScan<Metal>,
    threads: usize,
    reach: Reach,
) {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = Default::default();
    }
    let chunks: Vec<(usize, std::ops::Range<usize>)> = lists
        .lens()
        .into_iter()
        .enumerate()
        .flat_map(|(l, len)| {
            (0..len)
                .step_by(CHUNK)
                .map(move |at| (l, at..(at + CHUNK).min(len)))
        })
        .collect();
    if chunks.is_empty() {
        return;
    }
    if scan.since.is_none() {
        scan.since = Some(std::time::Instant::now());
        title.host.begin_mirror_scope();
    }
    let memory = title.host.memory();
    let resources = title.host.resources_borrow();
    let shared = Shared {
        lists,
        reach,
        host: &title.host,
        resources: &resources,
        memory: &memory,
        readable: lists.readable(title),
        guest: title.host.guest_descriptors_on(),
        index_sources: switch::on(switch::TABLE_TEXTURE_INDICES),
        wide: switch::on(switch::TABLE_TEXTURE_INDICES_FROM_VIEWS),
        noted: scan.deps.is_some(),
    };
    let submit = std::thread::current().id();
    let (next, found, notes, wait) = (
        AtomicUsize::new(0),
        Mutex::new(Vec::new()),
        Mutex::new(Vec::new()),
        Mutex::new(None),
    );
    let work = || {
        let _scan = ft::Timer::new(Metric::SyncNamedSplitScan);
        // `Shared` as a whole: its fields alone are not `Sync`.
        let (shared, mut mine, mut taken) = (&shared, Vec::new(), 0);
        SCRATCH.with_borrow_mut(|scratch| {
            while let Some((l, range)) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                if taken == 0 {
                    scratch.begin(shared);
                }
                taken += 1;
                shared.lists.draws(*l, range.clone(), |d| {
                    scratch.visit(shared, *l, d, &mut mine);
                });
            }
            for f in &mut mine {
                let mut bits = std::mem::take(&mut f.bits);
                f.indices.iter().for_each(|i| bits[i >> 6] = 0);
                scratch.bits.push(bits);
            }
            lock(&notes).extend(scratch.notes.take());
        });
        lock(&found).append(&mut mine);
        if std::thread::current().id() == submit {
            ft::count(Metric::SyncNamedSplitOwn, taken);
            *lock(&wait) = Some(ft::Timer::new(Metric::SyncNamedSplitWait));
        }
    };
    let threads = threads.min(chunks.len());
    if threads < 2 || !helpers::run_on(threads - 1, &work) {
        work();
    }
    drop(wait);
    ft::count(Metric::SyncNamedSplit, 1);
    ft::count(Metric::SyncNamedSplitChunks, chunks.len() as u64);
    let found = found.into_inner().unwrap_or_else(|e| e.into_inner());
    let found = found.into_iter().map(|f| {
        let work = if f.dispatch {
            Work::Dispatches
        } else {
            Work::Draws
        };
        let heap = lists.heap(title, f.list, f.heap);
        (heap, f.indices, f.name.into(), f.draws, work)
    });
    let found = found.collect();
    drop(resources);
    // `absorb` ends the notes, which do not cover what it adds. Here the threads' own do.
    let mut deps = scan.deps.take();
    scan.absorb(title, &found);
    if let Some((deps, bufs)) = deps.as_mut().zip(scan.bufs.as_mut()) {
        let first = deps.first.get_or_insert_default();
        for noted in notes.into_inner().unwrap_or_else(|e| e.into_inner()) {
            for (list, heap, _, read) in noted.entries {
                let heap = lists.heap(title, list, heap);
                held_first::of(first, &heap).append(read);
            }
            deps.words.extend(noted.words);
            bufs.extend(noted.bufs);
        }
    }
    scan.deps = deps;
}

/// The lists to scan this way, and how: none when that is off, when the lists are not the submit
/// thread's own, or when draws are traced (`BAREMETAL_TRACE_HEAP_DRAWS`).
pub(in crate::native) fn wanted<'a>(
    lists: &Lists<'a>,
    fast: FastMode,
) -> Option<(&'a [&'a MetalList], Mode)> {
    let Lists::Owned(lists) = lists else {
        return None;
    };
    let mode = Mode::now();
    let on = mode.threads > 0 && fast == FastMode::On && heap_draw_trace_spec().is_none();
    on.then_some((*lists, mode))
}

/// `verify`: what the scan on several threads finds by itself.
pub(in crate::native) fn found(title: &MetalTitle, lists: &[&MetalList], threads: usize) -> Sorted {
    let mut scan = HeapDrawScan::new_fast(title.host.memory(), true);
    for l in lists {
        list_local::native_segments(l, |segment| scan.visit_native_list(title, segment));
    }
    self::scan(title, lists, &mut scan, threads);
    scan.found_sorted_by_work()
}

/// `verify`: [`found`], but only what the shaders declare. Segments recorded under `TITLE` come here too: today's scan,
/// which has them in play, reads on past what is declared.
fn found_declared(title: &MetalTitle, lists: &[&MetalList], threads: usize, reach: Reach) -> Sorted {
    let mut segments = Vec::new();
    for l in lists {
        list_local::native_segments(l, |segment| segments.push(Rc::new(segment.snapshot())));
    }
    let mut scan = HeapDrawScan::new_fast(title.host.memory(), true);
    scan_on(title, Of::Held(&segments, &resource_heaps(title)), &mut scan, threads, reach);
    scan_on(title, Of::Recorded(lists), &mut scan, threads, reach);
    scan.found_sorted_by_work()
}

/// What [`compare`] finds where two scans disagree.
#[derive(Debug, PartialEq)]
pub(in crate::native) struct Differs {
    /// The title wrote in between: a third scan does not find again what the first did.
    pub raced: bool,
    /// Entries that a shader declares and the first scan, the live one, lacked: those that show a texture, and a buffer.
    pub textures: u64,
    pub buffers: u64,
    /// Such entries of either kind that only a root constant buffer names: an upper limit, for what lies past its end
    /// is read too.
    pub roots: u64,
}

/// `verify`, after `first` ([`found`]) and then today's scan ran: counts the submission as a
/// mismatch when they disagree on an index, a third scan still does, and so does `again`, today's
/// from the start. The title may write a buffer between two scans; that is only raced, also when it
/// writes twice and no two scans agree, or when only today's saw what stood there in between.
/// Either way it counts what `first` lacked and a shader declares.
pub(in crate::native) fn compare(
    title: &MetalTitle,
    lists: &[&MetalList],
    threads: usize,
    first: &Sorted,
    scan: &HeapDrawScan<Metal>,
    again: impl FnOnce() -> Sorted,
) -> Option<Differs> {
    let today = scan.found_sorted_by_work();
    if *first == today {
        return None;
    }
    // Before the third scan, which then sees every write that these see: such a submission counts as raced.
    let declared = [Reach::Declared, Reach::DeclaredAndRoots]
        .map(|reach| found_declared(title, lists, threads, reach));
    let differ = |split: &Sorted, today: &Sorted| -> HashSet<(bool, u64, usize)> {
        let (less, more) = (
            named_offlock::missed(split, today),
            named_offlock::missed(today, split),
        );
        less.chain(more).collect()
    };
    let third = found(title, lists, threads);
    let mut wrong = &differ(first, &today) & &differ(&third, &today);
    if third == *first && !wrong.is_empty() {
        wrong = &wrong & &differ(first, &again());
    }
    let (raced, wrong) = (wrong.is_empty() || third != *first, wrong.len());
    if raced {
        ft::count(Metric::SyncNamedSplitRaced, 1);
    } else {
        ft::count(Metric::SyncNamedSplitMismatch, 1);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let count = LOGGED.fetch_add(1, Relaxed) + 1;
        if count <= 32 || count.is_power_of_two() {
            let lacking: Vec<_> = named_offlock::missed(first, &today).collect();
            tracing::warn!(
                picture = glue::presents() + 1,
                wrong,
                lacking = lacking.len(),
                first = ?lacking.first(),
                stands_in = ?lacking.first().and_then(|&one| holder(scan, one)),
                count,
                "BAREMETAL_SYNC_NAMED_THREADS=verify: the scan on several threads disagreed with today's"
            );
        }
    }
    Some(count_lost(title, first, &declared, raced, scan))
}

/// Counts what `declared` ([`Reach::Declared`], [`Reach::DeclaredAndRoots`]) found and `first` lacked.
fn count_lost(
    title: &MetalTitle,
    first: &Sorted,
    declared: &[Sorted; 2],
    raced: bool,
    scan: &HeapDrawScan<Metal>,
) -> Differs {
    // An entry is served alike whether a draw or a dispatch names it.
    let live = |heap: u64, index: usize| {
        let mut of_heap = first.iter().flatten().filter(|(h, _)| *h == heap);
        of_heap.any(|(_, indices)| indices.binary_search(&index).is_ok())
    };
    let [by_table, all] = declared.each_ref().map(|found| -> HashSet<(u64, usize)> {
        let entries = found.iter().flatten().flat_map(|(h, indices)| indices.iter().map(|&i| (*h, i)));
        entries.filter(|&(heap, index)| !live(heap, index)).collect()
    });
    let (mut one, mut differs) = (None, Differs { raced, textures: 0, buffers: 0, roots: 0 });
    for &(heap, index) in by_table.union(&all) {
        let Some(texture) = shows_texture(title, heap, index) else { continue };
        one.get_or_insert((heap, index));
        *match (by_table.contains(&(heap, index)), texture) {
            (false, _) => &mut differs.roots,
            (true, true) => &mut differs.textures,
            (true, false) => &mut differs.buffers,
        } += 1;
    }
    let Some((heap, index)) = one else { return differs };
    let Differs { textures, buffers, roots, .. } = differs;
    use Metric::*;
    let metrics = if raced {
        [SyncNamedSplitRacedLostTextures, SyncNamedSplitRacedLostBuffers, SyncNamedSplitRacedLostRoots]
    } else {
        [SyncNamedSplitLostTextures, SyncNamedSplitLostBuffers, SyncNamedSplitLostRoots]
    };
    metrics.into_iter().zip([textures, buffers, roots]).for_each(|(metric, n)| ft::count(metric, n));
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // Every one up to 300: these are the pictures to look at.
    if LOGGED.fetch_add(1, Relaxed) < 300 {
        tracing::warn!(
            picture = glue::presents() + 1,
            raced,
            textures,
            buffers,
            roots,
            first = ?(heap, index),
            stands_in = ?[false, true].into_iter().find_map(|work| holder(scan, (work, heap, index))),
            "BAREMETAL_SYNC_NAMED_THREADS=verify: the scan on several threads lacked entries that a shader declares"
        );
    }
    differs
}

/// Whether entry `index` of the heap at `heap` shows a texture now, or else a buffer. `None`: it shows nothing.
fn shows_texture(title: &MetalTitle, heap: u64, index: usize) -> Option<bool> {
    let host = &title.host;
    let (heap, _) = host.heap_at(heap)?;
    if host.entry_buffer(&heap, index).is_some() {
        return Some(false);
    }
    // One for sampling is known by its resource, also before the host has it; one for writing by its view.
    let view = host.entry_view_of(&heap, index)?;
    let written = matches!(decode(&view, &host.resources_borrow()), Some(Decoded::Image { .. }));
    (written || host.entry_texture(&heap, index).is_some()).then_some(true)
}

/// The buffer that `scan` read and that holds the index `one` ([`named_offlock::missed`]) now: its address, the
/// bytes read, and where in them it stands.
pub(in crate::native) fn holder(
    scan: &HeapDrawScan<Metal>,
    (dispatch, heap, index): (bool, u64, usize),
) -> Option<(u64, usize, usize)> {
    let part = if dispatch {
        &scan.dispatches
    } else {
        &scan.draws
    };
    let read = part.seen_buffers_inline.iter().chain(&part.seen_buffers);
    let mut bytes = Vec::new();
    read.filter(|buffer| buffer.0 == heap)
        .find_map(|&(_, at, len)| {
            let n = read_buffer(&scan.memory, &mut bytes, at, len, true);
            let mut words = bytes[..n].chunks_exact(4);
            let word = words.position(|w| w == (index as u32).to_le_bytes())?;
            Some((at, len, 4 * word))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_a_number_of_threads_or_verify() {
        let mode = |threads, verify| Mode { threads, verify };
        for (value, want) in [
            ("0", Mode::OFF),
            ("", Mode::OFF),
            ("on", Mode::OFF),
            ("1", mode(1, false)),
            (" 4 ", mode(4, false)),
            ("99", mode(6, false)),
            ("verify", mode(6, true)),
        ] {
            assert_eq!(Mode::parse(value), want, "{value:?}");
        }
    }
}

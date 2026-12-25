//! The scan of a submission's lists for the textures they name, run on its own thread while the
//! submit thread is busy with earlier jobs (`BAREMETAL_SYNC_NAMED_OFFLOCK`; [`Early`]). `TITLE` is
//! not held, so what the scan learnt of the registered resources is checked again under it
//! ([`Prepared::current`]).
use super::super::switch::{
    self, BAKE_SOURCES, TABLE_TEXTURE_INDICES, TABLE_TEXTURE_INDICES_FROM_VIEWS,
};
pub(in crate::native) use super::FastMode as Mode;
use super::*;
use crate::native::{
    descriptors,
    glue::{self, Lists, MetalList, MetalTitle},
    list::HeapMeta,
    list_local,
    memory::{NamedBuffers, copy_volatile},
};
use baremetal_backend::guest_descriptor as guest;
use std::sync::{Arc, Mutex, OnceLock, mpsc};

/// The mode for the next submission: the launch's, unless an A/B phase has it off.
pub(in crate::native) fn offlock_mode() -> Mode {
    let launch = offlock_launch();
    if crate::native::ab::Switch::SyncNamedOfflock.enabled(launch != Mode::Off) {
        launch
    } else {
        Mode::Off
    }
}
/// The mode the run started with: with it off the buffer registry is not kept.
pub(in crate::native) fn offlock_launch() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::SYNC_NAMED_OFFLOCK
            .value()
            .as_str()
        {
            "1" => Mode::On,
            "verify" => Mode::Verify,
            _ => Mode::Off,
        }
    })
}
/// A submission's recordings by list, `None` for a list executed again without `Reset`.
pub(in crate::native) type Taken = Vec<(usize, Option<MetalList>)>;

/// A queued submission's recordings, scanned by whoever gets to them first: the scan thread off
/// the lock, or else the submit thread as without the switch. The submit thread waits only for a
/// scan that has begun.
pub(in crate::native) struct Early(Mutex<(Taken, Option<Prepared>)>);
// SAFETY: the recordings' `Rc`s are only read here, under the mutex, and leave by value in
// `take`: none is cloned or dropped off the thread that runs the job.
unsafe impl Send for Early {}
// SAFETY: as above; the mutex gives one thread at a time the contents.
unsafe impl Sync for Early {}

impl Early {
    /// Hands `lists` to the scan thread.
    pub(in crate::native) fn start(lists: Taken) -> Arc<Self> {
        static SCAN: OnceLock<mpsc::Sender<Arc<Early>>> = OnceLock::new();
        let scan = SCAN.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Arc<Early>>();
            std::thread::Builder::new()
                .name("baremetal scan".into())
                .spawn(move || {
                    for early in rx {
                        // As on the submit thread: a panic would leave the title in a fence wait.
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| early.scan()))
                            .is_err()
                        {
                            tracing::error!("the scan thread panicked: aborting");
                            std::process::abort();
                        }
                    }
                })
                .expect("the scan thread");
            tx
        });
        let early = Arc::new(Self(Mutex::new((lists, None))));
        // Bounded by the submit queue, which the title waits for with this submission in hand.
        let _ = scan.send(early.clone());
        early
    }
    fn scan(&self) {
        let (lists, names) = &mut *self.0.lock().unwrap_or_else(|e| e.into_inner());
        // A list executed again is kept by the submit thread: the locked scan reads it.
        let fresh: Option<Vec<&MetalList>> = lists.iter().map(|(_, l)| l.as_ref()).collect();
        // None left: the submit thread was here first.
        if let Some(fresh) = fresh.filter(|l| !l.is_empty()) {
            *names = Prepared::prepare(&Lists::Owned(&fresh));
        }
    }
    pub(in crate::native) fn take(&self) -> (Taken, Option<Prepared>) {
        let _wait = ft::Timer::new(Metric::SyncNamedOfflockWait);
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}
pub(in crate::native) enum Param<'a> {
    View(u64),
    Table(&'a Arc<HeapMeta>, usize),
    Constants(&'a [u32]),
}
pub(in crate::native) struct Recording<'a> {
    pub binding: Option<&'a Binding>,
    pub heap: Option<&'a Arc<HeapMeta>>,
    pub dispatch: bool,
    pub len: usize,
    pub param: &'a dyn Fn(usize) -> Option<Param<'a>>,
}
impl Recording<'_> {
    // The list owns each Rc for this borrow. Read only immutable fields and never clone the Rc.
    pub(in crate::native) fn record<B: GraphicsBackend>(
        cmd: &Cmd<B>,
        visit: &mut dyn FnMut(Recording<'_>),
    ) {
        let (binding, root, heaps, dispatch) = match cmd {
            Cmd::Draw {
                binding,
                root,
                heaps,
                ..
            } => (binding.as_deref(), root, heaps, false),
            Cmd::Dispatch {
                pso, root, heaps, ..
            } => (pso.binding.as_ref(), root, heaps, true),
            _ => return,
        };
        visit(Recording {
            binding,
            heap: heaps.0.as_ref().map(|h| &h.meta),
            dispatch,
            len: root.len(),
            param: &|i| {
                Some(match root.get(i)?.as_ref()? {
                    Root::View(a) => Param::View(*a),
                    Root::Constants(words) => Param::Constants(words),
                    Root::Table(h, at) => Param::Table(&h.meta, *at),
                })
            },
        });
    }
}
type Buffer = (u64, u32, bool);
struct Slot(Option<usize>, Option<Buffer>, Option<Buffer>);
/// The resources looked up, with the buffer range each had (`None`: no buffer).
type Seen = HashMap<usize, Option<(u64, u64)>>;
fn decode_slot(
    data: &[u8; 32],
    buffers: &NamedBuffers,
    seen: &mut Seen,
    fast_guest: bool,
    views: &mut Option<crate::descriptor::ViewRecords>,
) -> Slot {
    let record = data[..12].try_into().expect("12 bytes");
    if vvie_ticket(&record).is_none() {
        return Slot(None, None, None);
    }
    let cbv = data[28..] == guest::CONSTANT_DWORD3.to_le_bytes();
    let guest = (fast_guest && guest::valid_slot(data)).then(|| {
        let (addr, size) = guest::view_range(data);
        (addr, size.min(u64::from(u32::MAX)) as u32, cbv)
    });
    if is_direct_guest(&record) {
        // As `read_direct_guest_buf` takes it.
        let raw = match crate::descriptor::direct_guest_view(data) {
            Some(View::DirectBuffer(v, false)) => {
                let (addr, size, _) = guest::vsharp_range(v);
                (addr != 0 && size != 0).then_some((addr, size as u32, cbv))
            }
            _ => None,
        };
        return Slot(None, raw, guest.or(raw));
    }
    let Ok(view) = views
        .get_or_insert_with(crate::descriptor::view_records)
        .get(record)
    else {
        return Slot(None, None, guest);
    };
    // Taken after the view table's lock, never before it: the writer takes no other lock.
    let buffers = &*buffers.0.read().unwrap_or_else(|e| e.into_inner());
    if let View::Shader(r, _) | View::Unordered(r, ..) = view {
        seen.entry(*r)
            .or_insert_with(|| descriptors::registered_buffer(buffers, *r));
    }
    // The map holds every Res::Buffer: a resource it lacks can still be a texture.
    let named = match view {
        View::Shader(r, _) | View::Unordered(r, ..) if !buffers.contains_key(r) => Some(*r),
        View::Placed(_, res, d) if res[0] > 1 => Some(super::super::placed_key(
            u64::from(d[10]) | u64::from(d[11]) << 32,
            res,
        )),
        _ => None,
    };
    let buffer = match descriptors::decode(view, buffers) {
        Some(descriptors::Decoded::Buffer { addr, size }) if addr != 0 && size != 0 => {
            Some((addr, size, matches!(view, View::Constant(..))))
        }
        _ => None,
    };
    Slot(
        named.filter(|_| guest.is_none()),
        buffer.filter(|b| b.2 || matches!(view, View::Shader(..) | View::Placed(false, ..))),
        guest.or(buffer),
    )
}
/// A buffer whose words were searched for indices of the `count` entries of the heap at `heap`.
struct Read {
    addr: u64,
    len: usize,
    /// A root constant buffer: its first 256 bytes do when the whole is not readable.
    root: bool,
    hash: HeldHash,
    dispatch: bool,
    heap: u64,
    count: usize,
    /// `verify`: what was read.
    was: Option<Vec<u8>>,
}
type Batch = (Arc<HeapMeta>, Box<str>, u64, Vec<usize>, Vec<u64>);
#[derive(Default)]
pub(in crate::native) struct Prepared {
    names: HashSet<usize>,
    batches: [Vec<Batch>; 2],
    guest_heaps: HashMap<usize, (Arc<HeapMeta>, bool)>,
    resources: Seen,
    // Title memory the scan read. The title and the GPU go on writing it until the submission
    // runs, so all of it is checked under `TITLE`: `slots_unchanged`, `recheck`.
    /// Heap slots: address, bytes, and whether the heap is read in place.
    slots: Vec<(u64, [u8; 32], bool)>,
    /// Index words by address.
    words: HashMap<u64, Option<[u8; 4]>>,
    buffers: Vec<Read>,
    at: Option<std::time::Instant>,
}
impl Prepared {
    pub(in crate::native) fn prepare(lists: &Lists<'_>) -> Option<Self> {
        let _timer = ft::Timer::new(Metric::SyncNamedOfflockScan);
        Self::scan(
            glue::pools(),
            scan_fast_mode() == FastMode::On,
            crate::descriptor::guest_mode() != crate::native::GuestMode::Off,
            |visit| lists.each(|l| list_local::named_inputs(l, visit)),
        )
    }
    pub(super) fn scan(
        memory: &PoolTable,
        fast: bool,
        guest: bool,
        visit: impl FnOnce(&mut dyn FnMut(Recording<'_>)),
    ) -> Option<Self> {
        let mut out = Self {
            at: Some(std::time::Instant::now()),
            ..Self::default()
        };
        let keep_bytes = offlock_mode() == Mode::Verify;
        let mut words = HashMap::default();
        let mut read_word = |addr| {
            *words.entry(addr).or_insert_with(|| {
                let mut bytes = [0; 4];
                read_title_bytes(memory, addr, &mut bytes).then_some(bytes)
            })
        };
        let (mut slots, mut bytes) = (HashMap::default(), Vec::new());
        let guest = fast
            && guest
            && std::env::var("BAREMETAL_RECORD_LOADS").as_deref() != Ok("0")
            && std::env::var("BAREMETAL_DENSE_ENTRIES").as_deref() != Ok("0");
        let mut table = |slots: &mut HashMap<_, _>,
                         h: &Arc<HeapMeta>,
                         range: std::ops::Range<usize>| {
            let id = Arc::as_ptr(h) as usize;
            if range.clone().all(|i| slots.contains_key(&(id, i))) {
                return true;
            }
            bytes.resize(range.len() * 32, 0);
            let addr = h.start + range.start as u64 * h.step;
            let readable = out
                .guest_heaps
                .entry(id)
                .or_insert_with(|| (h.clone(), crate::native::readable(h.start, h.end - h.start)))
                .1;
            if readable && range.end <= h.count {
                // SAFETY: the heap is mapped, and the title keeps one that a submission yet to
                // run names. The locked scan reads it in place too.
                unsafe { copy_volatile(addr as *const u8, &mut bytes) };
            // The legacy names pass can retry individual table spans after a failed merged read.
            } else if !crate::native::safe_read(addr as *const u8, &mut bytes) {
                return false;
            }
            let guest = guest && readable;
            let mut views = None;
            for (i, data) in range.zip(bytes.as_chunks::<32>().0) {
                slots.entry((id, i)).or_insert_with(|| {
                    out.slots
                        .push((h.start + i as u64 * h.step, *data, readable));
                    decode_slot(
                        data,
                        &memory.named_buffers,
                        &mut out.resources,
                        guest,
                        &mut views,
                    )
                });
            }
            true
        };
        let (mut buf, mut ignored, mut seen, mut tables) = (
            Vec::new(),
            (Vec::new(), Vec::new()),
            HashSet::default(),
            HashSet::default(),
        );
        let mut complete = true;
        let bake = switch::on(BAKE_SOURCES);
        let (index_sources, wide) = (
            switch::on(TABLE_TEXTURE_INDICES),
            switch::on(TABLE_TEXTURE_INDICES_FROM_VIEWS),
        );
        visit(&mut |Recording {
                        binding,
                        heap,
                        dispatch,
                        len,
                        param,
                    }| {
            if !complete {
                return;
            }
            let active = heap.zip(binding).filter(|(_, b)| bake && is_heap_draw(b));
            let (count, indices, bits) = if let Some((h, b)) = active {
                let batches = &mut out.batches[usize::from(dispatch)];
                let i = batches
                    .iter()
                    .position(|batch| batch.0.start == h.start)
                    .unwrap_or_else(|| {
                        batches.push((
                            h.clone(),
                            b.name.as_ref().into(),
                            0,
                            Vec::new(),
                            Vec::new(),
                        ));
                        batches.len() - 1
                    });
                let (_, _, draws, indices, bits) = &mut batches[i];
                *draws += 1;
                (h.count, indices, bits)
            } else {
                (0, &mut ignored.0, &mut ignored.1)
            };
            if count != 0
                && index_sources
                && let Some(shader) = binding
            {
                let mut raw = |slot: u8, entry: u32, cbv: bool| {
                    let Param::Table(h, at) = param(usize::from(slot))? else {
                        return None;
                    };
                    let i = at.checked_add(entry as usize)?;
                    if h.kind != HeapKind::Resource || i >= h.count {
                        return None;
                    }
                    if !table(&mut slots, h, i..i + 1) {
                        complete = false;
                        return None;
                    }
                    let (addr, size, constant) = slots[&(Arc::as_ptr(h) as usize, i)].1?;
                    (cbv || !constant).then_some((addr, size))
                };
                for (_, source) in texture_index_sources(shader).filter(|(_, s)| !s.wide || wide) {
                    let base = match source.base_view {
                        Some((slot, entry)) => raw(slot, entry, true)
                            .and_then(|(addr, size)| {
                                index_word_address(addr, size, source.dword.checked_mul(4)?)
                            })
                            .and_then(&mut read_word)
                            .map(u32::from_le_bytes),
                        None => match param(usize::from(source.constants)) {
                            Some(Param::Constants(words)) => {
                                words.get(source.dword as usize).copied()
                            }
                            _ => None,
                        },
                    };
                    let Some(base) = base else { continue };
                    let Some((addr, size)) = raw(source.table, source.entry, false) else {
                        continue;
                    };
                    for i in texture_index_slots(source)
                        .map_while(|s| {
                            index_word_address(
                                addr,
                                size,
                                (base & s.mask).wrapping_add(s.byte_offset),
                            )
                        })
                        .filter_map(&mut read_word)
                        .map(texture_index)
                    {
                        push_bit_index(i, indices, bits, count);
                    }
                }
            }
            for slot in 0..len {
                let mut scan_buffer = |addr, len, fallback| {
                    if count == 0
                        || addr == 0
                        || len == 0
                        || !seen.insert((dispatch, heap.map(|h| h.start), addr, len))
                    {
                        return;
                    }
                    let n = read_buffer(memory, &mut buf, addr, len, fallback);
                    out.buffers.push(Read {
                        addr,
                        len,
                        root: fallback,
                        hash: hash_ptr_fast(buf.as_ptr(), n),
                        dispatch,
                        heap: heap.map_or(0, |h| h.start),
                        count,
                        was: keep_bytes.then(|| buf[..n].to_vec()),
                    });
                    scan_slice_words(&buf[..n], count, indices, bits);
                };
                match param(slot) {
                    Some(Param::Constants(words)) if count != 0 => {
                        for &w in words {
                            push_bit_index(w as usize, indices, bits, count);
                        }
                    }
                    Some(Param::View(a)) if binding.is_some_and(|b| is_root_cbv(b, slot)) => {
                        scan_buffer(a, CBV_BYTES, true)
                    }
                    Some(Param::Table(h, at)) if h.kind == HeapKind::Resource => {
                        let end = at
                            .saturating_add(crate::native::host::table_check_count(
                                slot, binding, 16,
                            ))
                            .min(h.count);
                        let span = end.saturating_sub(at);
                        let id = Arc::as_ptr(h) as usize;
                        if span == 0
                            || !tables.insert((
                                dispatch,
                                id,
                                at,
                                end,
                                active.map(|(h, b)| (h.start, std::ptr::from_ref(b), slot)),
                            ))
                        {
                            continue;
                        }
                        let want = active
                            .filter(|_| fast && span <= 64 && slot < 16)
                            .and_then(|(_, b)| b.bake_meta().bake_buf_masks)
                            .map_or(u64::MAX, |m| m[slot]);
                        let sbuf = active.map_or(0, |(_, b)| ps_sbuf_mask_for_slot(b, slot, span));
                        if !table(&mut slots, h, at..end) {
                            complete = false;
                            return;
                        }
                        for i in at..end {
                            let &Slot(name, _, buffer) = &slots[&(id, i)];
                            out.names.extend(name);
                            let offset = i - at;
                            let skip = offset < 64 && want >> offset & 1 == 0;
                            match buffer.filter(|_| !skip) {
                                Some((addr, size, true)) => {
                                    scan_buffer(addr, (size as usize).min(CBV_BYTES), false)
                                }
                                Some((addr, size, false))
                                    if size as usize <= SBUF_BYTES
                                        && binding.is_some_and(|b| {
                                            is_sbuf_offset(b, slot, offset, sbuf)
                                        }) =>
                                {
                                    scan_buffer(addr, size as usize, false)
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        });
        out.words = words;
        complete.then_some(out)
    }
    /// Whether the resources and heaps are still what the scan took them for: a resource made
    /// just before the submission may not have been registered yet.
    pub(in crate::native) fn current(&self, title: &MetalTitle) -> bool {
        let memory = title.host.memory();
        let buffers = memory
            .named_buffers
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner());
        self.resources
            .iter()
            .all(|(&r, &range)| descriptors::registered_buffer(&buffers, r) == range)
            && self.guest_heaps.values().all(|(meta, readable)| {
                title.host.heap_at(meta.start).is_some_and(|(heap, _)| {
                    Arc::ptr_eq(meta, &heap.meta)
                        && *readable == title.host.records_readable_heap(&heap)
                })
            })
    }
    pub(in crate::native) fn names(&self, title: &MetalTitle, lists: &Lists<'_>) -> HashSet<usize> {
        let mut names = title
            .host
            .resources_named(title.held.segments().map(|l| &**l));
        names.extend(self.names.iter().copied());
        if offlock_mode() == Mode::Verify {
            let locked = list_local::scan_names_for_lists(title, lists);
            let missed: Vec<_> = locked.difference(&names).copied().collect();
            count_missed("names", missed.len());
            if !missed.is_empty() {
                // As `explain`: raced, if the early scan finds them now.
                let slots_unchanged = self.slots_unchanged();
                let raced = Self::prepare(lists)
                    .is_some_and(|again| missed.iter().all(|k| again.names.contains(k)));
                ft::count(Metric::SyncNamedOfflockRaced, u64::from(raced));
                if log_change(if raced { 3 } else { 4 }) {
                    tracing::warn!(
                        names = missed.len(),
                        raced,
                        slots_unchanged,
                        "BAREMETAL_SYNC_NAMED_OFFLOCK=verify: missed names"
                    );
                }
            }
            names.extend(locked);
        }
        names
    }
    pub(in crate::native) fn found(
        &mut self,
        title: &MetalTitle,
    ) -> Option<HeapFound<baremetal_metal::metal::Metal>> {
        if !self.current(title)
            || (offlock_mode() == Mode::On
                && (scan_fast_mode() == FastMode::Verify || heap_draw_trace_spec().is_some()))
            || !self.settle(&title.host.memory())
        {
            return None;
        }
        std::mem::take(&mut self.batches)
            .into_iter()
            .zip([Work::Draws, Work::Dispatches])
            .flat_map(|(batches, work)| {
                batches
                    .into_iter()
                    .map(move |(meta, name, draws, indices, _)| {
                        let (heap, _) = title.host.heap_at(meta.start)?;
                        Arc::ptr_eq(&meta, &heap.meta).then_some((
                            heap,
                            indices,
                            Rc::from(name),
                            draws,
                            work,
                        ))
                    })
            })
            .collect()
    }
    /// `found`, which [`Self::found`] gave, with all it depends on (`BAREMETAL_BAKE_HELD_FIRST`).
    /// Right after it, under the same hold of `TITLE`.
    pub(in crate::native) fn keep<B: PresentBackend + DescriptorBackend>(
        self,
        title: &Title<B>,
        found: HeapFound<B>,
    ) -> Option<HeldScan<B>> {
        let mut first: Vec<held_first::Entries<B>> = Vec::new();
        for (addr, slot, readable) in &self.slots {
            if !readable {
                return None;
            }
            let known = held_first::entry_at(&first, *addr);
            let (heap, at) = known.or_else(|| title.host.heap_at(*addr))?;
            let head = slot[..16].try_into().expect("16 bytes");
            let hash = held_first::entry_hash(at, head);
            held_first::of(&mut first, &heap).add(at >> 6, 1 << (at & 63), hash);
        }
        let read = |b: Read| BufRec {
            addr: b.addr,
            len: b.len,
            fallback: b.root,
            hash: b.hash,
            src: "early",
            pool: None,
        };
        Some(HeldScan {
            found,
            fp: 0,
            bufs: self.buffers.into_iter().map(read).collect(),
            deps: HeldDeps {
                records: Vec::new(),
                words: self.words.into_iter().collect(),
                hash_mode: HeldHashMode::Fast,
                pool_gen: title.host.memory().generation(),
                first: Some(first),
            },
        })
    }
    /// Whether the heap slots read still hold what the scan read. Only after [`Self::current`],
    /// under `TITLE`: the heaps are the same and as readable.
    pub(in crate::native) fn slots_unchanged(&self) -> bool {
        let _timer = ft::Timer::new(Metric::SyncNamedOfflockRecheck);
        let moved = self.slots.iter().find_map(|(addr, was, readable)| {
            let mut now = [0; 32];
            if *readable {
                // SAFETY: a slot of a heap that is mapped, by the contract above.
                unsafe { copy_volatile(*addr as *const u8, &mut now) };
            } else if !crate::native::safe_read(*addr as *const u8, &mut now) {
                now = [0; 32];
            }
            (now != *was).then_some((addr, was, now))
        });
        if let Some((addr, was, now)) = moved {
            ft::count(Metric::SyncNamedOfflockMoved, 1);
            if log_change(0) {
                tracing::warn!(
                    slot = format!("{addr:#x}"), ?was, ?now, age = ?self.age(),
                    "BAREMETAL_SYNC_NAMED_OFFLOCK=verify: a heap slot changed after the early scan"
                );
            }
        }
        moved.is_none()
    }
    fn age(&self) -> Option<std::time::Duration> {
        self.at.map(|at| at.elapsed())
    }
    /// Reads the buffers that changed since they were last read again: the indices they hold now,
    /// as [`missed`] gives them. `None`: an index word changed, which can name another buffer.
    fn recheck(&mut self, memory: &PoolTable) -> Option<Vec<(bool, u64, usize)>> {
        thread_local! {
            static READ: std::cell::RefCell<(PoolTlb, Vec<u8>)> = Default::default();
        }
        let _timer = ft::Timer::new(Metric::SyncNamedOfflockRecheck);
        let age = self.age();
        READ.with_borrow_mut(|(tlb, buf)| {
            for (&addr, &was) in &self.words {
                let mut word = [0; 4];
                let now = match tlb.resolve_linear(memory, addr, 4) {
                    // SAFETY: mapped until its pool is let go of, under `TITLE`.
                    Some((_, ptr)) => Some(unsafe { ptr.cast::<[u8; 4]>().read_volatile() }),
                    None => read_title_bytes(memory, addr, &mut word).then_some(word),
                };
                if now != was {
                    ft::count(Metric::SyncNamedOfflockMoved, 1);
                    if log_change(1) {
                        tracing::warn!(
                            word = format!("{addr:#x}"), ?was, ?now, ?age,
                            "BAREMETAL_SYNC_NAMED_OFFLOCK=verify: an index word changed after the early scan"
                        );
                    }
                    return None;
                }
            }
            let mut late = Vec::new();
            for b in &mut self.buffers {
                if let Some((_, ptr)) = tlb.resolve_linear(memory, b.addr, b.len as u64)
                    && hash_ptr_fast(ptr, b.len) == b.hash
                {
                    continue;
                }
                let n = read_buffer(memory, buf, b.addr, b.len, b.root);
                let now = &buf[..n];
                let hash = hash_ptr_fast(now.as_ptr(), n);
                if hash == b.hash {
                    continue;
                }
                b.hash = hash;
                ft::count(Metric::SyncNamedOfflockChanged, 1);
                let (mut indices, mut bits) = (Vec::new(), Vec::new());
                scan_slice_words(now, b.count, &mut indices, &mut bits);
                if let Some(was) = &mut b.was {
                    let words = |bytes: &[u8]| bytes.as_chunks::<4>().0.to_vec();
                    let (old, new) = (words(was), words(now));
                    // Only a word that is an index the early read did not have can be a miss.
                    let first = new.iter().enumerate().find(|(_, w)| {
                        let i = u32::from_le_bytes(**w) as usize;
                        i != 0 && i < b.count && !old.contains(w)
                    });
                    if let Some((at, w)) = first
                        && log_change(2)
                    {
                        tracing::warn!(
                            buffer = format!("{:#x}", b.addr), len = b.len, root_cbv = b.root,
                            b.dispatch, b.heap, dword = at,
                            was = ?old.get(at).map(|w| u32::from_le_bytes(*w)), now = u32::from_le_bytes(*w),
                            early_bytes = was.len(), late_bytes = n, ?age,
                            "BAREMETAL_SYNC_NAMED_OFFLOCK=verify: a buffer changed after the early scan"
                        );
                    }
                    *was = now.to_vec();
                }
                late.extend(indices.into_iter().map(|i| (b.dispatch, b.heap, i)));
            }
            Some(late)
        })
    }
    /// [`Self::recheck`] into the batches; `false`: scan the lists again. The slots once more: the
    /// names pass since the first check can take long, and the locked scan would read them now.
    fn settle(&mut self, memory: &PoolTable) -> bool {
        if !self.slots_unchanged() {
            return false;
        }
        let Some(late) = self.recheck(memory) else {
            return false;
        };
        for (dispatch, heap, i) in late {
            let batches = &mut self.batches[usize::from(dispatch)];
            if let Some((h, _, _, indices, bits)) = batches.iter_mut().find(|b| b.0.start == heap) {
                push_bit_index(i, indices, bits, h.count);
            }
        }
        true
    }
    /// `verify`: what was written while the locked scan ran. `locked_raced`: a buffer holds an index
    /// now that the locked scan did not find, so without the switch it is missed too. `raced`: the
    /// early scan, run again now, finds all of `locked` it had missed, so its input was written
    /// between the recheck and the locked scan. Logs the first misses, raced or not.
    pub(in crate::native) fn explain(
        &mut self,
        title: &MetalTitle,
        lists: &Lists<'_>,
        early: &Sorted,
        locked: &Sorted,
    ) {
        let late = self.recheck(&title.host.memory());
        let words_unchanged = late.is_some();
        let late = late.unwrap_or_default();
        ft::count(
            Metric::SyncNamedOfflockLockedRaced,
            u64::from(late.iter().any(|m| !has(early, m) && !has(locked, m))),
        );
        if missed(early, locked).next().is_none() {
            return;
        }
        let slots_unchanged = self.slots_unchanged();
        let again = Self::prepare(lists)
            .and_then(|mut again| again.found(title))
            .map(|found| {
                let mut scan = HeapDrawScan::new_fast(title.host.memory(), true);
                scan.absorb(title, &found);
                scan.found_sorted_by_work()
            });
        let raced = missed(early, locked)
            .all(|m| late.contains(&m) || again.as_ref().is_some_and(|a| has(a, &m)));
        ft::count(Metric::SyncNamedOfflockRaced, u64::from(raced));
        if log_change(if raced { 3 } else { 4 }) {
            tracing::warn!(
                missed = ?missed(early, locked).take(4).collect::<Vec<_>>(),
                raced,
                slots_unchanged,
                words_unchanged,
                changed_indices = late.len(),
                missed_by_rescan = ?again.map(|a| missed(&a, locked).count()),
                "BAREMETAL_SYNC_NAMED_OFFLOCK=verify: missed (dispatch, heap, index)"
            );
        }
    }
}

/// `verify`: whether to log one more of 32 lines about a changed slot (0), index word (1) or
/// buffer (2), or a miss, raced (3) or not (4).
fn log_change(kind: usize) -> bool {
    static LEFT: [AtomicU64; 5] = [const { AtomicU64::new(32) }; 5];
    offlock_mode() == Mode::Verify
        && LEFT[kind]
            .fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1))
            .is_ok()
}

fn index_word_address(addr: u64, size: u32, offset: u32) -> Option<u64> {
    if offset.checked_add(4)? > size {
        return None;
    }
    addr.checked_add(u64::from(offset))
}

/// `verify`: a submission whose locked scan found `missed` names or indices the earlier one did
/// not. What only the earlier scan found costs an upload at most and is not counted.
pub(in crate::native) fn count_missed(kind: &'static str, missed: usize) {
    if missed == 0 {
        return;
    }
    ft::count(Metric::SyncNamedOfflockMismatch, 1);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let count = LOGGED.fetch_add(1, Relaxed) + 1;
    if count.is_power_of_two() {
        tracing::warn!(
            kind,
            missed,
            count,
            "BAREMETAL_SYNC_NAMED_OFFLOCK=verify: the early scan missed what the locked scan found"
        );
    }
}

/// What `found_sorted_by_work` gives: each heap's indices, for draws and for dispatches.
type Sorted = [Vec<(u64, Vec<usize>)>; 2];

fn has(scan: &Sorted, (dispatch, heap, i): &(bool, u64, usize)) -> bool {
    scan[usize::from(*dispatch)]
        .iter()
        .any(|(h, v)| h == heap && v.binary_search(i).is_ok())
}

/// The indices of `locked` that are not in `early`: whether a dispatch's, the heap, the index.
pub(in crate::native) fn missed<'a>(
    early: &'a Sorted,
    locked: &'a Sorted,
) -> impl Iterator<Item = (bool, u64, usize)> + 'a {
    locked
        .iter()
        .zip(early)
        .zip([false, true])
        .flat_map(|((l, e), dispatch)| {
            l.iter().flat_map(move |(heap, indices)| {
                let have = e
                    .iter()
                    .find(|(h, _)| h == heap)
                    .map_or(&[][..], |(_, v)| v);
                indices
                    .iter()
                    .filter(|i| have.binary_search(i).is_err())
                    .map(move |&i| (dispatch, *heap, i))
            })
        })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::host::mirror_tests::Recording as Backend;
    use crate::native::list::NativeList;
    use crate::native::list::{ComputePso, StageHeapAccess};
    use crate::native::title::Title;
    use baremetal_backend::resources::Topology;

    #[test]
    fn only_what_the_locked_scan_alone_found_is_missed() {
        let early = [vec![(1, vec![2, 5]), (9, vec![1])], vec![]];
        assert_eq!(missed(&early, &[vec![(1, vec![5])], vec![]]).count(), 0);
        assert_eq!(
            missed(&early, &[vec![(1, vec![3, 5])], vec![(1, vec![5])]]).collect::<Vec<_>>(),
            [(false, 1, 3), (true, 1, 5)]
        );
        assert!(has(&early, &(false, 1, 5)) && !has(&early, &(false, 1, 1)));
        assert!(!has(&early, &(true, 1, 5)) && !has(&early, &(false, 9, 5)));
    }

    #[test]
    fn whoever_gets_to_a_submission_first_scans_it() {
        let early = |list| Early(Mutex::new((vec![(1, list)], None)));
        let scanned = early(Some(MetalList::default()));
        scanned.scan();
        let (lists, names) = scanned.take();
        assert!(lists.len() == 1 && names.is_some());
        let late = early(Some(MetalList::default()));
        assert!(late.take().1.is_none(), "the submit thread does not wait");
        late.scan();
        let (lists, names) = late.take();
        assert!(lists.is_empty() && names.is_none(), "nothing left to scan");
        let again = early(None);
        again.scan();
        assert!(again.take().1.is_none(), "an executed-again list");
    }

    #[test]
    fn unreadable_table_requests_legacy_scan() {
        let heap = Arc::new(HeapMeta::new(HeapKind::Resource, 0, 16));
        let prepared = Prepared::scan(&PoolTable::default(), false, false, |visit| {
            visit(Recording {
                binding: None,
                heap: None,
                dispatch: false,
                len: 1,
                param: &|_| Some(Param::Table(&heap, 0)),
            });
        });
        assert!(prepared.is_none());
    }

    #[test]
    fn wide_table_keeps_names_and_cbvs_but_respects_parameter_mask() {
        let memory = Arc::new(PoolTable::default());
        let title = Title::new(Backend::default(), memory.clone());
        let mut records = [0u64; 80 * 4];
        let heap = title
            .host
            .heap(HeapKind::Resource, records.as_mut_ptr() as u64, 80)
            .unwrap();
        let cbv = [7u32];
        let parameters = [9u32];
        let address = parameters.as_ptr() as u64;
        title.host.register_buffer(10, address, 4);
        memory.named_buffers.update(10, Some((address, 4)));
        crate::descriptor::record(heap.start, View::Shader(10, None));
        crate::descriptor::record(heap.start + 32, View::Constant(cbv.as_ptr() as u64, 4));
        let mut res = [0; 14];
        res[0] = 3;
        let mut desc = [0; 16];
        desc[10] = 0x10000;
        let placed_key = super::super::super::placed_key(0x10000, &res);
        crate::descriptor::record(heap.start + 72 * 32, View::Placed(false, res, desc));

        let binding = Binding {
            heap: true,
            table_entries: vec![(0, 80)],
            ps_heap_access: Some(StageHeapAccess {
                bounded: vec![StageHeapElem::Table {
                    slot: 0,
                    offset: 0,
                    writes: false,
                }],
                ..Default::default()
            }),
            bake_buf_masks: Some([0; 16]),
            ..Binding::default()
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(binding)));
        list.set_graphics_root_table(0, &heap, 0);
        list.draw_indirect(0x100, false).unwrap();
        for fast in [false, true] {
            let mut legacy = HeapDrawScan::new_fast(memory.clone(), fast);
            legacy.visit_native_list(&title, &list);
            let prepared = Prepared::scan(&memory, fast, false, |visit| {
                for cmd in &list.cmds {
                    Recording::record(cmd, visit);
                }
            })
            .unwrap();
            assert_eq!(legacy.found().0, vec![7]);
            assert_eq!(prepared.batches[0][0].3, vec![7]);
            assert_eq!(
                prepared.names,
                title.host.resources_named([&list].into_iter())
            );
            assert_eq!(prepared.names, [placed_key].into_iter().collect());
        }
    }

    #[test]
    fn checked_guest_slot_overrides_bake_source_but_not_raw_view() {
        let mut data = [0u8; 32];
        let memory = PoolTable::default();
        crate::descriptor::record_in_mode(
            data.as_mut_ptr() as u64,
            View::Shader(10, None),
            crate::native::GuestMode::Off,
            &memory,
        );
        let record_id = std::array::from_fn(|i| {
            u32::from_le_bytes(data[4 + i * 4..8 + i * 4].try_into().unwrap())
        });
        let tail = guest::checked_words(
            record_id,
            guest::buffer_words(0x2000, 0, 4, guest::buffer_dword3(true)),
        );
        for (dst, word) in data[12..].chunks_exact_mut(4).zip(tail) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        let buffers = NamedBuffers::default();
        buffers.update(10, Some((0x1000, 4)));
        let Slot(_, raw, source) =
            decode_slot(&data, &buffers, &mut Seen::default(), true, &mut None);
        assert_eq!(raw, Some((0x1000, 4, false)));
        assert_eq!(source, Some((0x2000, 4, false)));
        let Slot(name, _, source) = decode_slot(
            &data,
            &NamedBuffers::default(),
            &mut Seen::default(),
            false,
            &mut None,
        );
        assert_eq!(name, Some(10));
        assert_eq!(source, None);
        let Slot(name, _, _) = decode_slot(
            &data,
            &NamedBuffers::default(),
            &mut Seen::default(),
            true,
            &mut None,
        );
        assert_eq!(name, None);
    }

    /// What is written between the early scan and the lock is found: in a buffer read in its pool
    /// or through the kernel, and an index word or a heap slot sends the submission back.
    #[test]
    fn a_late_write_is_read_again_under_the_lock() {
        use crate::native::memory::{PoolInfo, PoolObserver};
        let put = |at: *mut u32, value: u32| {
            // SAFETY: a word of one of the leaked buffers below.
            unsafe { at.write_volatile(value) }
        };
        let leak = |words: usize| Box::leak(vec![0u32; words].into_boxed_slice()).as_mut_ptr();
        let memory = Arc::new(PoolTable::default());
        let title = Title::new(Backend::default(), memory.clone());
        let heap = title
            .host
            .heap(HeapKind::Resource, leak(32 * 8) as u64, 32)
            .unwrap();
        let (root_cbv, pool, index) = (leak(CBV_BYTES / 4), leak(0x4000), leak(1));
        let info = PoolInfo {
            id: 1,
            base: pool as usize,
            len: 0x1_0000,
            memory_entry: None,
        };
        memory.pool_created(&info);
        memory.mapped(0x4_0000_0000, 0x1_0000, &info, 0);
        crate::descriptor::record(heap.start, View::Constant(0x4_0000_0100, 256));
        crate::descriptor::record(heap.start + 32, View::Shader(12, None));
        title.host.register_buffer(12, index as u64, 4);
        memory.named_buffers.update(12, Some((index as u64, 4)));
        let binding = Binding {
            heap: true,
            views: vec![(0, crate::native::list::View::Cbv)],
            texture_indices: vec![StageTextureIndex {
                table: 1,
                entry: 1,
                constants: 2,
                dword: 0,
                mask: u32::MAX,
                byte_offset: 0,
                base_view: None,
                stride: 0,
                wide: false,
            }],
            ..Binding::default()
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding),
        }));
        list.set_compute_root_view(0, root_cbv as u64);
        list.set_compute_root_table(1, &heap, 0);
        list.set_compute_root_constants(2, &[0]);
        list.dispatch(1, 1, 1).unwrap();
        put(index, 5);
        let scan = || {
            Prepared::scan(&memory, true, false, |visit| {
                for cmd in &list.cmds {
                    Recording::record(cmd, visit);
                }
            })
            .unwrap()
        };
        let indices = |p: &Prepared| {
            let mut found = p.batches[1][0].3.clone();
            found.sort_unstable();
            found
        };

        let mut early = scan();
        assert!(early.slots_unchanged() && early.settle(&memory));
        assert_eq!(indices(&early), [0, 5], "the root constant and the index");
        put(root_cbv.wrapping_add(7), 9);
        put(pool.wrapping_add(0x100 / 4 + 3), 11);
        assert!(early.settle(&memory));
        let mut locked = HeapDrawScan::new_fast(memory.clone(), true);
        locked.visit_native_list(&title, &list);
        assert_eq!(indices(&early), [0, 5, 9, 11]);
        assert_eq!(locked.found_sorted_by_work()[1][0].1, [0, 5, 9, 11]);
        assert_eq!(early.recheck(&memory), Some(vec![]), "nothing new since");

        put(index, 6);
        assert!(!early.settle(&memory), "an index word");
        let mut early = scan();
        assert!(early.slots_unchanged());
        crate::descriptor::record(heap.start, View::Constant(root_cbv as u64, 256));
        assert!(!early.settle(&memory), "a heap slot, after the first check");
    }

    #[test]
    fn verify_matches_draws_dispatches_and_indirect_records() {
        let memory = Arc::new(PoolTable::default());
        let title = Title::new(Backend::default(), memory.clone());
        let mut heap_records = [0u64; 32 * 4];
        let heap = title
            .host
            .heap(HeapKind::Resource, heap_records.as_mut_ptr() as u64, 32)
            .unwrap();
        let root_cbv = {
            let mut words = [0u32; CBV_BYTES / 4];
            words[1] = 9;
            words
        };
        let table_cbv = [11u32];
        let parameters = [13u32];
        let index_buffer = [0xf000_000f_u32];
        // With the CPU backend these are the same title addresses the legacy scan reads.
        crate::descriptor::record(heap.start, View::Constant(table_cbv.as_ptr() as u64, 4));
        title
            .host
            .register_buffer(10, parameters.as_ptr() as u64, 4);
        title
            .host
            .register_buffer(12, index_buffer.as_ptr() as u64, 4);
        memory
            .named_buffers
            .update(10, Some((parameters.as_ptr() as u64, 4)));
        memory
            .named_buffers
            .update(12, Some((index_buffer.as_ptr() as u64, 4)));
        crate::descriptor::record(heap.start + 32, View::Shader(10, None));
        crate::descriptor::record(heap.start + 64, View::Shader(12, None));
        crate::descriptor::record(heap.start + 96, View::Shader(16, None));

        let binding = Binding {
            heap: true,
            views: vec![(0, crate::native::list::View::Cbv)],
            ps_heap_access: Some(StageHeapAccess {
                bounded: vec![StageHeapElem::Table {
                    slot: 1,
                    offset: 1,
                    writes: false,
                }],
                ..Default::default()
            }),
            texture_indices: vec![StageTextureIndex {
                table: 1,
                entry: 2,
                constants: 2,
                dword: 0,
                mask: u32::MAX,
                byte_offset: 0,
                base_view: None,
                stride: 0,
                wide: false,
            }],
            ..Binding::default()
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_graphics_pipeline(&Rc::new(()), Topology::Triangles);
        list.set_graphics_binding(Some(Rc::new(binding.clone())));
        list.set_graphics_root_view(0, root_cbv.as_ptr() as u64);
        list.set_graphics_root_table(1, &heap, 0);
        list.set_graphics_root_constants(2, &[0, 3]);
        list.draw_indirect(0x100, false).unwrap();
        list.set_compute_pipeline(&Rc::new(ComputePso {
            pso: (),
            threads: [1; 3],
            binding: Some(binding),
        }));
        list.set_compute_root_view(0, root_cbv.as_ptr() as u64);
        list.set_compute_root_table(1, &heap, 0);
        list.set_compute_root_constants(2, &[0, 5]);
        list.dispatch(1, 1, 1).unwrap();
        list.dispatch_indirect(0x200).unwrap();

        for (direct, fast) in [(false, false), (false, true), (true, false), (true, true)] {
            if direct {
                // The index buffer's view as the descriptor calls now write it: in the slot itself.
                let v = guest::buffer_words(
                    index_buffer.as_ptr() as u64,
                    0,
                    4,
                    guest::buffer_dword3(true),
                );
                let id = [
                    crate::descriptor::DIRECT_GUEST_INDEX,
                    crate::descriptor::direct_guest_gen(v),
                ];
                let [check, v0, v1, v2, v3] = guest::checked_words(id, v);
                // SAFETY: slot 2 of `heap_records`, which outlives the scans.
                unsafe {
                    ((heap.start + 64) as *mut [u32; 8]).write_unaligned([
                        guest::VIEW_TAG,
                        id[0],
                        id[1],
                        check,
                        v0,
                        v1,
                        v2,
                        v3,
                    ])
                };
            }
            let mut legacy = HeapDrawScan::new_fast(memory.clone(), fast);
            legacy.visit_native_list(&title, &list);
            let prepared = Prepared::scan(&memory, fast, false, |visit| {
                for cmd in &list.cmds {
                    Recording::record(cmd, visit);
                }
            })
            .unwrap();
            let mut offlock = HeapDrawScan::new_fast(memory.clone(), fast);
            for (batches, work) in prepared
                .batches
                .into_iter()
                .zip([Work::Draws, Work::Dispatches])
            {
                for (_, name, draws, indices, _) in batches {
                    offlock.absorb(
                        &title,
                        &vec![(heap.clone(), indices, Rc::from(name), draws, work)],
                    );
                }
            }
            assert_eq!(
                offlock.found_sorted_by_work(),
                legacy.found_sorted_by_work()
            );
            assert_eq!(offlock.found().0, vec![0, 3, 5, 9, 11, 13, 15]);
            assert_eq!(
                prepared.names,
                title.host.resources_named([&list].into_iter())
            );
        }
    }
}

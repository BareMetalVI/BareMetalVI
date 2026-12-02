//! Read recorded bake inputs before the submission enters HoldSync.
use super::{MetalList, segments};
use crate::descriptor::View;
use crate::native::descriptors::{Decoded, Res, decode};
use crate::native::glue::{MetalTitle, with_title};
use crate::native::list::{Cmd, NativeList};
use crate::native::memory::PoolTable;
use crate::native::textures::{bake::*, helpers};
use crate::object::This;
use baremetal_metal::metal::Metal;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

struct Snapshot {
    memory: Arc<PoolTable>,
    memory_epoch: u64,
    resource_epoch: u64,
    buffers: Arc<HashMap<usize, Res<()>>>,
}

struct Input<'a> {
    snap: &'a Snapshot,
    tables: RefCell<HashSet<HeapRead>>,
    block: RefCell<Vec<u8>>,
    observations: RefCell<Observations>,
}

#[derive(Default)]
struct Observations {
    ranges: Vec<Observed>,
    bytes: Vec<u8>,
}

struct Observed {
    address: u64,
    len: usize,
    offset: Option<usize>,
    descriptor_stride: Option<usize>,
}

impl Observations {
    fn record(
        &mut self,
        address: u64,
        bytes: &[u8],
        readable: bool,
        descriptor_stride: Option<usize>,
    ) {
        let offset = readable.then(|| {
            let offset = self.bytes.len();
            self.bytes.extend_from_slice(bytes);
            offset
        });
        self.ranges.push(Observed {
            address,
            len: bytes.len(),
            offset,
            descriptor_stride,
        });
    }

    fn unchanged(
        &self,
        memory: &PoolTable,
        generation: u64,
        buffer_generation: u64,
        scratch: &mut Vec<u8>,
        check: bool,
    ) -> bool {
        let mut unchanged = true;
        for range in &self.ranges {
            scratch.resize(range.len, 0);
            let readable = read_title_bytes(memory, range.address, scratch);
            let captured = range
                .offset
                .map(|offset| &self.bytes[offset..offset + range.len]);
            let current = readable.then_some(scratch.as_slice());
            let first_change = match (captured, current) {
                (Some(old), Some(now)) => {
                    old.iter()
                        .zip(now)
                        .enumerate()
                        .position(|(offset, (a, b))| {
                            range
                                .descriptor_stride
                                .is_none_or(|stride| offset % stride < 12)
                                && a != b
                        })
                }
                (None, None) => None,
                _ => Some(0),
            };
            if let Some(offset) = first_change {
                if !check {
                    return false;
                }
                unchanged = false;
                let word = |bytes: Option<&[u8]>, start: usize| {
                    Some(u32::from_le_bytes(
                        bytes?.get(start..start + 4)?.try_into().ok()?,
                    ))
                };
                let descriptor_generation = |bytes| {
                    let stride = range.descriptor_stride?;
                    word(bytes, offset / stride * stride + 8)
                };
                tracing::info!(
                    source = if range.descriptor_stride.is_some() { "descriptor" } else { "buffer" },
                    address = range.address, byte_offset = offset, source_len = range.len,
                    old_word = ?word(captured, offset & !3), new_word = ?word(current, offset & !3),
                    old_descriptor_generation = ?descriptor_generation(captured),
                    new_descriptor_generation = ?descriptor_generation(current),
                    memory_generation = generation, buffer_generation,
                    frame = crate::frame::current(), "off-lock bake source changed"
                );
            }
        }
        unchanged
    }
}

impl ReadViews for Input<'_> {
    fn record(&self, table: HeapRead, index: usize) -> [u8; 12] {
        self.tables.borrow_mut().insert(table);
        let mut record = [0; 12];
        if index < table.count {
            let address = table.start + index as u64 * 32;
            let readable = read_title_bytes(&self.snap.memory, address, &mut record);
            self.observations
                .borrow_mut()
                .record(address, &record, readable, Some(32));
        }
        record
    }

    fn records(&self, table: HeapRead, start: usize, end: usize, out: &mut Vec<[u8; 12]>) {
        if start >= end {
            return;
        }
        self.tables.borrow_mut().insert(table);
        let mut block = self.block.borrow_mut();
        block.resize((end - start) * 32, 0);
        let address = table.start + start as u64 * 32;
        if read_title_bytes(&self.snap.memory, address, &mut block) {
            self.observations
                .borrow_mut()
                .record(address, &block, true, Some(32));
            out.extend(
                block
                    .chunks_exact(32)
                    .map(|slot| <[u8; 12]>::try_from(&slot[..12]).unwrap()),
            );
        } else {
            out.extend((start..end).map(|index| self.record(table, index)));
        }
    }

    fn bytes(&self, memory: &PoolTable, address: u64, out: &mut [u8]) -> bool {
        let readable = read_title_bytes(memory, address, out);
        self.observations
            .borrow_mut()
            .record(address, out, readable, None);
        readable
    }

    fn buffer(&self, view: &View) -> Option<(u64, u32)> {
        match decode(view, &self.snap.buffers)? {
            Decoded::Buffer { addr, size } if addr != 0 && size != 0 => Some((addr, size)),
            _ => None,
        }
    }
}

type Shape = (u64, Vec<usize>, usize);
fn shape(list: &MetalList) -> Shape {
    (
        list.packet_epoch,
        segments(list)
            .map(|(segment, _)| segment.cmds.len())
            .collect(),
        list.fast.bake_draw_count(),
    )
}

struct Piece {
    shape: Shape,
    sources: DrawSources,
    dispatches: DrawSources,
    observations: Observations,
    tables: HashSet<HeapRead>,
}

pub(in crate::native) struct PreparedBake {
    snapshot: Snapshot,
    pieces: Vec<Piece>,
    started: std::time::Instant,
}

#[cfg(test)]
pub(in crate::native) fn test_scan(
    title: &mut MetalTitle,
    segment: &NativeList<Metal>,
    count: usize,
) -> (Vec<usize>, Vec<(u64, usize)>) {
    let memory = title.host.memory();
    let memory_epoch = memory.generation();
    let (resource_epoch, buffers) = title.host.bake_buffer_snapshot();
    let snap = Snapshot {
        memory,
        memory_epoch,
        resource_epoch,
        buffers,
    };
    let reads = Input {
        snap: &snap,
        tables: RefCell::default(),
        block: RefCell::default(),
        observations: RefCell::default(),
    };
    let first_read = TEST_READS.with(std::cell::Cell::get);
    let began = std::time::Instant::now();
    let mut actual = Default::default();
    for _ in 0..count {
        let mut scan = ReadScan::new(snap.memory.clone());
        visit_segment(
            segment,
            &mut scan,
            &mut ReadScan::new(snap.memory.clone()),
            &reads,
        );
        *reads.observations.borrow_mut() = Observations::default();
        actual = std::hint::black_box(scan.found());
    }
    let prepared = began.elapsed();
    assert!(TEST_READS.with(std::cell::Cell::get) > first_read);
    let _lock = crate::native::glue::lock_for_test();
    let began = std::time::Instant::now();
    let mut expected = Default::default();
    for _ in 0..count {
        let mut scan = HeapDrawScan::new(snap.memory.clone());
        scan.visit_native_list(title, segment);
        expected = std::hint::black_box(scan.found());
    }
    let ordered = began.elapsed();
    drop(_lock);
    assert_eq!(actual, expected);

    let mut scan = ReadScan::new(snap.memory.clone());
    visit_segment(
        segment,
        &mut scan,
        &mut ReadScan::new(snap.memory.clone()),
        &reads,
    );
    let observations = reads.observations.into_inner();
    let tables = reads.tables.into_inner();
    let pieces = vec![Piece {
        shape: (0, vec![], 0),
        sources: scan.by_heap,
        tables,
        dispatches: Default::default(),
        observations,
    }];
    let _lock = crate::native::glue::lock_for_test();
    let initial = TEST_READS.with(std::cell::Cell::get);
    let began = std::time::Instant::now();
    assert!(pieces[0].observations.unchanged(
        &snap.memory,
        snap.memory_epoch,
        snap.resource_epoch,
        &mut Vec::new(),
        false,
    ));
    let mut scan = combine(title, snap.memory, pieces).expect("validated heap");
    title.host.begin_mirror_scope();
    scan.reads.since = Some(began);
    title.finish_heap_draw_scan(scan);
    let apply = began.elapsed();
    let validation_reads = TEST_READS.with(std::cell::Cell::get) - initial;
    assert!(validation_reads > 0);
    eprintln!(
        "bake fixture: {count} one-draw scans, ordered {ordered:?}, prepared {prepared:?}, one validated locked apply {apply:?}, {validation_reads} validation reads"
    );
    actual
}

fn capture(list: &MetalList, snap: &Snapshot) -> Piece {
    let mut scan = ReadScan::new(snap.memory.clone());
    let mut dispatches = ReadScan::new(snap.memory.clone());
    let reads = Input {
        snap,
        tables: RefCell::default(),
        block: RefCell::default(),
        observations: RefCell::default(),
    };
    for (segment, _) in segments(list) {
        visit_segment(segment, &mut scan, &mut dispatches, &reads);
    }
    list.fast
        .visit_bake_draws(&mut scan, &mut dispatches, &reads);
    Piece {
        shape: shape(list),
        sources: scan.by_heap,
        dispatches: dispatches.by_heap,
        observations: reads.observations.into_inner(),
        tables: reads.tables.into_inner(),
    }
}

fn visit_segment(
    segment: &NativeList<Metal>,
    draws: &mut ReadScan,
    dispatches: &mut ReadScan,
    reads: &Input<'_>,
) {
    for command in &segment.cmds {
        let (scan, binding, root, heap) = match command {
            Cmd::Draw {
                binding: Some(binding),
                root,
                heaps: (Some(heap), _),
                ..
            } if segment.may_bake => (&mut *draws, &**binding, root, heap),
            Cmd::Dispatch {
                pso,
                root,
                heaps: (Some(heap), _),
                ..
            } => {
                let Some(binding) = &pso.binding else {
                    continue;
                };
                (&mut *dispatches, binding, root, heap)
            }
            _ => continue,
        };
        scan.visit(
            reads,
            binding,
            HeapRead::new(heap.as_ref()),
            root.iter()
                .enumerate()
                .filter_map(|(i, root)| Some((i, ReadRoot::of(root.as_ref()?)?))),
            |_, _| {},
            false,
        );
    }
}

fn snapshot(title: &MetalTitle) -> Snapshot {
    let memory = title.host.memory();
    let memory_epoch = memory.generation();
    let (resource_epoch, buffers) = title.host.bake_buffer_snapshot();
    Snapshot {
        memory,
        memory_epoch,
        resource_epoch,
        buffers,
    }
}

#[cfg(test)]
pub(in crate::native) fn test_write_between_bake_capture_and_apply(
    title: &mut MetalTitle,
    segment: NativeList<Metal>,
    write: impl FnOnce(),
) -> Vec<usize> {
    let list = crate::list::new_for_native_test();
    crate::list::native(list).lock().unwrap().list = segment;
    let make_packet = |title: &MetalTitle| {
        let snapshot = snapshot(title);
        let piece = capture(&crate::list::native(list).lock().unwrap(), &snapshot);
        PreparedBake {
            snapshot,
            pieces: vec![piece],
            started: std::time::Instant::now(),
        }
    };
    let good = make_packet(title);
    let stale = make_packet(title);
    let check = make_packet(title);
    {
        let _lock = crate::native::glue::lock_for_test();
        assert!(apply_mode(title, &[list], Some(good), RecordMode::On));
    }
    write();
    let found = {
        let _lock = crate::native::glue::lock_for_test();
        assert!(!apply_mode(title, &[list], Some(stale), RecordMode::On));
        assert!(apply_mode(title, &[list], Some(check), RecordMode::Check));
        let mut ordered = HeapDrawScan::new(title.host.memory());
        super::super::list_local::scan_heap_draw_sources(title, &[list], &mut ordered);
        let found = ordered.found().0;
        title.finish_heap_draw_scan(ordered);
        found
    };
    crate::list::free_for_native_test(list);
    found
}

pub(in crate::native) fn prepare(lists: &[This]) -> Option<PreparedBake> {
    if !prepare_enabled() {
        return None;
    }
    let snapshot = with_title(|title| title.held.is_empty().then(|| snapshot(title)))??;
    let started = std::time::Instant::now();
    let lists: Vec<_> = lists
        .iter()
        .filter(|list| !list.is_null())
        .map(|&list| list as usize)
        .collect();
    let pieces: Vec<OnceLock<Piece>> = (0..lists.len()).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let work = || loop {
        let index = next.fetch_add(1, Relaxed);
        let Some(&raw) = lists.get(index) else { break };
        let list = crate::list::native(raw as This)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = pieces[index].set(capture(&list, &snapshot));
    };
    if lists.len() < 2 || !helpers::run(&work) {
        work();
    }
    Some(PreparedBake {
        snapshot,
        pieces: pieces
            .into_iter()
            .map(|piece| piece.into_inner().unwrap())
            .collect(),
        started,
    })
}

fn normalize(sources: &mut DrawSources) {
    for (indices, _, _) in sources.values_mut() {
        indices.sort_unstable();
        indices.dedup();
    }
}

pub(in crate::native) fn apply(
    title: &mut MetalTitle,
    lists: &[This],
    packet: Option<PreparedBake>,
) -> bool {
    apply_mode(title, lists, packet, record_mode())
}

fn apply_mode(
    title: &mut MetalTitle,
    lists: &[This],
    packet: Option<PreparedBake>,
    mode: RecordMode,
) -> bool {
    let Some(packet) = packet else { return false };
    let _lock = lock_timer();
    if !title.held.is_empty()
        || title.host.bake_buffer_epoch() != Some(packet.snapshot.resource_epoch)
        || packet.snapshot.memory.generation() != packet.snapshot.memory_epoch
        || lists
            .iter()
            .filter(|list| !list.is_null())
            .zip(&packet.pieces)
            .any(|(&raw, piece)| {
                let list = crate::list::native(raw)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                shape(&list) != piece.shape
            })
    {
        return false;
    }
    let check = mode == RecordMode::Check;
    let mut scratch = Vec::new();
    let mut unchanged = true;
    for piece in &packet.pieces {
        if !piece.observations.unchanged(
            &packet.snapshot.memory,
            packet.snapshot.memory_epoch,
            packet.snapshot.resource_epoch,
            &mut scratch,
            check,
        ) {
            if !check {
                // The caller runs the ordered scan while it still owns TITLE.
                return false;
            }
            unchanged = false;
        }
    }
    // Pool mappings can change outside TITLE. Do not publish a packet if they changed
    // while validation was reading its ranges.
    if packet.snapshot.memory.generation() != packet.snapshot.memory_epoch {
        return false;
    }
    let Some(mut scan) = combine(title, packet.snapshot.memory, packet.pieces) else {
        return false;
    };
    if check {
        let mut expected = HeapDrawScan::new(title.host.memory());
        super::super::list_local::scan_heap_draw_sources(title, lists, &mut expected);
        normalize(&mut expected.reads.by_heap);
        normalize(&mut expected.dispatches.by_heap);
        let generation = packet.snapshot.memory_epoch;
        let (draws, draw_diffs) = report_differences(
            title,
            &scan.reads.by_heap,
            &expected.reads.by_heap,
            generation,
            packet.snapshot.resource_epoch,
            "draw",
            unchanged,
        );
        let (dispatches, dispatch_diffs) = report_differences(
            title,
            &scan.dispatches.by_heap,
            &expected.dispatches.by_heap,
            generation,
            packet.snapshot.resource_epoch,
            "dispatch",
            unchanged,
        );
        let snapshot_diffs = draw_diffs + dispatch_diffs;
        static COMPARED: AtomicU64 = AtomicU64::new(0);
        static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
        static STALE: AtomicU64 = AtomicU64::new(0);
        static SNAPSHOT_DIFFS: AtomicU64 = AtomicU64::new(0);
        let previous = COMPARED.fetch_add(draws + dispatches, Relaxed);
        let total = previous + draws + dispatches;
        let accepted_diffs = if unchanged { snapshot_diffs } else { 0 };
        let differences = DIFFERENCES.fetch_add(accepted_diffs, Relaxed) + accepted_diffs;
        let snapshot_differences =
            SNAPSHOT_DIFFS.fetch_add(snapshot_diffs, Relaxed) + snapshot_diffs;
        let stale_packets = STALE.fetch_add(u64::from(!unchanged), Relaxed) + u64::from(!unchanged);
        if (previous == 0 && total != 0)
            || previous / 1024 != total / 1024
            || snapshot_diffs != 0
            || !unchanged
        {
            tracing::info!(
                compared = total,
                differences,
                stale_packets,
                snapshot_diffs,
                snapshot_differences,
                "off-lock bake check"
            );
        }
        title.finish_heap_draw_scan(expected);
        return true;
    }
    if !scan.reads.by_heap.is_empty() || !scan.dispatches.by_heap.is_empty() {
        title.host.begin_mirror_scope();
        scan.reads.since = Some(packet.started);
    }
    title.finish_heap_draw_scan(scan);
    true
}

fn report_differences(
    title: &MetalTitle,
    captured: &DrawSources,
    ordered: &DrawSources,
    memory_generation: u64,
    buffer_generation: u64,
    work: &str,
    unchanged: bool,
) -> (u64, u64) {
    let mut compared = 0;
    let mut differences = 0;
    for heap in captured
        .keys()
        .chain(ordered.keys().filter(|heap| !captured.contains_key(heap)))
    {
        compared += 1;
        let old = captured.get(heap);
        let new = ordered.get(heap);
        let old_indices = old.map_or(&[][..], |e| e.0.as_slice());
        let new_indices = new.map_or(&[][..], |e| e.0.as_slice());
        if old_indices == new_indices && old.map(|e| e.2) == new.map(|e| e.2) {
            continue;
        }
        differences += 1;
        let native = title
            .host
            .heap_at(heap.start)
            .filter(|(h, at)| *at == 0 && heap.matches(h.as_ref()));
        for (side, indices, other) in [
            ("captured", old_indices, new_indices),
            ("ordered", new_indices, old_indices),
        ] {
            for &index in indices.iter().filter(|i| other.binary_search(i).is_err()) {
                let texture_id = native
                    .as_ref()
                    .and_then(|(h, _)| title.host.entry_texture(h, index).map(|(key, _)| key));
                let descriptor_generation = native.as_ref().map(|(h, _)| {
                    u32::from_le_bytes(title.host.entry_record(h, index)[8..12].try_into().unwrap())
                });
                tracing::info!(
                    work,
                    side,
                    descriptor_generation,
                    texture_id,
                    heap = heap.start,
                    index,
                    byte_offset = index * 32,
                    memory_generation,
                    buffer_generation,
                    unchanged,
                    frame = crate::frame::current(),
                    "off-lock bake candidate differs"
                );
            }
        }
        if old.map(|e| e.2) != new.map(|e| e.2) {
            tracing::info!(work, heap = heap.start, captured_commands = ?old.map(|e| e.2), ordered_commands = ?new.map(|e| e.2),
                memory_generation, buffer_generation, unchanged, frame = crate::frame::current(),
                "off-lock bake command count differs");
        }
    }
    (compared, differences)
}

fn combine(
    title: &MetalTitle,
    memory: Arc<PoolTable>,
    pieces: Vec<Piece>,
) -> Option<HeapDrawScan<Metal>> {
    let mut scan = HeapDrawScan::new(memory);
    for piece in pieces {
        for key in piece
            .tables
            .into_iter()
            .chain(piece.sources.keys().copied())
            .chain(piece.dispatches.keys().copied())
        {
            let (heap, index) = title.host.heap_at(key.start)?;
            if index != 0 || !key.matches(heap.as_ref()) {
                return None;
            }
            scan.heaps.entry(key).or_insert(heap);
        }
        for (part, sources) in [
            (&mut scan.reads, piece.sources),
            (&mut scan.dispatches, piece.dispatches),
        ] {
            for (heap, (indices, name, draws)) in sources {
                let entry = part
                    .by_heap
                    .entry(heap)
                    .or_insert_with(|| (Vec::new(), name, 0));
                entry.0.extend(indices);
                entry.2 += draws;
            }
        }
    }
    normalize(&mut scan.reads.by_heap);
    normalize(&mut scan.dispatches.by_heap);
    Some(scan)
}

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
}

impl ReadViews for Input<'_> {
    fn record(&self, table: HeapRead, index: usize) -> [u8; 12] {
        self.tables.borrow_mut().insert(table);
        let mut record = [0; 12];
        if index < table.count {
            let _ = read_title_bytes(
                &self.snap.memory,
                table.start + index as u64 * 32,
                &mut record,
            );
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
        if read_title_bytes(
            &self.snap.memory,
            table.start + start as u64 * 32,
            &mut block,
        ) {
            out.extend(
                block
                    .chunks_exact(32)
                    .map(|slot| <[u8; 12]>::try_from(&slot[..12]).unwrap()),
            );
        } else {
            out.extend((start..end).map(|index| self.record(table, index)));
        }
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
    };
    let first_read = TEST_READS.with(std::cell::Cell::get);
    let began = std::time::Instant::now();
    let mut actual = Default::default();
    for _ in 0..count {
        let mut scan = ReadScan::new(snap.memory.clone());
        visit_segment(segment, &mut scan, &reads);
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
    visit_segment(segment, &mut scan, &reads);
    let tables = reads.tables.into_inner();
    let pieces = vec![Piece {
        shape: (0, vec![], 0),
        sources: scan.by_heap,
        tables,
    }];
    let _lock = crate::native::glue::lock_for_test();
    let initial = TEST_READS.with(std::cell::Cell::get);
    let began = std::time::Instant::now();
    let mut scan = combine(title, snap.memory, pieces).expect("validated heap");
    title.host.begin_mirror_scope();
    scan.reads.since = Some(began);
    title.finish_heap_draw_scan(scan);
    let apply = began.elapsed();
    assert_eq!(TEST_READS.with(std::cell::Cell::get) - initial, 0);
    eprintln!(
        "bake fixture: {count} one-draw scans, ordered {ordered:?}, prepared {prepared:?}, one locked apply {apply:?}, zero locked read_title_bytes calls"
    );
    actual
}

fn capture(list: &MetalList, snap: &Snapshot) -> Piece {
    let mut scan = ReadScan::new(snap.memory.clone());
    let reads = Input {
        snap,
        tables: RefCell::default(),
        block: RefCell::default(),
    };
    for (segment, _) in segments(list) {
        visit_segment(segment, &mut scan, &reads);
    }
    list.fast.visit_bake_draws(&mut scan, &reads);
    Piece {
        shape: shape(list),
        sources: scan.by_heap,
        tables: reads.tables.into_inner(),
    }
}

fn visit_segment(segment: &NativeList<Metal>, scan: &mut ReadScan, reads: &Input<'_>) {
    if !segment.may_bake {
        return;
    }
    for command in &segment.cmds {
        if let Cmd::Draw {
            binding: Some(binding),
            root,
            heaps: (Some(heap), _),
            ..
        } = command
        {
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
}

pub(in crate::native) fn prepare(lists: &[This]) -> Option<PreparedBake> {
    if !prepare_enabled() {
        return None;
    }
    let snapshot = with_title(|title| {
        if !title.held.is_empty() {
            return None;
        }
        let memory = title.host.memory();
        let memory_epoch = memory.generation();
        let (resource_epoch, buffers) = title.host.bake_buffer_snapshot();
        Some(Snapshot {
            memory,
            memory_epoch,
            resource_epoch,
            buffers,
        })
    })??;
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
    let Some(mut scan) = combine(title, packet.snapshot.memory, packet.pieces) else {
        return false;
    };
    if record_mode() == RecordMode::Check {
        let mut expected = HeapDrawScan::new(title.host.memory());
        super::super::list_local::scan_heap_draw_sources(title, lists, &mut expected);
        normalize(&mut expected.reads.by_heap);
        let differences = scan
            .reads
            .by_heap
            .iter()
            .filter(|(key, v)| {
                expected
                    .reads
                    .by_heap
                    .get(key)
                    .is_none_or(|other| v.0 != other.0 || v.2 != other.2)
            })
            .count()
            + expected
                .reads
                .by_heap
                .keys()
                .filter(|key| !scan.reads.by_heap.contains_key(key))
                .count();
        static COMPARED: AtomicU64 = AtomicU64::new(0);
        static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
        let previous = COMPARED.fetch_add(scan.reads.by_heap.len() as u64, Relaxed);
        let total = previous + scan.reads.by_heap.len() as u64;
        let differences = DIFFERENCES.fetch_add(differences as u64, Relaxed) + differences as u64;
        if (previous == 0 && total != 0) || previous / 1024 != total / 1024 || differences != 0 {
            tracing::info!(compared = total, differences, "off-lock bake check");
        }
        title.finish_heap_draw_scan(expected);
        return true;
    }
    if !scan.reads.by_heap.is_empty() {
        title.host.begin_mirror_scope();
        scan.reads.since = Some(packet.started);
    }
    title.finish_heap_draw_scan(scan);
    true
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
        {
            let (heap, index) = title.host.heap_at(key.start)?;
            if index != 0 || !key.matches(heap.as_ref()) {
                return None;
            }
            scan.heaps.entry(key).or_insert(heap);
        }
        for (heap, (indices, name, draws)) in piece.sources {
            let entry = scan
                .reads
                .by_heap
                .entry(heap)
                .or_insert_with(|| (Vec::new(), name, 0));
            entry.0.extend(indices);
            entry.2 += draws;
        }
    }
    normalize(&mut scan.reads.by_heap);
    Some(scan)
}

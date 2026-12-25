//! `BAREMETAL_METAL_RT` through the host: the title's descriptions, recorded and executed, and the
//! root argument of a shader that traces what they built.

use super::super::memory::{PoolInfo, PoolObserver};
use super::super::rt;
use super::*;
use baremetal_backend::backend::ComputeBackend;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::UserData;

const BOTTOM: u64 = 0xB000;
const TOP: u64 = 0xA000;

/// 80 bytes a build: destination, inputs (level, flags, count, layout, descriptions), the rest 0.
fn build(dest: u64, bottom: u32, descs: &[u32], count: u32) -> [u32; 20] {
    let mut d = [0u32; 20];
    let at = descs.as_ptr() as u64;
    (d[0], d[2], d[4]) = (dest as u32, bottom, count);
    (d[6], d[7]) = (at as u32, (at >> 32) as u32);
    d
}

#[test]
fn a_recorded_build_is_what_a_later_dispatch_is_given() {
    let metal = Metal::new()
        .ok()
        .map(|m| m.with_residency_sets(true))
        .filter(|m| m.structure_header(None).is_some());
    let Some(metal) = metal else {
        return baremetal_metal::msc::skip_or_fail("no GPU builds structures here");
    };
    // A pool at its own address, as the title's are, with a triangle 256 bytes in.
    #[repr(C, align(16384))]
    struct Pages([[f32; 4]; 1024]);
    let mut pages = Box::new(Pages([[0.0; 4]; 1024]));
    pages.0[16] = [-1.0, -1.0, 0.0, 1.0];
    (pages.0[17], pages.0[18]) = ([-1.0, 0.0, 0.0, 1.0], [0.0; 4]);
    let base = std::ptr::from_mut(&mut pages.0) as usize;
    let pool = PoolInfo {
        id: 1,
        base,
        len: 16384,
        memory_entry: None,
    };
    let h = NativeHost::new(metal);
    h.memory().pool_created(&pool);
    h.memory().mapped(base, 16384, &pool, 0);
    let vb = base as u64 + 256;
    let mut geometry = [0u32; 14];
    // No indices, three FLOAT3 vertices of 12 bytes.
    (geometry[5], geometry[7], geometry[12]) = (6, 3, 12);
    (geometry[10], geometry[11]) = (vb as u32, (vb >> 32) as u32);
    let mut instance = [0u32; 16];
    (instance[0], instance[5], instance[10]) =
        (1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits());
    (instance[12], instance[14]) = (0xFF00_0000, BOTTOM as u32);
    let descs = [build(BOTTOM, 1, &geometry, 1), build(TOP, 0, &instance, 1)];
    let mut list = NativeList::default();
    list.cmds.push(Cmd::Structures(Rc::new(rt::builds(
        2,
        descs.as_ptr() as u64,
        80,
    ))));
    let (queue, fence) = (
        h.backend.create_queue().unwrap(),
        h.backend.create_fence(0).unwrap(),
    );
    h.execute(&queue, &[&list], &[], &[(&fence, 1)]).unwrap();
    assert!(h.backend.wait(&fence, 1, 10_000));

    // The structure views of a heap: entry 2 of the top level, entry 3 of nothing built.
    let records = [0u32; 8 * 4];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    for (entry, location) in [(2, TOP), (3, 0xDEAD_0000)] {
        let mut srv = [0u32; 10];
        (srv[1], srv[4]) = (11, location as u32);
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, start + 32 * entry);
    }
    let header = |entry: u32| {
        // Root parameter 1 is a table that starts at entry 1.
        let root = vec![None, Some(Root::Table(heap.clone(), 1))];
        // `t250 space1`: k = 2.
        let names = UserData {
            index: 0,
            slot: 1,
            root: baremetal_shader::RootType::Other(0x4c41_0107),
            dword: (entry - 1) * 8,
        };
        let b = Binding {
            dwords: 4,
            user_data: vec![names],
            views: vec![(250, super::super::list::View::Srv)],
            ..Binding::default()
        };
        let mut p = Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: (0, 0),
            vertex: (0, 0),
            index: None,
            blit: (0, 0),
            indirect: None,
            count: None,
            heap: None,
            heap_all_stages: 0,
            heap_all_writes: false,
            heap_ranges: (0, 0),
            heap_ranges_complete: true,
            untracked_resources: false,
            root_cbv_reads: (0, 0),
        };
        h.translated_args(
            &root,
            &b,
            Some(&heap),
            [1; 3],
            None,
            &mut p,
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(p.root.0[..16], [0; 16], "the naming dword reads 0");
        u64::from_le_bytes(p.root.0[16..24].try_into().unwrap())
    };
    let empty = h.backend.structure_header(None).unwrap();
    assert_eq!(header(2), h.backend.structure_header(Some(TOP)).unwrap());
    assert_ne!(header(2), empty);
    assert_eq!(header(3), empty);
}

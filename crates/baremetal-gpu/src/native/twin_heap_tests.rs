//! Depth twins ([`super::super::twin`]) read through views that shaders take from the resource
//! heap themselves, which no table names: hand-assembled GFX10 (our own programs, no title data)
//! translated to DXIL and drawn or dispatched on Metal. A 4x4 `D32_FLOAT` texture gets a twin
//! from an unordered view of its depth plane; its twin plane then holds a marker, 0.25, as compute
//! would have left it. The depth texture is cleared to 0.5 and a shader reads the `R32_FLOAT`
//! view of it at heap entry 1, which shows the twin plane. On the console that view is the depth
//! texture: the read gives 0.5. Before the heap's own uses were planned, the host copied nothing
//! for them and the read gave the stale 0.25.

use super::addr_tests::{CANARY, Fixture, VA_A, halves, title};
use crate::native::list::{LAYOUT_READS, LAYOUT_WRITES, NativeList};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use baremetal_backend::resources::*;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use baremetal_shader::native::HwStage;

const W: usize = 4;

/// The title objects and heap of one test: entry 0 the `R32_FLOAT` unordered view that makes the
/// twin, entry 1 the `R32_FLOAT` shader view of the depth texture, entries 2 and 3 left for the
/// test. A table from entry 2 spans neither view, so only the heap's own uses can move the twin.
struct Depth {
    object: crate::object::This,
    depth: std::rc::Rc<<Metal as ResourceBackend>::Texture>,
    heap: std::rc::Rc<crate::native::list::NativeHeap<Metal>>,
    records: Vec<u32>,
}

impl Depth {
    fn new(t: &Title<Metal>) -> Depth {
        Depth::made_in(t, None)
    }

    /// [`Depth::new`], with the depth texture made in a layout that allows `created` (as the
    /// title's creation call gives it) before its twin is made.
    fn made_in(t: &Title<Metal>, created: Option<u8>) -> Depth {
        let records = vec![0u32; 8 * 4];
        let start = records.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
        // DXGI 40 (D32_FLOAT); flags 2 | 4: a depth target that compute also writes.
        let object = crate::resource::test_texture_at(VA_A + 0x8_0000, (W as u64, W as u32), 1, 40, baremetal_formats::texture::Swizzle::LINEAR.0, 2 | 4);
        let desc = crate::resource::texture_info(object).unwrap().desc().unwrap();
        assert_eq!(desc.format, Format::D32Float);
        let depth = t.host.texture(&desc).unwrap();
        t.host.register_texture(object as usize, &depth);
        if let Some(access) = created {
            t.host.note_created_layout(object as usize, access);
        }
        crate::descriptor::create_uav(std::ptr::null_mut(), object, std::ptr::null_mut(), &[41u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], start);
        assert!(t.host.mirror(start).unwrap());
        // DXGI 41 (R32_FLOAT), TEXTURE2D, default mapping, level 0, one level.
        crate::descriptor::create_srv(std::ptr::null_mut(), object, &[41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], start + 32);
        assert!(t.host.mirror(start + 32).unwrap());
        let plane = t.host.twin_of(&depth).expect("the unordered view made a twin");
        let marker: Vec<u8> = (0..W * W).flat_map(|_| 0.25f32.to_le_bytes()).collect();
        t.host.backend.upload_texture(&plane, 0, 0, &marker, W * 4, 0);
        Depth { object, depth, heap, records }
    }

    fn start(&self) -> u64 {
        self.records.as_ptr() as u64
    }
}

impl Drop for Depth {
    fn drop(&mut self) {
        crate::native::glue::resource_released(self.object);
    }
}

fn translate(stage: HwStage, words: &[u32]) -> HostShader {
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(stage, &bytes, &meta).unwrap();
    shaders::translate(&c).unwrap()
}

/// A vertex shader whose vertices 0-2 are the corners of a triangle covering the target.
const COVER: &[u32] = &[
    0x7E14_02F3, // v_mov_b32 v10, -1.0
    0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
    0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
    0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
    0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
    0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0xBF81_0000, // s_endpgm
];

/// A pixel shader that loads the image descriptor at heap entry 1 (byte 0x20 from the heap base in
/// s2, a fixed index) and writes its texel (0, 0).
const PS_FIXED: &[u32] = &[
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0101, 0xFA00_0020, // s_load_dwordx8 s[4:11], s[2:3], 0x20
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0001_0000, // image_load v[0:3], v[0:1], s[4:11] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF800_180F, 0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
    0xBF81_0000, // s_endpgm
];

/// A draw into the depth texture (here its clear) and then a pixel shader that reads the twin's
/// plane at a fixed heap index: the read sees the depth, as the console's view of the depth
/// texture does.
#[test]
fn a_fixed_heap_index_read_of_a_twin_follows_the_depth_texture() {
    let (vs, ps) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, PS_FIXED));
    assert!(ps.heap);
    let Some(mut t) = title() else { return };
    let _f = Fixture::new(&t);
    let d = Depth::new(&t);
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "twin by heap index") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    let copies = t.host.twin_heap_copies();
    let mut list = NativeList::default();
    list.clear_depth(&d.depth, 0.5);
    list.set_render_targets(std::slice::from_ref(&color), None);
    list.clear_render_target(&color, [0.0; 4]);
    list.set_heaps(Some(&d.heap), None);
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let mut p = [0u8; 8 * 8 * 4];
    t.host.backend.read_texture(&color, 0, 0, &mut p, 8 * 4, 0);
    let red: Vec<u8> = p.chunks(4).map(|c| c[0]).collect();
    // 0.5 is 128 in the target (64 was the stale twin's 0.25).
    assert!(red.iter().all(|&r| r == 128), "{red:?}");
    assert_eq!(t.host.twin_heap_copies() - copies, 1, "one copy, depth to twin, for the heap's own use");
    drop(d);
}

/// A twin starts in the layout its depth texture was made in, when no barrier has moved it since:
/// made in a shader resource layout, the computed-index write is not taken for one of the twin.
#[test]
fn a_twin_starts_in_its_texture_s_creation_layout() {
    let Some((got, copies, back)) = write_through_a_computed_index_from(LAYOUT_READS, true) else { return };
    assert_eq!(got, vec![0.5f32.to_bits(); W * W]);
    assert_eq!(copies, 1, "depth to twin before the dispatch (it may read the plane), none back");
    assert_eq!(back, 0);
}

/// A compute program of the title's shape (a raw UAV in the table at user data 4, the heap's base
/// in s6) that takes the heap index from dword 1 of its UAV, which the title wrote: an index no
/// table or constant gives. It loads that entry's texel (0, 0) and stores its red to dword 0.
const CS_COMPUTED: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0086, 0xFA00_0004, // s_buffer_load_dword s2, s[12:15], 0x4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8F02_8502, // s_lshl_b32 s2, s2, 5
    0xF40C_0400, 0x0400_0000, // s_load_dwordx8 s[16:23], s[0:1], s2
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0004_0200, // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8003_0200, // buffer_store_dword v2, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// The same through a heap index a compute program computes: the twin is brought up to date from
/// the depth texture before the dispatch, and the read gives the cleared depth.
#[test]
fn a_computed_heap_index_read_of_a_twin_follows_the_depth_texture() {
    // A raw UAV (kind 3) in a table (root type 3) at user data 4, slot 0.
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_COMPUTED, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let d = Depth::new(&t);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000); dword 1 names
    // entry 1.
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, d.start() + 64);
    assert!(t.host.mirror(d.start() + 64).unwrap());
    f.put(0x2_0000, &[0, 1]);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "twin by computed index") else { panic!("{:?}", t.shaders) };
    assert!(pso.binding.as_ref().is_some_and(|b| b.heap_access.unbounded), "the index is not one the host can see");
    let copies = t.host.twin_heap_copies();
    let mut l = NativeList::default();
    l.clear_depth(&d.depth, 0.5);
    l.set_heaps(Some(&d.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &d.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    // 0.5, not the stale twin's 0.25.
    assert_eq!(f.get(0x2_0000, 3), [0.5f32.to_bits(), 1, CANARY]);
    assert_eq!(t.host.twin_heap_copies() - copies, 1, "one copy, depth to twin, for the heap's own use");
    drop(d);
}

/// [`CS_COMPUTED`]'s shape, but it stores 0.75 to texel (0, 0) of the entry its UAV's dword 1
/// names: a write through a heap index no table or constant gives.
const CS_WRITE_COMPUTED: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0086, 0xFA00_0004, // s_buffer_load_dword s2, s[12:15], 0x4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8F02_8502, // s_lshl_b32 s2, s2, 5
    0xF40C_0400, 0x0400_0000, // s_load_dwordx8 s[16:23], s[0:1], s2
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0x7E04_02FF, 0x3F40_0000, // v_mov_b32 v2, 0.75
    0x7E06_0302, // v_mov_b32 v3, v2
    0x7E08_0302, // v_mov_b32 v4, v2
    0x7E0A_0302, // v_mov_b32 v5, v2
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF020_1F08, 0x0004_0200, // image_store v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    0xBF81_0000, // s_endpgm
];

/// The compute program of [`CS_WRITE_COMPUTED`], its table at heap entry 2 (a raw UAV whose
/// dword 1 names entry 0, the twin plane's unordered view) and the depth texture cleared to 0.5
/// and then given a layout that allows `layout` by a barrier, with the depth texture copied to
/// pool offset 0x2_1000 after the dispatch: what that copy read, and the twin copies and copies
/// back it took.
fn write_through_a_computed_index(layout: u8) -> Option<(Vec<u32>, u64, u64)> {
    write_through_a_computed_index_from(layout, false)
}

/// [`write_through_a_computed_index`], with the layout given at the texture's creation instead
/// of by a barrier if `at_creation`.
fn write_through_a_computed_index_from(layout: u8, at_creation: bool) -> Option<(Vec<u32>, u64, u64)> {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_WRITE_COMPUTED, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap);
    let mut t = title()?;
    let f = Fixture::new(&t);
    let d = Depth::made_in(&t, at_creation.then_some(layout));
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, d.start() + 64);
    assert!(t.host.mirror(d.start() + 64).unwrap());
    f.put(0x2_0000, &[0u32, 0]);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "twin written by computed index") else { panic!("{:?}", t.shaders) };
    let access = &pso.binding.as_ref().expect("a binding").heap_access;
    assert!(access.unbounded && access.unbounded_texture_writes, "{access:?}");
    let (copies, back) = (t.host.twin_copies(), t.host.twin_heap_write_copies());
    let mut l = NativeList::default();
    l.clear_depth(&d.depth, 0.5);
    // The title's barrier before the dispatch: the depth texture to `UNORDERED_ACCESS`, or to a
    // shader resource layout.
    if !at_creation {
        l.layouts(&[(d.object as usize, layout)], true);
        l.barrier();
    }
    l.set_heaps(Some(&d.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &d.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    // The depth texture to pool offset 0x2_1000, a row of 4 floats at a time.
    l.copy_texture_to_buffer(&d.depth, 0, 0, [0; 3], [W, W, 1], VA_A + 0x1000, W * W * 4, W * 4, W * W * 4);
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x2_1000, W * W);
    let counts = (t.host.twin_copies() - copies, t.host.twin_heap_write_copies() - back);
    drop(d);
    Some((got, counts.0, counts.1))
}

/// A compute program writes the twin's plane through a heap index it computes (entry 0, the
/// plane's unordered view) while the depth texture is in an unordered access layout, and then
/// the depth texture is read (copied to memory). On the console the view is the depth texture,
/// so the read sees the write. The host cannot tell which entry such a write hits, so it takes
/// it for a write of every twin with a plane's unordered view in the heap whose depth texture is
/// in such a layout: the twin becomes the newer side and is copied back before the read. Before,
/// the twin stayed even with the depth texture and the read gave the cleared 0.5.
#[test]
fn a_computed_heap_index_write_of_a_twin_reaches_the_depth_texture() {
    let Some((got, copies, back)) = write_through_a_computed_index(LAYOUT_WRITES) else { return };
    let mut want = vec![0.5f32.to_bits(); W * W];
    want[0] = 0.75f32.to_bits();
    assert_eq!(got, want, "texel (0, 0) as written through the twin, the rest as cleared");
    assert_eq!(copies, 2, "depth to twin before the dispatch, twin to depth before the read");
    assert_eq!(back, 1, "the copy back follows the computed write");
}

/// The same with the depth texture in a shader resource layout: no view of it can be written
/// then, so the computed-index write is not taken for one of this twin, and nothing is copied
/// back. (The program does write the plane here, which a title cannot: the read shows that the
/// host trusted the layout.)
#[test]
fn a_computed_heap_index_write_leaves_a_twin_in_a_read_layout_alone() {
    let Some((got, copies, back)) = write_through_a_computed_index(LAYOUT_READS) else { return };
    assert_eq!(got, vec![0.5f32.to_bits(); W * W]);
    assert_eq!(copies, 1, "depth to twin before the dispatch (it may read the plane), none back");
    assert_eq!(back, 0);
}

/// [`CS_WRITE_COMPUTED`], but what it takes from the entry its UAV's dword 1 names is a buffer
/// descriptor, and it stores 0.75 to that buffer's dword 2: a write through a computed heap index
/// that no twin's plane can take.
const CS_BUFFER_COMPUTED: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xBE80_0306, // s_mov_b32 s0, s6
    0xBE81_0380, // s_mov_b32 s1, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0086, 0xFA00_0004, // s_buffer_load_dword s2, s[12:15], 0x4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8F02_8502, // s_lshl_b32 s2, s2, 5
    0xF408_0400, 0x0400_0000, // s_load_dwordx4 s[16:19], s[0:1], s2
    0x7E04_02FF, 0x3F40_0000, // v_mov_b32 v2, 0.75
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_0008, 0x8004_0200, // buffer_store_dword v2, off, s[16:19], 0 offset:8
    0xBF81_0000, // s_endpgm
];

/// A buffer store through a computed heap index cannot reach a twin's plane (a view's dimension
/// is its handle's), so it leaves the twins as they were: no copy back before the depth read.
#[test]
fn a_computed_heap_index_buffer_write_leaves_the_twins_alone() {
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 1;
    uav[20..23].copy_from_slice(&[4, 4, 0]);
    let c = crate::pipeline::test_compute_container(CS_BUFFER_COMPUTED, &[uav], 7);
    let cs = shaders::translate(&c).unwrap();
    assert!(cs.heap);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let d = Depth::new(&t);
    // Entry 2: a raw buffer UAV of 64 dwords at `VA_A`; dword 1 names entry 2 itself.
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, d.start() + 64);
    assert!(t.host.mirror(d.start() + 64).unwrap());
    f.put(0x2_0000, &[0u32, 2, 0]);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "buffer written by computed index") else { panic!("{:?}", t.shaders) };
    let access = &pso.binding.as_ref().expect("a binding").heap_access;
    assert!(access.unbounded && access.unbounded_writes && !access.unbounded_texture_writes, "{access:?}");
    let (copies, back) = (t.host.twin_copies(), t.host.twin_heap_write_copies());
    let mut l = NativeList::default();
    l.clear_depth(&d.depth, 0.5);
    l.set_heaps(Some(&d.heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &d.heap, 2);
    l.dispatch(1, 1, 1).unwrap();
    l.copy_texture_to_buffer(&d.depth, 0, 0, [0; 3], [W, W, 1], VA_A + 0x1000, W * W * 4, W * 4, W * W * 4);
    super::run(&t.host, &[&l]);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert_eq!(f.get(0x2_0000, 3), [0, 2, 0.75f32.to_bits()], "the store went to the buffer");
    assert_eq!(f.get(0x2_1000, W * W), vec![0.5f32.to_bits(); W * W]);
    assert_eq!(t.host.twin_copies() - copies, 1, "depth to twin before the dispatch (it may read the plane), none back");
    assert_eq!(t.host.twin_heap_write_copies() - back, 0);
    drop(d);
}

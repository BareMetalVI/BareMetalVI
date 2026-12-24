//! Structures built from descriptions in a title buffer, as the title's calls give them, and
//! traced through the header a converted shader gets.

use super::*;
use crate::metal::Fence;
use baremetal_backend::backend::ComputeBackend;

/// Traces six rays along +z from z = -10 and writes for each the hit's distance, instance index,
/// user ID, contribution, geometry and triangle.
const TRACE: &str = r#"
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;
struct Header { instance_acceleration_structure top; const device uint *contributions; };
struct Hit { float distance; uint instance, user, contribution, geometry, primitive; };
kernel void trace(const device Header &h [[buffer(0)]], const device packed_float3 *rays [[buffer(1)]],
                  device Hit *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    intersection_query<triangle_data, instancing> q;
    intersection_params p;
    q.reset(ray(float3(rays[i]), float3(0, 0, 1), 0.0f, 1000.0f), h.top, 0xFF, p);
    while (q.next()) {}
    bool hit = q.get_committed_intersection_type() == intersection_type::triangle;
    Hit r = { -1.0f, 0, 0, 0, 0, 0 };
    if (hit) {
        uint instance = q.get_committed_instance_id();
        r = { q.get_committed_distance(), instance, q.get_committed_user_instance_id(), h.contributions[instance],
              q.get_committed_geometry_id(), q.get_committed_primitive_id() };
    }
    out[i] = r;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    distance: f32,
    instance: u32,
    user: u32,
    contribution: u32,
    geometry: u32,
    primitive: u32,
}
const MISS: Hit = Hit {
    distance: -1.0,
    instance: 0,
    user: 0,
    contribution: 0,
    geometry: 0,
    primitive: 0,
};

struct Bench {
    metal: Metal,
    queue: Queue,
    fence: Fence,
    serial: Cell<u64>,
    /// Stands for title memory; title addresses are its own.
    memory: Rc<Buffer>,
    trace: State,
}

impl Bench {
    fn new() -> Option<Bench> {
        let metal = Metal::new().ok()?.with_residency_sets(true);
        if !metal.dev.supportsRaytracing() || !metal.pool_sets {
            return None;
        }
        let library = metal
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(TRACE), None)
            .expect("the test's kernel");
        let function = library
            .newFunctionWithName(&NSString::from_str("trace"))
            .unwrap();
        let trace = metal
            .dev
            .newComputePipelineStateWithFunction_error(&function)
            .unwrap();
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let memory = Rc::new(metal.host_buffer(1 << 20).unwrap().0);
        Some(Bench {
            metal,
            queue,
            fence,
            serial: Cell::new(0),
            memory,
            trace,
        })
    }

    /// Writes title memory `at` bytes in; the address.
    fn put<T: Copy>(&self, at: usize, values: &[T]) -> u64 {
        let base = self.memory.buf.contents().as_ptr().cast::<u8>();
        assert!(at + size_of_val(values) <= self.memory.buf.length());
        // SAFETY: inside the shared buffer; the GPU is idle between submissions.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                base.add(at),
                size_of_val(values),
            )
        };
        self.memory.base as u64 + at as u64
    }

    fn submit(&self, ops: &[StructureOp]) {
        let (base, len) = (self.memory.base as u64, self.memory.buf.length() as u64);
        let made = self
            .metal
            .prepare_structures(ops, &mut |at, n| {
                (at >= base && at + n <= base + len).then(|| (self.memory.clone(), at as *const u8))
            })
            .expect("structures are made here");
        self.serial.set(self.serial.get() + 1);
        let passes = [Pass::Structures(made)];
        let work = PassSubmission {
            waits: &[],
            passes: &passes,
            signals: &[(&self.fence, self.serial.get())],
        };
        self.metal
            .submit_passes(&self.queue, &work)
            .expect("the builds are encoded");
        assert!(
            self.metal.wait(&self.fence, self.serial.get(), 10_000),
            "the builds finish"
        );
        // The fence is signaled before Metal reports the command buffer done.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !work_done(work_mark()) && std::time::Instant::now() < until {
            std::thread::yield_now();
        }
    }

    /// What rays from `at` (x, y) hit in the top level at `title`.
    fn trace(&self, title: Option<u64>, at: &[[f32; 2]]) -> Vec<Hit> {
        let header = self.metal.structure_header(title).unwrap();
        let s = self.metal.structures().unwrap().borrow();
        let built = title
            .and_then(|t| s.map.get(&t))
            .filter(|b| b.top.is_some())
            .unwrap_or(&s.empty);
        let side = &built.top.as_ref().unwrap().0;
        assert_eq!(side.gpuAddress(), header);
        let shared = MTLResourceOptions::StorageModeShared;
        let rays = self
            .metal
            .dev
            .newBufferWithLength_options(4096, shared)
            .unwrap();
        for (i, &[x, y]) in at.iter().enumerate() {
            write(&rays, i * 12, [x, y, -10.0f32]);
        }
        let out = self
            .metal
            .dev
            .newBufferWithLength_options(4096, shared)
            .unwrap();
        let cb = self.queue.0.commandBuffer().unwrap();
        let e = Encoding(cb.computeCommandEncoder().unwrap());
        e.setComputePipelineState(&self.trace);
        // SAFETY: the buffers the kernel declares, large enough for its threads.
        unsafe {
            e.setBuffer_offset_atIndex(Some(side), 0, 0);
            e.setBuffer_offset_atIndex(Some(&rays), 0, 1);
            e.setBuffer_offset_atIndex(Some(&out), 0, 2);
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        e.dispatchThreads_threadsPerThreadgroup(size(at.len()), size(1));
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none(), "{:?}", cb.error());
        // SAFETY: the kernel wrote a `Hit` a ray.
        (0..at.len())
            .map(|i| unsafe { out.contents().as_ptr().cast::<Hit>().add(i).read() })
            .collect()
    }

    fn counts(&self) -> Counts {
        self.metal.structures().unwrap().borrow().counts
    }
}

fn geometry(
    formats: [u32; 2],
    indices: u32,
    vertices: u32,
    ib: u64,
    vb: u64,
    stride: u64,
    index_len: u64,
) -> Geometry {
    let bytes = if formats[1] == 6 { 12 } else { 8 };
    Geometry {
        opaque: true,
        index_format: formats[0],
        vertex_format: formats[1],
        indices,
        vertices,
        ib,
        vb,
        stride,
        swap: false,
        vertex_len: u64::from(vertices - 1) * stride + bytes,
        index_len,
        transform: None,
    }
}

fn bottom(dest: u64, flags: u32, geometries: Vec<Geometry>) -> StructureOp {
    StructureOp::Build(Job {
        dest,
        flags,
        level: Level::Bottom(geometries),
    })
}

/// An instance moved by (x, y, z).
fn instance(at: [f32; 3], id: u32, mask: u32, contribution: u32, bottom: u64) -> [u32; 16] {
    let mut d = [0u32; 16];
    for k in 0..3 {
        d[5 * k] = 1.0f32.to_bits();
        d[4 * k + 3] = at[k].to_bits();
    }
    d[12] = id | mask << 24;
    d[13] = contribution;
    (d[14], d[15]) = (bottom as u32, (bottom >> 32) as u32);
    d
}

fn top(dest: u64, instances: Vec<[u32; 16]>) -> StructureOp {
    StructureOp::Build(Job {
        dest,
        flags: 0,
        level: Level::Top(instances),
    })
}

/// One triangle round the origin at depth z, as 16-byte vertices.
fn triangle(z: f32) -> [[f32; 4]; 3] {
    [
        [-1.0, -1.0, z, 9.0],
        [1.0, -1.0, z, 9.0],
        [0.0, 1.0, z, 9.0],
    ]
}

const BOTTOM: u64 = 0xB000;
const TOP: u64 = 0xA000;

#[test]
fn a_ray_query_finds_the_title_s_triangles_through_the_header() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let vb = b.put(0, &triangle(0.0));
    let ib = b.put(0x102, &[0u16, 1, 2, 0, 1, 7]); // The second triangle leaves the vertices.
    let g = geometry([57, 6], 6, 3, ib, vb, 16, 12);
    let instances = vec![
        instance([0.0; 3], 0x1234, 0xFF, 7, BOTTOM),
        instance([10.0, 0.0, 5.0], 0xABCDEF, 1, 0x654321, BOTTOM),
        instance([20.0, 0.0, 0.0], 1, 0, 0, BOTTOM), // Masked out.
        instance([30.0, 0.0, 0.0], 1, 0xFF, 0, 0xDEAD00), // Of nothing built.
    ];
    b.submit(&[
        bottom(BOTTOM, ALLOW_UPDATE, vec![g]),
        top(TOP, instances.clone()),
    ]);
    let rays = [
        [0.0, 0.0],
        [10.0, 0.0],
        [20.0, 0.0],
        [30.0, 0.0],
        [5.0, 0.0],
    ];
    let hit = |distance, instance, user, contribution| Hit {
        distance,
        instance,
        user,
        contribution,
        geometry: 0,
        primitive: 0,
    };
    let near = [
        hit(10.0, 0, 0x1234, 7),
        hit(15.0, 1, 0xABCDEF, 0x654321),
        MISS,
        MISS,
        MISS,
    ];
    assert_eq!(b.trace(Some(TOP), &rays), near);
    // Addresses that name no top level: an empty one.
    assert_eq!(b.trace(None, &rays), [MISS; 5]);
    assert_eq!(b.trace(Some(BOTTOM), &rays), [MISS; 5]);

    // An update in place refits the bottom level; the top level is built again over it.
    b.put(0, &triangle(3.0));
    b.submit(&[
        bottom(BOTTOM, ALLOW_UPDATE | PERFORM_UPDATE, vec![g]),
        top(TOP, instances.clone()),
    ]);
    assert_eq!(
        b.trace(Some(TOP), &rays)[..2],
        [hit(13.0, 0, 0x1234, 7), hit(18.0, 1, 0xABCDEF, 0x654321)]
    );
    let c = b.counts();
    assert_eq!(
        (c.bottoms, c.tops, c.refits, c.unbuilt, c.instances),
        (2, 2, 1, 2, 8)
    );

    // A copy keeps what it names when the original is built at again or ends.
    b.submit(&[StructureOp::Copy {
        dest: TOP + 1,
        source: TOP,
    }]);
    b.submit(&[top(TOP, vec![]), StructureOp::End(BOTTOM)]);
    assert_eq!(b.trace(Some(TOP), &rays), [MISS; 5]);
    assert_eq!(b.trace(Some(TOP + 1), &rays)[0], hit(13.0, 0, 0x1234, 7));
}

#[test]
fn the_console_s_formats_build_what_plain_ones_do() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    // Quantised positions: x in 24 bits, y in 24, z in 16, a header of offset, mode and scale.
    // The triangle at z = 0: offset (-1, -1, 0), scale 1 and mode 2 (axes as they stand).
    let quantised = |x: u32, y: u32, z: u32| [x << 8 | y & 0xFF, z << 16 | y >> 8];
    b.put(
        0x1000,
        &[
            (-1.0f32).to_bits(),
            (-1.0f32).to_bits(),
            0,
            2,
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            0,
        ],
    );
    let vb16 = b.put(
        0x1020,
        &[quantised(0, 0, 0), quantised(2, 0, 0), quantised(1, 2, 0)],
    );
    // Packed indices: one block at base 0, two triangles, the first of vertices 0 1 2.
    let mut packed = vec![1u32, 2, 0, 0, 0, 0, 0];
    packed.extend([1 << 7 | 2 << 14, 2 << 7 | 1 << 14]);
    packed.extend([1 << 16, 2]);
    let ib53 = b.put(0x2000, &packed);
    let half = b.put(
        0x3000,
        &[
            [0xBC00u16, 0xBC00, 0, 0],
            [0x3C00, 0xBC00, 0, 0],
            [0, 0x3C00, 0, 0],
        ],
    );
    let ib32 = b.put(0x3100, &[0u32, 1, 2]);
    let vb = b.put(0x3200, &triangle(0.0));
    let far = b.put(0x3300, &[[f32::NAN; 4], [1.0; 4], [0.0; 4]]);
    let mut moved = geometry([0, 6], 0, 3, 0, vb, 16, 0);
    moved.transform = Some([1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
    let mut lost = moved;
    lost.transform = Some([f32::INFINITY; 12]);
    let cases = [
        vec![geometry(
            [53, 16],
            6,
            3,
            ib53,
            vb16,
            8,
            packed.len() as u64 * 4,
        )],
        vec![geometry([42, 10], 3, 3, ib32, half, 8, 12)],
        vec![geometry([0, 6], 0, 3, 0, far, 16, 0), lost, moved],
    ];
    let hits: Vec<Vec<Hit>> = cases
        .into_iter()
        .map(|g| {
            b.submit(&[
                bottom(BOTTOM, 0, g),
                top(TOP, vec![instance([0.0; 3], 5, 0xFF, 0, BOTTOM)]),
            ]);
            b.trace(Some(TOP), &[[0.0, 0.0], [4.0, 0.0], [0.9, 0.9]])
        })
        .collect();
    let hit = |distance, geometry| Hit {
        distance,
        instance: 0,
        user: 5,
        contribution: 0,
        geometry,
        primitive: 0,
    };
    let first = |h: Hit| Hit { primitive: 0, ..h };
    assert_eq!(
        [first(hits[0][0]), hits[0][1], hits[0][2]],
        [hit(10.0, 0), MISS, MISS]
    );
    assert_eq!(hits[1], [hit(10.0, 0), MISS, MISS]);
    assert_eq!(hits[2], [MISS, hit(12.0, 2), MISS]);

    // What no buffer holds ends the structure, and its instances.
    let gone = geometry([0, 6], 0, 3, 0, 0x10, 16, 0);
    b.submit(&[
        bottom(BOTTOM, 0, vec![gone]),
        top(TOP, vec![instance([0.0; 3], 5, 0xFF, 0, BOTTOM)]),
    ]);
    assert_eq!(b.trace(Some(TOP), &[[0.0, 0.0]]), [MISS]);
}

#[test]
fn rebuilding_reuses_buffers_and_what_the_cap_ends_is_let_go() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let vb = b.put(0, &triangle(0.0));
    let g = geometry([0, 6], 0, 3, 0, vb, 16, 0);
    let frame = || {
        [
            bottom(BOTTOM, 0, vec![g]),
            top(TOP, vec![instance([0.0; 3], 5, 0xFF, 0, BOTTOM)]),
        ]
    };
    for _ in 0..4 {
        b.submit(&frame());
    }
    let state = || {
        let s = b.metal.structures().unwrap().borrow();
        (s.held.get(), s.set.allocationCount())
    };
    let steady = state();
    for _ in 0..20 {
        b.submit(&frame());
    }
    assert_eq!(state(), steady, "the same frame holds the same memory");
    b.submit(&[StructureOp::End(BOTTOM), StructureOp::End(TOP)]);
    for _ in 0..3 {
        b.submit(&[]);
    }
    let s = b.metal.structures().unwrap().borrow();
    assert_eq!(
        s.held.get(),
        s.stand_in.bytes + s.empty.object.bytes,
        "only the structures made once are left"
    );
}

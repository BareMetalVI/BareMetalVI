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
pub(super) struct Hit {
    pub(super) distance: f32,
    instance: u32,
    pub(super) user: u32,
    contribution: u32,
    geometry: u32,
    primitive: u32,
}
pub(super) const MISS: Hit = Hit {
    distance: -1.0,
    instance: 0,
    user: 0,
    contribution: 0,
    geometry: 0,
    primitive: 0,
};

pub(super) struct Bench {
    pub(super) metal: Metal,
    queue: Queue,
    fence: Fence,
    serial: Cell<u64>,
    /// Stands for title memory; title addresses are its own.
    pub(super) memory: Rc<Buffer>,
    trace: State,
}

impl Bench {
    pub(super) fn new() -> Option<Bench> {
        Bench::with(1 << 20)
    }

    /// With `bytes` of title memory.
    pub(super) fn with(bytes: usize) -> Option<Bench> {
        Bench::of(bytes, 0)
    }

    /// The same, its top levels refitted at most `tops` times in a row.
    fn of(bytes: usize, tops: u32) -> Option<Bench> {
        let metal = Metal::new().ok()?.with_residency_sets(true);
        let metal = metal.with_top_refits(tops);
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
        let memory = Rc::new(metal.host_buffer(bytes).unwrap().0);
        // As the host does ahead of each submission: from here on the queue's encoders are fenced.
        metal.make_resident(&queue, &[&memory]).unwrap();
        assert!(queue.1.get());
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
    pub(super) fn put<T: Copy>(&self, at: usize, values: &[T]) -> u64 {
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

    pub(super) fn prepare(&self, ops: &[StructureOp]) -> Rc<dyn Any> {
        let (base, len) = (self.memory.base as u64, self.memory.buf.length() as u64);
        self.metal
            .prepare_structures(ops, &mut |at, n| {
                (at >= base && at + n <= base + len).then(|| (self.memory.clone(), at as *const u8))
            })
            .expect("structures are made here")
    }

    /// The GPU milliseconds of `ops` in a command buffer of their own.
    fn build_ms(&self, ops: &[StructureOp]) -> f64 {
        let made = self.prepare(ops);
        self.metal.submitting_structures(&self.queue);
        let order = Order::new(&self.metal.dev, false);
        let cb = self.queue.0.commandBuffer().unwrap();
        self.metal
            .encode_structures(&cb, &*made, Some(&order))
            .expect("the builds are encoded");
        run(&cb)
    }

    /// Submits `made`, to run once `waits` are at their values.
    pub(super) fn send(&self, made: Rc<dyn Any>, waits: &[(&Fence, u64)]) {
        self.serial.set(self.serial.get() + 1);
        let passes = [Pass::Structures(&*made)];
        let work = PassSubmission {
            waits,
            passes: &passes,
            signals: &[(&self.fence, self.serial.get())],
        };
        self.metal
            .submit_passes(&self.queue, &work)
            .expect("the builds are encoded");
    }

    pub(super) fn submit(&self, ops: &[StructureOp]) {
        self.send(self.prepare(ops), &[]);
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

    /// Waits until what the GPU says about the builds so far has arrived.
    pub(super) fn hear(&self) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let told = |b: &Rc<Built>| {
            let (tree, seats) = (b.tree.borrow(), b.seats.borrow());
            let built = |(_, s): &(u32, Seats)| s.built.load(Relaxed) || !b.whole();
            tree.as_ref().is_none_or(refit::Tree::told) && seats.as_ref().is_none_or(built)
        };
        let s = self.metal.structures().unwrap().borrow();
        while !s.map.values().all(told) {
            assert!(std::time::Instant::now() < until, "the reports land");
            std::thread::yield_now();
        }
    }

    /// What rays from `at` (x, y) hit in the top level at `title`.
    pub(super) fn trace(&self, title: Option<u64>, at: &[[f32; 2]]) -> Vec<Hit> {
        self.traced(title, at).0
    }

    /// The hits, and the GPU milliseconds they took.
    fn traced(&self, title: Option<u64>, at: &[[f32; 2]]) -> (Vec<Hit>, f64) {
        let (cb, out) = self.shoot(title, at);
        let ms = end(&cb);
        (hits(&out, at.len()), ms)
    }

    /// The same without the wait, in the order of the queue's submissions: its command buffer, and
    /// where the hits go.
    fn shoot(
        &self,
        title: Option<u64>,
        at: &[[f32; 2]],
    ) -> (Retained<ProtocolObject<dyn MTLCommandBuffer>>, RawBuffer) {
        let header = self.metal.structure_header(title).unwrap();
        let s = self.metal.structures().unwrap().borrow();
        let built = title
            .and_then(|t| s.map.get(&t))
            .filter(|b| b.top.is_some() && b.whole())
            .unwrap_or(&s.empty);
        let side = &built.top.as_ref().unwrap().0;
        assert_eq!(side.gpuAddress(), header);
        let shared = MTLResourceOptions::StorageModeShared;
        let rays = self
            .metal
            .dev
            .newBufferWithLength_options(at.len() * size_of::<Hit>(), shared)
            .unwrap();
        for (i, &[x, y]) in at.iter().enumerate() {
            write(&rays, i * 12, [x, y, -10.0f32]);
        }
        let out = self
            .metal
            .dev
            .newBufferWithLength_options(at.len() * size_of::<Hit>(), shared)
            .unwrap();
        let cb = self.queue.0.commandBuffer().unwrap();
        let order = &self.queue.3;
        fast_order::wait(&cb, &self.queue.2, order.get());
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
        e.dispatchThreads_threadsPerThreadgroup(size(at.len()), size(32));
        e.end();
        order.set(order.get() + 1);
        fast_order::signal(&cb, &self.queue.2, order.get());
        cb.commit();
        (cb, out)
    }

    pub(super) fn counts(&self) -> Counts {
        self.metal.structures().unwrap().borrow().counts
    }
}

/// Runs `cb` to its end: its GPU milliseconds.
fn run(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> f64 {
    cb.commit();
    end(cb)
}

/// What `n` rays of an ended command buffer wrote.
fn hits(out: &RawBuffer, n: usize) -> Vec<Hit> {
    assert!(n * size_of::<Hit>() <= out.length());
    // SAFETY: inside the buffer, where the kernel wrote a `Hit` a ray.
    (0..n)
        .map(|i| unsafe { out.contents().as_ptr().cast::<Hit>().add(i).read() })
        .collect()
}

/// Waits for the end of a committed command buffer.
fn end(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> f64 {
    cb.waitUntilCompleted();
    assert!(cb.error().is_none(), "{:?}", cb.error());
    (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
}

pub(super) fn geometry(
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

pub(super) fn bottom(dest: u64, flags: u32, geometries: Vec<Geometry>) -> StructureOp {
    StructureOp::Build(Job {
        dest,
        flags,
        source: (flags & PERFORM_UPDATE != 0).then_some(dest),
        level: Level::Bottom(geometries),
    })
}

/// An instance moved by (x, y, z).
pub(super) fn instance(
    at: [f32; 3],
    id: u32,
    mask: u32,
    contribution: u32,
    bottom: u64,
) -> [u32; 16] {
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

pub(super) fn top(dest: u64, instances: Vec<[u32; 16]>) -> StructureOp {
    StructureOp::Build(Job {
        dest,
        flags: 0,
        source: None,
        level: Level::Top(instances),
    })
}

/// One triangle round the origin at depth z, as 16-byte vertices.
pub(super) fn triangle(z: f32) -> [[f32; 4]; 3] {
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
    finds_the_title_s_triangles();
}

/// `BAREMETAL_ENCODE_THREAD`: its recorder must answer every call a structure encoder gets. With
/// `BAREMETAL_ENCODE_SUBMISSION` that thread makes these calls itself.
#[test]
fn builds_made_on_the_encode_thread_are_found_too() {
    for live in [1, 2, 3] {
        let _whole = rec::encode_submission::tests::Whole::at(live);
        finds_the_title_s_triangles();
    }
}

fn finds_the_title_s_triangles() {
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

    // An update is a full build in place; the top level is built again over it.
    b.put(0, &triangle(3.0));
    b.submit(&[
        bottom(BOTTOM, ALLOW_UPDATE | 0x20, vec![g]),
        top(TOP, instances.clone()),
    ]);
    assert_eq!(
        b.trace(Some(TOP), &rays)[..2],
        [hit(13.0, 0, 0x1234, 7), hit(18.0, 1, 0xABCDEF, 0x654321)]
    );
    let c = b.counts();
    assert_eq!(
        (c.bottoms, c.tops, c.in_place, c.unbuilt, c.instances),
        (2, 2, 2, 2, 8)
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

/// Levels of a triangle each in the console's formats, the last beside two that no ray may meet.
pub(super) fn in_the_console_s_formats(b: &Bench) -> [Vec<Geometry>; 3] {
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
    [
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
    ]
}

#[test]
fn the_console_s_formats_build_what_plain_ones_do() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let hits: Vec<Vec<Hit>> = in_the_console_s_formats(&b)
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

/// Another job's words, read where corners should be, are numbers no corner has: with the switch
/// Metal gets 0 for them. All others, and without the switch these too, stay as they are.
#[test]
fn numbers_no_corner_has_become_0() {
    let Some(b) = Bench::refitting() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    // Two words of a list of pixels, and the smallest number that is a corner's.
    let (x, y, stays) = (
        1 << 25 | 700 << 14 | 900,
        1 << 31 | 700 << 16 | 900,
        0x0DA2_4261,
    );
    let [one, minus_0] = [1.0f32, -0.0].map(f32::to_bits);
    let corners = [[0, x, y], [stays, minus_0, one], [1, one, x]];
    let vb = b.put(0, &corners);
    let level = bottom(BOTTOM, 0, vec![geometry([0, 6], 0, 3, 0, vb, 12, 0)]);
    let given = |on| {
        refit::TEST_TINY.set(Some(on));
        let made = b.prepare(std::slice::from_ref(&level));
        refit::TEST_TINY.set(None);
        let p = made.downcast_ref::<Prepared>().unwrap();
        let (decoded, report) = (p.decoded.clone(), p.report.clone());
        b.send(made, &[]);
        assert!(b.metal.wait(&b.fence, b.serial.get(), 10_000), "it runs");
        let shared = MTLResourceOptions::StorageModeShared;
        let out = raw_buffer(&b.metal.dev, 36, shared).unwrap();
        let cb = b.queue.0.commandBuffer().unwrap();
        let blit = cb.blitCommandEncoder().unwrap();
        // SAFETY: both buffers hold the nine words.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &decoded.unwrap(),
                0,
                &out,
                0,
                36,
            )
        };
        blit.endEncoding();
        run(&cb);
        b.hear();
        let counted: u32 = report.get().unwrap().iter().map(|[_, n]| n >> 20).sum();
        // SAFETY: the nine words, whose command buffer has ended.
        let words = unsafe { *out.contents().as_ptr().cast::<[[u32; 3]; 3]>() };
        (words, counted)
    };
    // Only the first is no corner at all.
    assert_eq!(given(false), (corners, 1));
    let zeroed = [[0; 3], [stays, minus_0, one], [0, one, 0]];
    assert_eq!(given(true), (zeroed, 1));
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

/// `BAREMETAL_METAL_RT_ROOMS_GO`: a room that no build took between two looks is freed, one in use stays, and a build that
/// finds none makes one.
#[test]
fn rooms_that_no_build_takes_are_freed() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let dev = &b.metal.dev;
    let mut s = b.metal.structures().unwrap().borrow_mut();
    s.works.clear();
    let room = |kb: usize| raw_buffer(dev, kb << 10, MTLResourceOptions::StorageModePrivate).unwrap();
    let left = |s: &Structures| s.works.iter().map(|b| b.length() >> 10).collect::<Vec<_>>();
    s.idle = None;
    s.works.extend([64, 1024, 4096].map(room));
    s.free_idle_rooms();
    s.free_idle_rooms();
    assert_eq!(left(&s), [64, 1024, 4096], "off: all stay");
    s.idle = Some(0);
    s.free_idle_rooms();
    assert_eq!(left(&s), [64, 1024, 4096], "all were just seen");
    let used = s.work(dev, 1000 << 10).unwrap();
    assert_eq!(used.length() >> 10, 1024);
    s.works.push(used);
    s.free_idle_rooms();
    assert_eq!(left(&s), [1024], "the one a build took");
    let new = s.work(dev, 4000 << 10).unwrap();
    s.works.push(new);
    s.free_idle_rooms();
    assert_eq!(left(&s), [4032]);
    s.free_idle_rooms();
    assert!(left(&s).is_empty());
}

/// What was let go stays held until the GPU has finished, and every call looks at the limit again.
#[test]
fn a_full_store_lets_go_of_an_eighth_once_and_not_again_at_every_call() {
    let gib = |n: u64| n << 30;
    let limits = [gib(38), gib(18), gib(96)].map(held_most);
    assert_eq!(limits, [gib(4), gib(2), gib(4)], "a ninth of what the GPU can hold");
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let structures = || b.metal.structures().unwrap().borrow_mut();
    structures().again = None; // the way without `BAREMETAL_METAL_RT_LET_GO`, whatever the environment says
    let g = geometry([0, 6], 0, 3, 0, b.put(0, &triangle(0.0)), 16, 0);
    for k in 0..64 {
        b.submit(&[bottom(BOTTOM + k, 0, vec![g])]);
    }
    let one = structures().map[&BOTTOM].object.bytes;
    let full = structures().held.get();
    structures().most = full - one;
    let made = [(); 4].map(|_| b.prepare(&[]));
    let evicted = b.counts().evicted;
    assert!((8..=11).contains(&evicted), "{evicted} of 64");
    {
        let s = structures();
        assert_eq!((s.held.get(), s.going), (full, evicted * one), "the GPU is not done with it");
        assert!(!s.map.contains_key(&BOTTOM) && s.map.contains_key(&(BOTTOM + 63)), "the oldest go");
    }
    for made in made {
        b.send(made, &[]);
    }
    for _ in 0..3 {
        b.submit(&[]);
    }
    let s = structures();
    assert_eq!((s.held.get(), s.going), (full - evicted * one, 0));
    assert_eq!(s.counts.evicted, evicted);
}

/// `n` small triangles strewn over a cube of 100 by `seed`, as 16-byte vertices.
pub(super) fn strewn(n: usize, seed: u64) -> Vec<[[f32; 4]; 3]> {
    let mut x = seed;
    let mut next = || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n)
        .map(|_| {
            let at = [next() * 100.0, next() * 100.0, next() * 100.0];
            [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]].map(|[x, y]| [at[0] + x, at[1] + y, at[2], 0.0])
        })
        .collect()
}

/// Prints what builds and rays cost on this GPU: `-- --ignored --nocapture what_builds_cost`.
#[test]
#[ignore = "a measurement"]
fn what_builds_cost() {
    const N: usize = 77_000;
    let b = Bench::with(8 << 20).expect("a GPU that builds structures");
    let median = |mut f: Box<dyn FnMut() -> f64 + '_>| {
        let mut ms: Vec<f64> = (0..15).map(|_| f()).collect();
        ms.sort_by(f64::total_cmp);
        ms[7]
    };
    let rays: Vec<[f32; 2]> = (0..128 * 128)
        .map(|i| [(i % 128) as f32 * 0.78, (i / 128) as f32 * 0.78])
        .collect();
    let mesh = |seed| {
        let vb = b.put(0, &strewn(N, seed));
        geometry([0, 6], 0, 3 * N as u32, 0, vb, 16, 0)
    };
    let over = || top(TOP, vec![instance([0.0; 3], 5, 0xFF, 0, BOTTOM)]);
    for (name, first, then) in [
        ("static", 0, 0),
        ("fast build", PREFER_FAST_BUILD, PREFER_FAST_BUILD),
        ("update", ALLOW_UPDATE, ALLOW_UPDATE),
    ] {
        b.submit(&[StructureOp::End(BOTTOM)]);
        b.submit(&[bottom(BOTTOM, first, vec![mesh(1)]), over()]);
        let (hits, fresh) = b.traced(Some(TOP), &rays);
        let met = hits.iter().filter(|h| h.distance >= 0.0).count();
        // The same triangles elsewhere in the same cube.
        let g = mesh(2);
        let build = median(Box::new(|| b.build_ms(&[bottom(BOTTOM, then, vec![g])])));
        b.submit(&[over()]);
        let (_, moved) = b.traced(Some(TOP), &rays);
        println!(
            "{name}: 77,000 triangles rebuilt in {build:.3} ms; 16,384 rays {fresh:.3} ms ({met} hit), {moved:.3} ms after it"
        );
    }

    // Half floats go to Metal as they are: one corner in a hundred triangles infinite or NaN.
    for (name, bad) in [("none", 0x3C00u16), ("infinite", 0x7C00), ("NaN", 0x7E00)] {
        let half = |v: f32| {
            let bits = v.to_bits();
            if v < 1e-4 {
                0
            } else {
                ((bits >> 13) - (112 << 10)) as u16
            }
        };
        let mut v: Vec<[u16; 4]> = strewn(N, 3).iter().flatten().map(|p| p.map(half)).collect();
        v.iter_mut().step_by(300).for_each(|p| p[0] = bad);
        let g = geometry([0, 10], 0, 3 * N as u32, 0, b.put(0, &v), 8, 0);
        b.submit(&[bottom(BOTTOM, ALLOW_UPDATE, vec![g]), over()]);
        let (hits, ms) = b.traced(Some(TOP), &rays);
        let met = hits.iter().filter(|h| h.distance >= 0.0).count();
        println!("half floats, {name} bad: 16,384 rays {ms:.3} ms ({met} hit)");
    }

    // A frame's worth of moving levels, and a burst as a load may bring.
    let vb = b.put(0, &strewn(N, 4));
    let part = |k: usize, n: usize, count: usize| {
        geometry(
            [0, 6],
            0,
            3 * n as u32,
            0,
            vb + (k % count * n * 48) as u64,
            16,
            0,
        )
    };
    for (levels, n) in [(50, 1540), (5000, 150)] {
        let ops: Vec<StructureOp> = (0..levels)
            .map(|k| bottom(0x10_0000 + k as u64, ALLOW_UPDATE, vec![part(k, n, N / n)]))
            .collect();
        let first = b.build_ms(&ops);
        let again = median(Box::new(|| b.build_ms(&ops)));
        let encoders = b.prepare(&ops);
        let encoders = encoders.downcast_ref::<Prepared>().unwrap().stages.len();
        println!(
            "{levels} levels of {n} triangles: {first:.3} ms, then {again:.3} ms, {encoders} encoders"
        );
    }

    // Five thousand instances, all met, then nine in ten masked out or flattened to a point.
    b.submit(&[bottom(BOTTOM, 0, vec![part(0, 1540, 50)])]);
    let spots = strewn(5000, 5);
    for (name, mask, scale) in [
        ("met", 0xFF, 1.0f32),
        ("masked", 0, 1.0),
        ("flattened", 0xFF, 0.0),
    ] {
        let all: Vec<[u32; 16]> = spots
            .iter()
            .enumerate()
            .map(|(i, [[x, y, z, _], ..])| {
                let mask = if i % 10 == 0 { 0xFF } else { mask };
                let mut d = instance([x * 20.0, y * 20.0, z * 5.0], 0, mask, 0, BOTTOM);
                if i % 10 != 0 {
                    [0, 5, 10].iter().for_each(|&k| d[k] = scale.to_bits());
                }
                d
            })
            .collect();
        let build = median(Box::new(|| b.build_ms(&[top(TOP, all.clone())])));
        let (hits, ms) = b.traced(Some(TOP), &rays);
        let met = hits.iter().filter(|h| h.distance >= 0.0).count();
        println!(
            "5,000 instances, {name}: built in {build:.3} ms; 16,384 rays {ms:.3} ms ({met} hit)"
        );
    }
    println!("{:?}", b.counts());
}

/// Prints what compacting would save and cost: `-- --ignored --nocapture what_compaction_saves`.
#[test]
#[ignore = "a measurement"]
fn what_compaction_saves() {
    let b = Bench::with(16 << 20).expect("a GPU that builds structures");
    let encoded = |encode: &dyn Fn(&ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>)| {
        let cb = b.queue.0.commandBuffer().unwrap();
        cb.useResidencySet(&b.metal.structures().unwrap().borrow().set);
        let e = Encoding(cb.accelerationStructureCommandEncoder().unwrap());
        encode(&e);
        e.end();
        run(&cb)
    };
    for side in [4usize, 16, 32, 70, 196] {
        let (n, corners) = (side * side * 2, (side + 1) * (side + 1));
        let surface: Vec<[f32; 3]> = (0..corners)
            .map(|i| {
                let (x, y) = ((i % (side + 1)) as f32, (i / (side + 1)) as f32);
                [x, y, (x * 0.3).sin() * (y * 0.2).cos() * 3.0]
            })
            .collect();
        let corner = |x: usize, y: usize| (y * (side + 1) + x) as u32;
        let indices: Vec<u32> = (0..side * side)
            .flat_map(|i| {
                let (x, y) = (i % side, i / side);
                let [a, b, c, d] = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)].map(|(x, y)| corner(x, y));
                [a, b, c, b, d, c]
            })
            .collect();
        let (vb, ib) = (b.put(0, &surface), b.put(8 << 20, &indices));
        let mesh = geometry([42, 6], 3 * n as u32, corners as u32, ib, vb, 12, 12 * n as u64);
        let soup = geometry([0, 6], 0, 3 * n as u32, 0, b.put(4 << 20, &strewn(n, 7)), 16, 0);
        for (what, g) in [("surface", mesh), ("strewn", soup)] {
            for (how, flags) in [("static", 0), ("fast build", PREFER_FAST_BUILD), ("update", ALLOW_UPDATE)] {
                // Sixty-four of a kind, so that the times say something.
                let ops: Vec<StructureOp> = (0..64).map(|k| bottom(BOTTOM + k, flags, vec![g])).collect();
                b.submit(&(0..64).map(|k| StructureOp::End(BOTTOM + k)).collect::<Vec<_>>());
                let build = b.build_ms(&ops);
                let object = |k: u64| b.metal.structures().unwrap().borrow().map[&(BOTTOM + k)].object.accel.clone();
                let from: Vec<Accel> = (0..64).map(object).collect();
                let sizes = b.metal.dev.newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared).unwrap();
                let size = encoded(&|e| {
                    for (k, accel) in from.iter().enumerate() {
                        e.writeCompactedAccelerationStructureSize_toBuffer_offset(accel, &sizes, 4 * k);
                    }
                });
                // SAFETY: the GPU wrote 64 dwords there and has ended.
                let small = unsafe { sizes.contents().as_ptr().cast::<u32>().read() } as usize;
                let to: Vec<Accel> = (0..64)
                    .map(|_| b.metal.dev.newAccelerationStructureWithSize(small).unwrap())
                    .collect();
                let copy = encoded(&|e| {
                    for (from, to) in from.iter().zip(&to) {
                        e.copyAndCompactAccelerationStructure_toAccelerationStructure(from, to);
                    }
                });
                println!(
                    "{what} {n} triangles, {how}: {} -> {} bytes held ({:.2}), {:.0} -> {:.0} a triangle; 64 built in {build:.3} ms, sized in {size:.3}, copied in {copy:.3}",
                    from[0].size(),
                    to[0].size(),
                    to[0].size() as f64 / from[0].size() as f64,
                    from[0].size() as f64 / n as f64,
                    to[0].size() as f64 / n as f64,
                );
            }
        }
    }
}

#[test]
fn what_was_never_built_is_not_traced() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let g = geometry([0, 6], 0, 3, 0, b.put(0, &triangle(0.0)), 16, 0);
    let bottom = || bottom(BOTTOM, 0, vec![g]);
    let flat = {
        let mut d = instance([0.0, 0.0, -5.0], 1, 0xFF, 0, BOTTOM);
        d[10] = 0;
        d
    };
    let top = || top(TOP, vec![instance([0.0; 3], 5, 0xFF, 0, BOTTOM), flat]);
    let met = || b.trace(Some(TOP), &[[0.0, 0.0]])[0].user == 5;
    b.submit(&[bottom(), top()]);
    assert!(met(), "past the flat instance, which is left out");
    // The submission is dropped before it encodes these.
    drop(b.prepare(&[bottom(), top()]));
    assert!(!met(), "the top level that never ran");
    b.submit(&[top()]);
    assert!(!met(), "the bottom level that never ran");
    b.submit(&[bottom(), top()]);
    assert!(met(), "built again");
}

#[test]
fn an_instance_may_be_mirrored_or_small_and_not_flat() {
    let scaled = |x, y, z| [x, 0.0, 0.0, 7.0, 0.0, y, 0.0, 7.0, 0.0, 0.0, z, 7.0];
    assert!(invertible(&scaled(-1.0, 1.0, 1.0)) && invertible(&scaled(1e-4, 1e-4, 1e-4)));
    for flat in [
        scaled(1.0, 0.0, 1.0),
        scaled(0.0, 0.0, 0.0),
        scaled(1.0, 1e-30, 1.0),
        [1.0; 12],
    ] {
        assert!(!invertible(&flat), "{flat:?}");
    }
}

/// Prints what a frame's sixty-four moving levels cost as four calls and as one.
#[test]
#[ignore = "a measurement"]
fn what_merging_calls_saves() {
    let b = Bench::with(64 << 20).expect("a GPU that builds structures");
    let median = |f: &mut dyn FnMut() -> f64| {
        let mut ms: Vec<f64> = (0..15).map(|_| f()).collect();
        ms.sort_by(f64::total_cmp);
        ms[7]
    };
    for side in [16usize, 32, 48, 64, 96] {
        // A sheet of side * side * 2 triangles a level, indexed, its vertices shared.
        let mut ops = Vec::new();
        let (vertices, triangles) = ((side + 1) * (side + 1), side * side * 2);
        let mut ib = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let v = (y * (side + 1) + x) as u32;
                let w = v + side as u32 + 1;
                ib.extend([v, v + 1, w, v + 1, w + 1, w]);
            }
        }
        let ib = b.put(0, &ib);
        for flags in [ALLOW_UPDATE, 0] {
            ops.clear();
            for k in 0..64usize {
                let sheet: Vec<[f32; 3]> = (0..vertices)
                    .map(|i| {
                        let (x, y) = ((i % (side + 1)) as f32, (i / (side + 1)) as f32);
                        [x, y, ((x + k as f32) * 0.3).sin() * (y * 0.2).cos() * 3.0]
                    })
                    .collect();
                let vb = b.put((1 << 20) + k * vertices * 12, &sheet);
                let g = geometry(
                    [42, 6],
                    triangles as u32 * 3,
                    vertices as u32,
                    ib,
                    vb,
                    12,
                    triangles as u64 * 12,
                );
                ops.push(bottom(0x20_0000 + k as u64, flags, vec![g]));
            }
            let one = median(&mut || b.build_ms(&ops[..1]));
            let call = median(&mut || b.build_ms(&ops[..16]));
            let calls: f64 = (0..4)
                .map(|c| median(&mut || b.build_ms(&ops[c * 16..][..16])))
                .sum();
            let merged = median(&mut || b.build_ms(&ops));
            println!(
                "{triangles} triangles, flags {flags}: one {one:.3}, sixteen {call:.3}, four calls {calls:.3}, merged {merged:.3} ms"
            );
        }
    }
}

/// The 8 * 8 * 2 triangles of [`sheet`].
fn sheet_indices() -> Vec<[u32; 6]> {
    (0..64)
        .map(|i| i + i / 8)
        .map(|v| [v, v + 1, v + 9, v + 1, v + 10, v + 9])
        .collect()
}

/// A sheet of 8 * 8 * 2 triangles in 32-bit indices at 0, and its corners at 0x1000 as they stand
/// at `time`.
fn sheet(b: &Bench, time: f32) -> Geometry {
    sheet_at(b, time, 0x1000)
}

/// The same with its corners at `at`.
fn sheet_at(b: &Bench, time: f32, at: usize) -> Geometry {
    let ib = sheet_indices();
    let corners: Vec<[f32; 3]> = (0..81)
        .map(|i| [(i % 9) as f32, (i / 9) as f32])
        .map(|[x, y]| [x + time * 0.1 * y, y, (x + time).sin() * 2.0 + y * 0.3])
        .collect();
    let (ib, vb) = (b.put(0, &ib), b.put(at, &corners));
    geometry([42, 6], 384, 81, ib, vb, 12, 384 * 4)
}

const UPDATE: u32 = ALLOW_UPDATE | PERFORM_UPDATE;

impl Bench {
    /// With `BAREMETAL_METAL_RT_REFIT` on.
    fn refitting() -> Option<Bench> {
        Bench::refitting_too(0)
    }

    /// And with top levels refitted at most `tops` times in a row.
    fn refitting_too(tops: u32) -> Option<Bench> {
        refit::BEGUN.store(false, Relaxed);
        refit::OFF_UNTIL.store(0, Relaxed);
        refit::TEST_ON.set(Some(true));
        let b = Bench::of(1 << 20, tops);
        // They count full builds, so without the environment's `BAREMETAL_METAL_RT_REFIT_BUNCH`.
        let b = b.inspect(|b| b.metal.structures().unwrap().borrow_mut().bunch = false);
        refit::TEST_ON.set(None);
        b
    }

    /// Builds or updates the level of `g`, waits for its report, and traces it from a grid of rays.
    fn frame(&self, flags: u32, g: Geometry) -> Vec<Hit> {
        let instances = vec![instance([0.0; 3], 5, 0xFF, 0, BOTTOM)];
        self.submit(&[bottom(BOTTOM, flags, vec![g]), top(TOP, instances)]);
        self.hear();
        self.trace(Some(TOP), &grid())
    }

    fn refits(&self) -> refit::Counts {
        let s = self.metal.structures().unwrap().borrow();
        s.reports.as_ref().unwrap().1
    }
}

fn grid() -> Vec<[f32; 2]> {
    (0..400)
        .map(|i| [(i % 20) as f32 * 0.43 + 0.03, (i / 20) as f32 * 0.41 + 0.07])
        .collect()
}

/// The distances agree to a float's last bits and the rest exactly.
fn assert_same(a: &[Hit], b: &[Hit], what: &str) {
    assert!(a.iter().any(|h| h.user == 5), "{what}: the rays meet it");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        let near = Hit {
            distance: b.distance,
            ..*a
        };
        assert!(
            near == *b && (a.distance - b.distance).abs() < 1e-3,
            "{what}, ray {i}: {a:?} {b:?}"
        );
    }
}

/// The rules alone, without a GPU: each report has landed by the next update.
#[test]
fn a_level_is_built_in_full_every_eighth_time_and_when_it_must() {
    refit::OFF_UNTIL.store(0, Relaxed);
    let (mut counts, mut tree) = (refit::Counts::default(), None);
    let bunched = Cell::new(None);
    // Whether an update is a refit: of indices at `ib` that add up to `sum`, a corner bad or not.
    let mut refits = |ib: u64, sum: u32, bad: u32| {
        let g = vec![geometry([42, 6], 3, 3, ib, 0, 12, 12)];
        let level = Level::Bottom(g.clone());
        let (dest, source, flags) = (BOTTOM, Some(BOTTOM), UPDATE);
        let job = Job {
            dest,
            flags,
            source,
            level,
        };
        let (mut t, refit) = refit::next(&job, &g, bunched.get(), tree.take(), &mut counts);
        let report = refit::Report::default();
        t.wait_for(&report, 0..2, refit);
        report.set(Box::new([[sum, 0], [0, bad]])).unwrap();
        tree = Some(t);
        refit
    };
    let went: Vec<bool> = (0..100).map(|_| refits(0, 7, 0)).collect();
    assert_eq!(went[..4], [false; 4]);
    let full_in = |w: &[bool]| w.iter().filter(|r| !**r).count();
    // The first round is shorter, by the address.
    assert!(
        (4..11).any(|i| went[i..].chunks_exact(8).all(|w| full_in(w) == 1 && !w[0])),
        "{went:?}"
    );
    while refits(0, 7, 0) {}
    assert_eq!(
        [refits(0, 7, 1), refits(0, 7, 0), refits(0, 7, 0)],
        [true, false, true],
        "bad"
    );
    assert_eq!(
        [refits(64, 7, 0), refits(64, 7, 0)],
        [false; 2],
        "another address"
    );
    while !refits(64, 7, 0) {}
    assert_eq!(
        [refits(64, 8, 0), refits(64, 8, 0), refits(64, 8, 0)],
        [true, false, true],
        "sum"
    );
    let full: Vec<u32> = (0..96)
        .filter(|&frame| {
            bunched.set(Some(frame));
            !refits(64, 8, 0)
        })
        .collect();
    assert_eq!((full.len(), full[0] % 4), (6, 0), "bunched: {full:?}");
    assert!(full.windows(2).all(|w| w[1] == w[0] + 16), "{full:?}");
    // One whose turn never comes.
    bunched.set(Some(1));
    let went: Vec<bool> = (0..64).map(|_| refits(64, 8, 0)).collect();
    assert!(went.windows(16).all(|w| full_in(w) == 1), "{went:?}");
    bunched.set(None);
    refit::OFF_UNTIL.store(u64::MAX, Relaxed);
    assert!((0..20).all(|_| !refits(64, 8, 0)), "off");
    refit::OFF_UNTIL.store(0, Relaxed);
}

#[test]
fn a_refit_hits_what_a_full_build_does_and_takes_turns_with_one() {
    hits_the_same_with_a_full_build_in(8);
}

/// `BAREMETAL_METAL_RT_REFIT_BUNCH`.
#[test]
fn bunched_refits_hit_what_full_builds_do() {
    hits_the_same_with_a_full_build_in(16);
}

fn hits_the_same_with_a_full_build_in(updates: u64) {
    let (Some(a), Some(b)) = (Bench::refitting(), Bench::new()) else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    a.metal.structures().unwrap().borrow_mut().bunch = updates == 16;
    a.frame(ALLOW_UPDATE, sheet(&a, 0.0));
    for t in 1..=340 {
        let time = t as f32 * 0.05;
        let met = a.frame(UPDATE, sheet(&a, time));
        if t % 20 == 0 {
            let full = b.frame(UPDATE, sheet(&b, time));
            assert_same(&met, &full, &format!("update {t}"));
        }
    }
    let c = a.refits();
    let (settling, due) = (c.full(refit::Why::Settling), c.full(refit::Why::Due));
    assert_eq!((settling, c.refits + due), (3, 337), "{c}");
    let every = 337 / updates;
    assert!((every..=every + 1).contains(&due), "one in {updates}: {c}");
}

/// `BAREMETAL_METAL_RT_HOLD`.
#[test]
fn a_held_frame_builds_nothing_and_its_rays_miss() {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    b.frame(ALLOW_UPDATE, sheet(&b, 0.0));
    let before = b.counts();
    refit::TEST_HOLDS.set(true);
    let held = b.frame(UPDATE, sheet(&b, 1.0));
    // One the title does not update is built all the same: it may never come again.
    b.submit(&[bottom(BOTTOM + 0x100, 0, vec![sheet(&b, 1.0)])]);
    refit::TEST_HOLDS.set(false);
    let after = b.counts();
    assert!(held.iter().all(|h| h.user != 5), "a ray met a held level");
    assert_eq!(
        [after.bottoms - before.bottoms, after.tops - before.tops],
        [1, 0]
    );
    let met = b.frame(UPDATE, sheet(&b, 2.0));
    let fresh = Bench::new().unwrap();
    assert_same(
        &met,
        &fresh.frame(ALLOW_UPDATE, sheet(&fresh, 2.0)),
        "after",
    );
}

/// The completion handler of every command buffer tells the watch, which counts only those of
/// submissions that trace rays.
#[test]
fn a_slow_or_failed_command_buffer_ends_refits() {
    let Some(b) = Bench::refitting() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let submit = || b.submit(&[bottom(BOTTOM, UPDATE, vec![sheet(&b, 1.0)])]);
    let off = || b.refits().full(refit::Why::Off);
    b.frame(ALLOW_UPDATE, sheet(&b, 1.0));
    refit::ended(u64::MAX, true, || true);
    (0..8).for_each(|_| drop(b.frame(UPDATE, sheet(&b, 1.0))));
    assert!(b.refits().refits > 0 && off() == 0, "{}", b.refits());
    // The last frame's trace has asked for a header: this one may trace, those after it do not.
    submit();
    refit::SLOW.store(0, Relaxed);
    (0..3).for_each(|_| submit());
    assert_eq!(off(), 0, "slow, but without rays");
    b.metal.structure_header(Some(TOP));
    submit();
    refit::SLOW.store(100_000_000, Relaxed);
    (0..3).for_each(|_| submit());
    assert_eq!(off(), 3, "one with rays was slow");
    let pause_ends = || refit::OFF_UNTIL.swap(0, Relaxed);
    assert_ne!(pause_ends(), u64::MAX, "a pause");
    submit();
    assert_eq!(off(), 3);
    refit::ended(0, true, || true);
    submit();
    assert_eq!((off(), pause_ends()), (4, u64::MAX), "one failed");
}

/// No GPU: `BEGUN` and the rest are this process's, and tests run one at a time.
#[test]
fn refits_pause_after_a_slow_command_buffer_a_few_times_a_session() {
    refit::TEST_PAUSE.set(Some(Some(60))); // whatever the environment says
    refit::BEGUN.store(true, Relaxed);
    refit::OFF_UNTIL.store(0, Relaxed);
    refit::PAUSED.store(0, Relaxed);
    let slow = || refit::ended(u64::MAX, false, || panic!("fixed pauses need no history"));
    refit::ended(1, false, || true);
    assert!(refit::may(true) && refit::may(false), "a quick one");
    for n in 1..=refit::PAUSES {
        slow();
        assert!(!refit::may(true) && !refit::may(false));
        slow();
        assert_eq!(refit::PAUSED.load(Relaxed), n, "one in a pause begins none");
        assert_ne!(refit::OFF_UNTIL.swap(0, Relaxed), u64::MAX);
        assert!(refit::may(true) && refit::may(false), "the pause is over");
    }
    slow();
    assert_eq!(
        refit::OFF_UNTIL.swap(0, Relaxed),
        u64::MAX,
        "once too often"
    );
    refit::PAUSED.store(0, Relaxed);

    // `BAREMETAL_METAL_RT_REFIT_PAUSE=0`
    refit::TEST_PAUSE.set(Some(Some(0)));
    for _ in 0..=refit::PAUSES {
        slow();
        refit::ended(0, true, || true);
        assert!(refit::may(true) && refit::may(false), "never off");
    }
    refit::TEST_PAUSE.set(None);
    refit::OFF_UNTIL.store(0, Relaxed);
    refit::PAUSED.store(0, Relaxed);
}

/// `BAREMETAL_METAL_RT_REFIT_PAUSE=grow`. No GPU, as above.
#[test]
fn growing_pauses_are_short_are_forgotten_and_end_refits_after_a_failure() {
    let off = || refit::OFF_UNTIL.load(Relaxed);
    let slow = |now, rays| refit::ended_at(now, None, 200_000_000, false, rays);
    let fresh = || {
        refit::OFF_UNTIL.store(0, Relaxed);
        refit::PAUSED.store(0, Relaxed);
    };
    fresh();
    slow(1000, false);
    assert_eq!(off(), 0, "a slow one without rays");
    // Each a second after the last pause: twice as long, 60 at most, the ninth for good.
    let mut now = 1000;
    for seconds in [5, 10, 20, 40, 60, 60, 60, 60] {
        slow(now, true);
        assert_eq!(off(), now + seconds);
        slow(now + 1, false);
        assert_eq!(off(), now + seconds, "without rays: no longer");
        slow(now + 1, true);
        assert_eq!(off(), now + 1 + seconds, "in the pause: longer, not another");
        now = off() + 1;
    }
    slow(now, true);
    assert_eq!(off(), u64::MAX, "once too often");
    // Those before are forgotten after so many seconds with refits, not a second earlier.
    fresh();
    (0..3).for_each(|n| slow(1000 + 50 * n, true));
    assert_eq!(off(), 1120);
    slow(1120 + refit::GROW[2] - 1, true);
    assert_eq!(off() - 1419, 40);
    let clean = off() + refit::GROW[2];
    slow(clean, true);
    assert_eq!(off(), clean + 5);
    // A failed one ends them at once, traced or not, in a pause or not, and nothing brings them back.
    for (now, rays) in [(clean + 1, true), (clean + 2000, false)] {
        refit::OFF_UNTIL.store(clean + 5, Relaxed);
        refit::ended_at(now, None, 0, true, rays);
        assert_eq!(off(), u64::MAX);
        slow(now + 10_000, true);
        assert_eq!(off(), u64::MAX);
    }
    fresh();
}

/// `BAREMETAL_ENCODE_THREAD`: a call its recorder does not answer ends the process. What is
/// refitted is the same as without it, round after round.
fn is_refitted_alike_on_the_encode_thread(rounds: u32) {
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let time = |t: usize| t as f32 * 0.05;
    let full: Vec<_> = (0..13)
        .map(|t| b.frame(UPDATE, sheet(&b, time(t))))
        .collect();
    let mut without = None;
    for round in 0..=rounds {
        // From the second on the encode thread makes the calls, then the passes as well.
        let live = 1 + (round.saturating_sub(1) % 3) as u8;
        let whole = (round > 0).then(|| rec::encode_submission::tests::Whole::at(live));
        let a = Bench::refitting().expect("as the one above");
        for (t, full) in full.iter().enumerate() {
            let flags = if t == 0 { ALLOW_UPDATE } else { UPDATE };
            let met = a.frame(flags, sheet(&a, time(t)));
            assert_same(&met, full, &format!("round {round}, update {t}"));
        }
        drop(whole);
        let c = a.refits();
        assert!(c.refits > 0 && c.full(refit::Why::Due) > 0, "{c}");
        let c = c.to_string();
        assert_eq!(c, *without.get_or_insert(c.clone()), "round {round}");
    }
}

#[test]
fn a_refit_made_on_the_encode_thread_hits_the_same() {
    is_refitted_alike_on_the_encode_thread(3);
}

#[test]
#[ignore = "the one above, two hundred times"]
fn refits_made_on_the_encode_thread_always_hit_the_same() {
    is_refitted_alike_on_the_encode_thread(200);
}

/// As in the game, which prepares a frame while the GPU is behind with those before it: here it is
/// held back by more frames than a level has full builds first. Nothing is refitted before a build
/// of it is known to have finished, and the rays of each frame hit what they hit in full builds.
#[test]
fn refits_made_ahead_of_the_gpu_hit_the_same() {
    const BEHIND: usize = 6;
    let (Some(a), Some(b)) = (Bench::refitting_too(4), Bench::new()) else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    // The wait for the gate is no slow command buffer.
    refit::SLOW.store(u64::MAX, Relaxed);
    let gate = a.metal.create_fence(0).unwrap();
    let ops = |b: &Bench, t: usize| {
        let g = sheet_at(b, t as f32 * 0.05, 0x1000 + 0x400 * (t % 8));
        // Side by side, none at another's depth. The camera moves, and the title gives them in
        // another order each frame.
        let mut all: Vec<_> = (0..40u32)
            .map(|i| {
                let [x, y] = [i % 8, i / 8].map(|k| k as f32 * 1.1);
                let at = [x + 0.0037 - t as f32 * 0.01, y + 0.0021, i as f32];
                let mut d = instance(at, i + 1, 0xFF, 3 * i, BOTTOM);
                for k in [0, 5, 10] {
                    d[k] = 0.125f32.to_bits();
                }
                d
            })
            .collect();
        all.rotate_left(t * 7 % 40);
        let flags = if t == 0 { ALLOW_UPDATE } else { UPDATE };
        [bottom(BOTTOM, flags, vec![g]), top(TOP, all)]
    };
    // First, since a submission that is waited for waits for all there are.
    let full: Vec<_> = (0..200)
        .map(|t| {
            b.submit(&ops(&b, t));
            b.trace(Some(TOP), &grid())
        })
        .collect();
    let mut behind = VecDeque::new();
    set_encode_thread(Some(true));
    for t in 0..200 + BEHIND {
        if t >= BEHIND {
            let ended = t - BEHIND;
            a.metal.signal(&gate, ended as u64 + 1);
            let (cb, out): (Retained<ProtocolObject<dyn MTLCommandBuffer>>, RawBuffer) =
                behind.pop_front().expect("frames in flight");
            end(&cb);
            let full = &full[ended];
            assert!(full.iter().filter(|h| h.distance > 0.0).count() > 100);
            for (i, (met, full)) in hits(&out, 400).iter().map(numbered).zip(full).enumerate() {
                // On an edge that two triangles share, either may be the one.
                let near = Hit {
                    distance: full.distance,
                    primitive: full.primitive,
                    ..met
                };
                assert!(
                    near == *full && (met.distance - full.distance).abs() < 1e-3,
                    "frame {ended}, ray {i}: {met:?} {full:?}"
                );
            }
        }
        if t < 200 {
            a.send(a.prepare(&ops(&a, t)), &[(&gate, t as u64 + 1)]);
            behind.push_back(a.shoot(Some(TOP), &grid()));
        }
        if t < BEHIND {
            let made = [a.refits().refits, a.counts().top_refits];
            assert_eq!(made, [0; 2], "frame {t}: nothing has been built yet");
        }
    }
    set_encode_thread(None);
    refit::SLOW.store(100_000_000, Relaxed);
    let (bottoms, tops) = (a.refits(), a.counts().top_refits);
    println!("{bottoms}, {tops} of 200 top levels refitted");
    let enough = if refits_tops(&a) { tops > 140 } else { tops == 0 };
    assert!(bottoms.refits > 150 && enough, "{bottoms} {tops}");

    // The encode thread was refused an encoder: the command buffer ends well, but built nothing.
    let mut made = ops(&a, 0);
    if let StructureOp::Build(job) = &mut made[1] {
        job.dest += 0x100;
    }
    let made = a.prepare(&made);
    let p = made.downcast_ref::<Prepared>().unwrap();
    p.lost.store(true, Relaxed);
    let (built, report) = (p.built.first().cloned(), p.report.clone());
    assert_eq!(built.is_some(), refits_tops(&a));
    a.send(made, &[]);
    end(&a.shoot(None, &grid()).0);
    a.hear();
    assert_eq!(report.get().map(|words| words.len()), Some(0));
    assert!(built.is_none_or(|b| !b.load(Relaxed)));
}

#[test]
fn what_a_refit_cannot_follow_is_built_in_full() {
    use refit::Why;
    let (Some(a), Some(b)) = (Bench::refitting(), Bench::new()) else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    // One frame on both, and the refits and full builds for `why` it took.
    let frame = |flags, make: &dyn Fn(&Bench) -> Geometry, why, what: &str| {
        let before = a.refits();
        let met = a.frame(flags, make(&a));
        let after = a.refits();
        (
            assert_same(&met, &b.frame(flags, make(&b)), what),
            [
                after.refits - before.refits,
                after.full(why) - before.full(why),
            ],
        )
            .1
    };
    let plain = |b: &Bench| sheet(b, 1.0);
    // To the start of a round: what comes next is refitted, if a refit can follow it.
    let settle = || {
        let due = a.refits().full(Why::Due);
        for _ in 0..20 {
            a.frame(UPDATE, plain(&a));
            if a.refits().full(Why::Due) > due {
                break;
            }
        }
        assert_eq!(frame(UPDATE, &plain, Why::Due, "settled"), [1, 0]);
    };
    a.frame(ALLOW_UPDATE, plain(&a));
    settle();

    // Other index bytes at the same address: seen by the pass of the update that has them.
    let turned = |b: &Bench| {
        let g = plain(b);
        let ib: Vec<[u32; 6]> = (0..64)
            .rev()
            .map(|i| i + i / 8)
            .map(|v| [v, v + 1, v + 10, v, v + 10, v + 9])
            .collect();
        b.put(0, &ib);
        g
    };
    a.frame(UPDATE, turned(&a));
    assert_eq!(frame(UPDATE, &turned, Why::Indices, "indices"), [0, 1]);
    assert_eq!(frame(UPDATE, &turned, Why::Indices, "after"), [1, 0]);
    a.frame(UPDATE, plain(&a));
    settle();

    // The same indices at another address: seen by the update itself.
    let elsewhere = |b: &Bench| Geometry {
        ib: b.put(0x4000, &sheet_indices()),
        ..plain(b)
    };
    assert_eq!(frame(UPDATE, &elsewhere, Why::Shape, "address"), [0, 1]);
    settle();

    let fewer = |b: &Bench| Geometry {
        indices: 300,
        ..plain(b)
    };
    assert_eq!(frame(UPDATE, &fewer, Why::Shape, "count"), [0, 1]);
    settle();

    // The last build had to be made to allow it.
    assert_eq!(frame(0, &plain, Why::NotAsked, "a build"), [0, 1]);
    assert_eq!(frame(UPDATE, &plain, Why::New, "not allowed"), [0, 1]);
    settle();

    // An update of another structure.
    let from = |source| {
        let level = Level::Bottom(vec![plain(&a)]);
        StructureOp::Build(Job {
            dest: BOTTOM,
            flags: UPDATE,
            source,
            level,
        })
    };
    a.submit(&[from(Some(BOTTOM + 1)), from(None)]);
    assert_eq!(a.refits().full(Why::Source), 2);
    settle();

    // A submission that was dropped.
    let update = || a.prepare(&[bottom(BOTTOM, UPDATE, vec![plain(&a)])]);
    let made = update();
    let builds = &made.downcast_ref::<Prepared>().unwrap().stages[0];
    assert!(
        builds.len() == 1 && builds[0].refit,
        "Metal is told to refit"
    );
    drop(made);
    assert_eq!(frame(UPDATE, &plain, Why::New, "dropped"), [0, 1]);
    settle();
    // One dropped once another update was made over it.
    let made = update();
    a.submit(&[bottom(BOTTOM, UPDATE, vec![plain(&a)])]);
    drop(made);
    assert_eq!(frame(UPDATE, &plain, Why::Lost, "lost"), [0, 1]);
    settle();

    // Vertices that no pass reads.
    let raw = |b: &Bench| {
        let half = [[0u16, 0, 0, 0], [0x4400, 0, 0, 0], [0, 0x4400, 0, 0]];
        let ib = b.put(0x800, &[0u32, 1, 2]);
        geometry([42, 10], 3, 3, ib, b.put(0x3000, &half), 8, 12)
    };
    a.frame(UPDATE, raw(&a));
    assert_eq!(frame(UPDATE, &raw, Why::Format, "raw"), [0, 1]);

    // A corner missing from the first builds would stay missing: full builds until one has it.
    let torn = |b: &Bench| {
        let g = plain(b);
        b.put(0x1000 + 40 * 12, &[f32::NAN; 3]);
        g
    };
    a.frame(UPDATE, torn(&a));
    for _ in 0..6 {
        assert_eq!(frame(UPDATE, &torn, Why::Due, "torn"), [0, 0]);
    }
    assert_eq!(frame(UPDATE, &torn, Why::Dropped, "torn"), [0, 1]);
    assert_eq!(frame(UPDATE, &plain, Why::Dropped, "mended"), [0, 1]);
    assert_eq!(frame(UPDATE, &plain, Why::Due, "whole"), [1, 0]);
    // One that goes bad in a refit is at the mesh's origin there, and the next build is full.
    let met = a.frame(UPDATE, torn(&a));
    let g = plain(&b);
    b.put(0x1000 + 40 * 12, &[0.0f32; 3]);
    assert_same(&met, &b.frame(UPDATE, g), "at the origin");
    assert_eq!(frame(UPDATE, &plain, Why::Dropped, "healed"), [0, 1]);
    assert_eq!(frame(UPDATE, &plain, Why::Due, "whole again"), [1, 0]);
}

/// `hit` with the title's numbers, as a ray program reads them (`Bounds::seated`).
fn numbered(hit: &Hit) -> Hit {
    Hit {
        instance: (hit.user >> 16 & 0xFF00) | hit.contribution >> 24,
        user: hit.user & 0xFF_FFFF,
        contribution: hit.contribution & 0xFF_FFFF,
        ..*hit
    }
}

/// Whether top levels are refitted here at all ([`Structures::hardware`]).
fn refits_tops(b: &Bench) -> bool {
    b.metal.structures().unwrap().borrow().hardware
}

/// The title has five top levels in a call, refitted from the second frame on where rays are traced
/// in hardware. In software (an M1 Max, macOS 27.3) Apple's encoder crashes in the third such refit
/// it is given. Everywhere each level is hit as one built in full.
#[test]
fn several_top_levels_of_a_call_are_refitted() {
    const TOPS: u64 = 5;
    refit::BEGUN.store(false, Relaxed);
    refit::OFF_UNTIL.store(0, Relaxed);
    refit::hold_refits(false, false, false, false, false);
    let (Some(a), Some(b)) = (Bench::of(1 << 20, 4), Bench::new()) else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let at = |n: u64| TOP + 0x100 * n;
    for frame in 0..3 {
        let [met, full] = [&a, &b].map(|b| {
            let corners = [[0.0f32; 3], [0.9, 0.0, 0.0], [0.0, 0.9, 0.0]];
            let vb = b.put(0, &corners);
            let mut ops = vec![bottom(BOTTOM, 0, vec![geometry([0, 6], 0, 3, 0, vb, 12, 0)])];
            ops.extend((0..TOPS).map(|n| {
                let place = |i: u32| {
                    // No ray of the grid comes nearer to an edge than 0.0035.
                    let x = i as f32 + 0.015 + 0.010 * (frame * TOPS + n) as f32;
                    instance([x, n as f32, 1.0], i + 1, 0xFF, 0, BOTTOM)
                };
                top(at(n), (0..8).map(place).collect())
            }));
            b.submit(&ops);
            b.hear();
            [0, 1, 2, 3, 4].map(|n| b.trace(Some(at(n)), &grid()))
        });
        for (n, (met, full)) in met.iter().zip(&full).enumerate() {
            assert!(full.iter().any(|h| h.distance > 0.0), "frame {frame}, level {n}: hits");
            for (i, (a, b)) in met.iter().map(numbered).zip(full).enumerate() {
                let near = Hit { distance: b.distance, ..a };
                let same = near == *b && (a.distance - b.distance).abs() < 1e-4;
                assert!(same, "frame {frame}, level {n}, ray {i}: {a:?} {b:?}");
            }
        }
        let refits = if refits_tops(&a) { frame * TOPS } else { 0 };
        assert_eq!(a.counts().top_refits, refits, "frame {frame}");
    }
}

/// `BAREMETAL_METAL_RT_TOP_REFIT`: while instances keep their seats a top level is refitted, over
/// bottom levels built again under it, and rays hit what they hit in one built for the same
/// instances: after all moved a little, after a few went, came or were given another place, bottom
/// level, ID or mask. The steps are those of WinMac's test (sahib453/WinMac, GPL-3.0-or-later),
/// crates/winmac-gpu/src/metal/tests.rs.
#[test]
fn a_top_level_refitted_for_its_new_instances_hits_what_a_full_build_does() {
    const SQUARES: u64 = BOTTOM;
    const TRIANGLES: u64 = BOTTOM + 0x100;
    refit::BEGUN.store(false, Relaxed);
    refit::OFF_UNTIL.store(0, Relaxed);
    refit::hold_refits(false, false, false, false, false);
    let (Some(a), Some(b)) = (Bench::of(1 << 20, 4), Bench::new()) else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    let rays: Vec<_> = (0..64 * 56)
        .map(|i| [(i % 64) as f32, (i / 64) as f32])
        .map(|[x, y]| [x * 0.2631 + 0.013, y * 0.2573 + 0.017])
        .collect();
    let level = |b: &Bench, dest: u64, corners: &[[f32; 3]]| {
        let (n, vb) = (
            corners.len() as u32,
            b.put((dest - BOTTOM) as usize, corners),
        );
        bottom(dest, 0, vec![geometry([0, 6], 0, n, 0, vb, 12, 0)])
    };
    let mut turn = 0;
    let mut step = |what: &str, instances: &[[u32; 16]], refit: bool| {
        turn += 1;
        let s = 0.7 + turn as f32 * 0.01;
        let before = a.counts().top_refits;
        let [met, full] = [&a, &b].map(|b| {
            let square = [
                [0.0; 3],
                [s, 0.0, 0.0],
                [0.0, s, 0.0],
                [s, 0.0, 0.0],
                [s, s, 0.0],
                [0.0, s, 0.0],
            ];
            b.submit(&[
                level(b, SQUARES, &square),
                level(b, TRIANGLES, &square[..3]),
                top(TOP, instances.to_vec()),
            ]);
            b.hear();
            b.trace(Some(TOP), &rays)
        });
        assert_eq!(
            a.counts().top_refits - before,
            u64::from(refit && refits_tops(&a)),
            "{what}: a refit or not"
        );
        // By their places 846 rays meet one in the step with the fewest.
        assert!(
            full.iter().filter(|h| h.distance > 0.0).count() > 500,
            "{what}: hits"
        );
        for (i, (a, b)) in met.iter().map(numbered).zip(&full).enumerate() {
            let near = Hit {
                distance: b.distance,
                ..a
            };
            let same = near == *b && (a.distance - b.distance).abs() < 1e-4;
            assert!(same, "{what}, ray {i}: {a:?} {b:?}");
        }
    };
    let at = |d: &mut [u32; 16], by: [f32; 3]| {
        for (k, by) in by.into_iter().enumerate() {
            d[4 * k + 3] = (f32::from_bits(d[4 * k + 3]) + by).to_bits();
        }
    };
    // No two at one depth, so that the closest is never a matter of order.
    let one = |i: u32, [x, y, z]: [f32; 3], bottom| {
        instance([x, y, z + i as f32 * 1e-3], i + 1, 0xFF, 3 * i, bottom)
    };
    let mut all: Vec<_> = (0..200u32)
        .map(|i| (i, [(i % 16) as f32, (i / 16) as f32, (i % 7) as f32]))
        .map(|(i, at)| one(i, at, if i % 3 == 0 { TRIANGLES } else { SQUARES }))
        .collect();
    // One of all zeros, as the title has some: what comes to it later is hit all the same.
    let zeros = instance([0.0; 3], 61, 0xFF, 7, SQUARES);
    let real = std::mem::replace(&mut all[60], zeros);
    all[60][..12].fill(0);
    step("the first build", &all, false);
    all[60] = real;
    for (i, d) in all.iter_mut().enumerate() {
        at(d, [0.1 * (i % 5) as f32, 0.0, 0.0]);
    }
    step("all moved a little", &all, true);
    all.truncate(199);
    step("one went", &all, true);
    for d in &mut all {
        at(d, [0.7, 0.9, 1.5]);
    }
    all.reverse();
    all.swap(3, 150);
    step("the camera moved, and another order", &all, true);
    all.push(one(500, [2.3, 13.5, 3.0], SQUARES));
    all[20] = one(700, [9.5, 13.2, 9.0], TRIANGLES);
    all[40][12] &= 0x00FF_FFFF;
    all[41][12] = 900 | 0xFF << 24;
    step(
        "one came, one elsewhere, one masked out, one with another ID",
        &all,
        true,
    );
    step("due after four refits", &all, false);
    for d in all.iter_mut().take(40) {
        at(d, [0.0, 9.0, 0.0]);
    }
    step("forty moved nine metres", &all, false);
    all.extend((0..90).map(|i| {
        one(
            1000 + i,
            [(i % 16) as f32 + 0.2, (i / 16) as f32 + 0.4, 20.0],
            SQUARES,
        )
    }));
    step("more than there is room for", &all, false);
    let many = all.clone();
    all.truncate(150);
    step("half of them went", &all, false);
    all.extend_from_slice(&many[150..]);
    all.extend((0..60).map(|i| one(2000 + i, [(i % 16) as f32 + 0.3, 12.0, 30.0], TRIANGLES)));
    step("more than ever", &all, false);
    step("and again", &all, true);

    refit::hold_refits(false, true, false, false, false);
    step("an A/B phase holds refits back", &all, false);
    refit::hold_refits(false, false, false, false, false);
    step("the next lets go, and nothing stands to refit", &all, false);
    step("and again", &all, true);
    refit::ended(0, true, || true);
    step("after a command buffer that failed", &all, false);
    refit::OFF_UNTIL.store(0, Relaxed);
}

/// Prints what refits cost this thread, against a hash of the index bytes on it.
#[test]
#[ignore = "a measurement"]
fn what_refits_cost_the_cpu() {
    let (Some(a), Some(b)) = (Bench::refitting(), Bench::new()) else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    for (name, b) in [("full builds", &b), ("refits", &a)] {
        let (mut cpu, mut gpu) = (Vec::new(), Vec::new());
        for t in 0..60 {
            let g = sheet(b, t as f32 * 0.05);
            let ops: Vec<_> = (0..40)
                .map(|k| bottom(0x20_0000 + 0x100 * k, UPDATE, vec![g]))
                .collect();
            let from = std::time::Instant::now();
            let made = b.prepare(&ops);
            cpu.push(from.elapsed().as_secs_f64() * 1e3);
            b.metal.submitting_structures(&b.queue);
            let cb = b.queue.0.commandBuffer().unwrap();
            let order = Order::new(&b.metal.dev, false);
            b.metal
                .encode_structures(&cb, &*made, Some(&order))
                .unwrap();
            gpu.push(run(&cb));
        }
        let median = |ms: &mut [f64]| {
            ms.sort_by(f64::total_cmp);
            ms[ms.len() / 2]
        };
        println!(
            "{name}: forty levels prepared in {:.3} ms, {:.3} ms on the GPU",
            median(&mut cpu[10..]),
            median(&mut gpu[10..])
        );
    }
    println!("{}", a.refits());
    let indices = vec![0x1234_5678_9ABCu64; (5 << 20) / 4 / 8];
    let from = std::time::Instant::now();
    let hash = indices.iter().fold(0u64, |hash, word| {
        (hash ^ word)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29)
    });
    let ms = from.elapsed().as_secs_f64() * 1e3;
    println!("1.25 MB of indices hashed in {ms:.3} ms ({hash:x})");
}

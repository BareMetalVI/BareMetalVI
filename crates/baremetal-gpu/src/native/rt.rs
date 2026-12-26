//! `BAREMETAL_METAL_RT`: the title's calls into its ray-tracing structure builder, read at the
//! call into what the backend builds beside the title's own structures (`Cmd::Structures`).
//! Nothing here answers the title: its builder still runs, but for what [`super::bvh_skip`] leaves out.
//!
//! The descriptions are the console's, not D3D12's: 80 bytes a build, 48 a rehydrate, 56 a
//! geometry with formats of its own.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/rt.rs and
//! bvh.rs.

use super::host::{DescriptorBackend, NativeHost};
use super::list::{Cmd, Root};
use crate::object::This;
use baremetal_backend::resources::HeapKind;
use baremetal_backend::structures::{
    Geometry, Job, Level, PERFORM_UPDATE, QUANTISED_HEADER, Refusal, StructureOp,
};
use baremetal_metal::frame_time::{self, Metric, Timer};
use baremetal_metal::gfx::structures as metal;
use baremetal_shader::RootType;
use baremetal_shader::emit::UserData;
use baremetal_shader::emit::queries::{SLOT_PLACES, STRUCTURES};
use std::rc::Rc;

/// Whether `BAREMETAL_METAL_RT` is on.
pub fn on() -> bool {
    metal::on()
}

/// Geometries of one bottom level, instances of one top level and descriptions of one call at
/// most.
const MOST_GEOMETRIES: u32 = 5000;
const MOST_INSTANCES: u32 = 1 << 20;
pub(super) const MOST_DESCRIPTIONS: u32 = 4096;

const BUILD_DESC: u64 = 80;
const REHYDRATE_DESC: u64 = 48;

/// `N` bytes of title memory as dwords; `None` if they cannot be read.
pub(super) fn read<const N: usize>(at: u64) -> Option<[u32; N]> {
    let mut words = [[0u32; 1]; N];
    (at != 0 && read_into(at, &mut words)).then(|| words.map(|[w]| w))
}

pub(super) fn read_into<const N: usize>(at: u64, out: &mut [[u32; N]]) -> bool {
    // SAFETY: the bytes of plain dwords, any value of which is valid.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), size_of_val(out)) };
    super::safe_read(at as *const u8, bytes)
}

pub(super) fn quad(words: &[u32], at: usize) -> u64 {
    u64::from(words[at]) | u64::from(words[at + 1]) << 32
}

/// The bytes of one component and of one vertex of a DXGI format the builder takes.
fn vertex_bytes(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        6 => (4, 12),
        16 => (4, 8),
        24 => (4, 4),
        10 | 13 | 11 => (2, 8),
        34 | 37 | 35 => (2, 4),
        28 | 31 => (1, 4),
        49 | 51 => (1, 2),
        _ => return None,
    })
}

/// The bytes of an index buffer in the console's packed format (53): a 12-byte header whose
/// first dword's low 17 bits count 16-byte block records and whose second counts triangle
/// dwords, those, then 16-bit indices, which a block record places and a triangle's dword up to
/// 254 bytes further. Block records that cannot be read count as the format's furthest.
fn packed_indices(ib: u64) -> Option<u64> {
    let [blocks, triangles] = read::<2>(ib)?;
    let blocks = blocks & 0x1_FFFF;
    let mut records = vec![[0u32; 4]; blocks as usize];
    let read = !records.is_empty() && read_into(ib + 12, &mut records);
    let furthest = records
        .iter()
        .filter(|_| read)
        .map(|r| u64::from((r[0] << 2) & 0x1_0000 | r[1] & 0xFFFF))
        .max()
        .unwrap_or(0x1_FFFF);
    Some(12 + 16 * u64::from(blocks) + 4 * u64::from(triangles) + 2 * furthest + 256 + 4)
}

/// The 56-byte geometry description at `at`: type, flags, transform, index and vertex formats
/// and counts, index and vertex buffers, stride (15 bits; bit 15 swaps corners 0 and 2).
fn geometry(at: u64) -> Result<Geometry, Refusal> {
    let d = read::<14>(at).ok_or(Refusal::Unreadable)?;
    if d[0] != 0 {
        return Err(Refusal::Procedural);
    }
    let (index_format, vertex_format, indices, vertices) = (d[4], d[5], d[6], d[7]);
    let (transform, ib, vb) = (quad(&d, 2), quad(&d, 8), quad(&d, 10));
    let stride = u64::from(d[12] & 0x7FFF);
    let (component, bytes) = vertex_bytes(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertices > 0 && !stride.is_multiple_of(component) {
        return Err(Refusal::Alignment);
    }
    if vertices > 0 && vertex_format == 16 {
        let header = vb
            .checked_sub(QUANTISED_HEADER)
            .ok_or(Refusal::Unreadable)?;
        read::<8>(header).ok_or(Refusal::Unreadable)?;
    }
    let index_len = match index_format {
        0 => 0,
        57 => u64::from(indices) * 2,
        42 => u64::from(indices) * 4,
        53 if vertices > 0 => packed_indices(ib).ok_or(Refusal::Unreadable)?,
        53 => 0,
        _ => return Err(Refusal::IndexFormat),
    };
    let transform = match transform {
        0 => None,
        at => Some(
            read::<12>(at)
                .ok_or(Refusal::Unreadable)?
                .map(f32::from_bits),
        ),
    };
    Ok(Geometry {
        opaque: d[1] & 1 != 0,
        index_format,
        vertex_format,
        indices,
        vertices,
        ib,
        vb,
        stride,
        swap: d[12] & 0x8000 != 0,
        vertex_len: vertices
            .checked_sub(1)
            .map_or(0, |last| u64::from(last) * stride + bytes),
        index_len,
        transform,
    })
}

/// The structure that the 24 bytes of inputs at `inputs` describe (level, flags, count, layout,
/// descriptions), to be named `dest`.
fn job(dest: u64, inputs: u64) -> Result<Job, Refusal> {
    let i = read::<6>(inputs).ok_or(Refusal::Unreadable)?;
    let (top, flags, count, descs) = (i[0] == 0, i[1] & 0x3F, i[2], quad(&i, 4));
    if count > 0 && i[3] != 0 {
        return Err(Refusal::Layout);
    }
    if count > if top { MOST_INSTANCES } else { MOST_GEOMETRIES } {
        return Err(Refusal::TooMany);
    }
    let level = if top {
        let mut instances = vec![[0u32; 16]; count as usize];
        if count > 0 && (descs == 0 || !read_into(descs, &mut instances)) {
            return Err(Refusal::Unreadable);
        }
        Level::Top(instances)
    } else {
        Level::Bottom(
            (0..u64::from(count))
                .map(|k| geometry(descs + k * 56))
                .collect::<Result<_, _>>()?,
        )
    };
    Ok(Job {
        dest,
        flags,
        source: None,
        level,
    })
}

/// The builds of `count` descriptions `step` bytes apart: a destination, then the inputs.
pub(super) fn builds(count: u32, descs: u64, step: u64) -> Vec<StructureOp> {
    let mut ops = Vec::new();
    for at in (0..u64::from(count.min(MOST_DESCRIPTIONS))).map(|k| descs + k * step) {
        let Some(dest) = read::<2>(at).map(|d| quad(&d, 0)).filter(|&d| d != 0) else {
            continue;
        };
        ops.push(match job(dest, at + 8) {
            Ok(mut job) => {
                if step == BUILD_DESC && job.flags & PERFORM_UPDATE != 0 {
                    job.source = read::<2>(at + 0x20)
                        .map(|d| quad(&d, 0))
                        .filter(|&s| s != 0);
                }
                StructureOp::Build(job)
            }
            Err(why) => {
                metal::refused(why);
                StructureOp::End(dest)
            }
        });
    }
    ops
}

/// Where in `cmds` the last call's structures stand, if nothing but barriers follows them.
fn last_structures<B: DescriptorBackend>(cmds: &[Cmd<B>]) -> Option<usize> {
    let at = cmds
        .iter()
        .rposition(|c| !matches!(c, Cmd::Barrier(..)))?;
    matches!(cmds[at], Cmd::Structures(_)).then_some(at)
}

/// Ahead of one of the builder's own calls on `list`: the call its structures can join. What is
/// recorded between the two is then barriers and this call's own dispatches, and none of it writes
/// what the call reads, so both are built in the first one's place, in fewer encoders.
pub fn last_call(list: u64) -> Option<usize> {
    super::glue::with_list(list as This, |_, l| last_structures(&l.list.cmds)).flatten()
}

fn join<B: DescriptorBackend>(cmds: &mut Vec<Cmd<B>>, after: Option<usize>, ops: Vec<StructureOp>) {
    if let Some(Cmd::Structures(last)) = after.and_then(|at| cmds.get_mut(at)) {
        Rc::make_mut(last).extend(ops);
        frame_time::count(Metric::RtJoined, 1);
    } else {
        cmds.push(Cmd::Structures(ops.into()));
    }
}

fn record(list: u64, after: Option<usize>, ops: Vec<StructureOp>) {
    if !ops.is_empty() {
        super::hit_shading::structure_built();
        super::glue::with_list(list as This, |_, l| join(&mut l.list.cmds, after, ops));
    }
}

/// `after` is [`last_call`]'s answer here and below. After the title's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`.
pub fn built(list: u64, after: Option<usize>, count: u32, descs: u64) {
    let _read = Timer::counted(Metric::RtRead, Metric::RtCalls);
    record(list, after, builds(count, descs, BUILD_DESC));
}

/// After `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs, cpu)`: full
/// builds from the descriptions' inputs.
pub fn rehydrated(list: u64, after: Option<usize>, count: u32, descs: u64) {
    let _read = Timer::counted(Metric::RtRead, Metric::RtCalls);
    record(list, after, builds(count, descs, REHYDRATE_DESC));
}

/// After `CopyRaytracingAccelerationStructure(list, dest, source, mode)`, whatever the mode: a
/// clone and a compaction both name the source's structure.
pub fn copied(list: u64, after: Option<usize>, dest: u64, source: u64) {
    let _read = Timer::counted(Metric::RtRead, Metric::RtCalls);
    record(list, after, vec![StructureOp::Copy { dest, source }]);
}

/// The root SRVs `t248` to `t251 space1` of a program that traces host structures, and the kind of
/// the user-data dword that names the title's view for each (`STRUCTURE_VIEW + k` for `t248 + k`):
/// its slot is the root parameter of the descriptor table, its dword where in the table the view
/// stands. WinMac's numbers; the shader side has them in `emit`.
const STRUCTURE_SLOT: u8 = 248;
const STRUCTURE_VIEW: u32 = 0x4c41_0105;

/// The root SRV of the structure that user-data dword `u` names a view for.
pub(super) fn structure_slot(u: &UserData) -> Option<u8> {
    let RootType::Other(kind) = u.root else {
        return None;
    };
    kind.checked_sub(STRUCTURE_VIEW)
        .filter(|&k| k < 4)
        .map(|k| STRUCTURE_SLOT + k as u8)
}

/// The dword of `user_data` that names the structure bound at root SRV `slot`: as a structure, or
/// four slots lower as the raw buffer that says where its triangles are (`emit::queries::SLOT_PLACES`).
pub(super) fn structure_of(user_data: &[UserData], slot: u8) -> Option<&UserData> {
    let k = slot
        .checked_sub(SLOT_PLACES)
        .filter(|&k| k < 2 * STRUCTURES)?
        % STRUCTURES;
    user_data
        .iter()
        .find(|u| structure_slot(u) == Some(STRUCTURE_SLOT + k))
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// The title address of the structure whose view stands `dword` dwords into the descriptor
    /// table of root parameter `slot`.
    pub(super) fn structure_address(
        &self,
        root: &[Option<Root<B>>],
        slot: usize,
        dword: u32,
    ) -> Option<u64> {
        let Some(Some(Root::Table(heap, start))) = root.get(slot) else {
            return None;
        };
        let index = start + dword as usize * 4 / Self::step(HeapKind::Resource) as usize;
        if heap.kind != HeapKind::Resource || index >= heap.count {
            return None;
        }
        super::descriptors::structure_location(&self.entry_view_of(heap, index)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::View;
    use baremetal_backend::backend::BarrierBefore;

    fn at<T>(words: &[T]) -> u64 {
        words.as_ptr() as u64
    }

    fn halves(v: u64) -> [u32; 2] {
        [v as u32, (v >> 32) as u32]
    }

    /// A geometry description: (index format, vertex format), (indices, vertices), buffers.
    fn desc(
        transform: u64,
        formats: [u32; 2],
        counts: [u32; 2],
        ib: u64,
        vb: u64,
        stride: u64,
    ) -> Vec<u32> {
        let mut d = vec![0, 1];
        d.extend(halves(transform));
        d.extend(formats);
        d.extend(counts);
        for q in [ib, vb, stride] {
            d.extend(halves(q));
        }
        assert_eq!(d.len() * 4, 56);
        d
    }

    fn inputs(kind: u32, flags: u32, count: u32, layout: u32, descs: u64) -> Vec<u32> {
        let mut i = vec![kind, flags, count, layout];
        i.extend(halves(descs));
        i
    }

    #[test]
    fn a_geometry_gives_the_bytes_a_build_reads_and_its_transform() {
        let transform = [
            1.0f32, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0,
        ];
        let g = geometry(at(&desc(
            at(&transform),
            [57, 6],
            [30, 100],
            0x1000,
            0x2000,
            0x1_0000 | 20,
        )))
        .unwrap();
        assert_eq!(
            (g.vertex_len, g.index_len, g.triangles(), g.stride),
            (99 * 20 + 12, 60, 10, 20)
        );
        assert_eq!(
            (g.transform, g.swap, g.opaque),
            (Some(transform), false, true)
        );
        let g = geometry(at(&desc(
            0,
            [42, 10],
            [30, 100],
            0x1000,
            0x2000,
            0x8000 | 8,
        )))
        .unwrap();
        assert_eq!((g.vertex_len, g.index_len, g.swap), (99 * 8 + 8, 120, true));
        // No indices: a third of the vertices; no vertices: nothing.
        assert_eq!(
            geometry(at(&desc(0, [0, 6], [0, 100], 0, 0x2000, 12)))
                .unwrap()
                .triangles(),
            33
        );
        let g = geometry(at(&desc(0, [57, 6], [30, 0], 0x1000, 0, 12))).unwrap();
        assert_eq!((g.vertex_len, g.triangles()), (0, 0));
    }

    #[test]
    fn what_no_build_takes_is_refused_by_why() {
        let refused = |d: Vec<u32>| geometry(at(&d)).unwrap_err();
        assert_eq!(
            refused(desc(0, [57, 41], [30, 100], 0x1000, 0x2000, 12)),
            Refusal::VertexFormat
        );
        assert_eq!(
            refused(desc(0, [62, 6], [30, 100], 0x1000, 0x2000, 12)),
            Refusal::IndexFormat
        );
        assert_eq!(
            refused(desc(0, [57, 6], [30, 100], 0x1000, 0x2000, 13)),
            Refusal::Alignment
        );
        assert_eq!(
            refused(desc(0x10, [57, 6], [30, 100], 0x1000, 0x2000, 12)),
            Refusal::Unreadable
        );
        assert_eq!(
            refused(desc(0, [53, 6], [30, 100], 0x10, 0x2000, 12)),
            Refusal::Unreadable
        );
        assert_eq!(
            refused(desc(0, [57, 16], [30, 100], 0x1000, 16, 8)),
            Refusal::Unreadable
        );
        let mut procedural = desc(0, [57, 6], [30, 100], 0x1000, 0x2000, 12);
        procedural[0] = 1;
        assert_eq!(refused(procedural), Refusal::Procedural);
        let refused = |i: Vec<u32>| job(0xAA00, at(&i)).unwrap_err();
        assert_eq!(refused(inputs(1, 0, 3, 1, 0x40)), Refusal::Layout);
        assert_eq!(refused(inputs(0, 0, 3, 0, 0x10)), Refusal::Unreadable);
        assert_eq!(
            refused(inputs(1, 0, MOST_GEOMETRIES + 1, 0, 0x40)),
            Refusal::TooMany
        );
    }

    #[test]
    fn a_packed_index_buffer_is_sized_from_its_header_and_every_block_record() {
        let packed = |bases: &[u32], words: u32| {
            let mut b = vec![bases.len() as u32 | 0xABC0_0000, words, 0];
            for base in bases {
                b.extend([(base >> 16 & 1) << 14, base & 0xFFFF, 0, 0]);
            }
            packed_indices(at(&b))
        };
        assert_eq!(packed(&[0], 10), Some(12 + 16 + 40 + 260));
        assert_eq!(packed(&[], 10), Some(12 + 40 + 2 * 0x1_FFFF + 260));
        assert_eq!(
            packed(&[0, 0x1_2345, 300], 7),
            Some(12 + 48 + 28 + 2 * 0x1_2345 + 260)
        );
        assert_eq!(packed_indices(0x10), None);
    }

    #[test]
    fn a_shader_names_the_structures_it_traces_by_user_data() {
        let dword = |root| UserData {
            index: 0,
            slot: 1,
            root,
            dword: 8,
        };
        assert_eq!(
            structure_slot(&dword(RootType::Other(STRUCTURE_VIEW + 3))),
            Some(251)
        );
        assert_eq!(
            structure_slot(&dword(RootType::Other(STRUCTURE_VIEW + 4))),
            None
        );
        assert_eq!(structure_slot(&dword(RootType::Table)), None);
        let named = [
            dword(RootType::Table),
            dword(RootType::Other(STRUCTURE_VIEW + 1)),
        ];
        let slots: Vec<u8> = (0..=255)
            .filter(|&s| structure_of(&named, s).is_some())
            .collect();
        assert_eq!(
            slots,
            [245, 249],
            "the structure and the raw buffer of its triangles"
        );
        let mut d = [0u32; 10];
        (d[1], d[4], d[5]) = (11, 0x1000, 2);
        assert_eq!(
            crate::native::descriptors::structure_location(&View::Shader(0, Some(d))),
            Some(0x2_0000_1000)
        );
        d[1] = 1;
        assert_eq!(
            crate::native::descriptors::structure_location(&View::Shader(0, Some(d))),
            None
        );
    }

    #[test]
    fn a_call_joins_the_one_before_it_past_barriers_only() {
        type Cmds = Vec<Cmd<baremetal_metal::metal::Metal>>;
        let mut cmds: Cmds = Vec::new();
        assert_eq!(last_structures(&cmds), None);
        join(&mut cmds, None, vec![StructureOp::End(1)]);
        cmds.extend([BarrierBefore::Title, BarrierBefore::TitleBuffers].map(|b| Cmd::Barrier(b, None)));
        let after = last_structures(&cmds);
        assert_eq!(after, Some(0));
        // What the builder's own call records meanwhile.
        cmds.push(Cmd::Barrier(BarrierBefore::Title, None));
        join(&mut cmds, after, vec![StructureOp::End(2)]);
        assert_eq!(cmds.len(), 4);
        let Cmd::Structures(ops) = &cmds[0] else {
            panic!("the first call")
        };
        assert_eq!(**ops, [StructureOp::End(1), StructureOp::End(2)]);
        cmds.push(Cmd::Fill {
            dst: 0,
            len: 4,
            value: 0,
        });
        assert_eq!(
            last_structures(&cmds),
            None,
            "a write the next call may read"
        );
    }

    #[test]
    fn a_batch_keeps_its_order_and_an_update_is_a_build_at_its_destination() {
        let mut instances = vec![[0u32; 16]; 2];
        instances[1][14] = 0xBB00;
        let g = desc(0, [57, 6], [6, 4], 0x1000, 0x2000, 12);
        let build = |dest: u64, inputs: Vec<u32>, source: u64| {
            let mut d = halves(dest).to_vec();
            d.extend(inputs);
            d.extend(halves(source));
            d.resize(BUILD_DESC as usize / 4, 0);
            d
        };
        let mut descs = build(0xA00, inputs(1, 0x1_0021, 1, 0, at(&g)), 0xA00);
        descs.extend(build(0xB00, inputs(1, 0x21, 1, 0, at(&g)), 0xA00));
        descs.extend(build(0xC00, inputs(1, 0, 1, 1, at(&g)), 0));
        descs.extend(build(0xD00, inputs(0, 0, 2, 0, at(&instances)), 0));
        let ops = builds(4, at(&descs), BUILD_DESC);
        instances[1][14] = 0;
        let dest = |op: &StructureOp| match op {
            StructureOp::Build(j) => j.dest,
            _ => panic!("{op:?}"),
        };
        assert_eq!((dest(&ops[0]), dest(&ops[1])), (0xA00, 0xB00));
        for op in &ops[..2] {
            assert!(matches!(op, StructureOp::Build(j) if j.source == Some(0xA00)));
        }
        assert_eq!(ops[2], StructureOp::End(0xC00));
        let StructureOp::Build(Job {
            dest: 0xD00,
            level: Level::Top(read),
            ..
        }) = &ops[3]
        else {
            panic!("{:?}", ops[3])
        };
        assert_eq!(read[1][14], 0xBB00, "read at the call");
    }
}

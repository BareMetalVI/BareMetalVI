//! What the title asks its ray-tracing structure builder for, as the backend builds it
//! (`BAREMETAL_METAL_RT`): plain data with title addresses, read at the title's call.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/rt.rs.

/// Bytes before a quantised vertex buffer (DXGI format 16): the offset (3 floats), a mode dword,
/// the scale (3 floats), a dword.
pub const QUANTISED_HEADER: u64 = 32;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_*`.
pub const ALLOW_UPDATE: u32 = 1;
pub const ALLOW_COMPACTION: u32 = 2;
pub const PREFER_FAST_BUILD: u32 = 8;
pub const MINIMIZE_MEMORY: u32 = 0x10;
pub const PERFORM_UPDATE: u32 = 0x20;

/// The bytes the title is told a structure has once compacted where its own builder builds none
/// (`BAREMETAL_BVH_SKIP=2`): the least that keeps each at an address of its own.
pub const COMPACTED: u64 = 256;

/// Why a structure gets no host structure, or a part of one is left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride or a buffer's place that is not on its element's size.
    Alignment,
    /// A vertex or index buffer no host buffer holds.
    NotMapped,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    TooMany,
    /// The device made no object, buffer or pipeline.
    Device,
}

impl Refusal {
    pub const ALL: [Refusal; 9] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NotMapped,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::TooMany,
        Refusal::Device,
    ];
}

/// One triangle geometry of a bottom level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    pub opaque: bool,
    /// DXGI: 0 none, 57 16-bit, 42 32-bit, 53 the console's packed indices.
    pub index_format: u32,
    /// DXGI; 16 is the console's quantised positions, whose header is the
    /// [`QUANTISED_HEADER`] bytes before `vb`.
    pub vertex_format: u32,
    pub indices: u32,
    pub vertices: u32,
    /// Title addresses.
    pub ib: u64,
    pub vb: u64,
    pub stride: u64,
    /// Corners 0 and 2 of a packed index buffer's triangles change places.
    pub swap: bool,
    /// The bytes a build reads from `vb` and `ib`.
    pub vertex_len: u64,
    pub index_len: u64,
    /// 3x4, row major, as it was at the call.
    pub transform: Option<[f32; 12]>,
}

impl Geometry {
    pub fn triangles(&self) -> u32 {
        if self.vertices == 0 || self.vb == 0 {
            0
        } else if self.index_format == 0 {
            self.vertices / 3
        } else {
            self.indices / 3
        }
    }
}

/// One structure to build, named by the title address the title builds its own at.
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub dest: u64,
    /// The D3D12 build flags.
    pub flags: u32,
    /// The structure an update starts from.
    pub source: Option<u64>,
    pub level: Level,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Level {
    Bottom(Vec<Geometry>),
    /// D3D12's 64-byte instance descriptions as read at the call: the 3x4 transform, ID and
    /// mask, contribution and flags, the bottom level's title address.
    Top(Vec<[u32; 16]>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum StructureOp {
    Build(Job),
    /// Clone or compact: `dest` names what `source` names.
    Copy {
        dest: u64,
        source: u64,
    },
    /// A build at this address was refused: what stood there is gone.
    End(u64),
}

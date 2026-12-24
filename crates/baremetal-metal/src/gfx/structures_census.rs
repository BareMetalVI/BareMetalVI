//! `BAREMETAL_METAL_RT_CENSUS`: what the bottom levels built are made of, and how many are built from
//! the bytes of their last build.
//!
//! The bytes are the CPU's view as the submission is prepared: what the GPU still writes ahead of
//! the build is seen one build late. A level that never changes counts as the same all the same; the
//! count says whether a skip is worth looking for, not which builds could be skipped.

use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Census {
    /// By destination: the last build's description and its bytes.
    last: FastMap<u64, [u64; 2]>,
    now: Period,
}

/// What is counted between two lines of the log.
#[derive(Default, Debug)]
struct Period {
    builds: u64,
    geometries: u64,
    triangles: u64,
    /// Built at an address built at before; of those, from the same description, the same bytes,
    /// and both.
    again: u64,
    same_description: u64,
    same_bytes: u64,
    same_both: u64,
    /// The triangles of `same_both`.
    same_triangles: u64,
    allow_update: u64,
    perform_update: u64,
    fast_build: u64,
    /// Builds by the power of two their triangles reach.
    sizes: BTreeMap<u32, u64>,
    /// Geometries and triangles by index and vertex format (DXGI).
    formats: BTreeMap<(u32, u32), (u64, u64)>,
}

fn mix(hash: u64, word: u64) -> u64 {
    (hash ^ word)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29)
}

impl Census {
    pub(super) fn new() -> Option<Census> {
        baremetal_core::switch_on!(baremetal_core::switches::METAL_RT_CENSUS).then(Census::default)
    }

    pub(super) fn note(
        &mut self,
        dest: u64,
        flags: u32,
        geometries: &[Geometry],
        resolve: &mut Resolve<'_>,
    ) {
        let (mut description, mut bytes, mut triangles) = (u64::from(flags), 0, 0);
        for g in geometries {
            let n = u64::from(g.triangles());
            triangles += n;
            let by = self
                .now
                .formats
                .entry((g.index_format, g.vertex_format))
                .or_default();
            *by = (by.0 + 1, by.1 + n);
            for w in [g.ib, g.vb, g.stride, g.vertex_len, g.index_len, n] {
                description = mix(description, w);
            }
            for v in g.transform.iter().flatten() {
                description = mix(description, u64::from(v.to_bits()));
            }
            let header = if g.vertex_format == 16 {
                QUANTISED_HEADER
            } else {
                0
            };
            for (at, len) in [
                (g.vb.saturating_sub(header), g.vertex_len + header),
                (g.ib, g.index_len),
            ] {
                if n == 0 || len == 0 {
                    continue;
                }
                let Some((_, ptr)) = resolve(at, len) else {
                    continue;
                };
                for word in 0..len as usize / 8 {
                    // SAFETY: inside the `len` mapped bytes `resolve` found; the GPU may be writing
                    // them, and any value will do.
                    bytes = mix(bytes, unsafe {
                        ptr.cast::<u64>().add(word).read_unaligned()
                    });
                }
            }
        }
        let p = &mut self.now;
        p.builds += 1;
        p.geometries += geometries.len() as u64;
        p.triangles += triangles;
        p.allow_update += u64::from(flags & ALLOW_UPDATE != 0);
        p.perform_update += u64::from(flags & 0x20 != 0);
        p.fast_build += u64::from(flags & PREFER_FAST_BUILD != 0);
        *p.sizes
            .entry(triangles.max(1).next_power_of_two().trailing_zeros())
            .or_default() += 1;
        if let Some([was, had]) = self.last.insert(dest, [description, bytes]) {
            let (d, b) = (was == description, had == bytes);
            p.again += 1;
            p.same_description += u64::from(d);
            p.same_bytes += u64::from(b);
            p.same_both += u64::from(d && b);
            p.same_triangles += if d && b { triangles } else { 0 };
        }
    }

    pub(super) fn say(&mut self) {
        tracing::info!(
            places = self.last.len(),
            "metal rt census: {:?}",
            std::mem::take(&mut self.now)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_from_the_same_bytes_is_told_from_one_of_new_ones() {
        let mut vertices = [[0.0f32; 3]; 3];
        let geometry = Geometry {
            opaque: true,
            index_format: 0,
            vertex_format: 6,
            indices: 0,
            vertices: 3,
            ib: 0,
            vb: 0x1000,
            stride: 12,
            swap: false,
            vertex_len: 36,
            index_len: 0,
            transform: None,
        };
        let Ok(metal) = Metal::new() else {
            return crate::msc::skip_or_fail("no Metal device");
        };
        let buffer = Rc::new(metal.host_buffer(64).unwrap().0);
        let mut census = Census::default();
        for x in [1.0, 1.0, 2.0] {
            vertices[1][0] = x;
            let from = vertices.as_ptr().cast::<u8>();
            census.note(7, ALLOW_UPDATE, &[geometry], &mut |_, _| {
                Some((buffer.clone(), from))
            });
        }
        let p = census.now;
        assert_eq!((p.builds, p.again, p.triangles), (3, 2, 3));
        assert_eq!((p.same_description, p.same_both), (2, 1));
    }
}

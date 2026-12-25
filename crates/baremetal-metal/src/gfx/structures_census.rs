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
    /// Instances left out for their transform, by why, and whether a ray could otherwise meet them
    /// (a mask, and a bottom level that stands).
    left_out: BTreeMap<(&'static str, bool), u64>,
    /// The last one of those that the title's own builder leaves within a ray's reach.
    lost: Option<[f32; 12]>,
}

/// Why an instance with this transform is left out. The title's builder keeps a leaf for each, but
/// inverts a determinant of 0 to all zeros and a non-finite one to NaN, which no ray meets: only
/// "far" and "small" are cut by our bounds alone.
fn why(t: &[f32; 12]) -> &'static str {
    let [a, b, c, d, e, f, g, h, i] = linear(t);
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !t.iter().all(|v| v.is_finite()) {
        "not finite"
    } else if det == 0.0 {
        "flat"
    } else if !in_bounds(t) {
        "far"
    } else {
        "small"
    }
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

    pub(super) fn left_out(&mut self, transform: &[f32; 12], met: bool) {
        let why = why(transform);
        *self.now.left_out.entry((why, met)).or_default() += 1;
        if met && matches!(why, "far" | "small") {
            self.now.lost = Some(*transform);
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
    fn an_instance_left_out_is_told_by_why() {
        let scaled = |s: f32, x: f32| [s, 0.0, 0.0, x, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0];
        let mut census = Census::default();
        for (transform, says) in [
            (scaled(0.0, 5.0), "flat"),
            (scaled(1.0, f32::NAN), "not finite"),
            (scaled(1.0, 2.0 * FAR), "far"),
            (scaled(1e-6, 5.0), "small"),
        ] {
            assert!(!(in_bounds(&transform) && invertible(&transform)));
            assert_eq!(why(&transform), says);
            census.left_out(&transform, says != "small");
        }
        assert_eq!(census.now.left_out[&("small", false)], 1);
        assert_eq!(census.now.lost, Some(scaled(1.0, 2.0 * FAR)));
    }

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

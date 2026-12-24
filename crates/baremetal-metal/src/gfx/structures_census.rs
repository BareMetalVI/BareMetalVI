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
    /// By destination: the hashes of the last build's [`PARTS`].
    last: FastMap<u64, [u64; PARTS.len()]>,
    now: Period,
}

/// What a build is told apart by: seven parts of its description, then the bytes.
const PARTS: [&str; 9] = [
    "flags",
    "counts",
    "formats",
    "lengths",
    "transforms",
    "ib",
    "vb",
    "index bytes",
    "vertex bytes",
];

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
    same_indices: u64,
    /// Those of another description, by the parts that differ.
    differs: BTreeMap<String, u64>,
    /// Updates of the structure at their destination and of another one, and those of the same
    /// counts and formats as the last build but other index bytes.
    source_here: u64,
    source_elsewhere: u64,
    updates_of_other_indices: u64,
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

    pub(super) fn note(&mut self, job: &Job, geometries: &[Geometry], resolve: &mut Resolve<'_>) {
        let (dest, flags, mut triangles) = (job.dest, job.flags, 0);
        let mut parts = [0u64; PARTS.len()];
        // The build that makes a level and those that update it ask for the same structure.
        parts[0] = u64::from(flags & !PERFORM_UPDATE);
        for g in geometries {
            let n = u64::from(g.triangles());
            triangles += n;
            let by = self
                .now
                .formats
                .entry((g.index_format, g.vertex_format))
                .or_default();
            *by = (by.0 + 1, by.1 + n);
            let [_, counts, formats, lengths, transforms, ib, vb, ..] = &mut parts;
            let kinds = [g.opaque, g.swap, g.transform.is_some()];
            let kinds = kinds.iter().fold(0, |all, &f| all << 1 | u64::from(f));
            for (part, words) in [
                (counts, &[n, g.vertices.into()][..]),
                (
                    formats,
                    &[
                        g.index_format.into(),
                        g.vertex_format.into(),
                        g.stride,
                        kinds,
                    ],
                ),
                (lengths, &[g.vertex_len, g.index_len]),
                (ib, &[g.ib]),
                (vb, &[g.vb]),
            ] {
                *part = words.iter().fold(*part, |hash, &w| mix(hash, w));
            }
            for v in g.transform.iter().flatten() {
                *transforms = mix(*transforms, u64::from(v.to_bits()));
            }
            let header = if g.vertex_format == 16 {
                QUANTISED_HEADER
            } else {
                0
            };
            for (part, at, len) in [
                (7, g.ib, g.index_len),
                (8, g.vb.saturating_sub(header), g.vertex_len + header),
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
                    parts[part] = mix(parts[part], unsafe {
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
        p.perform_update += u64::from(flags & PERFORM_UPDATE != 0);
        p.fast_build += u64::from(flags & PREFER_FAST_BUILD != 0);
        *p.sizes
            .entry(triangles.max(1).next_power_of_two().trailing_zeros())
            .or_default() += 1;
        match job.source {
            Some(at) if at == dest => p.source_here += 1,
            Some(_) => p.source_elsewhere += 1,
            None => {}
        }
        if let Some(was) = self.last.insert(dest, parts) {
            let other: Vec<_> = (0..PARTS.len()).filter(|&i| was[i] != parts[i]).collect();
            let (d, b) = (other.iter().all(|&i| i > 6), other.iter().all(|&i| i < 7));
            if !d {
                let names: Vec<_> = other
                    .iter()
                    .filter(|&&i| i < 7)
                    .map(|&i| PARTS[i])
                    .collect();
                *p.differs.entry(names.join("+")).or_default() += 1;
            }
            p.same_indices += u64::from(!other.contains(&7));
            p.updates_of_other_indices += u64::from(
                flags & PERFORM_UPDATE != 0
                    && other.contains(&7)
                    && !other.contains(&1)
                    && !other.contains(&2),
            );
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
        for (x, vb) in [(1.0, 0x1000), (1.0, 0x1000), (2.0, 0x1000), (2.0, 0x2000)] {
            vertices[1][0] = x;
            let from = vertices.as_ptr().cast::<u8>();
            let job = Job {
                dest: 7,
                flags: ALLOW_UPDATE | PERFORM_UPDATE,
                source: Some(if vb == 0x1000 { 7 } else { 8 }),
                level: Level::Bottom(Vec::new()),
            };
            census.note(&job, &[Geometry { vb, ..geometry }], &mut |_, _| {
                Some((buffer.clone(), from))
            });
        }
        let p = census.now;
        assert_eq!((p.builds, p.again, p.triangles), (4, 3, 4));
        assert_eq!((p.same_description, p.same_bytes, p.same_both), (2, 2, 1));
        assert_eq!((p.source_here, p.source_elsewhere), (3, 1));
        assert_eq!(
            p.differs.into_iter().collect::<Vec<_>>(),
            [("vb".into(), 1)]
        );
        assert_eq!((p.same_indices, p.updates_of_other_indices), (3, 0));
    }
}

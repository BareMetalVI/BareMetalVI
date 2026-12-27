//! `BAREMETAL_METAL_RT_CENSUS`: what the bottom levels built are made of, and how many are built from
//! the bytes of their last build.
//!
//! The bytes are the CPU's view as the submission is prepared: what the GPU still writes ahead of
//! the build is seen one build late. A level that never changes counts as the same all the same; the
//! count says whether a skip is worth looking for, not which builds could be skipped.
//!
//! And of the top levels: which of them programs are given, and how far from the camera what they
//! name is.

use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Census {
    /// By destination: the hashes of the last build's [`PARTS`].
    last: FastMap<u64, [u64; PARTS.len()]>,
    now: Period,
    /// By destination, since the last line of the log.
    tops: BTreeMap<u64, Top>,
    bottoms: FastMap<u64, Bottom>,
    /// By top level: the bottom levels its last build named, by instance.
    places: FastMap<u64, Vec<u64>>,
    /// By bottom level: its builds so far. By top level: what its last build was made of, see
    /// [`Top::same`].
    made: FastMap<u64, u64>,
    whole: FastMap<u64, u64>,
}

/// Metres from the camera that the bottom levels are sorted by.
const NEAR: [f32; 6] = [4.0, 8.0, 16.0, 32.0, 64.0, 128.0];

#[derive(Default, Debug)]
struct Top {
    builds: u64,
    flags: u32,
    instances: u64,
    /// Of those, the ones a ray can meet.
    met: u64,
    /// Builds whose every instance names the bottom level it named in the build before.
    same_places: u64,
    /// Dispatches given it.
    bound: u64,
    /// Builds that change nothing: from the instances of the build before, byte for byte, none of
    /// whose bottom levels was built since (a copy onto one is not seen).
    same: u64,
}

#[derive(Default)]
struct Bottom {
    triangles: u64,
    geometries: usize,
    builds: u64,
    /// From the description and bytes of the build before.
    unchanged: u64,
    /// Its first corner, which stands for where it is.
    corner: [f32; 3],
    /// How near the camera, which the title's positions are from, an instance that a ray can meet
    /// came, and the top levels with such an instance.
    nearest: Option<f32>,
    tops: Vec<u64>,
}

/// `p` moved by the 3x4 transform `t`.
fn moved(t: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [0, 4, 8].map(|r| t[r] * p[0] + t[r + 1] * p[1] + t[r + 2] * p[2] + t[r + 3])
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

/// `hash` with the title's `len` bytes at `at` as the CPU sees them now; `None` if they are not mapped.
pub(super) fn bytes(hash: u64, at: u64, len: u64, resolve: &mut Resolve<'_>) -> Option<u64> {
    let (_, ptr) = resolve(at, len)?;
    let words = (0..len as usize / 8).map(|word| {
        // SAFETY: inside the `len` mapped bytes `resolve` found; the GPU may be writing them, and any
        // value will do.
        unsafe { ptr.cast::<u64>().add(word).read_unaligned() }
    });
    Some(words.fold(hash, mix))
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
                parts[part] = bytes(parts[part], at, len, resolve).unwrap_or(parts[part]);
            }
        }
        let corner = geometries
            .iter()
            .find(|g| g.vertex_format == 6 && g.triangles() > 0)
            .and_then(|g| {
                let (_, ptr) = resolve(g.vb, 12)?;
                // SAFETY: the 12 mapped bytes `resolve` found; any value will do.
                let p = unsafe { ptr.cast::<[f32; 3]>().read_unaligned() };
                Some(g.transform.as_ref().map_or(p, |t| moved(t, p)))
            });
        *self.made.entry(dest).or_default() += 1;
        let b = self.bottoms.entry(dest).or_default();
        b.builds += 1;
        (b.triangles, b.geometries) = (triangles, geometries.len());
        b.corner = corner.unwrap_or_default();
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
            if let Some(bottom) = self.bottoms.get_mut(&dest) {
                bottom.unchanged += u64::from(d && b);
            }
        }
    }

    /// Ahead of the build of a top level at `at`; `stands` tells which bottom levels do.
    pub(super) fn top(
        &mut self,
        at: u64,
        flags: u32,
        instances: &[[u32; 16]],
        stands: impl Fn(u64) -> bool,
    ) {
        let top = self.tops.entry(at).or_default();
        top.builds += 1;
        top.flags |= flags;
        top.instances += instances.len() as u64;
        let named: Vec<u64> = instances
            .iter()
            .map(|d| u64::from(d[14]) | u64::from(d[15]) << 32)
            .collect();
        for (d, &bottom) in instances.iter().zip(&named) {
            let t: [f32; 12] = std::array::from_fn(|k| f32::from_bits(d[k]));
            if d[12] >> 24 == 0 || !in_bounds(&t) || !invertible(&t) || !stands(bottom) {
                continue;
            }
            top.met += 1;
            if let Some(b) = self.bottoms.get_mut(&bottom) {
                let far = moved(&t, b.corner)
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt();
                b.nearest = Some(b.nearest.map_or(far, |near| near.min(far)));
                if !b.tops.contains(&at) {
                    b.tops.push(at);
                }
            }
        }
        let words = instances.iter().flatten().map(|&w| u64::from(w));
        let made = named.iter().map(|b| self.made.get(b).copied().unwrap_or(0));
        let whole = words.chain(made).fold(u64::from(flags), mix);
        top.same += u64::from(self.whole.insert(at, whole) == Some(whole));
        top.same_places += u64::from(self.places.get(&at) == Some(&named));
        self.places.insert(at, named);
    }

    /// A dispatch is given the top level at `at`.
    pub(super) fn bound(&mut self, at: u64) {
        self.tops.entry(at).or_default().bound += 1;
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
        let tops = std::mem::take(&mut self.tops);
        for (at, top) in tops.iter().take(16) {
            tracing::info!(tops = tops.len(), "metal rt top {at:#x}: {top:?}");
        }
        let mut bottoms: Vec<_> = std::mem::take(&mut self.bottoms).into_values().collect();
        // By distance, then beyond the last and those no ray can meet.
        let mut near = [[0u64; 4]; NEAR.len() + 2];
        for b in &bottoms {
            let at = b.nearest.map_or(NEAR.len() + 1, |d| {
                NEAR.iter().filter(|&&near| d >= near).count()
            });
            let bound = |at| tops.get(at).is_some_and(|t: &Top| t.bound > 0);
            let all = b.builds * b.triangles;
            let given = if b.tops.iter().any(bound) { all } else { 0 };
            let counts = [b.builds, all, b.unchanged * b.triangles, given];
            for (sum, n) in near[at].iter_mut().zip(counts) {
                *sum += n;
            }
        }
        tracing::info!(
            "metal rt near [builds, triangles, unchanged, given to programs], under {NEAR:?} m, beyond, out of reach: {near:?}"
        );
        bottoms.sort_by_key(|b| std::cmp::Reverse(b.triangles * b.builds));
        let largest: Vec<_> = bottoms
            .iter()
            .take(16)
            .map(|b| {
                let (far, tops) = (b.nearest.unwrap_or(-1.0), b.tops.len());
                let Bottom {
                    triangles,
                    geometries,
                    builds,
                    unchanged,
                    ..
                } = b;
                format!("{triangles}/{geometries} x{builds} ={unchanged} {far:.0}m in {tops}")
            })
            .collect();
        tracing::info!(
            "metal rt largest [triangles/geometries xbuilds =unchanged distance in tops]: {}",
            largest.join(", ")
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
    fn a_top_level_tells_how_near_its_bottom_levels_come_and_which_keep_their_places() {
        let mut census = Census::default();
        let bottom = Bottom {
            corner: [0.0, 3.0, 0.0],
            ..Bottom::default()
        };
        census.bottoms.insert(7, bottom);
        let instance = |x: f32, mask: u32, bottom: u32| {
            let mut d = [0u32; 16];
            for (k, v) in [(0, 1.0), (5, 1.0), (10, 1.0), (3, x)] {
                d[k] = v.to_bits();
            }
            (d[12], d[14]) = (mask << 24, bottom);
            d
        };
        // Masked out, or of a level that does not stand: neither is met.
        for x in [40.0, 4.0] {
            let list = [
                instance(x, 0xFF, 7),
                instance(1.0, 0, 7),
                instance(1.0, 0xFF, 9),
            ];
            census.top(1, PREFER_FAST_BUILD, &list, |b| b == 7);
        }
        census.top(1, 0, &[instance(9.0, 0xFF, 7)], |_| true);
        census.bound(1);
        let b = &census.bottoms[&7];
        assert_eq!((b.nearest, &b.tops[..]), (Some(5.0), &[1][..]));
        let t = &census.tops[&1];
        assert_eq!((t.builds, t.flags, t.instances), (3, PREFER_FAST_BUILD, 7));
        assert_eq!((t.met, t.same_places, t.bound, t.same), (3, 1, 1, 0));

        // The same list again; then its bottom level was built, and once more.
        for (built, same) in [(0, 1), (1, 1), (0, 2)] {
            *census.made.entry(7).or_default() += built;
            census.top(1, 0, &[instance(9.0, 0xFF, 7)], |_| true);
            assert_eq!(census.tops[&1].same, same);
        }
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

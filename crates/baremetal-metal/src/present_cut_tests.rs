//! The difference metric on synthetic pictures: the same picture, a small pan, another scene;
//! the hold, which puts the real picture over the output only at a cut; and what stands still at
//! the lower edge.

use super::*;
use crate::metal::Metal;
use crate::metalfx_interpolate::{InterpolateDesc, InterpolateFrame, Interpolator};
use crate::metalfx_interpolate::tests::{Tex, gpu, motion, picture, read};
use crate::present_pair::CUT;

type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// 1080p shrunk by six: a pan of 8 pixels here is one of 48 at 1080p. The blobs are a worst case
/// for pans: full-contrast light and dark the size of a few grid cells.
const SIZE: [usize; 2] = [320, 180];

/// Smooth light and dark blobs, moved `dx` pixels right.
fn blobs(m: &Metal, q: &Queue, dx: f32) -> Tex {
    picture(m, q, SIZE, |x, y| {
        let x = x as f32 - dx;
        (128.0 + 100.0 * (x / 25.0).sin() * (y as f32 / 20.0).cos()) as u8
    })
}

/// Another scene: large blocks of dark and light.
fn blocks(m: &Metal, q: &Queue) -> Tex {
    picture(m, q, SIZE, |x, y| if (x / 40 + y / 30) % 2 == 0 { 40 } else { 220 })
}

/// The difference of `cur` from `prev`, with the hold of `cur` over `output` encoded after it.
fn difference(m: &Metal, q: &Queue, det: &mut CutDetector, prev: &Tex, cur: &Tex, output: &Tex) -> f32 {
    let _ = m;
    let cb = q.commandBuffer().unwrap();
    det.luma(&cb, prev, 1).unwrap();
    det.luma(&cb, cur, 0).unwrap();
    det.compare(&cb, 0).unwrap();
    det.hold(&cb, cur, output, None).unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    det.diff(0)
}

#[test]
fn the_same_picture_differs_by_nothing() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let a = blobs(&m, &q, 0.0);
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let d = difference(&m, &q, &mut det, &a, &a, &out);
    assert!(d < 0.002, "{d}");
    assert!(read(&m, &q, &out).iter().all(|&p| p == 7), "no cut: the output is left alone");
}

/// The intro measured 0.12 to 0.14 between frames that showed double images; a pan that fast
/// gives no usable midpoint at a low real frame rate, so it counts as a cut.
#[test]
fn a_fast_pan_counts_as_a_cut() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let a = blobs(&m, &q, 0.0);
    let b = blobs(&m, &q, 24.0);
    let d = difference(&m, &q, &mut det, &a, &b, &out);
    eprintln!("pan 24 px: difference {d:.4}");
    assert!(d > CUT, "pan 24: {d}");
}

#[test]
fn a_small_pan_stays_below_the_threshold() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let a = blobs(&m, &q, 0.0);
    for dx in [4.0, 8.0, 16.0] {
        let b = blobs(&m, &q, dx);
        let d = difference(&m, &q, &mut det, &a, &b, &out);
        eprintln!("pan {dx} px: difference {d:.4}");
        assert!(d > 0.0 && d < CUT, "pan {dx}: {d}");
    }
    assert!(read(&m, &q, &out).iter().all(|&p| p == 7), "no cut: the output is left alone");
}

#[test]
fn another_scene_is_a_cut_and_the_real_picture_is_held() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let a = blobs(&m, &q, 0.0);
    let b = blocks(&m, &q);
    let d = difference(&m, &q, &mut det, &a, &b, &out);
    eprintln!("cut: difference {d:.4}");
    assert!(d > 2.0 * CUT, "{d}");
    assert_eq!(read(&m, &q, &out), read(&m, &q, &b), "the output is the real picture");
    // Back to the same scene: the hold of the frame before does not stick.
    let out2 = picture(&m, &q, SIZE, |_, _| 7);
    let d = difference(&m, &q, &mut det, &b, &b, &out2);
    assert!(d < 0.002, "{d}");
    assert!(read(&m, &q, &out2).iter().all(|&p| p == 7));
}

/// By the title's motion a turn is no cut; another scene is one whatever the motion, and so is a motion longer than the
/// picture.
#[test]
fn a_fast_pan_along_its_motion_is_no_cut() {
    let Some((m, q)) = gpu() else { return };
    let det = CutDetector::new(&m.dev).unwrap();
    let (a, b, other) = (blobs(&m, &q, 0.0), blobs(&m, &q, 60.0), blocks(&m, &q));
    let along = |older: &Tex, newer: &Tex, x: f32| {
        let v = motion(&m, &q, SIZE, |_, _| [x, 0.0]);
        let cb = q.commandBuffer().unwrap();
        det.luma(&cb, newer, 0).unwrap();
        det.along(&cb, [newer, older, &v], 0).unwrap();
        det.compare(&cb, 0).unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        det.diff(0)
    };
    let d = [along(&a, &b, -60.0), along(&a, &b, 0.0), along(&a, &other, -60.0), along(&a, &b, -400.0)];
    eprintln!("pan 60 px along its motion, without, another scene, a motion longer than the picture: {d:.4?}");
    assert!(d[0] < 0.03 && d[1..].iter().all(|&d| d > CUT), "{d:?}");
}

/// The two slots: each frame writes its own luminance and difference, so the one read a frame
/// later is still there.
#[test]
fn each_slot_keeps_its_own_difference() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let out = picture(&m, &q, SIZE, |_, _| 7);
    let (a, b) = (blobs(&m, &q, 0.0), blocks(&m, &q));
    let cb = q.commandBuffer().unwrap();
    det.luma(&cb, &a, 0).unwrap();
    det.luma(&cb, &b, 1).unwrap();
    det.compare(&cb, 1).unwrap();
    det.hold(&cb, &b, &out, None).unwrap();
    det.luma(&cb, &b, 0).unwrap();
    det.compare(&cb, 0).unwrap();
    det.hold(&cb, &b, &out, None).unwrap();
    cb.commit();
    cb.waitUntilCompleted();
    assert!(det.diff(1) > CUT && det.diff(0) < 0.002, "{} {}", det.diff(1), det.diff(0));
}

/// How far the road goes down in half a frame: the height of the strip that has left the newer
/// picture.
const DOWN: i64 = 10;

/// Picture `k` (the older, the one between, the newer) of a road that goes down with a line lying
/// slanted on it, under a shadow with a slanted edge that stands still.
fn road(x: usize, y: usize, k: i64) -> u8 {
    let (x, y) = (x as i64, y as i64);
    let light = if (x - 460 + y - DOWN * k).abs() < 5 { 230 } else { 150 };
    let shadow = x > 20 && x - 60 < y - 100;
    (if shadow { light * 3 / 10 } else { light }) as u8
}

/// The interpolator's picture is made here as it was seen to be: below the newer picture's edge it
/// is the older one, moved with the road.
#[test]
fn a_standing_shadow_has_no_second_edge_at_the_bottom() {
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let [older, between, newer] = [0, 1, 2].map(|k| picture(&m, &q, SIZE, |x, y| road(x, y, k)));
    let strip = SIZE[1] - DOWN as usize;
    let made = |x: usize, y: usize| if y < strip { road(x, y, 1) } else { road(x, y - DOWN as usize, 0) };
    // The title's motion is smaller than its picture: ten of its pixels are twenty here.
    let down = motion(&m, &q, SIZE.map(|n| n / 2), |_, _| [0.0, -(DOWN as f32)]);
    let still = motion(&m, &q, SIZE.map(|n| n / 2), |_, _| [0.0; 2]);
    let mut kept = |older: &Tex, motion: &Tex, slot: usize| {
        let out = picture(&m, &q, SIZE, made);
        let cb = q.commandBuffer().unwrap();
        det.hold(&cb, &newer, &out, Some(LowerEdge { older, newer: &newer, motion, part: 1.0, slot: Some(slot), road: false })).unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        (read(&m, &q, &out), changed(&det.kept, slot))
    };
    let before = read(&m, &q, &picture(&m, &q, SIZE, made));
    let right = read(&m, &q, &between);
    let (after, changed) = kept(&older, &down, 0);
    let wrong = |px: &[u8]| px.iter().zip(&right).filter(|(a, b)| a.abs_diff(**b) > 12).count();
    eprintln!("wrong before {} after {}, {changed} changed", wrong(&before), wrong(&after));
    assert!(wrong(&before) >= 90 && wrong(&after) * 10 <= wrong(&before));
    assert!((90..600).contains(&changed), "{changed}");
    let split = before.len() / SIZE[1] * strip;
    assert_eq!(after[..split], before[..split], "above the strip nothing changes");
    let line = |px: &[u8]| px[split..].iter().filter(|&&p| p > 200).count();
    assert_eq!(line(&after), line(&before), "the line goes with the road");
    // Without motion nothing has left the picture.
    let (after, changed) = kept(&older, &still, 1);
    assert_eq!((after == before, changed), (true, 0));
}

/// The title's sizes: the picture, and its depth and motion.
const SHOWN: [usize; 2] = [1920, 1080];
const DRAWN: [usize; 2] = [1280, 720];

/// A road seen from a chase camera two metres above it, `ahead` metres further on than at the
/// start, with the own car and its shadow, which stand still on the screen.
struct Drive {
    ahead: f32,
}

impl Drive {
    const HORIZON: f32 = 0.42;
    /// Focal length times the camera's height, in picture heights and metres.
    const LENS: f32 = 2.14;

    /// How far away the road is that shows at height `v` (0 at the top, 1 at the bottom).
    fn far(v: f32) -> f32 {
        if v > Self::HORIZON { (Self::LENS / (v - Self::HORIZON)).min(400.0) } else { 400.0 }
    }

    fn car(u: f32, v: f32) -> bool {
        (u - 0.5).abs() < 0.11 && (0.52..0.80).contains(&v)
    }

    fn grey(&self, u: f32, v: f32) -> u8 {
        if v <= Self::HORIZON {
            return 200;
        }
        if Self::car(u, v) {
            return if (0.60..0.64).contains(&v) { 160 } else { 60 };
        }
        let z = Self::far(v);
        let (x, along) = ((u - 0.5) * 16.0 / 9.0 * z / 1.07, z + self.ahead);
        let noise = |size: f32| {
            let (a, b) = (x / size, along / size);
            let at = |i: f32, j: f32| {
                let n = (i as i32 as u32).wrapping_mul(0x9E37_79B1) ^ (j as i32 as u32).wrapping_mul(0x85EB_CA77);
                let n = (n ^ (n >> 15)).wrapping_mul(0x2C1B_3C6D);
                ((n ^ (n >> 13)) & 0xff) as f32 / 255.0 - 0.5
            };
            let (i, j) = (a.floor(), b.floor());
            let ease = |t: f32| t * t * (3.0 - 2.0 * t);
            let (s, t) = (ease(a - i), ease(b - j));
            let row = |j| at(i, j) * (1.0 - s) + at(i + 1.0, j) * s;
            row(j) * (1.0 - t) + row(j + 1.0) * t
        };
        let sharp = (8.0 / z).min(1.0);
        let mut light = 120.0 + 50.0 * noise(0.5) + 50.0 * sharp * noise(0.12);
        // The dashed line at the left, a whole one at the right.
        if (x + 1.6).abs() < 0.08 && along.rem_euclid(9.0) < 4.0 || (x - 2.0).abs() < 0.08 {
            light = 225.0;
        }
        // The shadow of the car: below it and to its right, its edge a few pixels soft.
        let inside = (0.15 - (u - 0.53).abs()).min(0.93 - (u - 0.5) * 0.3 - v);
        (light * (1.0 - 0.65 * (inside * 150.0).clamp(0.0, 1.0))) as u8
    }

    fn picture(&self, m: &Metal, q: &Queue) -> Tex {
        let [w, h] = SHOWN.map(|n| n as f32);
        picture(m, q, SHOWN, |x, y| self.grey((x as f32 + 0.5) / w, (y as f32 + 0.5) / h))
    }

    /// The motion of the title: where a pixel was one frame before, in its own pixels.
    fn moved(u: f32, v: f32, step: f32) -> [f32; 2] {
        if v <= Self::HORIZON || Self::car(u, v) {
            return [0.0; 2];
        }
        let z = Self::far(v);
        let nearer = z / (z + step);
        [(u - 0.5) * (nearer - 1.0) * DRAWN[0] as f32, (v - Self::HORIZON) * (nearer - 1.0) * DRAWN[1] as f32]
    }

    fn at(x: usize, y: usize) -> (f32, f32) {
        ((x as f32 + 0.5) / DRAWN[0] as f32, (y as f32 + 0.5) / DRAWN[1] as f32)
    }
}

/// What MetalFX itself makes of a fast road, and what [`LowerEdge`] leaves of its faults.
#[test]
fn a_fast_road_at_the_lower_edge() {
    use crate::metalfx_interpolate::tests::{all_usage, filled, texture};
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    for step in [0.5f32, 1.0, 2.0] {
        let depth: Vec<u8> = (0..DRAWN[1])
            .flat_map(|y| (0..DRAWN[0]).map(move |x| Drive::at(x, y)))
            .flat_map(|(u, v)| (0.1 / if Drive::car(u, v) { 5.5 } else { Drive::far(v) }).to_le_bytes())
            .collect();
        let depth = filled(&m, &q, MTLPixelFormat::R32Float, DRAWN, &depth);
        let motion = motion(&m, &q, DRAWN, |x, y| {
            let (u, v) = Drive::at(x, y);
            Drive::moved(u, v, step).map(|n| if n.abs() < 0.001 { 0.0 } else { n })
        });
        let color = MTLPixelFormat::RGBA8Unorm;
        let it = Interpolator::new(&m.dev, InterpolateDesc {
            input: DRAWN,
            output: SHOWN,
            color,
            depth: MTLPixelFormat::R32Float,
            motion: MTLPixelFormat::RG16Float,
            output_format: color,
        })
        .unwrap();
        let output = texture(&m, color, SHOWN, all_usage(), MTLStorageMode::Private);
        let real = |k: f32| Drive { ahead: k * step }.picture(&m, &q);
        let mut pictures = [real(0.0), real(1.0)];
        for k in 1..6 {
            if k > 1 {
                pictures = [pictures[1].clone(), real(k as f32)];
            }
            let cb = q.commandBuffer().unwrap();
            it.encode(&cb, &InterpolateFrame {
                color: &pictures[1],
                prev_color: &pictures[0],
                depth: &depth,
                motion: &motion,
                output: &output,
                jitter: [0.0; 2],
                motion_scale: [1.0; 2],
                depth_reversed: true,
                delta_seconds: 1.0 / 25.0,
                near: 0.1,
                far: 1000.0,
                fov_degrees: 60.0,
                reset: k == 1,
                fence: None,
            })
            .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
        }
        let right = read(&m, &q, &real(4.5));
        let made = read(&m, &q, &output);
        let mut drawn = |road| {
            let out = picture(&m, &q, SHOWN, |x, y| made[y * SHOWN[0] + x]);
            let cb = q.commandBuffer().unwrap();
            let edge = LowerEdge { older: &pictures[0], newer: &pictures[1], motion: &motion, part: 1.0, slot: Some(road as usize), road };
            det.hold(&cb, &pictures[1], &out, Some(edge)).unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
            read(&m, &q, &out)
        };
        let (edge, road) = (drawn(false), drawn(true));
        let [older, newer] = [0, 1].map(|i| read(&m, &q, &pictures[i]));
        let w = SHOWN[0];
        for top in (680..1080).step_by(40) {
            let err = |px: &[u8]| {
                let of = |p: &[u8]| p[top * w..(top + 40) * w].to_vec();
                of(px).iter().zip(of(&right)).map(|(a, b)| a.abs_diff(b) as u64).sum::<u64>() as f32 / (40 * w) as f32
            };
            eprintln!("step {step} rows {top}: made {:.1} edge {:.1} road {:.1} older {:.1} newer {:.1}", err(&made), err(&edge), err(&road), err(&older), err(&newer));
        }
        let sky = (Drive::HORIZON * SHOWN[1] as f32) as usize * w;
        assert_eq!(road[..sky], made[..sky], "what stands still is not touched");
        let strip = |px: &[u8]| px[1040 * w..].iter().zip(&right[1040 * w..]).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>();
        assert!(strip(&road) * 4 < strip(&made) * 3 && strip(&road) < strip(&edge), "step {step}");
        // The outer columns at both sides, from below the horizon to above the strip.
        let sides = |px: &[u8]| {
            let of = |y: usize| (0..60).chain(w - 60..w).map(move |x| y * w + x);
            (540..900).flat_map(of).map(|i| px[i].abs_diff(right[i]) as u64).sum::<u64>()
        };
        eprintln!("step {step} sides: made {} road {}", sides(&made), sides(&road));
        assert!(sides(&road) < sides(&made), "step {step}");
        assert!(changed(&det.kept, 1) as usize > 10 * w, "step {step}: {}", changed(&det.kept, 1));
    }
}

/// The made pictures of a run again, from what `BAREMETAL_DUMP_SHOWN` saved in the folder `SHOWN_FRAMES`:
/// for each frame in `SHOWN_LIST` the picture between the real ones two apart, against the real one between
/// them (the road goes twice as far as in the run), as MetalFX makes it, with [`LowerEdge`] and with its
/// `road`. Mean differences (of 255) of the lowest rows, the right and the left edge and what is right behind
/// the own car, then that of the worst hundredth of the 8 by 8 squares there. The pictures are written to
/// `SHOWN_OUT`: `<frame>.twice.<form>.ppm`, and `<frame>.once.<form>.ppm` for the pair of the run itself.
#[test]
#[ignore = "takes the pictures a run has shown (SHOWN_FRAMES)"]
fn shown_pictures_are_made_again() {
    use crate::metalfx_interpolate::tests::{all_usage, filled, from_half, read_rgb, texture, to_half};
    use crate::present_interp::tests::ppm_file;
    let var = |name: &str| std::env::var(name).expect(name);
    let (dir, to) = (std::path::PathBuf::from(var("SHOWN_FRAMES")), std::path::PathBuf::from(var("SHOWN_OUT")));
    let Some((m, q)) = gpu() else { return };
    let mut det = CutDetector::new(&m.dev).unwrap();
    let color = MTLPixelFormat::RGBA8Unorm;
    let [w, h] = SHOWN;
    let rgb = |n: u64| ppm_file(&dir.join(format!("{n}.real.ppm"))).2;
    let upload = |rgb: &[u8]| {
        let px: Vec<u8> = rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        filled(&m, &q, color, SHOWN, &px)
    };
    let half = |b: &[u8]| from_half(u16::from_le_bytes([b[0], b[1]]));
    let vectors = |n: u64| -> Vec<[f32; 2]> {
        let px = std::fs::read(dir.join(format!("{n}.motion.bin"))).unwrap();
        px.as_chunks::<4>().0.iter().map(|p| [half(&p[..2]), half(&p[2..])].map(|v| if v < -5000.0 { 0.0 } else { v })).collect()
    };
    // Where each pixel of frame `n` was `back` frames before.
    let moved = |n: u64, back: usize| -> Tex {
        let mut v = vectors(n);
        if back == 2 {
            let before = vectors(n - 1);
            for (i, v) in v.iter_mut().enumerate() {
                let was = [(i % DRAWN[0]) as f32 + v[0], (i / DRAWN[0]) as f32 + v[1]];
                let was = [0, 1].map(|k| was[k].round().clamp(0.0, DRAWN[k] as f32 - 1.0) as usize);
                let u = before[was[1] * DRAWN[0] + was[0]];
                *v = [v[0] + u[0], v[1] + u[1]];
            }
        }
        let bytes: Vec<u8> = v.into_iter().flatten().flat_map(|c| to_half(c).to_le_bytes()).collect();
        filled(&m, &q, MTLPixelFormat::RG16Float, DRAWN, &bytes)
    };
    let areas = [
        ("strip", 680..1700, 960..1080),
        ("right", 1720..1920, 540..1080),
        ("left", 0..200, 540..680),
        ("behind", 760..1190, 840..940),
        ("all", 0..1920, 0..1080),
    ];
    let mut sums = std::collections::BTreeMap::<(&str, &str), Vec<[f64; 2]>>::new();
    for n in var("SHOWN_LIST").split_whitespace().map(|n| n.parse::<u64>().unwrap()) {
        for back in [2u64, 1] {
            let it = Interpolator::new(&m.dev, InterpolateDesc {
                input: DRAWN,
                output: SHOWN,
                color,
                depth: MTLPixelFormat::R32Float,
                motion: MTLPixelFormat::RG16Float,
                output_format: color,
            })
            .unwrap();
            let output = texture(&m, color, SHOWN, all_usage(), MTLStorageMode::Private);
            let real = [2, 1, 0].map(|k| upload(&rgb(n - k * back)));
            let motions = [1, 0].map(|k| moved(n - k * back, back as usize));
            // The first step twice: MetalFX shows nothing new in the first two after a reset.
            for (i, step) in [0, 0, 1].into_iter().enumerate() {
                let depth = std::fs::read(dir.join(format!("{}.depth.bin", n - (1 - step as u64) * back))).unwrap();
                let depth = filled(&m, &q, MTLPixelFormat::R32Float, DRAWN, &depth);
                let cb = q.commandBuffer().unwrap();
                it.encode(&cb, &InterpolateFrame {
                    color: &real[step + 1],
                    prev_color: &real[step],
                    depth: &depth,
                    motion: &motions[step],
                    output: &output,
                    jitter: [0.0; 2],
                    motion_scale: [1.0; 2],
                    depth_reversed: true,
                    delta_seconds: 1.0 / 25.0,
                    near: 0.1,
                    far: 1000.0,
                    fov_degrees: 60.0,
                    reset: i == 0,
                    fence: None,
                })
                .unwrap();
                cb.commit();
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
            }
            let made = read_rgb(&m, &q, &output);
            let mut drawn = |road| {
                let out = upload(&made);
                let mut ms = 0.0f64;
                for _ in 0..3 {
                    let cb = q.commandBuffer().unwrap();
                    let edge = LowerEdge { older: &real[1], newer: &real[2], motion: &motions[1], part: 1.0, slot: Some(road as usize), road };
                    if road { det.hold(&cb, &real[2], &output, Some(edge)) } else { det.hold(&cb, &real[2], &out, Some(edge)) }.unwrap();
                    cb.commit();
                    cb.waitUntilCompleted();
                    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
                    ms = cb.GPUEndTime() - cb.GPUStartTime();
                    if road { break }
                }
                (read_rgb(&m, &q, if road { &output } else { &out }), ms * 1e3)
            };
            let (edge, road) = (drawn(false), drawn(true));
            eprintln!("shown {n} by {back}: edge {:.2} ms, road {:.2} ms, {} pixels", edge.1, road.1, changed(&det.kept, 1));
            let name = ["", "once", "twice"][back as usize];
            let truth = rgb(n - 1);
            for (form, px) in [("made", &made), ("edge", &edge.0), ("road", &road.0), ("truth", &truth)] {
                let ppm = [format!("P6\n{w} {h}\n255\n").into_bytes(), px.clone()].concat();
                std::fs::write(to.join(format!("{n}.{name}.{form}.ppm")), ppm).unwrap();
                if back == 1 || form == "truth" { continue }
                for (area, xs, ys) in &areas {
                    let mut squares = std::collections::HashMap::<(usize, usize), (u64, u64)>::new();
                    for y in ys.clone() {
                        for x in xs.clone() {
                            let i = (y * w + x) * 3;
                            let s = squares.entry((x / 8, y / 8)).or_default();
                            s.0 += (0..3).map(|c| u64::from(px[i + c].abs_diff(truth[i + c]))).sum::<u64>();
                            s.1 += 3;
                        }
                    }
                    let mean = |s: &(u64, u64)| s.0 as f64 / s.1 as f64;
                    let all = squares.values().fold((0, 0), |a, s| (a.0 + s.0, a.1 + s.1));
                    let mut worst: Vec<f64> = squares.values().map(mean).collect();
                    worst.sort_by(|a, b| b.total_cmp(a));
                    worst.truncate(worst.len().div_ceil(100));
                    let worst = worst.iter().sum::<f64>() / worst.len() as f64;
                    sums.entry((area, form)).or_default().push([mean(&all), worst]);
                }
            }
        }
    }
    for ((area, form), v) in sums {
        let mean = |k: usize| v.iter().map(|e| e[k]).sum::<f64>() / v.len() as f64;
        eprintln!("shown {area:<7} {form}: {:6.2} worst squares {:6.2}", mean(0), mean(1));
    }
}

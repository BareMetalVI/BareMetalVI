//! Frame interpolation at present on synthetic pictures (no title data): the moving square of
//! `metalfx_interpolate_tests`, fed in as real frames 100 ms apart.

use super::*;
use crate::metalfx_interpolate::tests::{
    FRAMES, Queue, SIZE, Tex, all_usage, centre, filled, gpu, motion, picture, read, read_rgb, square, square_x, texture,
};

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// Waits for the work queued so far on `q`.
fn finish(q: &ProtocolObject<dyn MTLCommandQueue>) {
    let cb = q.commandBuffer().unwrap();
    cb.commit();
    cb.waitUntilCompleted();
}

/// `check` encodes every frame after the first and shows nothing; from the third encode the
/// output holds the square halfway between the last two pictures (zero motion, flat depth: what
/// the reference command gives).
#[test]
fn check_encodes_every_frame_and_the_output_lands_halfway() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    let frames: Vec<Tex> = (0..FRAMES).map(|n| square(&m, &q, square_x(n))).collect();
    let mut centres = Vec::new();
    for (n, frame) in frames.iter().enumerate() {
        let shown = fi.real_frame(&m.dev, &q, frame, None, start + ms(100 * n as u64));
        assert!(!shown, "check never shows a generated picture");
        finish(&q);
        if n > 0 {
            centres.push(centre(&read(&m, &q, fi.output().expect("an output"))));
        }
    }
    let halfway: Vec<f32> = (3..FRAMES).map(|n| square_x(n) as f32).collect();
    assert_eq!(
        centres[2..],
        halfway[..],
        "centres from the third encode: {centres:?}"
    );
    let c = fi.counters();
    assert_eq!(
        (c.real, c.encodes, c.warm_up, c.ready, c.shown, c.failed),
        (6, 5, 2, 3, 0, 0)
    );
}

/// `on` shows the output once it is a real midpoint.
#[test]
fn on_shows_the_output_once_warm() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    let shown: Vec<bool> = (0..5)
        .map(|n| {
            let frame = square(&m, &q, square_x(n));
            fi.real_frame(&m.dev, &q, &frame, None, start + ms(100 * n as u64))
        })
        .collect();
    finish(&q);
    assert_eq!(shown, [false, false, false, true, true]);
}

/// A picture of a new size makes a new interpolator and drops the history.
#[test]
fn a_new_size_makes_a_new_interpolator() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    let big = picture(&m, &q, SIZE, |x, _| x as u8);
    let small = picture(&m, &q, [128, 72], |x, _| x as u8);
    for (n, frame) in [&big, &big, &small, &small].into_iter().enumerate() {
        fi.real_frame(&m.dev, &q, frame, None, start + ms(100 * n as u64));
    }
    finish(&q);
    let out = fi.output().expect("an output");
    assert_eq!((out.width(), out.height()), (128, 72));
    let c = fi.counters();
    assert_eq!((c.resets, c.encodes, c.failed), (2, 2, 0));
}

/// A colour format the interpolator was not measured with is not offered to MetalFX (which aborts
/// on some misfits): the frames are counted as failed and nothing is encoded.
#[test]
fn an_unmeasured_format_is_counted_and_not_encoded() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    // SAFETY: plain sizes; Metal validates them at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R8Unorm,
            SIZE[0],
            SIZE[1],
            false,
        )
    };
    td.setUsage(MTLTextureUsage::ShaderRead);
    let odd = m.dev.newTextureWithDescriptor(&td).unwrap();
    let start = Instant::now();
    for n in 0..4 {
        assert!(!fi.real_frame(&m.dev, &q, &odd, None, start + ms(100 * n)));
    }
    finish(&q);
    let c = fi.counters();
    assert_eq!((c.encodes, c.failed), (3, 4));
    assert!(fi.output().is_none());
}

/// A hard cut (another scene) between two real frames: that frame's generated picture is the real
/// one, not a double image; the cut is counted a frame later and the history dropped.
#[test]
fn a_hard_cut_shows_the_real_picture_and_resets() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp::new(Mode::On);
    let start = Instant::now();
    for n in 0..4 {
        fi.real_frame(&m.dev, &q, &square(&m, &q, square_x(n)), None, start + ms(100 * n as u64));
        finish(&q);
    }
    assert_eq!(fi.counters().cuts, 0, "a moving square is no cut");
    let other = picture(&m, &q, SIZE, |x, y| if (x / 20 + y / 15) % 2 == 0 { 30 } else { 230 });
    let shown = fi.real_frame(&m.dev, &q, &other, None, start + ms(400));
    finish(&q);
    assert!(shown, "ready as before: the GPU decides");
    assert_eq!(read(&m, &q, fi.output().unwrap()), read(&m, &q, &other), "the real picture");
    let resets = fi.counters().resets;
    let shown = fi.real_frame(&m.dev, &q, &other, None, start + ms(500));
    finish(&q);
    assert!(!shown, "the history was dropped");
    let c = fi.counters();
    assert_eq!((c.cuts, c.resets), (1, resets + 1));
}

#[test]
fn the_log_line_says_real_and_presented_fps() {
    let window = Counters {
        real: 64,
        encodes: 64,
        ready: 60,
        shown: 56,
        warm_up: 2,
        resets: 1,
        no_pair: 4,
        cuts: 1,
        ..Default::default()
    };
    let line = log_line(Mode::On, &window, 8.0, Some(0.84), 0.0412);
    assert_eq!(
        line,
        "present interpolation: mode=On real=64 real_fps=8.0 shown=56 presented=120 \
         presented_fps=15.0 encodes=64 ready=60 warm_up=2 resets=1 stalls=0 cuts=1 \
         cut_diff_max=0.041 skipped_pace=0 no_pair=4 no_inputs=0 failed=0 \
         interp_gpu_ms=0.84"
    );
    let line = log_line(Mode::Check, &Counters::default(), 1.0, None, 0.0);
    assert!(line.ends_with("interp_gpu_ms=-"), "{line}");
}

#[test]
fn counters_subtract_field_by_field() {
    let a = Counters {
        real: 10,
        encodes: 9,
        shown: 3,
        failed: 1,
        ..Default::default()
    };
    let b = Counters {
        real: 74,
        encodes: 73,
        shown: 50,
        failed: 1,
        ..Default::default()
    };
    let d = since(&b, &a);
    assert_eq!((d.real, d.encodes, d.shown, d.failed), (64, 64, 47, 0));
}

/// Reads a P6 PPM: width, height, RGB bytes.
pub(crate) fn ppm_file(path: &std::path::Path) -> (usize, usize, Vec<u8>) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !path.exists() && Instant::now() < deadline {
        std::thread::sleep(ms(10));
    }
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let header: Vec<&[u8]> = data.splitn(4, |b| b.is_ascii_whitespace()).collect();
    assert_eq!(header[0], b"P6");
    let num = |b: &[u8]| std::str::from_utf8(b).unwrap().parse::<usize>().unwrap();
    let (w, h) = (num(header[1]), num(header[2]));
    let rgb = data[data.len() - w * h * 3..].to_vec();
    (w, h, rgb)
}

/// The square's centre on x in an RGB picture of [`SIZE`] (red channel).
fn rgb_centre(rgb: &[u8]) -> f32 {
    centre(&rgb.chunks(3).map(|p| p[0]).collect::<Vec<_>>())
}

/// A dump asked for (by `BAREMETAL_FRAME_DUMP`) writes the next real midpoint with the two
/// pictures it lies between, beside the frame dump's file; one asked for by number (by
/// `BAREMETAL_DUMP_PRESENTS`) the midpoint before that real frame.
#[test]
fn a_requested_dump_writes_the_generated_picture_and_its_neighbours() {
    let Some((m, q)) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    dump_next_generated(dir.path().join("frame.ppm"));
    dump_generated_before(dir.path().into(), [5].into());
    let mut fi = FrameInterp::new(Mode::Check);
    let start = Instant::now();
    for n in 0..5 {
        let frame = square(&m, &q, square_x(n));
        fi.real_frame(&m.dev, &q, &frame, None, start + ms(100 * n as u64));
    }
    finish(&q);
    // The first midpoint is the third encode: between frames 2 and 3.
    let (w, h, interp) = ppm_file(&dir.path().join("frame.interp.ppm"));
    assert_eq!([w, h], SIZE);
    assert_eq!(rgb_centre(&interp), square_x(3) as f32);
    let (_, _, prev) = ppm_file(&dir.path().join("frame.interp-prev.ppm"));
    assert_eq!(rgb_centre(&prev), square_x(2) as f32 + 8.0);
    let (_, _, next) = ppm_file(&dir.path().join("frame.interp-next.ppm"));
    assert_eq!(rgb_centre(&next), square_x(3) as f32 + 8.0);
    // The fifth real frame is number 4 here, counted from 0.
    let (_, _, before) = ppm_file(&dir.path().join("generated_5.interp.ppm"));
    assert_eq!(rgb_centre(&before), square_x(4) as f32);
}

#[test]
fn eight_and_ten_bit_pixels_become_rgb() {
    let px = [10u8, 20, 30, 255];
    assert_eq!(
        rgb8(MTLPixelFormat::RGBA8Unorm, &px),
        Some(vec![10, 20, 30])
    );
    assert_eq!(
        rgb8(MTLPixelFormat::BGRA8Unorm_sRGB, &px),
        Some(vec![30, 20, 10])
    );
    // 10-bit red 1023, green 512, blue 4: the top 8 bits.
    let word: u32 = 1023 | (512 << 10) | (4 << 20) | (3 << 30);
    assert_eq!(
        rgb8(MTLPixelFormat::RGB10A2Unorm, &word.to_le_bytes()),
        Some(vec![255, 128, 1])
    );
    assert_eq!(
        rgb8(MTLPixelFormat::BGR10A2Unorm, &word.to_le_bytes()),
        Some(vec![1, 128, 255])
    );
    assert_eq!(rgb8(MTLPixelFormat::RGBA16Float, &[0; 8]), None);
}

/// The title's depth as the host's copy of it is: 32-bit floats, a slope that moves with `n`.
fn title_depth(m: &crate::metal::Metal, q: &Queue, size: [usize; 2], n: usize) -> Tex {
    let px: Vec<u8> = (0..size[0] * size[1]).flat_map(|i| (((i + 7 * n) % 97) as f32 / 97.0).to_le_bytes()).collect();
    filled(m, q, MTLPixelFormat::R32Float, size, &px)
}

/// Encodes the copy of all of `from` over `to`.
fn copy_over(cb: &ProtocolObject<dyn MTLCommandBuffer>, from: &Tex, to: &Tex) {
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: two textures of one size and format.
    unsafe { blit.copyFromTexture_toTexture(from, to) };
    blit.endEncoding();
}

/// `BAREMETAL_PRESENT_BESIDE`: over 8 pictures the generated and the real one are the same bytes with the
/// title's depth, with our copy of it and on our own queue, also when the title's next command buffer writes
/// over all three of its textures at once, and when the ways take turns.
#[test]
fn made_pictures_beside_the_title_are_the_same() {
    let Some((m, q)) = gpu() else { return };
    let start = Instant::now();
    let junk: Scene = [
        picture(&m, &q, SIZE, |x, y| (x * 31 + y * 17) as u8),
        title_depth(&m, &q, SIZE, 50),
        motion(&m, &q, SIZE, |_, _| [9.0, -7.0]),
    ];
    let mut seen = Vec::new();
    for (levels, over) in [([0, 0], false), ([1, 1], false), ([1, 1], true), ([2, 2], false), ([2, 2], true), ([0, 2], true)] {
        let mut fi = FrameInterp::new(Mode::Scene);
        let mut pictures = Vec::new();
        for n in 0..8 {
            let level = levels[n / 2 % 2];
            set_beside(Some(level));
            fi.alone = true;
            let scene: Scene = [
                square(&m, &q, square_x(n % FRAMES)),
                title_depth(&m, &q, SIZE, n),
                motion(&m, &q, SIZE, |_, _| [-16.0, 0.0]),
            ];
            fi.real_frame(&m.dev, &q, &scene[0], Some(&scene), start + ms(100 * n as u64));
            assert_eq!(fi.aside.is_some(), level == 2 && fi.side.is_some() && n > levels.iter().position(|&l| l == 2).unwrap() * 2);
            send(&mut fi, &q);
            if over {
                let cb = q.commandBuffer().unwrap();
                junk.iter().zip(&scene).for_each(|(from, to)| copy_over(&cb, from, to));
                cb.commit();
            }
            finish(&q);
            // Our own queue may be behind: a buffer of ours on the title's waits for it.
            let last = fi.buffer(&q).unwrap();
            last.commit();
            last.waitUntilCompleted();
            let g = fi.gpu.as_ref().expect("an interpolator");
            if n > 0 {
                pictures.push([&g.output, &g.pictures[g.cur ^ 1]].map(|t| read_rgb(&m, &q, t)));
            }
        }
        assert_eq!((fi.counters().encodes, fi.counters().failed), (7, 0));
        seen.push(pictures);
    }
    set_beside(None);
    for (i, other) in seen.iter().enumerate() {
        assert!(seen[0] == *other, "way {i} gives other pictures");
    }
}

/// Commits what a frame left for the present to commit, as the present does.
fn send(fi: &mut FrameInterp, q: &Queue) {
    let cb = match &fi.aside {
        Some([copies, _]) => copies.clone(),
        None => fi.buffer(q).unwrap(),
    };
    fi.commit(&cb, || {
        cb.commit();
        true
    });
}

/// A frame whose draws were refused is never committed: the next one does not wait for it, and starts anew.
#[test]
fn a_frame_that_was_not_committed_holds_nothing_up() {
    let Some((m, q)) = gpu() else { return };
    let start = Instant::now();
    set_beside(Some(2));
    let mut fi = FrameInterp::new(Mode::Scene);
    fi.alone = true;
    for n in 0..6 {
        let scene: Scene = [square(&m, &q, square_x(n)), title_depth(&m, &q, SIZE, n), motion(&m, &q, SIZE, |_, _| [-16.0, 0.0])];
        fi.real_frame(&m.dev, &q, &scene[0], Some(&scene), start + ms(100 * n as u64));
        assert_eq!(fi.aside.is_some(), n > 0);
        if n != 3 {
            send(&mut fi, &q);
        }
    }
    set_beside(None);
    let last = fi.buffer(&q).unwrap();
    last.commit();
    last.waitUntilCompleted();
    assert_eq!(last.status(), MTLCommandBufferStatus::Completed, "{:?}", last.error());
    assert_eq!((fi.counters().resets, fi.counters().failed), (2, 0));
}

/// When the title's next command buffer starts, against the interpolation and the draws of the pair
/// before it: the medians for each kind of first pass, with and without the queue's order event, on
/// the same queue and on another. Prints only.
#[test]
#[ignore = "a measurement of about a second"]
fn when_the_next_buffer_starts() {
    let Some((m, q)) = gpu() else { return };
    let (inside, outside) = ([1280, 720], [1920, 1080]);
    let titles: Vec<Scene> = (0..2)
        .map(|n| {
            [
                picture(&m, &q, outside, |x, y| ((x + y + 8 * n) % 256) as u8),
                title_depth(&m, &q, inside, n),
                motion(&m, &q, inside, |_, _| [-4.0, 0.0]),
            ]
        })
        .collect();
    let target = || texture(&m, MTLPixelFormat::RGBA8Unorm, outside, all_usage(), MTLStorageMode::Private);
    let (shown, own, other) = (target(), target(), m.dev.newCommandQueue().unwrap());
    let depth = title_depth(&m, &q, inside, 3);
    let cut = CutDetector::new(&m.dev).unwrap();
    let kinds = ["compute", "copy", "render", "copy over the depth"];
    for (kind, event, level, next) in [
        (0, false, 0, &q), (0, true, 0, &q), (0, true, 1, &q), (0, true, 2, &q),
        (1, false, 0, &q), (1, true, 0, &q), (1, true, 1, &q), (1, true, 2, &q),
        (2, false, 0, &q), (2, true, 0, &q), (2, true, 1, &q), (2, true, 2, &q),
        (3, false, 0, &q), (3, false, 1, &q), (3, true, 2, &q),
        (0, true, 0, &other), (2, true, 0, &other),
    ] {
        set_beside(Some(level));
        let same = std::ptr::eq(next, &q);
        eprintln!("step {} event={event} beside={level} same queue={same}", kinds[kind]);
        let order = m.dev.newEvent().unwrap();
        let mut fi = FrameInterp::new(Mode::Scene);
        let start = Instant::now();
        let mut all = Vec::new();
        for n in 0..16u64 {
            let title = &titles[n as usize % 2];
            fi.alone = true;
            fi.real_frame(&m.dev, &q, &title[0], Some(title), start + ms(33 * n));
            let g = fi.gpu.as_ref().unwrap();
            let made = g.compared.as_ref().map(|(cb, _)| cb.clone());
            // The pair's draws, which read what was made.
            let pair = match &fi.aside {
                Some([_, own]) => own.clone(),
                None => q.commandBuffer().unwrap(),
            };
            copy_over(&pair, &g.output, &shown);
            if fi.aside.is_some() { send(&mut fi, &q) } else { pair.commit() }
            let cb = next.commandBuffer().unwrap();
            if event {
                cb.encodeWaitForEvent_value(&order, n);
            }
            match kind {
                0 => cut.luma(&cb, &own, 0).unwrap(),
                1 => copy_over(&cb, &titles[1][0], &own),
                2 => {
                    let rp = MTLRenderPassDescriptor::renderPassDescriptor();
                    // SAFETY: colour attachment 0 always exists.
                    let c = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
                    c.setTexture(Some(&own));
                    c.setLoadAction(MTLLoadAction::Clear);
                    c.setStoreAction(MTLStoreAction::Store);
                    cb.renderCommandEncoderWithDescriptor(&rp).unwrap().endEncoding();
                }
                _ => copy_over(&cb, &depth, &title[1]),
            }
            if event {
                cb.encodeSignalEvent_value(&order, n + 1);
            }
            cb.commit();
            all.push((made, pair, cb));
        }
        all.iter().for_each(|(_, _, cb)| cb.waitUntilCompleted());
        all.iter().for_each(|(_, pair, _)| pair.waitUntilCompleted());
        let mut rows: Vec<[f64; 4]> = all[4..]
            .iter()
            .filter_map(|(made, pair, cb)| {
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
                let (made, at) = (made.as_ref()?, cb.GPUStartTime());
                let from = made.GPUStartTime();
                Some([made.GPUEndTime() - from, at - from, at - made.GPUEndTime(), at - pair.GPUEndTime()].map(|s| s * 1e3))
            })
            .collect();
        let median = [0, 1, 2, 3].map(|i| {
            rows.sort_by(|a, b| a[i].total_cmp(&b[i]));
            rows[rows.len() / 2][i]
        });
        eprintln!(
            "next buffer: interpolation {:.2} ms; starts {:+.2} after its start, {:+.2} after its end, {:+.2} after the pair",
            median[0], median[1], median[2], median[3]
        );
    }
    set_beside(None);
}

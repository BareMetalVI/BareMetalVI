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

/// 3 and 4 pictures a real frame of the passing sign, by the title's motion and depth: the lettering is
/// where it is to be at a quarter, a half and three quarters of the way, and at the thirds. The real pictures
/// are twelve steps of the sign's apart (2 by 1 pixels each), so every one of those is a whole number of pixels.
#[test]
fn more_pictures_land_where_they_are_to_be() {
    let Some((m, q)) = gpu() else { return };
    const STEP: [i32; 2] = [2, -1];
    const OUT: [usize; 2] = [960, 540];
    const IN: [usize; 2] = [480, 270];
    let on = |x: i32, y: i32, at: i32| {
        let [left, top] = [300 + STEP[0] * at, 300 + STEP[1] * at];
        ((left..left + 240).contains(&x) && (top..top + 160).contains(&y)).then_some([x - left, y - top])
    };
    let hash = |x: i32, y: i32| ((x as u32).wrapping_mul(0x9e37_79b1) ^ (y as u32).wrapping_mul(0x85eb_ca77)).wrapping_mul(0x2c1b_3c6d) >> 24;
    let grey = |x: usize, y: usize, at: i32| match on(x as i32, y as i32, at) {
        Some([x, y]) if x % 18 < 15 && y % 24 < 21 && hash(x / 3, y / 3) % 2 == 0 => 235,
        Some(_) => 50,
        None => 90 + (hash(x as i32 / 8, y as i32 / 8) % 60) as u8,
    };
    let mut worst = [0.0f64; 2];
    for (factor, places, metalfx) in [(3, vec![4, 8], false), (4, vec![3, 6, 9], false), (3, vec![4, 8], true), (4, vec![3, 6, 9], true)] {
        let mut fi = FrameInterp { factor, metalfx, ..FrameInterp::new(Mode::Scene) };
        let start = Instant::now();
        let last = 6;
        let mut made = Vec::new();
        for n in 0..=last {
            let sign = |x: usize, y: usize| on(2 * x as i32, 2 * y as i32, 12 * n).is_some();
            let mv = motion(&m, &q, IN, |x, y| if sign(x, y) { STEP.map(|s| -12.0 * s as f32 / 2.0) } else { [0.0; 2] });
            let px: Vec<u8> = (0..IN[0] * IN[1])
                .flat_map(|i| if sign(i % IN[0], i / IN[0]) { 0.03f32 } else { 0.002 }.to_le_bytes())
                .collect();
            let depth = filled(&m, &q, MTLPixelFormat::R32Float, IN, &px);
            let scene = [picture(&m, &q, OUT, |x, y| grey(x, y, 12 * n)), depth, mv];
            made.clear();
            if fi.real_frame(&m.dev, &q, &scene[0], Some(&scene), start + ms(100 * n as u64)) {
                made = fi.made.clone();
            }
            finish(&q);
        }
        assert_eq!(made.len(), places.len(), "factor {factor}: {:?}", fi.counters());
        for (t, place) in made.iter().zip(places) {
            let at = 12 * (last - 1) + place;
            let (mut sign, mut rest) = ([0.0, 0.0], [0.0, 0.0]);
            for (i, got) in read(&m, &q, t).into_iter().enumerate() {
                let (x, y) = (i % OUT[0], i / OUT[0]);
                let sum = if on(x as i32, y as i32, at).is_some() { &mut sign } else { &mut rest };
                sum[0] += (f64::from(got) - f64::from(grey(x, y, at))).abs();
                sum[1] += 1.0;
            }
            let [sign, rest] = [sign, rest].map(|s| s[0] / s[1]);
            eprintln!("factor {factor}, metalfx {metalfx}, at {place}/12: sign {sign:.2} rest {rest:.2}");
            if metalfx {
                // Where the sign has left the newer picture, its strip stays as at the quarter.
                assert!(sign < 13.0 && rest < 2.0, "factor {factor} at {place}/12: {sign:.2} {rest:.2}");
            } else {
                worst = [worst[0].max(sign), worst[1].max(rest)];
            }
        }
        assert!(fi.counters().more > 0 && fi.counters().failed == 0, "{:?}", fi.counters());
    }
    assert!(worst[0] < 6.0 && worst[1] < 2.0, "{worst:?}");
}

/// `BAREMETAL_PRESENT_MADE_SIZE`: smaller made pictures show the same, a new size starts anew.
#[test]
fn smaller_made_pictures_show_the_same() {
    let Some((m, q)) = gpu() else { return };
    let mut fi = FrameInterp { percent: 50, ..FrameInterp::new(Mode::On) };
    let start = Instant::now();
    for n in 0..10 {
        if n == 5 {
            fi.percent = 100;
        }
        let frame = square(&m, &q, 8 + 8 * n);
        let shown = fi.real_frame(&m.dev, &q, &frame, None, start + ms(100 * n as u64));
        finish(&q);
        assert_eq!(shown, matches!(n, 3 | 4 | 8 | 9), "{n}");
        if shown {
            let t = fi.output().unwrap();
            let scale = SIZE[0] / t.width();
            assert_eq!(scale, if n < 5 { 2 } else { 1 });
            let px = read(&m, &q, t);
            let bright: Vec<usize> = px.iter().enumerate().filter(|(_, p)| **p > 127).map(|(i, _)| i % t.width() * scale).collect();
            let middle = bright.iter().sum::<usize>() as f32 / bright.len() as f32 + scale as f32 / 2.0;
            let wanted = (8 + 8 * n) as f32 + 8.0 - 4.0;
            assert!((middle - wanted).abs() <= 1.0, "{n}: {middle} for {wanted}");
        }
    }
    assert_eq!(fi.counters().failed, 0);
}

/// What all made pictures of a real frame cost, from the copy of the real one to the last mend, by the factor
/// and the output: the GPU time a frame takes in a row of 48, with nothing beside it.
/// `BAREMETAL_PRESENT_ROAD_EDGE=1` as the title is played.
#[test]
#[ignore = "a measurement, for an optimised program"]
fn what_each_factor_costs() {
    let Some((m, q)) = gpu() else { return };
    for (out, input) in [([1920, 1080], [1280, 720]), ([2560, 1440], [1920, 1080]), ([3840, 2160], [1920, 1080])] {
        let mv = motion(&m, &q, input, |x, y| [(x as f32 / input[0] as f32 - 0.5) * -40.0, -40.0 * y as f32 / input[1] as f32]);
        let depth = filled(&m, &q, MTLPixelFormat::R32Float, input, &0.01f32.to_le_bytes().repeat(input[0] * input[1]));
        let scene = [picture(&m, &q, out, |x, y| ((x * 7 + y * 13) % 256) as u8), depth, mv];
        let sizes = [100, 75, 67, 50].into_iter().flat_map(|p| [2, 3, 4].map(|f| (p, f, false)));
        for (percent, factor, metalfx) in sizes.chain([(100, 3, true), (100, 4, true)]) {
            let mut fi = FrameInterp { factor, percent, metalfx, ..FrameInterp::new(Mode::Scene) };
            let start = Instant::now();
            let mut marks = Vec::new();
            for n in 0..64u64 {
                fi.real_frame(&m.dev, &q, &scene[0], Some(&scene), start + ms(50 * n));
                if n == 15 || n == 63 {
                    if fi.made.is_empty() {
                        break;
                    }
                    marks.push(after(&m, &q, fi.made.last().unwrap()));
                }
            }
            if marks.len() < 2 {
                eprintln!("made at {percent} %, factor {factor}, output {out:?} from {input:?}: nothing made, {:?}", fi.counters());
                continue;
            }
            let ends = [&marks[0], &marks[1]].map(|cb| {
                cb.waitUntilCompleted();
                cb.GPUEndTime()
            });
            eprintln!("factor {factor}, metalfx {metalfx}, made at {percent} %, output {out:?} from {input:?}: {:.2} ms a real frame", (ends[1] - ends[0]) / 48.0 * 1e3);
            assert_eq!(fi.counters().failed, 0);
        }
    }
}

/// A command buffer that ends after `t` was written.
fn after(m: &crate::metal::Metal, q: &Queue, t: &Tex) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
    let b = m.dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).unwrap();
    let cb = q.commandBuffer().unwrap();
    let e = cb.blitCommandEncoder().unwrap();
    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
    let one = MTLSize { width: 1, height: 1, depth: 1 };
    // SAFETY: one texel of 4 bytes into 16.
    unsafe {
        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(t, 0, 0, origin, one, &b, 0, 4, 4)
    };
    e.endEncoding();
    cb.commit();
    cb
}

/// Real pictures of a run made again: `INTERP_FRAMES` is a folder as `saved_frames_are_made_again` takes. Of six
/// in a row the first is the one before, and between the third and the last (3), or the second and the last (4),
/// all others are left out and made. They go three or four times as far as in the game. The pictures are
/// written to `INTERP_OUT`; printed is the mean difference (of 255) and that of the worst hundredth of the
/// 40 by 40 squares.
#[test]
#[ignore = "takes a folder of frames saved in a run (INTERP_FRAMES)"]
fn left_out_frames_are_made_again() {
    use crate::metalfx_interpolate::tests::{from_half, read_rgb, to_half};
    let var = |name: &str| PathBuf::from(std::env::var(name).expect(name));
    let (dir, to) = (var("INTERP_FRAMES"), var("INTERP_OUT"));
    let Some((m, q)) = gpu() else { return };
    let file = |n: u64, name: &str| dir.join(format!("generated_{n}.{name}"));
    let there = |n: u64| (0..5).all(|k| file(n + k, "motion.bin").exists());
    let rows: Vec<u64> = (1..100_000).filter(|&n| there(n) && !there(n - 1)).collect();
    assert!(!rows.is_empty(), "no five frames in a row");
    for first in rows {
        let ppm = |n, name| ppm_file(&file(n, name));
        let (w, h, _) = ppm(first, "interp-prev.ppm");
        // `real[k]` is frame `first - 1 + k`; the motion of `first + k` leads to the one before it.
        let real: Vec<Vec<u8>> = std::iter::once(ppm(first, "interp-prev.ppm").2).chain((0..5).map(|k| ppm(first + k, "interp-next.ppm").2)).collect();
        let vectors: Vec<Vec<[f32; 2]>> = (0..5)
            .map(|k| {
                let px = std::fs::read(file(first + k, "motion.bin")).unwrap();
                let read = |b: &[u8]| from_half(u16::from_le_bytes([b[0], b[1]]));
                px.chunks_exact(4).map(|p| [read(&p[..2]), read(&p[2..])]).map(|v| if v[0] < -5000.0 { [0.0; 2] } else { v }).collect()
            })
            .collect();
        let texels = vectors[0].len();
        let iw = ((texels * w) as f64 / h as f64).sqrt().round() as usize;
        let input = [iw, texels / iw];
        let picture = |k: usize| {
            let px: Vec<u8> = real[k].chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
            filled(&m, &q, MTLPixelFormat::RGBA8Unorm, [w, h], &px)
        };
        // Where each pixel of `real[now]` was in `real[was]`.
        let title = |now: usize, was: usize| {
            let way = (0..texels).flat_map(|i| {
                let start = [(i % iw) as f32, (i / iw) as f32];
                let mut at = start;
                for k in (was..now).rev() {
                    let [x, y] = [0, 1].map(|c| at[c].round().clamp(0.0, input[c] as f32 - 1.0) as usize);
                    let v = vectors[k][y * iw + x];
                    at = [at[0] + v[0], at[1] + v[1]];
                }
                [at[0] - start[0], at[1] - start[1]]
            });
            let px: Vec<u8> = way.flat_map(|c| to_half(c).to_le_bytes()).collect();
            filled(&m, &q, MTLPixelFormat::RG16Float, input, &px)
        };
        let depth = |k: usize| {
            let px = std::fs::read(file(first + k.max(1) as u64 - 1, "depth.bin")).unwrap();
            filled(&m, &q, MTLPixelFormat::R32Float, input, &px)
        };
        // The last is a step as in the game, with nothing to compare.
        for (factor, a, b) in [(3, 2, 5), (4, 1, 5), (4, 2, 3)] {
            for (form, metalfx, percent) in [
                ("metalfx", true, 100),
            ("motion", false, 100),
            ("motion75", false, 75),
            ("motion67", false, 67),
            ("motion50", false, 50),
        ] {
                let mut fi = FrameInterp { factor, percent, metalfx, ..FrameInterp::new(Mode::Scene) };
                let start = Instant::now();
                // The first stands still until MetalFX is warm.
                let still = [picture(0), depth(0), title(0, 0)];
                let before = if b - a == 1 { a - 1 } else { 0 };
                let still = if before == 0 { still } else { [picture(before), depth(before), title(0, 0)] };
                let steps = [&still, &still, &still, &still, &[picture(a), depth(a), title(a, before)], &[picture(b), depth(b), title(b, a)]];
                let mut at = 0;
                for (n, scene) in steps.into_iter().enumerate() {
                    at += [40, 40, 40, 40, 40 * (a - before) as u64, 40 * (b - a) as u64][n];
                    fi.real_frame(&m.dev, &q, &scene[0], Some(scene), start + ms(at));
                    finish(&q);
                }
                assert_eq!(fi.made.len(), factor - 1, "{form}: {:?}", fi.counters());
                for (k, made) in (a + 1..).zip(&fi.made) {
                    let (small, [mw, mh]) = (read_rgb(&m, &q, made), size(made));
                    // As it is drawn over the whole window: between four pixels.
                    let at = |x: usize, w: usize, mw: usize| {
                        let p = ((x as f32 + 0.5) * mw as f32 / w as f32 - 0.5).clamp(0.0, mw as f32 - 1.0);
                        (p as usize, (p as usize + 1).min(mw - 1), p.fract())
                    };
                    let mut rgb = Vec::with_capacity(w * h * 3);
                    for y in 0..h {
                        let (y0, y1, fy) = at(y, h, mh);
                        for x in 0..w {
                            let (x0, x1, fx) = at(x, w, mw);
                            for c in 0..3 {
                                let p = |x: usize, y: usize| f32::from(small[(y * mw + x) * 3 + c]);
                                let row = |y| p(x0, y) * (1.0 - fx) + p(x1, y) * fx;
                                rgb.push((row(y0) * (1.0 - fy) + row(y1) * fy).round() as u8);
                            }
                        }
                    }
                    let save = |name: &str, rgb: &[u8]| {
                        let ppm = [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb.to_vec()].concat();
                        std::fs::write(to.join(format!("{first}.{}{factor}x{}.{name}.ppm", if b == 5 { "" } else { "once-" }, k - a)), ppm).unwrap();
                    };
                    if b < 5 {
                        save(form, &rgb);
                        continue;
                    }
                    let mut squares = vec![(0u64, 0u64); w.div_ceil(40) * h.div_ceil(40)];
                    for (i, (a, b)) in rgb.chunks_exact(3).zip(real[k].chunks_exact(3)).enumerate() {
                        let s = &mut squares[i / w / 40 * w.div_ceil(40) + i % w / 40];
                        s.0 += a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum::<u64>();
                        s.1 += 3;
                    }
                    let all = squares.iter().fold((0, 0), |a, s| (a.0 + s.0, a.1 + s.1));
                    let mut worst: Vec<f64> = squares.iter().map(|s| s.0 as f64 / s.1 as f64).collect();
                    worst.sort_by(|a, b| b.total_cmp(a));
                    worst.truncate(worst.len().div_ceil(100));
                    eprintln!(
                        "left out {first} {factor}x {}/{factor} {form:<8}: all {:5.2} worst squares {:5.2}",
                        k - a,
                        all.0 as f64 / all.1 as f64,
                        worst.iter().sum::<f64>() / worst.len() as f64
                    );
                    save(form, &rgb);
                    save("truth", &real[k]);
                }
            }
        }
    }
}

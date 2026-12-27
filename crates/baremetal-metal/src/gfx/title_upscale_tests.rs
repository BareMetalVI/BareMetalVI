//! `BAREMETAL_FSR4` in place of the title's upscaler, on synthetic inputs, with MetalFX itself where the
//! player's runtime would answer.

use super::*;
use crate::backend::ComputeBackend;
use crate::metalfx_temporal::TemporalDesc;

const IN: [usize; 2] = [320, 180];
const OUT: [usize; 2] = [640, 360];

fn blit(
    queue: &crate::metal::Queue,
    make: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>),
) {
    let cb = queue.0.commandBuffer().expect("command buffer");
    let e = Encoding::new(cb.blitCommandEncoder().expect("blit"));
    make(&e);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
}

const ORIGIN: MTLOrigin = MTLOrigin { x: 0, y: 0, z: 0 };

fn whole([width, height]: [usize; 2]) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

/// A texture of `texels`, rows packed; a depth-stencil one gets its depth.
fn texture(
    m: &Metal,
    queue: &crate::metal::Queue,
    format: Format,
    [w, h]: [usize; 2],
    texels: &[u8],
) -> Rc<Texture> {
    let depth = format == Format::D32FloatS8;
    let desc = TextureDesc {
        unordered_access: !depth,
        ..TextureDesc::d2(format, w, h)
    };
    let t = m.create_texture(&desc).expect("texture");
    let (from, at) = m.host_buffer(texels.len()).expect("buffer");
    // SAFETY: a new buffer of that length.
    unsafe { std::ptr::copy_nonoverlapping(texels.as_ptr(), at, texels.len()) };
    let options = if depth {
        MTLBlitOption::DepthFromDepthStencil
    } else {
        MTLBlitOption::None
    };
    // SAFETY: the buffer holds the whole texture.
    blit(queue, |e| unsafe {
        e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
            &from.buf, at as usize - from.base as usize, texels.len() / h, texels.len(), whole([w, h]), &t.tex, 0, 0, ORIGIN, options,
        );
    });
    Rc::new(t)
}

/// The texels of `t` as halves, all channels.
fn halves(m: &Metal, queue: &crate::metal::Queue, t: &Texture) -> Vec<u16> {
    let size @ [w, h] = m.texture_size(t);
    let (to, at) = m.host_buffer(w * h * 8).expect("buffer");
    // SAFETY: the buffer holds the whole texture.
    blit(queue, |e| unsafe {
        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &t.tex, 0, 0, ORIGIN, whole(size), &to.buf, at as usize - to.base as usize, w * 8, w * h * 8,
        );
    });
    // SAFETY: the GPU is done with it.
    unsafe { std::slice::from_raw_parts(at.cast_const().cast::<u16>(), w * h * 4) }.to_vec()
}

/// The first texel, if all are the same but for a rounding.
fn only(texels: &[u16]) -> [f32; 4] {
    let of = |t: &[u16]| [0, 1, 2, 3].map(|n| super::super::metalfx_check::half(t[n]));
    let first = of(texels);
    let near = |t: &[u16]| of(t).iter().zip(first).all(|(a, b)| (a - b).abs() < 0.01);
    assert!(texels.chunks_exact(4).all(near), "one value was expected");
    first
}

fn floats(m: &Metal, values: [f32; 2]) -> (Rc<Buffer>, *const u8) {
    let (buffer, at) = m.host_buffer(8).expect("buffer");
    // SAFETY: a new buffer of 8 bytes.
    unsafe { at.cast::<[f32; 2]>().write_unaligned(values) };
    (Rc::new(buffer), at.cast_const())
}

fn grey(half: u16, [w, h]: [usize; 2]) -> Vec<u8> {
    [half.to_le_bytes(); 4].concat().repeat(w * h)
}

/// A grey picture of 0.5, at the far plane, still; output, history and locks hold 3, 5 and 1.
fn parts(m: &Metal, queue: &crate::metal::Queue) -> UpscaleParts<Metal> {
    let [w, h] = IN;
    UpscaleParts {
        color: texture(m, queue, Format::Rgba16Float, IN, &grey(0x3800, IN)),
        depth: texture(m, queue, Format::D32FloatS8, IN, &vec![0; w * h * 4]),
        motion: texture(m, queue, Format::Rg16Float, IN, &vec![0; w * h * 4]),
        exposure: texture(m, queue, Format::R32Float, [1, 1], &0.25f32.to_le_bytes()),
        exposure_line: [2.0, 0.25],
        output: texture(m, queue, Format::Rgba16Float, OUT, &grey(0x4200, OUT)),
        history: texture(m, queue, Format::Rgba16Float, OUT, &grey(0x4500, OUT)),
        locks: Some(texture(
            m,
            queue,
            Format::Rgba16Float,
            OUT,
            &grey(0x3c00, OUT),
        )),
        factors: floats(m, [2.0, 0.25]),
        jitter_at: floats(m, [0.25, -0.5]),
        jitter: [0.25, -0.5],
        reset: false,
    }
}

fn scaler(m: &Metal, input: [usize; 2], output: [usize; 2]) -> TemporalScaler {
    let desc = TemporalDesc {
        input,
        output,
        color: MTLPixelFormat::RGBA16Float,
        depth: MTLPixelFormat::Depth32Float_Stencil8,
        motion: MTLPixelFormat::RG16Float,
        output_format: MTLPixelFormat::RGBA16Float,
        auto_exposure: false,
    };
    TemporalScaler::new(&m.dev, desc).expect("a scaler")
}

/// One picture on its own command buffer. How often the title's dispatch ran.
fn picture(
    m: &Metal,
    queue: &crate::metal::Queue,
    upscale: &TitleUpscale<Metal>,
    waves: bool,
) -> usize {
    let title = Cell::new(0);
    let cb = queue.0.commandBuffer().expect("command buffer");
    let order = Order::new(&m.dev, waves);
    let ran = m.encode_title_upscale(&cb, upscale, Some(&order), || {
        title.set(title.get() + 1);
        Ok(())
    });
    assert_eq!(ran, Ok(()));
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
    title.get()
}

fn metal() -> Option<(Metal, crate::metal::Queue)> {
    let m = crate::msc::test_resource(Metal::new())?;
    let queue = m.create_queue().expect("queue");
    let made = Made::new(&m, scaler(&m, IN, OUT)).expect("made");
    m.title_upscale.borrow_mut().made = Some(made);
    Some((m, queue))
}

/// In place of the title's: the output with its factors, and a history the title can go on from.
#[test]
fn the_picture_goes_into_the_output_and_the_titles_history() {
    let Some((m, queue)) = metal() else { return };
    for waves in [false, true] {
        let up = TitleUpscale {
            parts: Ok(parts(&m, &queue)),
            shown: true,
            both: false,
        };
        assert_eq!(
            picture(&m, &queue, &up, waves),
            0,
            "the title's does not run"
        );
        let p = up.parts.as_ref().unwrap();
        let near = |texture: &Texture, wanted: [f32; 4]| {
            let found = only(&halves(&m, &queue, texture));
            assert!(
                found.iter().zip(wanted).all(|(a, b)| (a - b).abs() < 0.01),
                "{found:?} for {wanted:?}"
            );
        };
        // 0.5 x 2 x 0.25.
        near(&p.output, [0.25, 0.25, 0.25, 1.0]);
        near(&p.history, [0.25, 0.25, 0.25, 0.0]);
        near(p.locks.as_ref().unwrap(), [0.0; 4]);
    }
    let state = m.title_upscale.borrow();
    assert!(state.going);
    // 2 x 0.25 + 0.25; the colour's own would be 1 / 9.6; and the jitter as the GPU saw it.
    // SAFETY: the GPU is done with it.
    let notes = unsafe {
        state
            .made
            .as_ref()
            .unwrap()
            .notes
            .contents()
            .cast::<[f32; 4]>()
            .read()
    };
    assert!(
        (notes[0] - 0.75).abs() < 1e-3 && (notes[1] - 1.0 / 9.6).abs() < 1e-2,
        "{notes:?}"
    );
    assert_eq!(notes[2..], [0.25, -0.5]);
}

/// Whatever FSR 4 cannot make, the title does; and the picture after it starts anew.
#[test]
fn the_title_upscales_what_fsr_4_cannot() {
    let Some((m, queue)) = metal() else { return };
    let of = |parts| TitleUpscale {
        parts,
        shown: true,
        both: false,
    };
    let good = || parts(&m, &queue);
    let said = || m.title_upscale.borrow().said.clone();
    let resets = |parts: &UpscaleParts<Metal>| {
        let mut state = m.title_upscale.borrow_mut();
        let going = state.going;
        let (frame, _) = state.frame(&m, parts).expect("a frame");
        (going, frame.reset, frame.jitter)
    };
    assert_eq!(resets(&good()), (false, true, [-0.25, 0.5]), "the first");
    assert_eq!(picture(&m, &queue, &of(Ok(good())), false), 0);
    assert_eq!(resets(&good()), (true, false, [-0.25, 0.5]));
    assert!(
        resets(&UpscaleParts {
            reset: true,
            ..good()
        })
        .1,
        "the title's own cut"
    );

    assert_eq!(picture(&m, &queue, &of(Err("no motion")), false), 1);
    assert_eq!(said(), "no motion");
    assert!(resets(&good()).1, "after the title's picture");
    let small = grey(0, IN);
    let wrong = [
        UpscaleParts {
            output: texture(&m, &queue, Format::Rgba16Float, IN, &small),
            ..good()
        },
        UpscaleParts {
            history: texture(&m, &queue, Format::Rgba16Float, IN, &small),
            ..good()
        },
        UpscaleParts {
            depth: texture(
                &m,
                &queue,
                Format::R32Float,
                IN,
                &small[..IN[0] * IN[1] * 4],
            ),
            ..good()
        },
    ];
    for (parts, why) in wrong
        .into_iter()
        .zip(["made ready for", "cannot write", "depth"])
    {
        let up = of(Ok(parts));
        assert_eq!(picture(&m, &queue, &up, false), 1);
        assert!(said().contains(why), "{:?} for {why:?}", said());
        let output = &up.parts.as_ref().unwrap().output;
        assert!(
            why == "made ready for" || only(&halves(&m, &queue, output))[0] == 3.0,
            "left to the title"
        );
    }
    // Without a runtime at all.
    let m = Metal::new().expect("Metal");
    let queue = m.create_queue().expect("queue");
    let up = of(Ok(parts(&m, &queue)));
    assert_eq!(
        [
            picture(&m, &queue, &up, false),
            picture(&m, &queue, &up, false)
        ],
        [1, 1]
    );
}

/// With both, each keeps its own history and the switch only picks what is seen; turned off, only the
/// title's runs.
#[test]
fn both_run_and_one_is_seen() {
    let Some((m, queue)) = metal() else { return };
    let seen = |shown, both| {
        let up = TitleUpscale {
            parts: Ok(parts(&m, &queue)),
            shown,
            both,
        };
        let title = picture(&m, &queue, &up, true);
        let p = up.parts.as_ref().unwrap();
        let [output, history] = [&p.output, &p.history].map(|t| only(&halves(&m, &queue, t))[0]);
        (title, output, history, m.title_upscale.borrow().going)
    };
    let (title, output, history, going) = seen(true, true);
    assert!((output - 0.25).abs() < 0.01);
    assert_eq!((title, history, going), (1, 5.0, true));
    assert_eq!(seen(false, true), (1, 3.0, 5.0, true));
    assert_eq!(seen(false, false), (1, 3.0, 5.0, false));
}

/// A picture that the encode thread encodes later, between passes that need it there.
#[test]
fn a_recorded_picture_is_made_in_its_place() {
    let Some((m, queue)) = metal() else { return };
    let up = TitleUpscale {
        parts: Ok(parts(&m, &queue)),
        shown: true,
        both: false,
    };
    let p = up.parts.as_ref().unwrap();
    let real = queue.0.commandBuffer().expect("command buffer");
    let cb = rec::record(real.clone(), rec::Mode::Inline);
    let order = Order::new(&m.dev, true);
    assert_eq!(
        m.encode_title_upscale(&cb, &up, Some(&order), || Ok(())),
        Ok(())
    );
    let e = Encoding::new(cb.blitCommandEncoder().expect("blit"));
    order.wait_blit(&e);
    // SAFETY: two textures of one size and format.
    unsafe {
        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &p.output.tex, 0, 0, ORIGIN, whole(OUT), &p.history.tex, 0, 0, ORIGIN,
        );
    }
    e.end();
    cb.commit();
    real.waitUntilCompleted();
    assert_eq!(
        real.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        real.error()
    );
    assert_eq!(
        only(&halves(&m, &queue, &p.history))[3],
        1.0,
        "the output's alpha, copied after"
    );
}

/// The 8 texels of the output across an edge from 0 to 1 in the middle of the picture, by the scaler
/// that [`crate::fsr4`] made (its test).
pub(crate) fn an_edge(m: &Metal, input: [usize; 2], output: [usize; 2]) -> Vec<f32> {
    let queue = m.create_queue().expect("queue");
    let colour = (0..input[0] * input[1]).flat_map(|n| {
        [if n % input[0] < input[0] / 2 {
            0
        } else {
            0x3c00u16
        }; 4]
    });
    let colour: Vec<u8> = colour.flat_map(u16::to_le_bytes).collect();
    let zeros = vec![0; input[0] * input[1] * 4];
    let empty = || texture(m, &queue, Format::Rgba16Float, output, &grey(0, output));
    let parts = UpscaleParts {
        color: texture(m, &queue, Format::Rgba16Float, input, &colour),
        depth: texture(m, &queue, Format::D32FloatS8, input, &zeros),
        motion: texture(m, &queue, Format::Rg16Float, input, &zeros),
        output: empty(),
        history: empty(),
        locks: None,
        factors: floats(m, [1.0, 1.0]),
        jitter_at: floats(m, [0.0, 0.0]),
        jitter: [0.0, 0.0],
        reset: true,
        ..parts(m, &queue)
    };
    let up = TitleUpscale {
        parts: Ok(parts),
        shown: true,
        both: false,
    };
    assert_eq!(
        picture(m, &queue, &up, false),
        0,
        "{}",
        m.title_upscale.borrow().said
    );
    let middle = output[1] / 2 * output[0] + output[0] / 2 - 4;
    let texels = halves(m, &queue, &up.parts.as_ref().unwrap().output);
    texels[middle * 4..(middle + 8) * 4]
        .chunks_exact(4)
        .map(|t| super::super::metalfx_check::half(t[0]))
        .collect()
}

/// Kept frames of the title through the same way, by the runtime that `BAREMETAL_FSR4` names, or by
/// MetalFX without it: the times, and the last four pictures of each stretch.
/// `BAREMETAL_UPSCALE_FRAMES=<folder in>,<folder out>[,<width>x<height>]`; a file is
/// `<frame>_<width>x<height>.bin`: four f32 (FidelityFX's jitter, two not used), then colour
/// (RGBA16Float), depth (f32) and motion (RG16Float), rows packed. They go to 1920x1080; with a size
/// they are blown up to it first and go to twice that, which is good for the times only.
#[test]
#[ignore = "reads kept frames of the title"]
fn kept_frames() {
    let asked = baremetal_core::switches::UPSCALE_FRAMES
        .var()
        .expect("BAREMETAL_UPSCALE_FRAMES=<in>,<out>");
    let mut asked = asked.split(',');
    let (from, to) = (
        asked.next().unwrap(),
        std::path::Path::new(asked.next().expect("<in>,<out>")),
    );
    let sides = |size: &str| {
        let (w, h) = size.split_once('x')?;
        Some([w.parse::<usize>().ok()?, h.parse::<usize>().ok()?])
    };
    let blown = asked
        .next()
        .map(|size| sides(size).expect("<width>x<height>"));
    std::fs::create_dir_all(to).expect("the folder of the pictures");
    let files = std::fs::read_dir(from)
        .expect("the folder of the frames")
        .map(|e| e.unwrap().path());
    let mut files: Vec<_> = files
        .filter(|p| p.extension().is_some_and(|e| e == "bin"))
        .collect();
    files.sort();
    let name = |path: &std::path::Path| {
        let (frame, size) = path.file_stem()?.to_str()?.split_once('_')?;
        Some((frame.parse::<u64>().ok()?, sides(size)?))
    };
    let frames: Vec<_> = files.iter().filter_map(|p| Some(name(p)?.0)).collect();
    let kept = name(&files[0]).expect("a frame's name").1;
    let input = blown.unwrap_or(kept);
    let output = blown.map_or([1920, 1080], |size| size.map(|s| 2 * s));
    let m = Metal::new().expect("Metal");
    let queue = m.create_queue().expect("queue");
    let run = if baremetal_core::switches::FSR4.var().is_ok() {
        "fsr4"
    } else {
        "metalfx"
    };
    if run == "fsr4" {
        let scale = input[0] as f32 / output[0] as f32 + 1e-4;
        let loaded = crate::fsr4::tests::load_asked(output.map(|s| s as u32), scale);
        println!("{run}: {loaded:?}");
    } else {
        m.title_upscale.borrow_mut().made =
            Some(Made::new(&m, scaler(&m, input, output)).expect("made"));
    }
    let empty = || texture(&m, &queue, Format::Rgba16Float, output, &grey(0, output));
    let (result, history) = (empty(), empty());
    let (mut last, mut cpu, mut gpu, mut own) = (None, Vec::new(), Vec::new(), Vec::new());
    for path in &files {
        let (frame, size) = name(path).expect("a frame's name");
        assert_eq!(size, kept, "{path:?}");
        let bytes = std::fs::read(path).expect("a frame");
        let texels = size[0] * size[1];
        assert_eq!(bytes.len(), 16 + texels * 16, "{path:?}");
        let head = |i: usize| f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap());
        let (colour, rest) = bytes[16..].split_at(texels * 8);
        let (depth, motion) = rest.split_at(texels * 4);
        let blow = |texels: &[u8], bytes: usize| -> Vec<u8> {
            let at = |x: usize, y: usize| {
                (y * kept[1] / input[1] * kept[0] + x * kept[0] / input[0]) * bytes
            };
            (0..input[0] * input[1])
                .flat_map(|n| {
                    texels[at(n % input[0], n / input[0])..][..bytes]
                        .iter()
                        .copied()
                })
                .collect()
        };
        let jitter = [-head(0), -head(1)];
        let up = TitleUpscale {
            parts: Ok(UpscaleParts {
                color: texture(&m, &queue, Format::Rgba16Float, input, &blow(colour, 8)),
                depth: texture(&m, &queue, Format::D32FloatS8, input, &blow(depth, 4)),
                motion: texture(&m, &queue, Format::Rg16Float, input, &blow(motion, 4)),
                // Not kept: the colour's own is taken.
                exposure: texture(&m, &queue, Format::R32Float, [1, 1], &[0; 4]),
                exposure_line: [0.0, 0.0],
                output: result.clone(),
                history: history.clone(),
                locks: None,
                factors: floats(&m, [1.0, 1.0]),
                jitter_at: floats(&m, jitter),
                jitter,
                reset: last != Some(frame.wrapping_sub(1)),
            }),
            shown: true,
            both: false,
        };
        last = Some(frame);
        let cb = queue.0.commandBuffer().expect("command buffer");
        let begun = std::time::Instant::now();
        let ran =
            m.encode_title_upscale(&cb, &up, None, || Err("the title's was asked for".into()));
        cpu.push(begun.elapsed().as_secs_f64() * 1e3);
        assert_eq!(ran, Ok(()), "{path:?}: {}", m.title_upscale.borrow().said);
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            cb.error()
        );
        let state = m.title_upscale.borrow();
        let (made, slot) = (
            state.made.as_ref().unwrap(),
            (state.pictures as usize - 1) % SLOTS,
        );
        let time = made
            .time(&m, slot)
            .map_or([f64::NAN; 2], |us| us.map(|us| us as f64 / 1e3));
        gpu.push(time[0]);
        own.push(time[1]);
        if blown.is_some() || frames.contains(&(frame + 4)) {
            continue;
        }
        // SAFETY: the GPU is done with it.
        let exposure =
            unsafe { made.notes.contents().cast::<[f32; 4]>().add(slot).read() }[0] * 1.6;
        let curve = |h: &u16| {
            let v = super::super::metalfx_check::half(*h) * exposure;
            (255.0 * (v / (1.0 + v)).powf(1.0 / 2.2)).round() as u8
        };
        let picture: Vec<u8> = halves(&m, &queue, &result)
            .chunks_exact(4)
            .flat_map(|t| [0, 1, 2].map(|n| curve(&t[n])))
            .collect();
        let head = format!("P6\n{} {}\n255\n", output[0], output[1]);
        std::fs::write(
            to.join(format!("{run}-{frame:05}.ppm")),
            [head.as_bytes(), &picture].concat(),
        )
        .expect("a picture");
    }
    let first = [cpu.remove(0), gpu.remove(0)];
    for list in [&mut cpu, &mut gpu, &mut own] {
        list.sort_by(f64::total_cmp);
    }
    let of = |list: &[f64]| [50, 95, 100].map(|part| list[(list.len() - 1) * part / 100]);
    println!(
        "{run}: {input:?} to {output:?}, first [CPU, GPU] {first:.2?} ms; then middle, 95 %, longest: CPU {:.2?}, GPU {:.2?}, of it our own passes {:.2?} ms; Metal holds {} MB",
        of(&cpu),
        of(&gpu),
        of(&own),
        m.dev.currentAllocatedSize() >> 20
    );
}

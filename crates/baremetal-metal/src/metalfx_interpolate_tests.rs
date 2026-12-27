//! MetalFX frame interpolator tests on synthetic pictures: no title data. Several of them are
//! probes of what MetalFX does (formats, motion sign, camera values, cost); each says what it
//! found in its doc comment.

use super::*;
use crate::metal::Metal;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLLoadAction, MTLOrigin, MTLRenderPassDescriptor, MTLResourceOptions, MTLSize, MTLStoreAction,
    MTLTextureDescriptor,
};

pub(crate) type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
pub(crate) type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// The size of the small pictures: colour, depth and motion all this size, so a motion vector of
/// one is one pixel of every texture.
pub(crate) const SIZE: [usize; 2] = [160, 90];

fn desc(color: MTLPixelFormat) -> InterpolateDesc {
    InterpolateDesc {
        input: SIZE,
        output: SIZE,
        color,
        depth: MTLPixelFormat::Depth32Float,
        motion: MTLPixelFormat::RG16Float,
        output_format: color,
    }
}

/// The device and a queue, or `None` (said why) without a GPU or MetalFX frame interpolation.
pub(crate) fn gpu() -> Option<(Metal, Queue)> {
    let m = crate::msc::test_resource(Metal::new())?;
    // SAFETY: a class method taking the device.
    if !unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(&m.dev) } {
        crate::msc::skip_or_fail("this GPU has no MetalFX frame interpolation");
        return None;
    }
    let queue = m.dev.newCommandQueue()?;
    Some((m, queue))
}

pub(crate) fn texture(
    m: &Metal,
    format: MTLPixelFormat,
    [w, h]: [usize; 2],
    usage: MTLTextureUsage,
    storage: MTLStorageMode,
) -> Tex {
    // SAFETY: plain sizes; Metal validates them at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    td.setStorageMode(storage);
    td.setUsage(usage);
    m.dev.newTextureWithDescriptor(&td).expect("texture")
}

/// What the tests give every input: read, write and render, more than MetalFX asks for.
pub(crate) fn all_usage() -> MTLTextureUsage {
    MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget
}

/// A private texture holding `bytes` (rows of `row` bytes).
pub(crate) fn filled(m: &Metal, q: &Queue, format: MTLPixelFormat, size: [usize; 2], bytes: &[u8]) -> Tex {
    let usage = match format {
        // No shader writes a depth texture.
        MTLPixelFormat::Depth32Float => all_usage() - MTLTextureUsage::ShaderWrite,
        _ => all_usage(),
    };
    let t = texture(m, format, size, usage, MTLStorageMode::Private);
    let row = bytes.len() / size[1];
    let ptr = std::ptr::NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap();
    // SAFETY: the bytes outlive the call, which copies them into a new shared buffer.
    let src = unsafe {
        m.dev.newBufferWithBytes_length_options(
            ptr,
            bytes.len(),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .unwrap();
    let cb = q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: the buffer holds `size` rows of `row` bytes and the texture is that size.
    unsafe {
        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &src, 0, row, row * size[1], MTLSize { width: size[0], height: size[1], depth: 1 },
            &t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    t
}

/// An RGBA8Unorm picture from `grey(x, y)` in [0, 255].
pub(crate) fn picture(m: &Metal, q: &Queue, size: [usize; 2], grey: impl Fn(usize, usize) -> u8) -> Tex {
    let px: Vec<u8> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let g = grey(x, y);
            [g, g, g, 255]
        })
        .collect();
    filled(m, q, MTLPixelFormat::RGBA8Unorm, size, &px)
}

/// An RG16Float motion texture from `v(x, y)`, in pixels.
pub(crate) fn motion(m: &Metal, q: &Queue, size: [usize; 2], v: impl Fn(usize, usize) -> [f32; 2]) -> Tex {
    let px: Vec<u8> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| (x, y)))
        .flat_map(|(x, y)| v(x, y))
        .flat_map(|c| half(c).to_le_bytes())
        .collect();
    filled(m, q, MTLPixelFormat::RG16Float, size, &px)
}

/// A private depth texture of `format`, cleared to `value` by a render pass.
fn depth(m: &Metal, q: &Queue, format: MTLPixelFormat, size: [usize; 2], value: f64) -> Tex {
    let t = texture(
        m,
        format,
        size,
        MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget,
        MTLStorageMode::Private,
    );
    let rp = MTLRenderPassDescriptor::renderPassDescriptor();
    let a = rp.depthAttachment();
    a.setTexture(Some(&t));
    a.setLoadAction(MTLLoadAction::Clear);
    a.setStoreAction(MTLStoreAction::Store);
    a.setClearDepth(value);
    if format == MTLPixelFormat::Depth32Float_Stencil8 {
        let s = rp.stencilAttachment();
        s.setTexture(Some(&t));
        s.setLoadAction(MTLLoadAction::Clear);
        s.setStoreAction(MTLStoreAction::Store);
    }
    let cb = q.commandBuffer().unwrap();
    cb.renderCommandEncoderWithDescriptor(&rp)
        .unwrap()
        .endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    t
}

/// Half-float bits of `v`, for 0 and normal halves (all the tests use).
fn half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "{v} is not a normal half");
    (((b >> 16) & 0x8000) | ((exp as u32) << 10) | ((b >> 13) & 0x3ff)) as u16
}

/// The red channel of RGBA8 texture `t`, row by row.
pub(crate) fn read(m: &Metal, q: &Queue, t: &Tex) -> Vec<u8> {
    read_rgb(m, q, t).chunks(3).map(|p| p[0]).collect()
}

/// The colours of RGBA8 texture `t`, row by row.
pub(crate) fn read_rgb(m: &Metal, q: &Queue, t: &Tex) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let dst = m
        .dev
        .newBufferWithLength_options(w * h * 4, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let cb = q.commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    // SAFETY: the buffer holds every row of the texture.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
            &dst, 0, w * 4, w * h * 4,
        );
    }
    blit.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    // SAFETY: a completed shared buffer of w * h RGBA8 pixels.
    let px = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), w * h * 4) };
    px.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect()
}

/// The camera of the tests unless one says otherwise: near 0.1, far 1000, 60 degrees.
const CAMERA: [f32; 3] = [0.1, 1000.0, 60.0];

/// The textures that stay the same from frame to frame: depth, a private output.
struct Fixed {
    depth: Tex,
    output: Tex,
}

fn fixed(m: &Metal, q: &Queue, size: [usize; 2], out: [usize; 2]) -> Fixed {
    Fixed {
        depth: depth(m, q, MTLPixelFormat::Depth32Float, size, 0.5),
        output: texture(
            m,
            MTLPixelFormat::RGBA8Unorm,
            out,
            all_usage(),
            MTLStorageMode::Private,
        ),
    }
}

impl Fixed {
    fn frame<'a>(
        &'a self,
        color: &'a Tex,
        prev_color: &'a Tex,
        motion: &'a Tex,
        camera: [f32; 3],
        reset: bool,
    ) -> InterpolateFrame<'a> {
        InterpolateFrame {
            color,
            prev_color,
            depth: &self.depth,
            motion,
            output: &self.output,
            jitter: [0.0; 2],
            motion_scale: [1.0, 1.0],
            depth_reversed: true,
            delta_seconds: 1.0 / 30.0,
            near: camera[0],
            far: camera[1],
            fov_degrees: camera[2],
            reset,
            fence: None,
        }
    }
}

/// Encodes `frame` into its own command buffer and waits; it must complete without an error.
fn interpolate(it: &Interpolator, q: &Queue, frame: &InterpolateFrame<'_>) {
    let cb = q.commandBuffer().unwrap();
    it.encode(&cb, frame).expect("a fitting frame encodes");
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(
        cb.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        cb.error()
    );
}

/// The device this Mac has supports the Metal 3 interpolator (and says whether Metal 4's too).
#[test]
fn the_gpu_supports_frame_interpolation() {
    let Some(m) = crate::msc::test_resource(Metal::new()) else {
        return;
    };
    // SAFETY: class methods taking the device.
    let (metal3, metal4) = unsafe {
        (
            MTLFXFrameInterpolatorDescriptor::supportsDevice(&m.dev),
            MTLFXFrameInterpolatorDescriptor::supportsMetal4FX(&m.dev),
        )
    };
    eprintln!(
        "{}: frame interpolation {metal3}, Metal 4 frame interpolation {metal4}",
        m.dev.name()
    );
    assert!(
        metal3,
        "{} has no MetalFX frame interpolation",
        m.dev.name()
    );
}

/// The title's sizes (1280x720 depth and motion, 1920x1080 colour and output) and formats, with
/// no temporal scaler attached: which colour formats MetalFX makes an interpolator for, with the
/// title's Depth32Float_Stencil8, plain Depth32Float and R32Float depth and RG16Float motion.
///
/// Measured on an M5 Max (macOS 27.2): every one of them, 8-bit, sRGB, 10-bit and half float,
/// with either true depth. MetalFX asks for shader read of colour, depth and motion, and only render
/// target of the output.
#[test]
fn the_title_formats_and_sizes_make_an_interpolator() {
    let Some((m, _q)) = gpu() else { return };
    let colors = [
        MTLPixelFormat::RGBA8Unorm,
        MTLPixelFormat::RGBA8Unorm_sRGB,
        MTLPixelFormat::BGRA8Unorm,
        MTLPixelFormat::BGRA8Unorm_sRGB,
        MTLPixelFormat::RGB10A2Unorm,
        MTLPixelFormat::BGR10A2Unorm,
        MTLPixelFormat::RGBA16Float,
    ];
    let mut made = Vec::new();
    for color in colors {
        for depth in [
            MTLPixelFormat::Depth32Float_Stencil8,
            MTLPixelFormat::Depth32Float,
            MTLPixelFormat::R32Float,
        ] {
            let title = InterpolateDesc {
                input: [1280, 720],
                output: [1920, 1080],
                depth,
                ..desc(color)
            };
            match Interpolator::new(&m.dev, title) {
                Ok(it) => {
                    assert_eq!(it.desc(), &title);
                    let [c, d, mo, o] = it.usage();
                    eprintln!("{color:?} {depth:?}: made; usage {c:?} {d:?} {mo:?} {o:?}");
                    made.push((color, depth));
                }
                Err(e) => eprintln!("{color:?} {depth:?}: {e}"),
            }
        }
    }
    let want: Vec<_> = colors
        .into_iter()
        .flat_map(|c| {
            [
                (c, MTLPixelFormat::Depth32Float_Stencil8),
                (c, MTLPixelFormat::Depth32Float),
                (c, MTLPixelFormat::R32Float),
            ]
        })
        .collect();
    assert_eq!(made, want);
}

/// A still picture (the same colour twice, no motion) interpolates to itself.
#[test]
fn a_still_picture_interpolates_to_itself() {
    let Some((m, q)) = gpu() else { return };
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(&m, &q, SIZE, SIZE);
    let grey = |x: usize, y: usize| (40 + x + y) as u8;
    let color = picture(&m, &q, SIZE, grey);
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    for n in 0..3 {
        interpolate(&it, &q, &f.frame(&color, &color, &still, CAMERA, n == 0));
    }
    let out = read(&m, &q, &f.output);
    let worst = (0..SIZE[0] * SIZE[1])
        .map(|i| (out[i] as i32 - grey(i % SIZE[0], i / SIZE[0]) as i32).abs())
        .max()
        .unwrap();
    assert!(worst <= 1, "a pixel moved {worst}/255");
}

/// How many pictures of the moving square the tests make.
pub(crate) const FRAMES: usize = 6;

/// Where a 16-pixel square stands in frame `n`: its left edge.
pub(crate) fn square_x(n: usize) -> usize {
    16 + 16 * n
}

/// A white 16x16 square on black at `x`, rows 37 to 52.
pub(crate) fn square(m: &Metal, q: &Queue, x: usize) -> Tex {
    picture(m, q, SIZE, |px, py| {
        if (x..x + 16).contains(&px) && (37..53).contains(&py) {
            255
        } else {
            0
        }
    })
}

/// The centre of brightness on x of a picture's red channel (pixels over half white).
pub(crate) fn centre(px: &[u8]) -> f32 {
    let (mut sum, mut n) = (0.0, 0.0);
    for (i, &v) in px.iter().enumerate() {
        if v > 127 {
            sum += (i % SIZE[0]) as f32 + 0.5;
            n += 1.0;
        }
    }
    sum / n
}

/// Moves the square 16 pixels right per frame over 6 frames, the motion on the square in each
/// frame `motion_x`, everything else still; returns each output's square centre and the last
/// output.
fn moving(m: &Metal, q: &Queue, camera: [f32; 3], motion_x: f32) -> (Vec<f32>, Vec<u8>) {
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(m, q, SIZE, SIZE);
    let frames: Vec<Tex> = (0..FRAMES).map(|n| square(m, q, square_x(n))).collect();
    let mut centres = Vec::new();
    let mut last = Vec::new();
    for n in 1..FRAMES {
        let x = square_x(n);
        let mv = motion(m, q, SIZE, |px, py| {
            if (x..x + 16).contains(&px) && (37..53).contains(&py) {
                [motion_x, 0.0]
            } else {
                [0.0; 2]
            }
        });
        interpolate(
            &it,
            q,
            &f.frame(&frames[n], &frames[n - 1], &mv, camera, n == 1),
        );
        last = read(m, q, &f.output);
        centres.push(centre(&last));
    }
    (centres, last)
}

/// The motion texture points from where a pixel is now to where it was: a square that moved 16
/// pixels right has motion -16, as Apple's header says, and the generated picture puts it halfway.
///
/// Measured on an M5 Max (macOS 27.2): the first two encodes after a reset return the current
/// picture unchanged (the reset one and the one after it); from the third on the square lands
/// exactly halfway with motion -16. With motion 0 it also lands exactly halfway (MetalFX finds the
/// motion of a plain square from the two colours itself); with the sign the wrong way round, +16,
/// it lands about 3 pixels short. So -16 is the sign, and wrong vectors hurt more than none.
#[test]
fn a_moved_square_lands_halfway() {
    let Some((m, q)) = gpu() else { return };
    // The current frame's square centre is square_x(n) + 8; halfway to the one before is
    // square_x(n).
    let current: Vec<f32> = (1..FRAMES).map(|n| square_x(n) as f32 + 8.0).collect();
    let halfway: Vec<f32> = (1..FRAMES).map(|n| square_x(n) as f32).collect();
    let runs: Vec<(f32, Vec<f32>)> = [-16.0, 16.0, 0.0]
        .into_iter()
        .map(|v| (v, moving(&m, &q, CAMERA, v).0))
        .collect();
    for (v, centres) in &runs {
        eprintln!("motion {v}: centres {centres:?}; current {current:?}, halfway {halfway:?}");
    }
    for (v, centres) in &runs {
        assert_eq!(centres[..2], current[..2], "motion {v}: warm-up");
    }
    for (v, centres) in &runs[..2] {
        let off = centres[2..]
            .iter()
            .zip(&halfway[2..])
            .map(|(c, h)| (c - h).abs());
        let off = off.fold(0.0, f32::max);
        match v {
            -16.0 => assert!(off <= 0.5, "motion {v}: {centres:?} against {halfway:?}"),
            _ => assert!(off > 2.0, "motion {v} lands halfway too: {centres:?}"),
        }
    }
    assert_eq!(runs[2].1[2..], halfway[2..], "motion 0");
}

/// Near, far and field of view: the moved square with (0.1, 1000, 60) and with (1, 100, 90).
/// Both still land halfway; the message says how far the two pictures differ.
///
/// Measured on an M5 Max (macOS 27.2): not one pixel differs. With flat depth and a plain square
/// that says only that guessed values do no harm here; a scene with depth edges may differ.
#[test]
fn the_camera_values_change_the_output_or_do_not() {
    let Some((m, q)) = gpu() else { return };
    let (a, pa) = moving(&m, &q, CAMERA, -16.0);
    let (b, pb) = moving(&m, &q, [1.0, 100.0, 90.0], -16.0);
    let diff = pa
        .iter()
        .zip(&pb)
        .map(|(x, y)| (*x as i32 - *y as i32).abs())
        .max()
        .unwrap();
    eprintln!("camera 0.1/1000/60 {a:?}, 1/100/90 {b:?}, largest pixel difference {diff}/255");
    let want = square_x(FRAMES - 1) as f32;
    for c in [a[FRAMES - 2], b[FRAMES - 2]] {
        assert!((c - want).abs() <= 2.0, "{c} against {want} (diff {diff})");
    }
}

/// A frame that does not fit the interpolator is refused with the reason, before MetalFX sees it.
#[test]
fn a_frame_that_does_not_fit_is_refused() {
    let Some((m, q)) = gpu() else { return };
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(&m, &q, SIZE, SIZE);
    let color = picture(&m, &q, SIZE, |_, _| 128);
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    let small = picture(&m, &q, [80, 45], |_, _| 128);
    let bgra = texture(
        &m,
        MTLPixelFormat::BGRA8Unorm,
        SIZE,
        all_usage(),
        MTLStorageMode::Private,
    );
    let unreadable = texture(
        &m,
        MTLPixelFormat::RGBA8Unorm,
        SIZE,
        MTLTextureUsage::RenderTarget,
        MTLStorageMode::Private,
    );
    let shared = texture(
        &m,
        MTLPixelFormat::RGBA8Unorm,
        SIZE,
        all_usage(),
        MTLStorageMode::Shared,
    );
    let good = || f.frame(&color, &color, &still, CAMERA, true);
    let cb = q.commandBuffer().unwrap();
    let err = |frame: InterpolateFrame<'_>| it.encode(&cb, &frame).unwrap_err();
    let e = err(InterpolateFrame {
        color: &small,
        ..good()
    });
    assert!(e.contains("colour") && e.contains("[80, 45]"), "{e}");
    let e = err(InterpolateFrame {
        prev_color: &bgra,
        ..good()
    });
    assert!(
        e.contains("previous colour") && e.contains("MTLPixelFormat(80)"),
        "{e}"
    );
    let e = err(InterpolateFrame {
        motion: &color,
        ..good()
    });
    assert!(e.contains("motion"), "{e}");
    let e = err(InterpolateFrame {
        depth: &still,
        ..good()
    });
    assert!(e.contains("depth"), "{e}");
    let e = err(InterpolateFrame {
        color: &unreadable,
        ..good()
    });
    assert!(e.contains("colour") && e.contains("lacks"), "{e}");
    let e = err(InterpolateFrame {
        output: &shared,
        ..good()
    });
    assert!(e.contains("private"), "{e}");
    // Nothing was encoded: the command buffer runs empty.
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    // A committed command buffer: MetalFX would crash encoding into it.
    let e = it.encode(&cb, &good()).unwrap_err();
    assert!(e.contains("committed"), "{e}");
}

/// Sizes Metal makes no texture of are refused before MetalFX makes the interpolator (it aborts
/// the process on them).
#[test]
fn sizes_metal_cannot_make_are_refused() {
    let with = |input, output| InterpolateDesc {
        input,
        output,
        ..desc(MTLPixelFormat::RGBA8Unorm)
    };
    assert_eq!(interpolate_sizes(&with(SIZE, SIZE)), Ok(()));
    assert_eq!(interpolate_sizes(&with([1280, 720], [1920, 1080])), Ok(()));
    for (input, output, says) in [
        ([0, 90], SIZE, "0x90"),
        (SIZE, [160, 0], "160x0"),
        ([16385, 90], SIZE, "16385x90"),
        (SIZE, [16385, 9216], "16385x9216"),
    ] {
        let e = interpolate_sizes(&with(input, output)).unwrap_err();
        assert!(e.contains(says), "{input:?} to {output:?}: {e}");
    }
    let Some((m, _q)) = gpu() else { return };
    let e = Interpolator::new(&m.dev, with(SIZE, [0, 90])).err();
    assert!(e.is_some_and(|e| e.contains("size")));
}

/// With a reset, a previous picture that has nothing to do with the current one does not show:
/// the output is the current picture.
#[test]
fn a_reset_ignores_the_previous_picture() {
    let Some((m, q)) = gpu() else { return };
    let it = Interpolator::new(&m.dev, desc(MTLPixelFormat::RGBA8Unorm)).expect("interpolator");
    let f = fixed(&m, &q, SIZE, SIZE);
    let grey = |x: usize, _| (60 + x) as u8;
    let color = picture(&m, &q, SIZE, grey);
    let garbage = picture(
        &m,
        &q,
        SIZE,
        |x, y| if (x / 4 + y / 4) % 2 == 0 { 255 } else { 0 },
    );
    let still = motion(&m, &q, SIZE, |_, _| [0.0; 2]);
    interpolate(&it, &q, &f.frame(&color, &garbage, &still, CAMERA, true));
    let out = read(&m, &q, &f.output);
    let worst = (0..SIZE[0] * SIZE[1])
        .map(|i| (out[i] as i32 - grey(i % SIZE[0], i / SIZE[0]) as i32).abs())
        .max()
        .unwrap();
    assert!(
        worst <= 2,
        "the reset output is {worst}/255 off the current picture"
    );
}

/// What one interpolated 1080p frame costs on the GPU: 32 frames at the title's sizes (1280x720
/// depth and motion, 1920x1080 colour), the median of each command buffer's GPU time.
///
/// Measured on an M5 Max (macOS 27.2), idle GPU: median 0.83 ms, 0.23 to 3.89 ms.
#[test]
fn one_frame_costs_this_long() {
    let Some((m, q)) = gpu() else { return };
    let (input, output) = ([1280, 720], [1920, 1080]);
    let it = Interpolator::new(
        &m.dev,
        InterpolateDesc {
            input,
            output,
            depth: MTLPixelFormat::Depth32Float_Stencil8,
            ..desc(MTLPixelFormat::RGBA8Unorm)
        },
    )
    .expect("interpolator");
    let f = Fixed {
        depth: depth(&m, &q, MTLPixelFormat::Depth32Float_Stencil8, input, 0.5),
        output: texture(
            &m,
            MTLPixelFormat::RGBA8Unorm,
            output,
            all_usage(),
            MTLStorageMode::Private,
        ),
    };
    let frames = [
        picture(&m, &q, output, |x, y| ((x + y) % 256) as u8),
        picture(&m, &q, output, |x, y| ((x + y + 8) % 256) as u8),
    ];
    let mv = motion(&m, &q, input, |_, _| [-4.0, 0.0]);
    let mut ms = Vec::new();
    for n in 0..32 {
        let frame = f.frame(&frames[n % 2], &frames[(n + 1) % 2], &mv, CAMERA, n == 0);
        let cb = q.commandBuffer().unwrap();
        it.encode(&cb, &frame).expect("a fitting frame encodes");
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        ms.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3);
    }
    let first = ms[0];
    ms.sort_by(f64::total_cmp);
    let median = ms[ms.len() / 2];
    eprintln!(
        "1080p interpolation: median {median:.2} ms, min {:.2}, max {:.2}, first {first:.2}",
        ms[0],
        ms[ms.len() - 1]
    );
    assert!(median < 16.0, "median {median} ms");
}

/// A road sign going past in front of ground that moves too, under black bars, as the title's
/// frames are: 1920x1080 pictures, 1120x630 depth and motion. The lettering repeats about every
/// 18 pixels and moves 24 a frame, so its motion cannot be guessed from the two pictures.
mod passing {
    pub const OUT: [usize; 2] = [1920, 1080];
    pub const IN: [usize; 2] = [1120, 630];
    /// Output pixels a frame.
    pub const SIGN: [i32; 2] = [24, -8];
    pub const GROUND: [i32; 2] = [12, -4];
    /// The rows of a bar in the depth and motion, and what stands there: the title writes neither.
    pub const BAR: usize = 19;
    pub const UNWRITTEN: f32 = -10000.0;

    fn hash(x: i32, y: i32) -> u32 {
        let h = (x as u32).wrapping_mul(0x9e37_79b1) ^ (y as u32).wrapping_mul(0x85eb_ca77);
        let h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h ^ (h >> 13)
    }

    /// The sign's left, top, width and height at `half` half frames.
    pub fn sign(half: i32) -> [i32; 4] {
        [700 + SIGN[0] * half / 2, 500 + SIGN[1] * half / 2, 240, 260]
    }

    pub fn on_sign(x: i32, y: i32, half: i32) -> bool {
        let [left, top, w, h] = sign(half);
        (left..left + w).contains(&x) && (top..top + h).contains(&y)
    }

    pub fn in_bar(y: i32) -> bool {
        let bar = (BAR * OUT[1] / IN[1] + 1) as i32;
        !(bar..OUT[1] as i32 - bar).contains(&y)
    }

    /// The picture's grey at `half` half frames.
    pub fn grey(x: usize, y: usize, half: i32) -> u8 {
        let (x, y) = (x as i32, y as i32);
        if in_bar(y) {
            return 0;
        }
        if on_sign(x, y, half) {
            // Letters of 5 by 7 dots of 3 pixels, 3 pixels apart.
            let [left, top, ..] = sign(half);
            let (x, y) = (x - left, y - top);
            let dot = x % 18 < 15 && y % 24 < 21 && hash(x / 3, y / 3) % 2 == 0;
            return if dot { 235 } else { 50 };
        }
        // Leaves of 4 pixels on hills of 48.
        let (x, y) = (x - GROUND[0] * half / 2 + 4096, y - GROUND[1] * half / 2 + 4096);
        let hill = |x: i32, y: i32| (hash(x, y) % 80) as i32;
        let (cx, cy, fx, fy) = (x / 48, y / 48, x % 48, y % 48);
        let row = |y| (hill(cx, y) * (48 - fx) + hill(cx + 1, y) * fx) / 48;
        let leaf = (hash(x / 4, y / 4) % 40) as i32;
        (70 + (row(cy) * (48 - fy) + row(cy + 1) * fy) / 48 + leaf) as u8
    }

    /// Where input pixel `x`, `y` lies in the picture.
    fn at(x: usize, y: usize) -> (i32, i32) {
        let to = |n: usize, i: usize| ((2 * n + 1) * OUT[i] / (2 * IN[i])) as i32;
        (to(x, 0), to(y, 1))
    }

    /// The title's motion at `half`: last position minus this one, in input pixels.
    pub fn motion(x: usize, y: usize, half: i32, bar: f32) -> [f32; 2] {
        if !(BAR..IN[1] - BAR).contains(&y) {
            return [bar; 2];
        }
        let (px, py) = at(x, y);
        let by = if on_sign(px, py, half) { SIGN } else { GROUND };
        [0, 1].map(|i| -by[i] as f32 * IN[i] as f32 / OUT[i] as f32)
    }

    /// Its depth, 1 near: the bars nearest, the sign before the ground.
    pub fn depth(x: usize, y: usize, half: i32) -> f32 {
        let (px, py) = at(x, y);
        if !(BAR..IN[1] - BAR).contains(&y) {
            1.0
        } else if on_sign(px, py, half) {
            0.03
        } else {
            0.002 + 0.006 * y as f32 / IN[1] as f32
        }
    }
}

/// [`passing::motion`] leads from each pixel to where it was a frame before (no GPU).
#[test]
fn the_passing_sign_was_where_its_motion_says() {
    use passing::{IN, OUT, grey, motion, sign};
    let [left, top, w, h] = sign(8).map(|n| n as usize);
    let on_sign = (0..w * h / 97).map(|i| (left + 97 * i % w, top + 97 * i / w));
    let on_ground = (0..5000).map(|i| (300 + 7 * i % 300, 100 + 7 * i / 300));
    for (x, y) in on_sign.chain(on_ground) {
        let v = motion(x * IN[0] / OUT[0], y * IN[1] / OUT[1], 8, 0.0);
        let was = [0, 1].map(|i| ([x, y][i] as f32 + v[i] * OUT[i] as f32 / IN[i] as f32).round() as usize);
        assert_eq!(grey(was[0], was[1], 6), grey(x, y, 8), "{x},{y} by {v:?}");
    }
}

/// The title's motion, in pixels of its own texture, keeps a passing sign's lettering. Prints the mean
/// difference (of 255) between the generated picture and the true one halfway: on the sign, on a
/// ring of 24 pixels around it, in the bars, in the 12 columns where new ground comes in, and
/// everywhere else.
///
/// Measured on an M5 Pro (macOS 27.2.1), sign / ring / bars / edge / rest: without motion, on flat
/// depth 39.6 / 7.6 / 0 / 6.5 / 3.2; with the title's motion 0 / 1.6 / 2.0 / 3.7 / 0.3; with that
/// scaled to the picture's pixels 25.0 / 9.6 / 9.9 / 6.8 / 3.6, with the other sign 30.5 on the
/// sign. The 2.0 in the bars come from the motion the title does not write there. Other camera
/// values and a jitter changed nothing.
#[test]
fn a_passing_sign_keeps_its_lettering_by_the_titles_motion() {
    use passing::{GROUND, IN, OUT, UNWRITTEN};
    let Some((m, q)) = gpu() else { return };
    let last = 5usize;
    let half = 2 * last as i32 - 1;
    let pictures: Vec<Tex> = (0..=last)
        .map(|n| picture(&m, &q, OUT, |x, y| passing::grey(x, y, 2 * n as i32)))
        .collect();
    let area = |x: i32, y: i32| {
        let [left, top, w, h] = passing::sign(half);
        let near = (left - 24..left + w + 24).contains(&x) && (top - 24..top + h + 24).contains(&y);
        if passing::in_bar(y) {
            2
        } else if passing::on_sign(x, y, half) {
            0
        } else if near {
            1
        } else if x < GROUND[0] {
            3
        } else {
            4
        }
    };
    let truth: Vec<(usize, f64)> = (0..OUT[0] * OUT[1])
        .map(|i| (i % OUT[0], i / OUT[0]))
        .map(|(x, y)| (area(x as i32, y as i32), passing::grey(x, y, half).into()))
        .collect();
    let written = crate::present_cut::CutDetector::new(&m.dev).unwrap();
    // Whether the title's motion is given, its depth and in which format, and whether the unwritten
    // motion is taken out.
    let made = |name: &str, moves: bool, deep: Option<MTLPixelFormat>, clean: bool| {
        let depth = deep.unwrap_or(MTLPixelFormat::Depth32Float);
        let it = Interpolator::new(
            &m.dev,
            InterpolateDesc { input: IN, output: OUT, depth, ..desc(MTLPixelFormat::RGBA8Unorm) },
        )
        .expect("interpolator");
        let mut f = fixed(&m, &q, IN, OUT);
        for n in 1..=last {
            let now = 2 * n as i32;
            let title = motion(&m, &q, IN, |x, y| match moves {
                true => passing::motion(x, y, now, UNWRITTEN),
                false => [0.0; 2],
            });
            let mv = motion(&m, &q, IN, |_, _| [0.0; 2]);
            let cb = q.commandBuffer().unwrap();
            if clean {
                written.motion(&cb, &title, &mv).unwrap();
            }
            if deep.is_some() {
                let px: Vec<u8> = (0..IN[0] * IN[1])
                    .flat_map(|i| passing::depth(i % IN[0], i / IN[0], now).to_le_bytes())
                    .collect();
                f.depth = filled(&m, &q, depth, IN, &px);
            }
            let mv = if clean { &mv } else { &title };
            it.encode(&cb, &f.frame(&pictures[n], &pictures[n - 1], mv, CAMERA, n == 1))
                .expect("a fitting frame encodes");
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
        }
        let out = read(&m, &q, &f.output);
        let mut sums = [(0.0, 0u32); 5];
        for ((area, grey), &got) in truth.iter().zip(&out) {
            sums[*area].0 += (f64::from(got) - grey).abs();
            sums[*area].1 += 1;
        }
        let e = sums.map(|(sum, n)| sum / f64::from(n));
        eprintln!(
            "passing sign: {name:<32} sign {:6.2} ring {:6.2} bars {:6.2} edge {:6.2} rest {:6.2}",
            e[0], e[1], e[2], e[3], e[4]
        );
        e
    };
    let none = made("no motion, flat depth", false, None, false);
    made("the title's", true, Some(MTLPixelFormat::Depth32Float), false);
    made("its motion, flat depth", true, None, true);
    // The host gives the title's depth in this format.
    let ours = made("the title's, none in the bars", true, Some(MTLPixelFormat::R32Float), true);
    for (i, most) in [1.0, 3.0, 0.1, 5.0, 1.0].into_iter().enumerate() {
        assert!(ours[i] <= most, "{ours:?}");
    }
    assert!(ours[0] < none[0] / 10.0, "{ours:?} against {none:?} without motion");
}

/// How well the forms the game has make a real picture again: of five frames in a row that
/// `BAREMETAL_DUMP_PRESENTS` saved in `scene`, the picture between the third and the fifth, against
/// the real fourth. `INTERP_FRAMES` is the folder. For each form the mean difference (of 255), that
/// of the worst hundredth of the 40 by 40 squares, and the time on the GPU; the pictures are
/// written there as `middle_<frame>.<form>.ppm`.
///
/// The steps are twice as long as the game's, so everything moves twice as far.
#[test]
#[ignore = "takes a folder of frames saved in a run (INTERP_FRAMES)"]
fn saved_frames_are_made_again() {
    let dir = std::path::PathBuf::from(std::env::var("INTERP_FRAMES").expect("INTERP_FRAMES"));
    let Some((m, q)) = gpu() else { return };
    let file = |n: u64, name: &str| dir.join(format!("generated_{n}.{name}"));
    let mut frames: Vec<u64> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|f| f.ok()?.file_name().to_str()?.strip_prefix("generated_")?.strip_suffix(".motion.bin")?.parse().ok())
        .collect();
    frames.sort_unstable();
    let written = crate::present_cut::CutDetector::new(&m.dev).unwrap();
    let mut groups = 0;
    // `first` is the second frame of the five: the picture before it is saved beside it.
    for first in frames.iter().copied().filter(|n| (1..4).all(|k| frames.binary_search(&(n + k)).is_ok())) {
        let ppm = |n, name| crate::present_interp::tests::ppm_file(&file(n, name));
        let (w, h, _) = ppm(first, "interp-prev.ppm");
        let real: Vec<Vec<u8>> = std::iter::once(ppm(first, "interp-prev.ppm"))
            .chain((0..4).map(|k| ppm(first + k, "interp-next.ppm")))
            .map(|p| p.2)
            .collect();
        let vectors = |n| -> Vec<[f32; 2]> {
            let px = std::fs::read(file(n, "motion.bin")).unwrap();
            let read = |b: &[u8]| from_half(u16::from_le_bytes([b[0], b[1]]));
            px.chunks_exact(4).map(|p| [read(&p[..2]), read(&p[2..])]).collect()
        };
        let texels = vectors(first).len();
        // The title renders at the picture's shape.
        let iw = ((texels * w) as f64 / h as f64).sqrt().round() as usize;
        let input = [iw, texels / iw];
        assert_eq!(input[0] * input[1], texels);
        // Where each pixel of frame `n` was two frames before.
        let two_back = |n: u64| -> Vec<u8> {
            let (now, before) = (vectors(n), vectors(n - 1));
            let known = |v: [f32; 2]| if v[0] < -5000.0 { [0.0; 2] } else { v };
            (0..texels)
                .flat_map(|i| {
                    let v = known(now[i]);
                    let was = [(i % iw) as f32 + v[0], (i / iw) as f32 + v[1]];
                    let was = [0, 1].map(|k| was[k].round().clamp(0.0, input[k] as f32 - 1.0) as usize);
                    let u = known(before[was[1] * iw + was[0]]);
                    [v[0] + u[0], v[1] + u[1]]
                })
                .flat_map(|c| to_half(c).to_le_bytes())
                .collect()
        };
        let upload = |rgb: &[u8]| {
            let px: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
            filled(&m, &q, MTLPixelFormat::RGBA8Unorm, [w, h], &px)
        };
        let pictures = [0, 2, 4].map(|k| upload(&real[k]));
        let truth = &real[3];
        let say = |form: &str, rgb: &[u8], ms: f64| {
            let mut squares = vec![(0u64, 0u64); w.div_ceil(40) * h.div_ceil(40)];
            for (i, (a, b)) in rgb.chunks_exact(3).zip(truth.chunks_exact(3)).enumerate() {
                let s = &mut squares[i / w / 40 * w.div_ceil(40) + i % w / 40];
                s.0 += a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum::<u64>();
                s.1 += 3;
            }
            let all = squares.iter().fold((0, 0), |a, s| (a.0 + s.0, a.1 + s.1));
            let mut worst: Vec<f64> = squares.iter().map(|s| s.0 as f64 / s.1 as f64).collect();
            worst.sort_by(|a, b| b.total_cmp(a));
            worst.truncate(worst.len().div_ceil(100));
            eprintln!(
                "saved frame {}: {form:<8} all {:6.2} worst squares {:6.2}  {ms:.2} ms",
                first + 2,
                all.0 as f64 / all.1 as f64,
                worst.iter().sum::<f64>() / worst.len() as f64
            );
        };
        let mixed: Vec<u8> = real[2].iter().zip(&real[4]).map(|(a, b)| a.midpoint(*b)).collect();
        say("mixed", &mixed, 0.0);
        for (form, depth) in [("on", MTLPixelFormat::Depth32Float), ("scene", MTLPixelFormat::R32Float)] {
            let wants = InterpolateDesc { input, output: [w, h], depth, ..desc(MTLPixelFormat::RGBA8Unorm) };
            let it = Interpolator::new(&m.dev, wants).expect("interpolator");
            let mut f = fixed(&m, &q, input, [w, h]);
            let mut ms = 0.0;
            // The first step twice: MetalFX shows nothing new in the first two after a reset.
            for (step, (n, now)) in [(first + 1, 1), (first + 1, 1), (first + 3, 2)].into_iter().enumerate() {
                let mv = if form == "scene" {
                    f.depth = filled(&m, &q, depth, input, &std::fs::read(file(n, "depth.bin")).unwrap());
                    let title = filled(&m, &q, MTLPixelFormat::RG16Float, input, &two_back(n));
                    let mv = motion(&m, &q, input, |_, _| [0.0; 2]);
                    let cb = q.commandBuffer().unwrap();
                    written.motion(&cb, &title, &mv).unwrap();
                    cb.commit();
                    cb.waitUntilCompleted();
                    mv
                } else {
                    motion(&m, &q, input, |_, _| [0.0; 2])
                };
                let cb = q.commandBuffer().unwrap();
                it.encode(&cb, &f.frame(&pictures[now], &pictures[now - 1], &mv, CAMERA, step == 0))
                    .expect("a fitting frame encodes");
                cb.commit();
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
                ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
            }
            let rgb = read_rgb(&m, &q, &f.output);
            say(form, &rgb, ms);
            let ppm = [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb].concat();
            std::fs::write(dir.join(format!("middle_{}.{form}.ppm", first + 2)), ppm).unwrap();
        }
        groups += 1;
    }
    assert!(groups > 0, "no five frames in a row in {dir:?}");
}

/// The value of half-float bits.
pub(crate) fn from_half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 0 { 1.0 } else { -1.0 };
    let (exp, frac) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023) / 1024.0);
    match exp {
        0 => sign * frac * 2f32.powi(-14),
        _ => sign * (1.0 + frac) * 2f32.powi(exp - 15),
    }
}

/// [`half`] for any value: small ones are 0, large ones the largest.
pub(crate) fn to_half(v: f32) -> u16 {
    if v.abs() < 1.0 / 16384.0 { 0 } else { half(v.clamp(-65504.0, 65504.0)) }
}

#[test]
fn halves_go_there_and_back() {
    for v in [0.0, 1.0, -1.0, 0.5, -10000.0, 13.375, -0.0625, 65504.0] {
        assert_eq!(from_half(to_half(v)), v);
    }
    assert_eq!(to_half(1e-7), 0);
}

/// Where the time of a made picture goes: the GPU time each pass takes in a row of 64, with nothing beside it.
#[test]
#[ignore = "a measurement, for an optimised program"]
fn what_a_made_picture_costs() {
    let Some((m, q)) = gpu() else { return };
    let each = |f: &mut dyn FnMut(&ProtocolObject<dyn MTLCommandBuffer>, usize)| {
        let cbs: Vec<_> = (0..96)
            .map(|n| {
                let cb = q.commandBuffer().unwrap();
                f(&cb, n);
                cb.commit();
                cb
            })
            .collect();
        let ends: Vec<f64> = cbs
            .iter()
            .map(|cb| {
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed, "{:?}", cb.error());
                cb.GPUEndTime()
            })
            .collect();
        // From end to end: a buffer's own time counts what it waits for those before it.
        (ends[95] - ends[31]) / 64.0 * 1e3
    };
    let color = MTLPixelFormat::RGBA8Unorm;
    for (out, input, color) in [
        ([1920, 1080], [1280, 720], color),
        ([2560, 1440], [1920, 1080], color),
        ([2560, 1440], [1280, 720], color),
        ([2560, 1440], [960, 540], color),
        ([2560, 1440], [1920, 1080], MTLPixelFormat::RGB10A2Unorm),
        ([2560, 1440], [1920, 1080], color),
        ([2560, 1440], [1920, 1080], MTLPixelFormat::RGBA16Float),
        ([3840, 2160], [1920, 1080], color),
    ] {
        let wants = InterpolateDesc { input, output: out, color, output_format: color, depth: MTLPixelFormat::R32Float, ..desc(color) };
        let it = Interpolator::new(&m.dev, wants).unwrap();
        let tex = |f, size| texture(&m, f, size, all_usage(), MTLStorageMode::Private);
        let p = [tex(color, out), tex(color, out)];
        let small = picture(&m, &q, out, |x, y| ((x * 7 + y * 13) % 256) as u8);
        if color == MTLPixelFormat::RGBA8Unorm {
            let cb = q.commandBuffer().unwrap();
            let b = cb.blitCommandEncoder().unwrap();
            // SAFETY: the same format and size.
            p.iter().for_each(|p| unsafe { b.copyFromTexture_toTexture(&small, p) });
            b.endEncoding();
            cb.commit();
        }
        let f = Fixed { depth: filled(&m, &q, MTLPixelFormat::R32Float, input, &0.01f32.to_le_bytes().repeat(input[0] * input[1])), output: tex(color, out) };
        // The road comes nearer: more the lower it is.
        let mv = motion(&m, &q, input, |x, y| [(x as f32 / input[0] as f32 - 0.5) * -40.0, -40.0 * y as f32 / input[1] as f32]);
        let to = motion(&m, &q, input, |_, _| [0.0; 2]);
        let mut cut = crate::present_cut::CutDetector::new(&m.dev).unwrap();
        let metalfx = each(&mut |cb, n| it.encode(cb, &f.frame(&p[n % 2], &p[(n + 1) % 2], &mv, CAMERA, n == 0)).unwrap());
        let copied = each(&mut |cb, n| {
            let b = cb.blitCommandEncoder().unwrap();
            // SAFETY: the same format and size.
            unsafe { b.copyFromTexture_toTexture(&f.output, &p[n % 2]) };
            b.endEncoding();
        });
        let moved = each(&mut |cb, _| cut.motion(cb, &mv, &to).unwrap());
        let luma = each(&mut |cb, n| {
            cut.luma(cb, &p[n % 2], n % 2).unwrap();
            cut.compare(cb, n % 2).unwrap();
        });
        let mut hold = |edge: bool| {
            each(&mut |cb, n| {
                let edge = edge.then(|| crate::present_cut::LowerEdge { older: &p[(n + 1) % 2], newer: &p[n % 2], motion: &mv, part: 1.0, slot: Some(n % 2), road: true });
                cut.hold(cb, &p[n % 2], &f.output, edge).unwrap();
            })
        };
        let (plain, road) = (hold(false), hold(true));
        eprintln!(
            "cost {out:?} from {input:?} {color:?}: MetalFX {metalfx:.2}, copy of a picture {copied:.2}, motion {moved:.2}, luma and compare {luma:.2}, hold {plain:.2}, with the road {road:.2} ms"
        );
    }
}

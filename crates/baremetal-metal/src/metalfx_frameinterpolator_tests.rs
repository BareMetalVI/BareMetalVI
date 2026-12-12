//! `BAREMETAL_FRAME_GENERATION=1` on synthetic inputs: measures the GPU time of one
//! MetalFX FrameInterpolator encode at the sizes this title runs with, on the same
//! colour/depth/motion/output shapes the real pass would bind.
//!
//! The encode goes through [`FrameInterpolator`] itself, not `encode_framegen`'s shared switch
//! path (the switch defaults off in tests), so the number is MetalFX's own cost.

use super::*;
use crate::gfx::Texture;
use std::rc::Rc;
use crate::backend::ComputeBackend;
use crate::metal::{Metal, Queue};
use crate::resources::{Format, FrameGenCamera, FrameGenPass, TexDim, TextureDesc};
use baremetal_backend::resources::ResourceBackend;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandQueue, MTLOrigin, MTLPixelFormat, MTLResourceOptions,
    MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

/// The title's 1280x720 output at `BAREMETAL_RENDER_SCALE=0.5`.
const GAME_IN: [usize; 2] = [640, 360];
const GAME_OUT: [usize; 2] = [1280, 720];
/// Around `FG-Metal`'s 1472x960 comparison size: the brief's higher point.
const BIG_IN: [usize; 2] = [1280, 720];
const BIG_OUT: [usize; 2] = [1920, 1080];

fn texture(
    m: &Metal,
    format: Format,
    [w, h]: [usize; 2],
    bytes: &[u8],
    unordered_access: bool,
) -> Rc<Texture> {
    let t = m
        .create_texture(&TextureDesc {
            dim: TexDim::D2,
            format,
            width: w,
            height: h,
            depth_or_layers: 1,
            mips: 1,
            render_target: false,
            unordered_access,
        })
        .expect("texture");
    m.upload_texture(&t, 0, 0, bytes, bytes.len() / h, bytes.len());
    Rc::new(t)
}

/// MetalFX's interpolated output: **private** storage and `ShaderRead|ShaderWrite`. The backend's
/// `create_texture` only makes shared textures, so the real wiring needs a private allocation like
/// this one (see the gap analysis in the commit message).
fn private_output(
    m: &Metal,
    [w, h]: [usize; 2],
) -> Retained<ProtocolObject<dyn MTLTexture>> {
    // SAFETY: a plain 2D descriptor; Metal validates it at creation.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGB9E5Float,
            w,
            h,
            false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(
        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | MTLTextureUsage::RenderTarget,
    );
    m.dev
        .newTextureWithDescriptor(&td)
        .expect("private output texture")
}

/// The textures one interpolated frame reads and writes, held across the timed encodes.
struct Inputs {
    color: Rc<Texture>,
    depth: Rc<Texture>,
    motion: Rc<Texture>,
    output: Retained<ProtocolObject<dyn MTLTexture>>,
}

impl Inputs {
    /// A frame like the title's: grey colour 0.5 (RGBA16Float), depth at the far plane, no motion,
    /// and a private RGB9E5Float output.
    fn new(m: &Metal, input: [usize; 2], output: [usize; 2]) -> Self {
        let grey = [0x3800u16, 0x3800, 0x3800, 0x3c00]
            .map(u16::to_le_bytes)
            .concat();
        Self {
            color: texture(m, Format::Rgba16Float, input, &grey.repeat(input[0] * input[1]), true),
            depth: texture(m, Format::R32Float, input, &vec![0; input[0] * input[1] * 4], true),
            motion: texture(m, Format::Rg16Float, input, &vec![0; input[0] * input[1] * 4], true),
            output: private_output(m, output),
        }
    }
}

/// Makes the interpolator for these textures.
fn make(m: &Metal, inputs: &Inputs, input: [usize; 2], output: [usize; 2]) -> FrameInterpolator {
    FrameInterpolator::new(
        &m.dev,
        FrameInterpolatorDesc {
            input,
            output,
            color: inputs.color.metal().pixelFormat(),
            depth: inputs.depth.metal().pixelFormat(),
            motion: inputs.motion.metal().pixelFormat(),
            output_format: inputs.output.pixelFormat(),
            ui_format: None,
        },
    )
    .expect("MetalFX frame interpolator")
}

/// One encode's GPU milliseconds: `MTLCommandBuffer`'s own start and end, not a wall clock around
/// `commit` + `waitUntilCompleted` (which is what the rejected attempt measured).
fn encode_gpu_ms(
    m: &Metal,
    queue: &Queue,
    fg: &FrameInterpolator,
    inputs: &Inputs,
    reset: bool,
) -> f64 {
    let cb = queue.0.commandBuffer().expect("command buffer");
    let frame = FrameInterpolatorFrame {
        color: inputs.color.metal(),
        depth: inputs.depth.metal(),
        motion: inputs.motion.metal(),
        output: &inputs.output,
        ui: None,
        delta_time: 1.0 / 60.0,
        near_plane: 0.1,
        far_plane: 1000.0,
        field_of_view: 75.0,
        aspect_ratio: inputs.color.metal().width() as f32
            / inputs.color.metal().height() as f32,
        jitter: [0.25, -0.25],
        motion_scale: [1.0, 1.0],
        depth_reversed: true,
        reset,
        fence: None,
        ui_composited: false,
    };
    fg.encode(&cb, &frame).expect("interpolator encode");
    let _ = m;
    cb.commit();
    cb.waitUntilCompleted();
    (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0
}

fn measure(
    m: &Metal,
    queue: &Queue,
    input: [usize; 2],
    output: [usize; 2],
    frames: usize,
) -> Option<Vec<f64>> {
    let inputs = Inputs::new(m, input, output);
    let fg = make(m, &inputs, input, output);
    // Warm-up: the first frame resets history; the interpolator was just made.
    let _ = encode_gpu_ms(m, queue, &fg, &inputs, true);
    let mut times = Vec::with_capacity(frames);
    for _ in 0..frames {
        times.push(encode_gpu_ms(m, queue, &fg, &inputs, false));
    }
    times.retain(|ms| *ms > 0.0);
    (!times.is_empty()).then_some(times)
}

/// The texels of one interpolated output that MetalFX wrote (non-zero RGB9E5 words).
fn output_written(
    m: &Metal,
    queue: &Queue,
    output_tex: &ProtocolObject<dyn MTLTexture>,
    output: [usize; 2],
) -> usize {
    let len = output[0] * output[1] * 4;
    let buffer = m
        .dev
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
        .expect("buffer");
    let cb = queue.0.commandBuffer().expect("command buffer");
    let blit = crate::gfx::Encoding::new(cb.blitCommandEncoder().expect("blit"));
    let size = MTLSize {
        width: output[0],
        height: output[1],
        depth: 1,
    };
    // SAFETY: the output is OUT size, one mip, one slice; the buffer holds one RGBA8-sized texel
    // per pixel (RGB9E5Float is 4 bytes), copied row by row.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            output_tex,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            size,
            &buffer,
            0,
            output[0] * 4,
            output[0] * output[1] * 4,
        );
    }
    blit.end();
    cb.commit();
    cb.waitUntilCompleted();
    // SAFETY: the blit wrote `len` bytes into a shared buffer.
    let data = unsafe {
        std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u32>(), output[0] * output[1])
    };
    let non_zero = data.iter().filter(|&&w| w != 0).count();
    println!("framegen: output non-zero texels: {non_zero}/{}", data.len());
    non_zero
}

/// One readback of an interpolated output: MetalFX wrote at least one texel.
fn assert_output_written(
    m: &Metal,
    queue: &Queue,
    output_tex: &ProtocolObject<dyn MTLTexture>,
    output: [usize; 2],
) {
    assert!(output_written(m, queue, output_tex, output) > 0, "frame generation produced all-zero output");
}

fn report(label: &str, times: &[f64]) {
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let p95 = sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)];
    println!(
        "framegen: {label}: mean {mean:.3} ms, p95 {p95:.3} ms over {} frames (GPU timestamps)",
        times.len()
    );
}

/// Direct mode's size contract: with input == output MetalFX fills the whole output. A larger
/// output leaves input-sized content in its upper-left corner, which is the quarter image the
/// present path saw at render scale 0.5; the present pass then stretches the 1:1 output itself.
#[test]
fn one_to_one_interpolation_fills_the_whole_output() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let queue = metal.create_queue().expect("queue");
    let inputs = Inputs::new(&metal, GAME_IN, GAME_IN);
    let fg = make(&metal, &inputs, GAME_IN, GAME_IN);
    let _ = encode_gpu_ms(&metal, &queue, &fg, &inputs, false);
    assert_eq!(
        output_written(&metal, &queue, &inputs.output, GAME_IN),
        GAME_IN[0] * GAME_IN[1],
        "a 1:1 interpolate must not leave an unwritten region"
    );
}

#[test]
fn framegen_gpu_cost() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let queue = metal.create_queue().expect("queue");

    let game = measure(&metal, &queue, GAME_IN, GAME_OUT, 30)
        .expect("Metal reported no GPU time for the game size");
    report("640x360 -> 1280x720", &game);

    // Prove the encode actually writes: the rejected attempt measured a pass that did nothing.
    let inputs = Inputs::new(&metal, GAME_IN, GAME_OUT);
    let fg = make(&metal, &inputs, GAME_IN, GAME_OUT);
    let _ = encode_gpu_ms(&metal, &queue, &fg, &inputs, false);
    assert_output_written(&metal, &queue, &inputs.output, GAME_OUT);

    if let Some(big) = measure(&metal, &queue, BIG_IN, BIG_OUT, 20) {
        report("1280x720 -> 1920x1080", &big);
    } else {
        println!("framegen: 1280x720 -> 1920x1080: Metal reported no GPU time; skipped");
    }
}

/// The backend encode the host's `Pass::FrameGen` reaches: it writes the interpolated frame into
/// its own private output (stashed for presentation), and a new size makes a new interpolator
/// and output instead of dropping the frame.
#[test]
fn encode_framegen_writes_and_recreates_per_size() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let queue = metal.create_queue().expect("queue");
    let pass_for = |input: [usize; 2], output: [usize; 2]| {
        let inputs = Inputs::new(&metal, input, output);
        let pass = FrameGenPass {
            color: inputs.color.clone(),
            depth: inputs.depth.clone(),
            motion: inputs.motion.clone(),
            // Only its size is read: the backend writes into its private output instead.
            output: texture(&metal, Format::Rgb9e5Float, output, &vec![0; output[0] * output[1] * 4], true),
            // Threaded explicitly (the real paths pass `None` and refuse fail-closed, below):
            // this test measures with the values a threaded source would supply.
            jitter: Some([0.25, -0.25]),
            reset: Some(true),
            camera: Some(FrameGenCamera { near: 0.1, far: 1000.0, fov_degrees: 75.0 }),
        };
        (inputs, pass)
    };
    let encode = |pass: &FrameGenPass<Rc<Texture>>| {
        let cb = queue.0.commandBuffer().expect("command buffer");
        metal.encode_framegen(&cb, pass, None);
        cb.commit();
        cb.waitUntilCompleted();
    };

    let (_inputs, pass) = pass_for(GAME_IN, GAME_OUT);
    encode(&pass);
    let written = metal.metalfx_framegen.borrow().output.clone().expect("interpolated frame stashed");
    assert_eq!(written.dimensions(), (GAME_OUT[0], GAME_OUT[1]));
    assert_output_written(&metal, &queue, written.metal(), GAME_OUT);

    let (_inputs, pass) = pass_for(BIG_IN, BIG_OUT);
    encode(&pass);
    let written = metal.metalfx_framegen.borrow().output.clone().expect("interpolated frame stashed");
    assert_eq!(written.dimensions(), (BIG_OUT[0], BIG_OUT[1]), "a new size recreates the interpolator");
}

/// A pass with threaded jitter/reset/camera, as a source that exposes them would build it.
fn threaded_pass(m: &Metal, camera: Option<FrameGenCamera>) -> (Inputs, FrameGenPass<Rc<Texture>>) {
    let inputs = Inputs::new(m, GAME_IN, GAME_OUT);
    let pass = FrameGenPass {
        color: inputs.color.clone(),
        depth: inputs.depth.clone(),
        motion: inputs.motion.clone(),
        output: texture(m, Format::Rgb9e5Float, GAME_OUT, &vec![0; GAME_OUT[0] * GAME_OUT[1] * 4], true),
        jitter: Some([0.25, -0.25]),
        reset: Some(true),
        camera,
    };
    (inputs, pass)
}

const CAMERA: FrameGenCamera = FrameGenCamera { near: 0.1, far: 1000.0, fov_degrees: 75.0 };

/// Without threaded jitter/reset/camera the encode refuses fail-closed (counted, pair cleared,
/// nothing written or presented stale) instead of interpolating on invented values — and the
/// next threaded pass encodes normally. Before the fix the draw-target path hardcoded
/// jitter [0, 0]/reset false and camera 0.1/1000/75, so these refusals wrote frames instead.
#[test]
fn encode_framegen_fails_closed_without_threaded_values_then_recovers() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let queue = metal.create_queue().expect("queue");
    let encode = |pass: &FrameGenPass<Rc<Texture>>| {
        let cb = queue.0.commandBuffer().expect("command buffer");
        metal.encode_framegen(&cb, pass, None);
        cb.commit();
        cb.waitUntilCompleted();
    };
    let counters = |m: &Metal| {
        let st = m.metalfx_framegen.borrow();
        (st.written, st.refused, st.output.is_some())
    };

    let (_inputs, pass) = threaded_pass(&metal, Some(CAMERA));
    encode(&pass);
    assert_eq!(counters(&metal), (1, 0, true), "threaded pass writes");

    let (_inputs, no_camera) = threaded_pass(&metal, None);
    encode(&no_camera);
    assert_eq!(counters(&metal), (1, 1, false), "no camera: refused, pair cleared, not written");

    let (_inputs, mut no_jitter) = threaded_pass(&metal, Some(CAMERA));
    no_jitter.jitter = None;
    encode(&no_jitter);
    assert_eq!(counters(&metal), (1, 2, false), "no jitter: refused again, counted");

    let (_inputs, pass) = threaded_pass(&metal, Some(CAMERA));
    encode(&pass);
    assert_eq!(counters(&metal), (2, 2, true), "threaded again: pair remade, writes");
}

/// The rejected attempt's load-bearing bug: an encode error cleared the output but kept the
/// interpolator, so the next same-size encode panicked on `expect("made above")`. A refused
/// encode (here: a depth texture at half the render size, which the interpolator's own check
/// refuses while the descriptor — colour size and formats — is unchanged, so the existing pair
/// is reused and its encode fails) must clear the pair, count the refusal, and let the next
/// encode remake the pair and write.
#[test]
fn encode_framegen_recovers_after_a_refused_encode() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let queue = metal.create_queue().expect("queue");
    let encode = |pass: &FrameGenPass<Rc<Texture>>| {
        let cb = queue.0.commandBuffer().expect("command buffer");
        metal.encode_framegen(&cb, pass, None);
        cb.commit();
        cb.waitUntilCompleted();
    };

    let (_inputs, pass) = threaded_pass(&metal, Some(CAMERA));
    encode(&pass);
    let before = metal.metalfx_framegen.borrow().written;
    assert_eq!(before, 1);

    let half = [GAME_IN[0] / 2, GAME_IN[1] / 2];
    let (_bad_inputs, mut bad) = threaded_pass(&metal, Some(CAMERA));
    bad.depth = texture(&metal, Format::R32Float, half, &vec![0; half[0] * half[1] * 4], true);
    encode(&bad);
    {
        let st = metal.metalfx_framegen.borrow();
        assert_eq!(st.written, before, "refused encode wrote nothing");
        assert!(st.refused >= 1, "refused encode counted, got {}", st.refused);
        assert!(st.output.is_none(), "pair cleared: no stale frame presented");
    }

    encode(&pass);
    let st = metal.metalfx_framegen.borrow();
    assert_eq!(st.written, before + 1, "next encode remakes the pair and writes (no panic)");
    assert_eq!(
        st.output.as_ref().expect("interpolated frame stashed").dimensions(),
        (GAME_OUT[0], GAME_OUT[1])
    );
}

/// Direct mode's reset rule at the encode: with nothing threaded, the host estimates carry
/// jitter/camera, but the history resets only on the interpolator's first frame and on a
/// scene-texture change - a steady scene encodes without resetting. The rejected attempt
/// reset on every direct frame (`direct_defaults` carried `reset: true`), which the second
/// same-scene encode here would show as `resets == 2`.
#[test]
fn direct_encode_resets_only_on_first_frame_or_scene_change() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let queue = metal.create_queue().expect("queue");
    let encode = |pass: &FrameGenPass<Rc<Texture>>| {
        let cb = queue.0.commandBuffer().expect("command buffer");
        metal.encode_framegen(&cb, pass, None);
        cb.commit();
        cb.waitUntilCompleted();
    };
    let direct_pass = |m: &Metal| {
        let (inputs, mut pass) = threaded_pass(m, None);
        pass.jitter = None;
        pass.reset = None;
        (inputs, pass)
    };
    // SAFETY: the present/framegen tests take turns and `on()` reads the variable fresh;
    // restored before the assertions.
    unsafe { std::env::set_var("BAREMETAL_METALFX_DIRECT", "1") };
    let (_inputs, pass) = direct_pass(&metal);
    encode(&pass);
    encode(&pass);
    let (_inputs2, pass2) = direct_pass(&metal);
    encode(&pass2);
    // SAFETY: as above.
    unsafe { std::env::remove_var("BAREMETAL_METALFX_DIRECT") };
    let st = metal.metalfx_framegen.borrow();
    assert_eq!(st.written, 3, "all three direct encodes wrote");
    assert_eq!(
        st.resets, 2,
        "reset on the first frame and the scene change only, not every frame"
    );
}

/// The direct temporal-upscale pass is built from the draws' final targets: the remembered
/// render-size scene (lit colour, depth, motion), a backend-private output at the title
/// output's size (never the title texture itself), replace semantics without the chain's
/// left-out state, and a reset only when the scene identity changed.
#[test]
fn direct_upscale_pass_uses_final_targets_with_private_output() {
    let Some(metal) = crate::msc::test_resource(Metal::new()) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    // SAFETY: as in the present test; restored at the end.
    unsafe { std::env::set_var("BAREMETAL_OUTPUT", "1280x720") };
    let lit = texture(&metal, Format::Rgba16Float, GAME_IN, &vec![0; GAME_IN[0] * GAME_IN[1] * 8], true);
    let depth = texture(&metal, Format::R32Float, GAME_IN, &vec![0; GAME_IN[0] * GAME_IN[1] * 4], true);
    let motion = texture(&metal, Format::Rg16Float, GAME_IN, &vec![0; GAME_IN[0] * GAME_IN[1] * 4], true);
    let title_out = texture(&metal, Format::Rgba8Unorm, GAME_OUT, &vec![0; GAME_OUT[0] * GAME_OUT[1] * 4], true);
    let draws: [(&[Rc<Texture>], Option<&Rc<Texture>>); 2] =
        [(&[lit.clone(), motion.clone()], Some(&depth)), (&[title_out.clone()], None)];
    let pass = metal.direct_upscale_inputs(&draws, None).expect("direct pass from the final targets");
    assert!(pass.direct && pass.replace && !pass.left_out, "direct replace semantics, no chain left-out");
    assert_eq!(pass.output.dimensions(), (GAME_OUT[0], GAME_OUT[1]));
    assert!(!Rc::ptr_eq(&pass.output, &title_out), "scaler writes the backend's private output");
    assert!(Rc::ptr_eq(&pass.color, &lit) && Rc::ptr_eq(&pass.depth, &depth) && Rc::ptr_eq(&pass.motion, &motion));
    assert!(!pass.reset, "first remembered scene: the scaler resets on its fresh frame instead");
    let again = metal.direct_upscale_inputs(&draws, None).expect("same scene again");
    assert!(!again.reset, "steady scene keeps building without a reset");
    let lit2 = texture(&metal, Format::Rgba16Float, GAME_IN, &vec![0; GAME_IN[0] * GAME_IN[1] * 8], true);
    let changed_draws: [(&[Rc<Texture>], Option<&Rc<Texture>>); 2] =
        [(&[lit2, motion.clone()], Some(&depth)), (&[title_out.clone()], None)];
    let changed = metal.direct_upscale_inputs(&changed_draws, None).expect("changed scene");
    // SAFETY: as above.
    unsafe { std::env::remove_var("BAREMETAL_OUTPUT") };
    assert!(changed.reset, "a new scene texture resets the scaler history at prep");
}

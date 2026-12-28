//! The textures of the pairs, and a pair shown on a layer with no window.

use super::*;
use crate::metal::Metal;
use objc2_foundation::{NSSize, NSString};
use objc2_quartz_core::CAMetalLayer;

fn gpu() -> Option<Metal> {
    crate::msc::test_resource(Metal::new())
}

#[test]
fn spares_are_capped_reused_and_dropped_on_a_new_size() {
    let Some(m) = gpu() else { return };
    let f = MTLPixelFormat::BGRA8Unorm;
    let mut s = Spares::default();
    let mut taken: Vec<Spare> = (0..SPARES)
        .map(|_| s.take(&m.dev, [8, 4], f, 2).unwrap())
        .collect();
    assert!(s.take(&m.dev, [8, 4], f, 2).is_none(), "all out in pairs");
    let ptrs: Vec<_> = taken
        .iter()
        .map(|t| Retained::as_ptr(&t.pictures[0]))
        .collect();
    // One stays out in a pair; the others come back.
    let out = taken.pop().unwrap();
    drop(taken);
    let again = s.take(&m.dev, [8, 4], f, 2).unwrap();
    assert!(
        ptrs.contains(&Retained::as_ptr(&again.pictures[0])),
        "a returned one is reused"
    );
    assert_eq!(s.made, SPARES);
    drop(again);
    // The returned ones of the old size are dropped; one of the new size is made.
    let new = s.take(&m.dev, [16, 8], f, 2).unwrap();
    assert!(
        new.pictures
            .iter()
            .all(|t| (t.width(), t.height()) == (16, 8))
    );
    assert_eq!(s.made, 2, "the one out in a pair and the new one");
    drop(out);
}

const COPY: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; };
vertex Out v(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o; o.position = float4(p * 2.0 - 1.0, 0.0, 1.0); o.uv = float2(p.x, 1.0 - p.y); return o;
}
fragment float4 f(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return t.sample(s, in.uv);
}
"#;

/// A pair puts each generated picture on a drawable and the real one on the last, and its
/// textures come back once the GPU has drawn the last. A picture without a drawable is not shown.
#[test]
fn a_pair_shows_its_pictures_in_turn_and_gives_its_textures_back() {
    let Some(m) = gpu() else { return };
    let (w, h) = (8, 4);
    let layer = CAMetalLayer::new();
    layer.setDevice(Some(&m.dev));
    layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    layer.setFramebufferOnly(false);
    layer.setDrawableSize(NSSize {
        width: w as f64,
        height: h as f64,
    });
    let lib = m
        .dev
        .newLibraryWithSource_options_error(&NSString::from_str(COPY), None)
        .unwrap();
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
    d.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
    // SAFETY: colour attachment 0 always exists.
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }
        .setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    let pipeline = m
        .dev
        .newRenderPipelineStateWithDescriptor_error(&d)
        .unwrap();
    let mut spares = Spares::default();
    let spare = spares
        .take(&m.dev, [w, h], MTLPixelFormat::BGRA8Unorm, 3)
        .unwrap();
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    let colours = [[10u8, 20, 30, 255], [90, 80, 70, 255], [200, 100, 50, 255]].map(|px| px.repeat(w * h));
    for (picture, px) in spare.pictures.iter().zip(&colours) {
        let ptr = NonNull::new(px.as_ptr().cast_mut().cast()).unwrap();
        // SAFETY: `px` holds `h` rows of `w * 4` bytes; the texture is shared.
        unsafe { picture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, ptr, w * 4) };
    }
    let queue = spares.queue(&m.dev).unwrap();
    let screen = Arc::new(OnScreen::default());
    let pair = Arc::new(Pair {
        spare,
        frame: 1,
        made: 2,
        hdr: false,
        pipeline,
        queue: queue.clone(),
        called: CACurrentMediaTime(),
        screen: screen.clone(),
    });
    let step = Duration::from_millis(20);
    for (made, px) in [Some((0, step)), Some((1, step)), None].into_iter().zip(&colours) {
        let drawable = layer.nextDrawable().unwrap();
        pair.show(Some(&drawable), made);
        let cb = queue.commandBuffer().unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        let mut out = vec![0u8; w * h * 4];
        let ptr = NonNull::new(out.as_mut_ptr().cast()).unwrap();
        // SAFETY: `out` holds the drawable's rows; the layer is not frame-buffer only.
        unsafe {
            drawable
                .texture()
                .getBytes_bytesPerRow_fromRegion_mipmapLevel(ptr, w * 4, region, 0)
        };
        assert_eq!(&out, px, "the drawable holds the picture");
    }
    pair.show(None, None);
    assert!(spares.returned.try_recv().is_err(), "still in the pair");
    drop(pair);
    // The GPU's completion handlers may still run.
    let back = spares.returned.recv_timeout(Duration::from_secs(5));
    assert!(back.is_ok(), "the textures came back");
    assert_eq!(screen.shown.load(Relaxed), 2, "two generated pictures");
    let line = screen.take();
    assert!(line.starts_with(" lag_ms="), "{line:?}");
    assert_eq!(screen.take(), "", "nothing shown since");
}

/// What the draw of a picture into a pair's texture costs, and the one from there to a drawable, by the
/// storage of that texture: the GPU time of each in a row of 64.
#[test]
#[ignore = "a measurement, for an optimised program"]
fn what_the_last_draws_cost() {
    let Some(m) = gpu() else { return };
    let q = m.dev.newCommandQueue().unwrap();
    let f = MTLPixelFormat::BGRA8Unorm;
    let lib = m.dev.newLibraryWithSource_options_error(&NSString::from_str(COPY), None).unwrap();
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("v")).as_deref());
    d.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str("f")).as_deref());
    // SAFETY: colour attachment 0 always exists.
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(f);
    let pipeline = m.dev.newRenderPipelineStateWithDescriptor_error(&d).unwrap();
    use crate::metalfx_interpolate::tests::{picture, texture};
    let size = [2560, 1440];
    let src = picture(&m, &q, size, |x, y| ((x / 7 + y / 3) % 256) as u8);
    let usage = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
    let screen = texture(&m, f, size, usage, MTLStorageMode::Private);
    let run = |from: &Tex, to: &Tex| {
        let cbs: Vec<_> = (0..96)
            .map(|_| {
                let cb = q.commandBuffer().unwrap();
                let pass = MTLRenderPassDescriptor::new();
                // SAFETY: colour attachment 0 always exists.
                let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                a.setTexture(Some(to));
                a.setLoadAction(MTLLoadAction::DontCare);
                a.setStoreAction(MTLStoreAction::Store);
                let e = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
                e.setRenderPipelineState(&pipeline);
                // SAFETY: texture 0 of the fragment stage, and three vertices without buffers.
                unsafe {
                    e.setFragmentTexture_atIndex(Some(from), 0);
                    e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
                }
                e.endEncoding();
                cb.commit();
                cb
            })
            .collect();
        let ends: Vec<f64> = cbs
            .iter()
            .map(|cb| {
                cb.waitUntilCompleted();
                cb.GPUEndTime()
            })
            .collect();
        (ends[95] - ends[31]) / 64.0 * 1e3
    };
    for storage in [MTLStorageMode::Shared, MTLStorageMode::Private, MTLStorageMode::Shared, MTLStorageMode::Private] {
        let pair = texture(&m, f, size, usage, storage);
        eprintln!("cost at 1440p, {storage:?}: into the pair {:.3}, to the screen {:.3} ms", run(&src, &pair), run(&pair, &screen));
    }
}

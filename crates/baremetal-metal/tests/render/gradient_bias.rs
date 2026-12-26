//! SampleGrad with two nonzero derivatives must see the sampler's fractional LOD bias.
//! The zero-gradient compute fixture clamps at mip 0 and cannot expose a missed negative bias.
use super::*;
use baremetal_metal::backend::{RootLayout, RootParam as Param};
use baremetal_shader::native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use baremetal_shader::{Container, FourCC, emit, io, ir, resource, structure};
use objc2::runtime::NSObjectProtocol;

// Synthetic pixel program. Load a 2D texture and sampler, sample at the centre,
// then export all four channels. The gradients cover four texels along each axis.
fn sample_grad() -> emit::HostShader {
    let mut words: Vec<u32> = vec![
        0xbe85_0380,
        0xbe87_0380, // zero the high words of the two table addresses
        0xf40c_0202,
        0xfa00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
        0xf408_0403,
        0xfa00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    ];
    let step = 4.0_f32 / 64.0;
    for (i, value) in [step, 0., 0., step, 0.5, 0.5].into_iter().enumerate() {
        // v_mov_b32 v[2+i], literal
        words.extend([0x7e00_02ff | ((2 + i as u32) << 17), value.to_bits()]);
    }
    words.extend([
        0xf088_0f08,
        0x0082_0a02, // image_sample_d v[10:13], v[2:7], s[8:15], s[16:19]
        0xf800_180f,
        0x0d0c_0b0a, // exp mrt0 v10, v11, v12, v13 done vm
        0xbf81_0000, // s_endpgm
    ]);
    let table = |user_data, slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let binding = |user_data, slot, kind, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    let pixel = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 32,
        layout: vec![table(4, 1), table(6, 2)],
        used: vec![
            binding(4, 1, ResourceType::Srv, 8),
            binding(6, 2, ResourceType::Sampler, 4),
        ],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    // Reuse only our test pixel shader's float4 output signature.
    let bytes = fixture("tri_ps");
    let mut container = Container::parse(&bytes).unwrap();
    container.parts.retain(|p| p.fourcc == FourCC::OSG1);
    assert_eq!(container.parts.len(), 1);
    let p = ir::build(&pixel.code, false, pixel.vgprs).unwrap();
    let flow = structure::structure(&p).unwrap();
    let resources = resource::track(&p, &pixel.layout, pixel.stage, Some(&flow)).unwrap();
    let io = io::raise(&p, &pixel).unwrap();
    emit::emit(&container, &pixel, &p, &flow, &io, &resources).unwrap()
}

#[test]
fn fractional_bias_reaches_explicit_gradients_on_heap_rewrite() {
    let Some(m) = backend() else { return };
    if !objc2_metal::MTLSamplerDescriptor::new().respondsToSelector(objc2::sel!(setLodBias:)) {
        eprintln!("native sampler LOD bias unavailable");
        return;
    }
    let shader = sample_grad();
    assert!(!shader.memory && shader.view_addresses && !shader.sampler_words);
    let data = vec![0u32; shader.user_data_dwords() as usize]; // both table offsets are zero
    let layout = RootLayout {
        params: vec![
            Param::Constants {
                register: 0,
                space: emit::USER_DATA_SPACE,
                dwords: data.len() as u32,
            },
            Param::Srv {
                register: 1,
                space: emit::MEMORY_SPACE,
            },
        ],
        ..Default::default()
    };
    let mut s = Scene::new(&m, None);
    s.pipe = Scene::pipeline_with_pixel(&m, None, &shader.dxil, Some(&layout));
    // View of a 64 by 64 RGBA8 texture with mips 0 through 4.
    s.arena.write(
        4096,
        &[
            0u32,
            1 | (3 << 30),
            15 | (63 << 14),
            0xfac | (4 << 16) | (9 << 28),
            0,
            (4 << 4) | (4 << 20),
            0,
            0,
        ],
    );
    let views = m.gpu_address(&s.arena.buf, s.arena.at(4096));
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 64, 64);
    desc.mips = 5;
    let tex = m.create_texture(&desc).unwrap();
    for mip in 0..desc.mips {
        let side = 64 >> mip;
        let c = [16 + 48 * mip as u8, 91, 231 - 40 * mip as u8, 255];
        m.upload_texture(&tex, mip, 0, &c.repeat(side * side), side * 4, 0);
    }
    m.write_texture(&s.res, 0, &tex, 0.);
    let sampler = m
        .create_sampler(&SamplerDesc {
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Filter::Linear,
            max_anisotropy: 4,
            lod_max: 4.,
            ..SamplerDesc::default()
        })
        .unwrap();
    s.arena.write(
        0,
        &[
            v(-1., -1., [1.; 4]),
            v(3., -1., [1.; 4]),
            v(-1., 3., [1.; 4]),
        ],
    );
    // log2(4) + bias gives the expected mip. Restore the initial state on the last draw.
    for (bias, mip) in [(0., 2.), (-0.75, 1.25), (-1.5, 0.5), (1., 3.), (0., 2.)] {
        m.write_sampler(&s.smp, 0, &sampler, bias);
        let mut draw = s.draw(
            0.5,
            DrawCall::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            0,
            false,
        );
        draw.fragment_root = Some(RootArgs::default().constants(&data).address(views));
        s.submit(&[s.pass(vec![draw], [0.; 4])]);
        let expected = [(16. + 48. * mip) as u8, 91, (231. - 40. * mip) as u8, 255];
        let pixels = s.pixels();
        assert_eq!(pixels.len(), W * W);
        for (i, p) in pixels.iter().enumerate() {
            assert!(
                p.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 2),
                "bias {bias}, pixel {i} gave {p:?}, expected {expected:?} at mip {mip}"
            );
        }
    }
}

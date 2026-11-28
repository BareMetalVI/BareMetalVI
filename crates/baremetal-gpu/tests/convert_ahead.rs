//! The warm-up ahead of a run (`baremetal translate --cache`) writes the Metal libraries a run's
//! pipelines look up: a run then finds every one on disk and converts none, and what it would
//! have written itself is the same bytes. Its own process, because the library folder is set once
//! per process (`baremetal_metal::disk::use_dir`) and no other test should write there. Our own
//! HLSL (`baremetal-metal/tests/fixtures`) stands in for translator output. Skipped without the
//! Metal Shader Converter.
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::sync::Arc;

use baremetal_gpu::native::memory::PoolTable;
use baremetal_gpu::native::shaders::{convert_ahead, library_counts};
use baremetal_gpu::native::state::Graphics;
use baremetal_gpu::native::title::{Pipe, Title};
use baremetal_metal::metal::Metal;
use baremetal_shader::HwStage;
use baremetal_shader::emit::HostShader;

fn read(path: &str) -> Vec<u8> {
    let p = format!("{}/../baremetal-metal/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn host_shader(stage: HwStage, dxil: Vec<u8>) -> HostShader {
    HostShader {
        stage,
        dxil,
        user_data: vec![],
        samplers: vec![],
        static_samplers: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
        root_uavs: vec![],
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        splits: vec![],
        table_entries: vec![],
    }
}

/// A stream with the fixture vertex shader's layout (POSITION, TEXCOORD, COLOR) and one target,
/// as `shader_tests::render_pipelines_come_from_the_translated_shaders_and_the_streams_state`.
fn graphics() -> Graphics {
    let names = [c"POSITION", c"TEXCOORD", c"COLOR"];
    let formats = [16u32, 16, 2];
    let mut elements = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(n.as_ptr() as u64).to_le_bytes());
        for (k, w) in [0, formats[i], 0, u32::MAX, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        elements.extend(e);
    }
    let mut layout = 12u32.to_le_bytes().to_vec();
    layout.extend([0; 4]);
    layout.extend((elements.as_ptr() as u64).to_le_bytes());
    layout.extend(3u32.to_le_bytes());
    layout.extend([0; 4]);
    let mut rts = 15u32.to_le_bytes().to_vec();
    for f in [28u32, 0, 0, 0, 0, 0, 0, 0, 1] {
        rts.extend(f.to_le_bytes());
    }
    rts.extend([0; 4]);
    let mut g = Graphics::default();
    for (kind, s) in [(12u32, &layout), (15, &rts)] {
        // SAFETY: whole subobjects over live elements and names.
        unsafe { g.read(kind, s.as_ptr()) };
    }
    g
}

/// The library files in `dir` (64-hex names: not the archive, crash marks or temporaries).
fn libraries(dir: &std::path::Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            let name = e.ok()?.file_name().into_string().ok()?;
            (name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| (name.clone(), std::fs::read(dir.join(&name)).unwrap()))
        })
        .collect()
}

/// A run's pipelines of `vs`/`ps` and `cs`, made the way a run makes them (waiting for Metal).
fn run_makes(vs: &HostShader, ps: &HostShader, cs: &HostShader) {
    let mut t = Title::new(Metal::new().unwrap(), Arc::new(PoolTable::default()));
    assert!(matches!(t.compute_pipe(cs, "compute"), Pipe::Compute(_)));
    assert!(matches!(t.render_pipe(vs, Some(ps), &graphics(), "tri"), Pipe::Render(..)));
}

#[test]
fn a_run_finds_every_library_the_warm_up_made_and_would_write_the_same_bytes() {
    if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
        && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
    {
        eprintln!("skipped: Metal Shader Converter not installed");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    baremetal_metal::disk::use_dir(dir.path().to_path_buf());
    let vs = host_shader(HwStage::Vs, read("tests/fixtures/tri_vs.dxil"));
    let ps = host_shader(HwStage::Ps, read("tests/fixtures/tri_ps.dxil"));
    let cs = host_shader(HwStage::Cs, read("tests/affine.dxil"));
    let mut refused = host_shader(HwStage::Cs, read("tests/affine.dxil"));
    refused.memory_writes = true;

    // The warm-up: one library a shader, none for one the host refuses.
    for s in [&vs, &ps, &cs] {
        assert_eq!(convert_ahead(s), Ok(true));
    }
    assert_eq!(convert_ahead(&refused), Ok(false));
    let warmed = libraries(dir.path());
    assert_eq!(warmed.len(), 3);
    assert_eq!(library_counts(), (0, 3));

    // The run: every lookup hits, nothing is converted or rewritten.
    run_makes(&vs, &ps, &cs);
    let (hits, misses) = library_counts();
    assert_eq!(misses, 3, "the run converted nothing");
    assert!(hits >= 3, "{hits} hits");
    assert_eq!(libraries(dir.path()), warmed);

    // A cold run writes the same files, byte for byte.
    for name in warmed.keys() {
        std::fs::remove_file(dir.path().join(name)).unwrap();
    }
    run_makes(&vs, &ps, &cs);
    assert_eq!(libraries(dir.path()), warmed);
}

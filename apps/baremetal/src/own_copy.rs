//! The shader containers and pipelines in the player's own copy of the title. A run learns them from the title, which
//! creates them once the story is chosen; the title's file of shaders holds the same bytes, so that a first start can make
//! everything before the title runs (`BAREMETAL_FIRST_DRIVE`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use baremetal_game::{pipelines, sgd5, shaderpack};
use baremetal_gpu::native::{shaders, solid_ahead};
use baremetal_shader::{Container, FourCC, native_programs};

/// Keeps the containers that the records of the pack in `file` name (`shaders::keep`; the title creates those and no
/// others) and the pipelines of the kinds made ahead (`solid_ahead`). Returns how many of each; `None` without a pack.
pub fn keep(file: &Path) -> Option<[usize; 2]> {
    let file = std::fs::read(file).ok()?;
    let packed = shaderpack::find(&file)?;
    let pack = shaderpack::Pack::parse(&packed).ok()?;
    let databases = sgd5::databases(&file);

    // The pack calls a first stage and a compute program by the database's hash, a pixel program by its code.
    let pixel = |g: &shaderpack::Graphics| shaderpack::program_id(g.stages[0]?.program);
    let compute = pack.compute().map(|c| c.shader_hash);
    let firsts: HashSet<u64> = pack
        .graphics()
        .map(|g| g.shader_hash)
        .chain(compute)
        .collect();
    let pixels: HashSet<[u8; 24]> = pack.graphics().filter_map(|g| pixel(&g)).collect();
    let mut kept = HashSet::new();
    let (mut first_names, mut pixel_names) = (HashMap::new(), HashMap::<_, HashSet<String>>::new());
    for shader in databases.iter().flat_map(|d| d.shaders.iter().flatten()) {
        let Some(bytes) = shader.record.unpack() else {
            continue;
        };
        // The title hands over as much as the container's header says; more lies behind it.
        let size = bytes.get(0x18..0x1c).map_or(0, |size| {
            u32::from_le_bytes(size.try_into().expect("4 bytes"))
        });
        let Some(container) = bytes.get(..size as usize) else {
            continue;
        };
        let programs = Container::parse(container)
            .ok()
            .and_then(|c| native_programs(c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?.data).ok())
            .unwrap_or_default();
        let drawn: Vec<_> = programs
            .iter()
            .filter_map(|program| shaderpack::program_id(&program.code))
            .filter(|id| pixels.contains(id))
            .collect();
        if drawn.is_empty() && !firsts.contains(&shader.hash) {
            continue;
        }
        let name = blake3::hash(container).to_hex()[..16].to_string();
        first_names.insert(shader.hash, name.clone());
        for id in drawn {
            pixel_names.entry(id).or_default().insert(name.clone());
        }
        if kept.insert(name) {
            shaders::keep(container);
        }
    }

    let named = pipelines::Named::find(&pack, &databases);
    let mut noted = 0;
    for record in pack.graphics() {
        let mesh = record.stages[2].is_some();
        let pixels = pixel(&record).and_then(|id| pixel_names.get(&id));
        let (Some(first), Some(pixels)) = (first_names.get(&record.shader_hash), pixels) else {
            continue;
        };
        let Ok(stream) = pipelines::stream(&record, &named, &[], mesh, Some(&[])) else {
            continue;
        };
        for pixel in pixels {
            // SAFETY: the stream holds the input elements it points to.
            noted +=
                usize::from(unsafe { solid_ahead::note_copy(stream.bytes(), mesh, first, pixel) });
        }
    }
    Some([kept.len(), noted])
}

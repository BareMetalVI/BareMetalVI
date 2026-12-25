//! The pipelines that shade solid objects ([`Graphics::solid_shading`]), made before the title's
//! first draw with them (`BAREMETAL_COMPUTE_AHEAD`, as `compute_ahead` does for compute programs).
//!
//! The title draws a solid object's depth first and shades it in a second draw. With that second
//! draw left out (`BAREMETAL_GRAPHICS_BUDGET_MS`) the object is black, so it is always waited for:
//! up to 0.7 s on the title's thread for a pipeline that Metal has to compile.
//!
//! The title describes all its pipelines when it starts, long before it draws with them. [`note`]
//! keeps the descriptions of this kind, as the title gave them, in a file beside the kept
//! containers. `translate --cache --pipelines` compiles them with no title running, and a start
//! reads them from the archive ([`prepare`]) into the library the title's draws look in, while the
//! title loads.
//! `solid_ahead=` on the frame line counts those a first draw found there, `solid_late=` those made
//! for it.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::glue::{self, MetalTitle, PreparedCompute};
use super::{compute_ahead, shaders, state::Graphics, title::Pipe};
use crate::pipeline::{self, Linked, Shader};

/// A pipeline of the file: the short hashes of its mesh and pixel containers, and its state.
pub struct Solid {
    mesh: String,
    pixel: Option<String>,
    state: Graphics,
}

/// The file; `None` with the switch off.
fn file() -> Option<PathBuf> {
    compute_ahead::keep()?;
    Some(crate::shader_cache::first_binds_file()?.with_file_name("solid-pipelines.txt"))
}

/// Keeps the pipeline the title creates from `stream`, if it shades solid objects. A failed write
/// is not fatal: the next run notes what is missing.
pub(crate) fn note(stream: &[u8], shaders: &[Arc<Shader>], state: &Graphics) {
    static KNOWN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    if !state.solid_shading() {
        return;
    }
    let Some(file) = file() else { return };
    let Some(line) = line(stream, shaders, state) else {
        return;
    };
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_with(|| {
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        text.lines().map(str::to_owned).collect()
    });
    if known.insert(line.clone()) {
        let file = std::fs::File::options()
            .create(true)
            .append(true)
            .open(&file);
        let _ = file.and_then(|mut file| file.write_all(format!("{line}\n").as_bytes()));
    }
}

/// `<mesh> <pixel or none> <state in hex>`. `None` for a pipeline of other stages or with state
/// behind a pointer (a vertex program's inputs): its first draw makes it.
fn line(stream: &[u8], shaders: &[Arc<Shader>], state: &Graphics) -> Option<String> {
    let stage = |name| {
        shaders
            .iter()
            .find(|s| s.stage == name)
            .map(|s| s.hash.as_str())
    };
    let (mesh, pixel) = (stage("mesh")?, stage("pixel"));
    let plain = pipeline::plain_state(stream);
    if shaders.len() != 1 + usize::from(pixel.is_some()) || pipeline::state_of(&plain) != *state {
        return None;
    }
    let hex: String = plain.iter().map(|byte| format!("{byte:02x}")).collect();
    Some(format!("{mesh} {} {hex}", pixel.unwrap_or("none")))
}

fn parse(line: &str) -> Option<Solid> {
    let mut parts = line.split(' ');
    let [mesh, pixel, hex] = [parts.next()?, parts.next()?, parts.next()?];
    let plain: Option<Vec<u8>> = (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok())
        .collect();
    let state = pipeline::state_of(&plain?);
    state.solid_shading().then(|| Solid {
        mesh: mesh.to_owned(),
        pixel: (pixel != "none").then(|| pixel.to_owned()),
        state,
    })
}

/// The pipelines the title described in earlier runs; none with the switch off.
pub fn list() -> Vec<Solid> {
    let text = file().and_then(|file| std::fs::read_to_string(file).ok());
    text.unwrap_or_default().lines().filter_map(parse).collect()
}

/// The files of their containers, to be linked first (as `shaders::linked_pairs`).
pub fn pairs() -> Vec<(PathBuf, Option<PathBuf>)> {
    let Some(kept) = crate::prewarm::kept_dir() else {
        return Vec::new();
    };
    let files = |solid: Solid| {
        (
            kept.join(solid.mesh),
            solid.pixel.map(|pixel| kept.join(pixel)),
        )
    };
    list().into_iter().map(files).collect()
}

/// Makes the pipelines of `list` whose programs are linked already ([`pairs`]). None is begun
/// after `limit`: a start does not compile for minutes what the command was not run for.
pub fn prepare(list: Vec<Solid>, limit: Duration, done: &AtomicUsize) -> PreparedCompute {
    let started = Instant::now();
    // The programs are read here: a round holds the lock that the title's threads need.
    let items = list.into_iter().map(|solid| {
        let linked = (started.elapsed() <= limit).then(|| solid.linked());
        (solid, linked.flatten())
    });
    glue::in_rounds(items, done, round)
}

type Open = (Solid, Option<Linked>);

/// One round (`Title::prepare_compute_round`): what is still open, how many were made, how many
/// failed. Nothing is counted or logged as the title's own work.
fn round(t: &mut MetalTitle, open: Vec<Open>) -> (Vec<Open>, usize, usize) {
    let own = t.shaders.clone();
    t.shaders.quiet = true;
    t.compile_wait = Duration::ZERO;
    let (mut still, mut made, mut failed) = (Vec::new(), 0, 0);
    for (solid, linked) in open {
        let Some(linked) = linked else { continue };
        let put_off = t.shaders.put_off;
        let pipe = glue::linked_pipe(t, &linked, &solid.state, &solid.mesh);
        if t.shaders.put_off != put_off {
            still.push((solid, Some(linked)));
        } else if matches!(pipe, Pipe::Render(..)) {
            made += 1;
        } else {
            failed += 1;
        }
    }
    t.shaders = own;
    (still, made, failed)
}

impl Solid {
    /// Its programs, from the linked cache only.
    fn linked(&self) -> Option<Linked> {
        let kept = crate::prewarm::kept_dir()?;
        let mesh = shaders::read_kept(&kept.join(&self.mesh))?;
        let pixel = match &self.pixel {
            Some(pixel) => Some(shaders::read_kept(&kept.join(pixel))?),
            None => None,
        };
        pipeline::link_cached(&mesh, pixel.as_deref(), false).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A creation stream: `mesh` (or, as stage 1, a vertex program) and `pixel`, six targets, and a
    /// depth tested GREATER_EQUAL and written. `unused`: what lay in the bytes behind the masks.
    fn stream(stage: u64, mesh: &[u8], pixel: &[u8], unused: u32) -> Vec<u8> {
        let mut stream = Vec::new();
        for (kind, code) in [(stage, mesh), (2, pixel)] {
            for word in [kind, code.as_ptr() as u64, code.len() as u64] {
                stream.extend(word.to_le_bytes());
            }
        }
        let target = [0, 0, 2, 1, 1, 2, 1, 1, 0, 0xf | unused << 8];
        let blend = [&[8, 0, 1], &target.repeat(8)[..], &[0]].concat();
        let depth = [11, 1, 1, 7, 0, 0xffff | unused << 16, 1, 1, 1, 8, 1, 1, 1, 8];
        let formats = [15, 28, 28, 28, 28, 28, 28, 0, 0, 6, 16, 40, 14, 3];
        for word in [&blend[..], &depth, &formats].concat() {
            stream.extend(u32::to_le_bytes(word));
        }
        stream
    }

    /// The shaders and the state the title's own creation call keeps.
    fn created(stream: &[u8]) -> (Vec<Arc<Shader>>, Graphics) {
        let (stages, state) = pipeline::native_stages(pipeline::test_stream(stream)).unwrap();
        (
            stages.into_iter().map(|(_, shader)| shader).collect(),
            state.unwrap(),
        )
    }

    #[test]
    fn a_pipeline_is_kept_as_the_title_described_it() {
        let (mesh, pixel) = (b"solid mesh".to_vec(), b"solid pixel".to_vec());
        let first = stream(24, &mesh, &pixel, 0);
        let (shaders, state) = created(&first);
        let kept = line(&first, &shaders, &state).expect("it shades solid objects");
        let read = parse(&kept).expect("a whole line");
        assert_eq!(read.mesh, shaders[0].hash);
        assert_eq!(read.pixel.as_deref(), Some(shaders[1].hash.as_str()));
        assert_eq!(read.state, state);

        let (mesh, pixel) = (mesh.clone(), pixel.clone());
        let again = stream(24, &mesh, &pixel, 0x1a5a);
        assert_ne!(again, first, "its programs lie elsewhere in the next run");
        assert_eq!(line(&again, &shaders, &state).as_ref(), Some(&kept));

        assert!(parse(&kept[..kept.len() - 200]).is_none(), "cut short");
        let vertex = stream(1, &mesh, &pixel, 0);
        let (shaders, state) = created(&vertex);
        assert_eq!(line(&vertex, &shaders, &state), None);
    }

    /// What is made from the file is what the title's first draw asks for: there, without a wait.
    #[test]
    fn a_pipeline_made_ahead_serves_the_titles_first_draw() {
        let Some(mut t) = crate::native::tests::addr_tests::title() else {
            return;
        };
        let (mesh, pixel) = baremetal_shader::native::synthetic::grid_pair(6, false, 64);
        let (shaders, state) = created(&stream(24, &mesh, &pixel, 0));
        let solid = Solid {
            mesh: shaders[0].hash.clone(),
            pixel: None,
            state: state.clone(),
        };
        let linked = pipeline::link(&mesh, Some(&pixel), shaders::mesh_fit()).unwrap();
        let (mut open, mut made) = (vec![(solid, Some(linked))], 0);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !open.is_empty() {
            let (still, now, failed) = round(&mut t, open);
            assert_eq!(failed, 0);
            assert!(Instant::now() < deadline, "never made");
            (open, made) = (still, made + now);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(made, 1);
        let counts = |t: &MetalTitle| (t.shaders.pipelines, t.shaders.put_off, t.shaders.cached);
        assert_eq!(counts(&t), (0, 0, 0), "not the title's own work");

        // The whole suite is one frame, past its budget by now: this starts a new one.
        glue::with_spent_frame_budget(|| ());
        let stages = ["mesh", "pixel"].into_iter().zip(shaders).collect();
        let drawn = glue::make_host_pipe_for_test(&mut t, stages, Some(state));
        assert!(matches!(drawn, Pipe::Render(..)), "{:?}", t.shaders);
        assert_eq!(counts(&t), (0, 0, 1));
    }
}

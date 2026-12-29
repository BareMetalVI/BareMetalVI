//! Pipelines made before the title's first draw with them (`BAREMETAL_COMPUTE_AHEAD`, as
//! `compute_ahead` does for compute programs), of two kinds.
//!
//! Those that shade solid objects ([`Graphics::solid_shading`]): the title draws a solid object's
//! depth first and shades it in a second draw. With that second draw left out
//! (`BAREMETAL_GRAPHICS_BUDGET_MS`) the object is black, so it is always waited for: up to 0.7 s
//! on the title's thread for a pipeline that Metal has to compile.
//!
//! Those whose programs are translated apart for how they draw: a pixel program into integer
//! targets, as all light programs do, a vertex program for rectangle lists. 250 such translations
//! held the title's thread in the first frame of the world.
//!
//! The title describes all its pipelines when it starts, long before it draws with them. [`note`]
//! keeps the descriptions of these kinds, as the title gave them, in a file beside the kept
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

/// A pipeline of the file: its first stage ([`first_stage`]), the short hashes of that and of its
/// pixel container, and its state.
pub struct Solid {
    stage: &'static str,
    first: String,
    pixel: Option<String>,
    state: Graphics,
}

/// What the pipelines of the two kinds begin with: a mesh program shades solid objects, a vertex
/// program draws rectangles or into integer targets. `None` for all other pipelines.
pub(super) fn first_stage(state: &Graphics) -> Option<&'static str> {
    if state.solid_shading() {
        Some("mesh")
    } else {
        (state.integer_targets() != 0 || state.rectangles()).then_some("vertex")
    }
}

/// The file; `None` with the switch off.
fn file() -> Option<PathBuf> {
    compute_ahead::keep()?;
    Some(crate::shader_cache::first_binds_file()?.with_file_name("solid-pipelines.txt"))
}

/// Keeps the pipeline the title creates from `stream`, if it is of the two kinds; one of those that
/// are the same to Metal ([`compiled`]). A failed write is not fatal: the next run notes what is
/// missing.
pub(crate) fn note(stream: &[u8], shaders: &[Arc<Shader>], state: &Graphics) {
    if first_stage(state).is_some() && let Some(line) = line(stream, shaders, state) {
        add(line);
    }
}

/// [`note`] for a pipeline read from the player's own copy (`first_drive`), whose first program (a `mesh` program or a vertex
/// program) and pixel program have these short hashes. Returns whether it is of the two kinds.
///
/// # Safety
/// `stream` is a creation stream whose pointers to input elements are valid. Those to programs are not read.
pub unsafe fn note_copy(stream: &[u8], mesh: bool, first: &str, pixel: &str) -> bool {
    let state = pipeline::state_of(stream);
    let line = (first_stage(&state) == Some(if mesh { "mesh" } else { "vertex" }))
        .then(|| line_of(stream, first, Some(pixel), &state))
        .flatten();
    line.map(add).is_some()
}

fn add(line: String) {
    static KNOWN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let Some(file) = file() else { return };
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_with(|| {
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        text.lines().filter_map(compiled).collect()
    });
    if compiled(&line).is_some_and(|compiled| known.insert(compiled)) {
        let file = std::fs::File::options()
            .create(true)
            .append(true)
            .open(&file);
        let _ = file.and_then(|mut file| file.write_all(format!("{line}\n").as_bytes()));
    }
}

/// [`line_of`] a pipeline of these `shaders`; `None` for other stages.
fn line(stream: &[u8], shaders: &[Arc<Shader>], state: &Graphics) -> Option<String> {
    let stage = |name| {
        shaders
            .iter()
            .find(|s| s.stage == name)
            .map(|s| s.hash.as_str())
    };
    let (first, pixel) = (stage(first_stage(state)?)?, stage("pixel"));
    if shaders.len() != 1 + usize::from(pixel.is_some()) {
        return None;
    }
    line_of(stream, first, pixel, state)
}

/// `<first> <pixel or none> <state in hex>`. `None` with state behind a pointer (a vertex program's
/// inputs): its first draw makes it.
fn line_of(stream: &[u8], first: &str, pixel: Option<&str>, state: &Graphics) -> Option<String> {
    let plain = pipeline::plain_state(stream);
    if pipeline::state_of(&plain) != *state {
        return None;
    }
    let hex: String = plain.iter().map(|byte| format!("{byte:02x}")).collect();
    Some(format!("{first} {} {hex}", pixel.unwrap_or("none")))
}

/// What a line's pipeline has in common with those that Metal compiles once for all of them.
fn compiled(line: &str) -> Option<String> {
    let (programs, hex) = line.rsplit_once(' ')?;
    let state = pipeline::compiled_state(&bytes(hex)?);
    Some(format!("{programs} {state:?}"))
}

fn bytes(hex: &str) -> Option<Vec<u8>> {
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok())
        .collect()
}

fn parse(line: &str) -> Option<Solid> {
    let mut parts = line.split(' ');
    let [first, pixel, hex] = [parts.next()?, parts.next()?, parts.next()?];
    let state = pipeline::state_of(&bytes(hex)?);
    Some(Solid {
        stage: first_stage(&state)?,
        first: first.to_owned(),
        pixel: (pixel != "none").then(|| pixel.to_owned()),
        state,
    })
}

/// The pipelines the title described in earlier runs; none with the switch off.
pub fn list() -> Vec<Solid> {
    let text = file().and_then(|file| std::fs::read_to_string(file).ok());
    text.as_deref().map_or_else(Vec::new, described)
}

/// One for each pipeline Metal compiles: files of older builds hold several.
fn described(text: &str) -> Vec<Solid> {
    let mut seen = HashSet::new();
    text.lines()
        .filter(|line| compiled(line).is_some_and(|compiled| seen.insert(compiled)))
        .filter_map(parse)
        .collect()
}

/// Makes the pipelines of `list` whose programs are there already ([`Solid::translate`]). None is begun
/// after `limit`: a start does not compile for minutes what the command was not run for.
pub fn prepare(list: Vec<Solid>, limit: Duration, done: &AtomicUsize) -> PreparedCompute {
    let started = Instant::now();
    // The programs are read here: a round holds the lock that the title's threads need.
    let items = list.into_iter().map(|solid| {
        let programs = (started.elapsed() <= limit).then(|| solid.kept_programs(false, false));
        let linked = programs.flatten().and_then(|(_, linked)| linked);
        (solid, linked)
    });
    let exact = |solid: &Solid| solid.kept_programs(true, true).and_then(|(_, linked)| linked);
    glue::in_rounds(items, done, Duration::from_millis(50), |t, open| round(t, open, exact))
}

type Open = (Solid, Option<Linked>);

/// One round (`Title::prepare_compute_round`): what is still open, how many were made, how many
/// failed. Nothing is counted or logged as the title's own work. `exact`: the programs without the
/// inexact maths, for those that crash Metal's compiler; asked for once.
fn round(t: &mut MetalTitle, open: Vec<Open>, exact: impl Fn(&Solid) -> Option<Linked>) -> (Vec<Open>, usize, usize) {
    let own = t.shaders.clone();
    t.shaders.quiet = true;
    t.compile_wait = Duration::ZERO;
    let (mut still, mut made, mut failed) = (Vec::new(), 0, 0);
    for (solid, linked) in open {
        let Some(mut linked) = linked else { continue };
        let put_off = t.shaders.put_off;
        let mut pipe = glue::linked_pipe(t, &linked, &solid.state, &solid.name());
        if pipe.wants_exact_maths()
            && let Some(exact) = exact(&solid).filter(|exact| !exact.same(&linked))
        {
            tracing::info!("{} crashes Metal's compiler: made again with exact maths", solid.name());
            pipe = glue::linked_pipe(t, &exact, &solid.state, &solid.name());
            linked = exact;
        }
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
    /// What `glue::make_host_pipe` calls it.
    fn name(&self) -> String {
        match &self.pixel {
            Some(pixel) if self.stage == "vertex" => format!("vertex {} pixel {pixel}", self.first),
            _ => format!("{} {}", self.stage, self.first),
        }
    }

    /// Translates its programs, for the command: whether the caches held them already, and whether
    /// there are any (`false`: refused). `None` without their containers.
    pub fn translate(&self) -> Option<(bool, bool)> {
        let (cached, programs) = self.kept_programs(false, true)?;
        Some((cached, programs.is_some()))
    }

    fn kept_programs(&self, exact_maths: bool, make: bool) -> Option<(bool, Option<Linked>)> {
        let kept = crate::prewarm::kept_dir()?;
        let first = shaders::read_kept(&kept.join(&self.first))?;
        let pixel = match &self.pixel {
            Some(pixel) => Some(shaders::read_kept(&kept.join(pixel))?),
            None => None,
        };
        Some(self.programs(&first, pixel.as_deref(), exact_maths, make))
    }

    /// Whether the caches hold its programs as it draws with them, and these programs; what the
    /// caches do not hold is made if `make`.
    fn programs(&self, first: &[u8], pixel: Option<&[u8]>, exact_maths: bool, make: bool) -> (bool, Option<Linked>) {
        if self.stage == "mesh" {
            return pipeline::link_cached(first, pixel, exact_maths, make);
        }
        // No extra parameters: the plain translation, or that for rectangles.
        let (rect, none) = (self.state.rectangles(), [0; 32]);
        let integer = self.state.integer_targets();
        let cached = shaders::extra_cached(first, rect, 0, none, None)
            && pixel.is_none_or(|pixel| shaders::targets_cached(pixel, integer));
        if !cached && !make {
            return (false, None);
        }
        let first = shaders::translate_extra(first, rect, 0, none, None);
        let pixel = pixel.map(|pixel| shaders::translate_targets(pixel, integer));
        let linked = first.and_then(|first| {
            Ok(Linked {
                passes: vec![Arc::new(first)],
                pixel: pixel.transpose()?.map(Arc::new),
                fit: baremetal_shader::emit::Fitted::AsLinked,
            })
        });
        (cached, linked.ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::title::why;

    const MESH: u64 = 24;
    const VERTEX: u64 = 1;
    const SIX: &[u32] = &[28; 6];

    /// A creation stream: `first` (a program of `stage`) and `pixel`, `targets` by their formats, a
    /// topology type (3: triangles) and a depth tested GREATER_EQUAL and written. `unused`: what lay
    /// in the bytes behind the masks.
    fn stream(
        stage: u64,
        first: &[u8],
        pixel: &[u8],
        targets: &[u32],
        topology: u32,
        unused: u32,
    ) -> Vec<u8> {
        let mut stream = Vec::new();
        for (kind, code) in [(stage, first), (2, pixel)] {
            for word in [kind, code.as_ptr() as u64, code.len() as u64] {
                stream.extend(word.to_le_bytes());
            }
        }
        let target = [0, 0, 2, 1, 1, 2, 1, 1, 0, 0xf | unused << 8];
        let blend = [&[8, 0, 1], &target.repeat(8)[..], &[0]].concat();
        let depth = [11, 1, 1, 7, 0, 0xffff | unused << 16, 1, 1, 1, 8, 1, 1, 1, 8];
        let mut formats = [&[15], targets].concat();
        formats.resize(9, 0);
        formats.extend([targets.len() as u32, 16, 40, 14, topology]);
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
        // One that shades solid objects, one that draws into an integer target (R32_UINT), and one
        // that draws rectangles.
        let kinds: [(_, _, &[u32], _); 3] =
            [(MESH, "mesh", SIX, 3), (VERTEX, "vertex", &[10, 42], 3), (VERTEX, "vertex", &[10], 19)];
        for (stage, name, targets, topology) in kinds {
            let first = stream(stage, &mesh, &pixel, targets, topology, 0);
            let (shaders, state) = created(&first);
            let kept = line(&first, &shaders, &state).expect(name);
            let hashes = [&shaders[0].hash, &shaders[1].hash];
            let copied = line_of(&first, hashes[0], Some(hashes[1]), &pipeline::state_of(&first));
            assert_eq!(copied.as_ref(), Some(&kept), "the player's copy gives the same line");
            let read = parse(&kept).expect("a whole line");
            assert_eq!((read.stage, &read.first), (name, &shaders[0].hash));
            assert_eq!(read.pixel.as_deref(), Some(shaders[1].hash.as_str()));
            assert_eq!(read.state, state);

            let (mesh, pixel) = (mesh.clone(), pixel.clone());
            let again = stream(stage, &mesh, &pixel, targets, topology, 0x1a5a);
            assert_ne!(again, first, "its programs lie elsewhere in the next run");
            assert_eq!(line(&again, &shaders, &state).as_ref(), Some(&kept));

            assert!(parse(&kept[..kept.len() - 200]).is_none(), "cut short");
            // Behind the programs and the blend state: a stencil mask, which each draw sets, and
            // the first target's format, which is in Metal's pipeline.
            for (at, same) in [(48 + 84 * 4 + 5 * 4, true), (48 + 84 * 4 + 15 * 4, false)] {
                let mut other = first.clone();
                other[at] ^= 1;
                let other = line(&other, &shaders, &created(&other).1).unwrap();
                assert_ne!(other, kept);
                assert_eq!(compiled(&other) == compiled(&kept), same, "{at}");
                let listed = described(&format!("{kept}\n{other}\n{kept}\n")).len();
                assert_eq!(listed, 2 - usize::from(same), "{at}");
            }
        }
        for (stage, targets) in [(VERTEX, SIX), (VERTEX, &[10, 28]), (MESH, &[10, 42])] {
            let other = stream(stage, &mesh, &pixel, targets, 3, 0);
            let (shaders, state) = created(&other);
            assert_eq!(line(&other, &shaders, &state), None, "{stage} {targets:?}");
        }
    }

    /// What is made from the file is what the title's first draw asks for: there, without a wait.
    #[test]
    fn a_pipeline_made_ahead_serves_the_titles_first_draw() {
        use baremetal_shader::native::synthetic::{grid_pair, memory_pair};
        let kinds: [(_, _, &[u32], _); 3] = [
            (MESH, grid_pair(6, false, 64), SIX, 3),
            (VERTEX, memory_pair(), &[42], 3),
            (VERTEX, memory_pair(), &[28], 19),
        ];
        for (stage, (first, pixel), targets, topology) in kinds {
            let Some(mut t) = crate::native::tests::addr_tests::title() else {
                return;
            };
            let stream = stream(stage, &first, &pixel, targets, topology, 0);
            let (shaders, state) = created(&stream);
            let solid = parse(&line(&stream, &shaders, &state).unwrap()).unwrap();
            let name = solid.stage;
            let (_, linked) = solid.programs(&first, Some(&pixel), false, true);
            assert!(linked.is_some(), "{name}");
            let (mut open, mut made) = (vec![(solid, linked)], 0);
            let deadline = Instant::now() + Duration::from_secs(30);
            while !open.is_empty() {
                let (still, now, failed) = round(&mut t, open, |_| None);
                assert_eq!(failed, 0, "{name}");
                assert!(Instant::now() < deadline, "never made");
                (open, made) = (still, made + now);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(made, 1);
            let counts = |t: &MetalTitle| (t.shaders.pipelines, t.shaders.put_off, t.shaders.cached);
            assert_eq!(counts(&t), (0, 0, 0), "not the title's own work");

            // The whole suite is one frame, past its budget by now: this starts a new one.
            glue::with_spent_frame_budget(|| ());
            let stages = [name, "pixel"].into_iter().zip(shaders).collect();
            let drawn = glue::make_host_pipe_for_test(&mut t, stages, Some(state));
            assert!(matches!(drawn, Pipe::Render(..)), "{name}: {:?}", t.shaders);
            assert_eq!(counts(&t), (0, 0, 1), "{name}");
        }
    }

    /// Metal's compiler crashes on some programs only with the inexact maths (#1152): made ahead and
    /// by the title's draw, such a pair gets a pipeline without them. Here Metal makes none of the
    /// pixel program, and `FAULT` says why.
    #[test]
    fn a_pair_that_crashes_metals_compiler_is_made_with_exact_maths() {
        const CRASH: &str = "XPC_ERROR_CONNECTION_INTERRUPTED";
        let (first, mut pixel) = baremetal_shader::native::synthetic::grid_pair(6, false, 64);
        pixel.extend_from_slice(b"exact-maths"); // a pair of this test's own
        let stream = stream(MESH, &first, &pixel, SIX, 3, 0);
        let (shaders, state) = created(&stream);
        let solid = || parse(&line(&stream, &shaders, &state).unwrap()).unwrap();
        let mut broken = solid().programs(&first, Some(&pixel), false, true).1.unwrap();
        Arc::make_mut(broken.pixel.as_mut().unwrap()).dxil = b"no program".to_vec().into();
        pipeline::keep_linked_for_test(&shaders[0], &shaders[1], broken.clone());
        let deadline = Instant::now() + Duration::from_secs(60);

        // By a draw. Its frame has its whole budget, and yet the second translation is not its work.
        let Some(mut t) = crate::native::tests::addr_tests::title() else {
            return;
        };
        t.compile_wait = Duration::from_secs(30);
        shaders::FAULT.set(Some(baremetal_metal::gfx::CRASHED_EARLIER));
        // Metal has refused it before the draw, which then takes nothing of its frame's budget.
        assert!(glue::linked_pipe(&mut t, &broken, &state, "refused").wants_exact_maths());
        glue::with_spent_frame_budget(|| ()); // whole again after it
        let mut drawn = || {
            let stages = ["mesh", "pixel"].into_iter().zip(shaders.clone()).collect();
            glue::make_host_pipe_for_test(&mut t, stages, Some(state.clone()))
        };
        assert!(matches!(drawn(), Pipe::Refused(w) if why::is_put_off(w)));
        assert!(!glue::frame_left_now().is_zero());
        while !matches!(drawn(), Pipe::Render(..)) {
            assert!(Instant::now() < deadline, "never drawn");
            std::thread::sleep(Duration::from_millis(10));
        }

        // Made ahead: what came of it, and how often it was translated again.
        let ahead = |why, exact: &dyn Fn(&Solid) -> Option<Linked>| {
            shaders::FAULT.set(Some(why));
            let mut t = crate::native::tests::addr_tests::title().unwrap();
            let asked = std::cell::Cell::new(0);
            let (mut open, mut ends) = (vec![(solid(), Some(broken.clone()))], (0, 0));
            while !open.is_empty() {
                let (still, made, failed) = round(&mut t, open, |solid| {
                    asked.set(asked.get() + 1);
                    exact(solid)
                });
                assert!(Instant::now() < deadline, "never made");
                (open, ends) = (still, (ends.0 + made, ends.1 + failed));
                std::thread::sleep(Duration::from_millis(10));
            }
            (ends, asked.get())
        };
        let exact = |s: &Solid| s.programs(&first, Some(&pixel), true, true).1;
        assert_eq!(ahead(CRASH, &exact), ((1, 0), 1));
        assert_eq!(ahead(baremetal_metal::gfx::CRASHED_EARLIER, &exact), ((1, 0), 1));
        // Where the exact form is the same one, or there is none, that is the end of it.
        assert_eq!(ahead(CRASH, &|_| Some(broken.clone())), ((0, 1), 1));
        assert_eq!(ahead(CRASH, &|_| None), ((0, 1), 1));
        // So it is where Metal refuses the pipeline for another reason: exact maths would not help.
        let other = "Metal's compiler took over 60 s (refused for this run)";
        assert_eq!(ahead(other, &exact), ((0, 1), 0));
        shaders::FAULT.set(None);
    }
}

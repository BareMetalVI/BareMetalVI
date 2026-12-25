//! `BAREMETAL_COMPUTE_AHEAD=<GiB>`: pipelines of the title's compute programs that no run has bound
//! yet, made in the background while the title runs. The first dispatch at a place nobody has been
//! to then finds its pipeline in memory (`Ahead`, `compute_ahead=` on the frame line), instead of a
//! frame waiting for Metal's compiler (draws can be left out for that time,
//! `BAREMETAL_GRAPHICS_BUDGET_MS`; dispatches never are).
//! `warm::before_title` prepares the programs runs did bind and hands the others over here.
//!
//! Better is to compile them all before the title is started: `translate --cache --pipelines` with
//! the switch set does that ([`every`]); then they only have to be read here.
//!
//! It gives way to the title: its threads are of the class macOS keeps on the efficiency cores,
//! and a program is only begun while no compile of a frame is open, a quarter of the cores is idle
//! and [`KEEP_MEMORY`] and `<GiB>` of the disk are free. The archive is its only record:
//! the next start goes through the list again and reads what is there without such a pause.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

use baremetal_metal::metal::{Ahead, compiles_open, free_disk, free_memory};
use baremetal_platform::{cpu, thread};

use super::{list::Binding, shaders};

/// Programs made side by side.
const WORKERS: usize = 2;
/// Percent of the memory to leave free. A run of the title on a 48 GB Mac had 18 to 29 (macOS's own
/// pressure level is a warning for the whole of it, so that says nothing here).
const KEEP_MEMORY: u32 = 10;

/// Bytes of the disk to leave free; `None` with the switch off.
pub(super) fn keep() -> Option<u64> {
    let gib = baremetal_core::switches::COMPUTE_AHEAD.var().ok()?;
    let gib = gib.trim().parse::<u64>().ok().filter(|&gib| gib > 0)?;
    Some(gib << 30)
}

/// Whether `translate --cache --pipelines` is to make every compute program, before it begins to
/// fill the cache in `dir`; an error if the disk has less free than the switch leaves.
pub fn every(dir: &Path) -> Result<bool, String> {
    room(keep(), free_disk(dir))
}

fn room(keep: Option<u64>, free: Option<u64>) -> Result<bool, String> {
    match keep.zip(free) {
        Some((keep, free)) if free < keep => Err(format!(
            "the disk has {} GiB free and BAREMETAL_COMPUTE_AHEAD asks for {}: nothing was made",
            free >> 30,
            keep >> 30
        )),
        _ => Ok(keep.is_some()),
    }
}

/// Starts the work on the kept compute containers `files`, if the switch is on.
pub fn start(files: Vec<PathBuf>) {
    let Some(keep) = keep() else { return };
    let makers = super::glue::with_title(|t| {
        (0..WORKERS)
            .map(|_| t.host.backend.ahead())
            .collect::<Result<Vec<_>, _>>()
    });
    let Some(Ok(makers)) = makers else { return };
    tracing::info!(
        open = files.len(),
        keep_gib = keep >> 30,
        "compute programs to make ahead"
    );
    let _ = std::thread::Builder::new()
        .name("compute-ahead".into())
        .spawn(move || {
            let work = Work {
                files,
                keep,
                next: AtomicUsize::new(0),
                done: Default::default(),
            };
            std::thread::scope(|s| {
                for maker in makers {
                    let work = &work;
                    s.spawn(move || work.run(&maker));
                }
            });
            work.report("done");
        });
}

struct Work {
    files: Vec<PathBuf>,
    /// Bytes of the disk to leave free.
    keep: u64,
    next: AtomicUsize,
    /// Compiled now, in the archive already, refused.
    done: [AtomicUsize; 3],
}

impl Work {
    fn run(&self, maker: &Ahead) {
        thread::background();
        let mut kind = 0;
        while let Some(file) = self.files.get(self.next.fetch_add(1, Relaxed)) {
            // After one that was only read from the archive, the next is likely there too.
            if kind == 0 {
                self.wait_for_room(file);
            }
            kind = match make(maker, file) {
                Some(true) => 0,
                Some(false) => 1,
                None => 2,
            };
            self.done[kind].fetch_add(1, Relaxed);
            if self.sum().is_multiple_of(64) {
                self.report("goes on");
            }
        }
    }

    /// Returns once nothing in [`held`] was so for 0.1 s.
    fn wait_for_room(&self, file: &Path) {
        let mut said = false;
        loop {
            let before = cpu::host_ticks();
            std::thread::sleep(Duration::from_millis(100));
            let ticks = before
                .zip(cpu::host_ticks())
                .map(|(before, now)| now.delta_since(before));
            let disk = file.parent().and_then(free_disk);
            let Some(why) = held(compiles_open(), ticks, free_memory(), disk, self.keep) else {
                return;
            };
            if why != FRAMES && !said {
                self.report(why);
                said = true;
            }
        }
    }

    fn sum(&self) -> usize {
        self.done.iter().map(|n| n.load(Relaxed)).sum()
    }

    fn report(&self, state: &str) {
        let [compiled, found, refused] = self.done.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(
            compiled,
            found,
            refused,
            open = self.files.len() - self.sum(),
            state,
            "compute programs made ahead so far"
        );
    }
}

/// Makes the pipeline a dispatch of the container `file` would ask for. Whether it
/// had to be compiled; `None` for a program the host refuses, which the title's use reports.
fn make(maker: &Ahead, file: &Path) -> Option<bool> {
    let shader = shaders::translate_with_cache_status(&shaders::read_kept(file)?)
        .0
        .ok()?;
    if shaders::threads_of(&shader.dxil).is_none() || shaders::unsupported(&shader, true).is_some()
    {
        return None;
    }
    maker
        .make(&shader.dxil, Binding::of(&shader).layout().as_ref())
        .ok()
}

const FRAMES: &str = "waits for frames";

/// What keeps the next program from beginning: a compile of a frame is `open`, less than a quarter
/// of the cores was idle (`ticks`: busy, total), `memory` percent free under [`KEEP_MEMORY`], or
/// `disk` bytes free under `keep`. What cannot be read keeps nothing.
fn held(
    open: usize,
    ticks: Option<(u64, u64)>,
    memory: Option<u32>,
    disk: Option<u64>,
    keep: u64,
) -> Option<&'static str> {
    if open > 0 || ticks.is_some_and(|(busy, total)| busy * 4 > total * 3) {
        Some(FRAMES)
    } else if memory.is_some_and(|free| free < KEEP_MEMORY) {
        Some("waits: memory is short")
    } else if disk.is_some_and(|free| free < keep) {
        Some("waits: the disk is nearly full")
    } else {
        None
    }
}

#[test]
fn the_command_makes_every_program_only_when_asked_and_with_room_on_the_disk() {
    assert_eq!(room(None, Some(0)), Ok(false), "the switch is off");
    assert_eq!(room(Some(5 << 30), Some(5 << 30)), Ok(true));
    assert_eq!(
        room(Some(5 << 30), None),
        Ok(true),
        "the disk could not be read"
    );
    assert!(room(Some(5 << 30), Some((5 << 30) - 1)).is_err_and(|e| e.contains("has 4 GiB free")));
}

#[test]
fn it_gives_way_to_frames_and_waits_while_memory_or_disk_is_short() {
    let idle = Some((75, 100));
    assert_eq!(held(0, idle, Some(10), Some(41), 41), None);
    assert_eq!(
        held(1, idle, Some(10), Some(41), 41),
        Some(FRAMES),
        "a frame's compile is open"
    );
    assert_eq!(
        held(0, Some((76, 100)), Some(10), Some(41), 41),
        Some(FRAMES),
        "less than a quarter of the cores is idle"
    );
    assert_eq!(
        held(0, idle, Some(9), Some(41), 41),
        Some("waits: memory is short")
    );
    assert_eq!(
        held(0, idle, Some(10), Some(40), 41),
        Some("waits: the disk is nearly full")
    );
    assert_eq!(held(0, None, None, None, 41), None, "nothing could be read");
    // The real readings on this Mac.
    assert!(free_memory().is_some_and(|percent| (1..=100).contains(&percent)));
    assert!(free_disk(&std::env::temp_dir()).is_some_and(|bytes| bytes > 0));
}

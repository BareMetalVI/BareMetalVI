//! `BAREMETAL_FIRST_DRIVE=<threads>`: what `translate --cache --pipelines` makes is made before the title's first start, by
//! that start itself (`baremetal`'s `warm::before_title`). Otherwise the title compiles it while it is played: on an M4 Pro
//! the pictures of a first drive stood still for 13 seconds of each minute.
//!
//! It is done once for each translator, its settings and macOS ([`Due::done`]). The player can skip it ([`skip`]): the title
//! then makes the rest as it needs it, and the next start goes on. What is made is in the archive, which is the only record
//! of it.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use baremetal_metal::{PATIENT, disk, frame_time, metal};

use super::{compute_ahead, shaders};
use crate::shader_cache::{build, first_binds_file};

static SKIPPED: AtomicBool = AtomicBool::new(false);

/// Leaves what is not made yet to the title.
pub fn skip() {
    SKIPPED.store(true, Relaxed);
    PATIENT.store(false, Relaxed);
}

pub fn skipped() -> bool {
    SKIPPED.load(Relaxed)
}

/// The one-time work of this start, until [`Due::done`].
pub struct Due {
    stamp: PathBuf,
    system: String,
}

/// `None` with the switch off, once it was done (here or by the command), or if the disk has no room for it.
pub fn due() -> Option<Due> {
    let asked = baremetal_core::switches::FIRST_DRIVE
        .var()
        .ok()?
        .trim()
        .parse()
        .ok()
        .filter(|&n| n > 0)?;
    let (keep, dir) = (compute_ahead::keep()?, disk::dir()?);
    // Other settings make other programs, and what they need is not there yet.
    let settings = format!("{:?} {}", shaders::options(), shaders::second_bits());
    let stamp = dir.join(format!(
        "first-drive-{}",
        &blake3::keyed_hash(build(), settings.as_bytes()).to_hex()[..16]
    ));
    // Metal refuses pipelines that another macOS or chip compiled.
    let system = [c"kern.osversion", c"machdep.cpu.brand_string"]
        .map(disk::system_text)
        .join(" ");
    let made = made(
        &std::fs::read_to_string(&stamp).unwrap_or_default(),
        &system,
    );
    // The first world asks for hundreds more, of the kinds that are not made ahead.
    let first_world = first_binds_file().is_none_or(|binds| !binds.exists());
    if made.is_none() || first_world {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let threads = if asked == 1 {
            threads(cores, metal::physical_memory())
        } else {
            asked
        };
        tracing::info!(
            threads,
            first_world,
            "threads that compile at a first start"
        );
        metal::more_compilers(threads);
    }
    if let Some(made) = made {
        frame_time::count(frame_time::Metric::FirstDrive, made);
        return None;
    }
    let free = metal::free_disk(dir);
    if free.is_some_and(|free| free < keep + SIZE) {
        tracing::warn!(
            free,
            "the disk is too full to make all programs before the title"
        );
        return None;
    }
    PATIENT.store(true, Relaxed);
    Some(Due { stamp, system })
}

/// How many pipelines a finished work left, by its `stamp`: none if it ran on another `system`.
fn made(stamp: &str, system: &str) -> Option<u64> {
    stamp.strip_prefix(system)?.trim().parse().ok()
}

/// What it writes at most.
const SIZE: u64 = 6 << 30;

/// Threads that compile at once on a Mac with so many `cores` and bytes of `memory`.
fn threads(cores: usize, memory: u64) -> usize {
    cores.min((memory >> 30) as usize / 2).max(2)
}

impl Due {
    /// `made` pipelines are there (`first_drive=` on the first frame line). Unless it was skipped, no later start comes
    /// here again.
    pub fn done(self, made: usize) {
        PATIENT.store(false, Relaxed);
        frame_time::count(frame_time::Metric::FirstDrive, made as u64);
        if skipped() {
            return;
        }
        if let Err(error) = std::fs::write(&self.stamp, format!("{} {made}", self.system)) {
            tracing::warn!(%error, "the next start makes the programs again");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_work_is_done_once_for_each_macos_and_chip() {
        let system = "26A123 Apple M9";
        assert_eq!(made(&format!("{system} 6572"), system), Some(6572));
        assert_eq!(made("26A124 Apple M9 6572", system), None, "another macOS");
        assert_eq!(made(system, system), None, "cut short");
        assert_eq!(made("", system), None, "not done yet");
    }

    #[test]
    fn a_mac_with_little_memory_compiles_less_at_once() {
        assert_eq!(
            [8, 16, 24, 48].map(|gib| threads(14, gib << 30)),
            [4, 8, 12, 14]
        );
        assert_eq!(threads(14, 0), 2, "not known");
    }
}

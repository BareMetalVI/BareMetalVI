//! One line in the log for a command buffer that took the GPU long, with what of rays and
//! structures its submission held, so that a slow one names itself.

use super::*;
use std::sync::Mutex;

/// GPU nanoseconds past which a command buffer is told of; [`refit::SLOW`] pauses refits later.
const LONG: u64 = 80_000_000;

/// The title's picture being made, from 1: the host counts it on at each present.
pub static PICTURE: AtomicU64 = AtomicU64::new(1);

/// What one submission holds.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct Load {
    /// Structure views bound for its programs: one for most dispatches that trace rays.
    pub(super) ray_views: u32,
    /// Built in full and refitted, bottom and top levels, and the bytes of these.
    pub(super) built: [u64; 2],
    pub(super) refitted: [u64; 2],
}

/// A submission: the number of its first command buffer, its picture and its place in that.
#[derive(Clone, Copy, Debug)]
struct Begun {
    serial: u64,
    picture: u64,
    nth: u32,
    load: Load,
}

/// The newest submissions, the oldest first.
static BEGUN: Mutex<VecDeque<Begun>> = Mutex::new(VecDeque::new());

/// A submission with `load` begins, its command buffers numbered from `serial` on.
pub(super) fn begins(serial: u64, load: Load) {
    let picture = PICTURE.load(Relaxed);
    let mut begun = BEGUN.lock().unwrap_or_else(|e| e.into_inner());
    let nth = begun
        .back()
        .filter(|b| b.picture == picture)
        .map_or(1, |b| b.nth + 1);
    // shortcut: 1,024 submissions, some ten pictures; one the GPU ends later is told without them.
    if begun.len() == 1024 {
        begun.pop_front();
    }
    begun.push_back(Begun {
        serial,
        picture,
        nth,
        load,
    });
}

/// The submission command buffer `serial` is of.
fn whose(serial: u64) -> Option<Begun> {
    let begun = BEGUN.lock().unwrap_or_else(|e| e.into_inner());
    begun.iter().rev().find(|b| b.serial <= serial).copied()
}

/// Whether the submission of command buffer `serial` traces rays; true if it is not known any more.
pub(super) fn traces(serial: u64) -> bool {
    whose(serial).is_none_or(|b| b.load.ray_views > 0)
}

/// Command buffer `serial` had the GPU for `nanos`.
pub(super) fn ended(serial: u64, nanos: u64) {
    static SAID: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if nanos <= LONG {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.is_some_and(|at| at.elapsed().as_secs() < 1) {
        return;
    }
    *said = Some(std::time::Instant::now());
    let ms = nanos as f64 / 1e6;
    let Some(Begun {
        serial: first,
        picture,
        nth,
        load,
    }) = whose(serial)
    else {
        tracing::warn!(serial, ms, "metal: a command buffer took the GPU long");
        return;
    };
    // Of a submission in pieces the last has the first number.
    let (piece, ray_views) = (serial - first, load.ray_views);
    let ([built, built_bytes], [refitted, refitted_bytes]) = (load.built, load.refitted);
    tracing::warn!(
        serial,
        ms,
        picture,
        submission = nth,
        piece,
        ray_views,
        built,
        built_bytes,
        refitted,
        refitted_bytes,
        "metal: a command buffer took the GPU long"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No GPU. The numbers lie past those of any other test's command buffers.
    #[test]
    fn a_command_buffer_is_told_with_its_own_submission() {
        let far = 1 << 60;
        let load = |ray_views| Load {
            ray_views,
            ..Load::default()
        };
        PICTURE.fetch_add(1, Relaxed);
        begins(far, load(1));
        begins(far + 1, load(2));
        PICTURE.fetch_add(1, Relaxed);
        begins(far + 4, load(3));
        let told = |serial| whose(serial).map(|b| (b.load.ray_views, b.nth, serial - b.serial));
        assert_eq!(told(far), Some((1, 1, 0)));
        assert_eq!(told(far + 3), Some((2, 2, 2)), "a piece of the second");
        assert_eq!(told(far + 9), Some((3, 1, 5)), "the first of its picture");
        begins(far + 20, load(0));
        assert_eq!([far + 19, far + 20].map(traces), [true, false]);
        BEGUN.lock().unwrap().clear();
        assert_eq!(told(far), None);
        assert!(traces(far), "not known");
    }
}

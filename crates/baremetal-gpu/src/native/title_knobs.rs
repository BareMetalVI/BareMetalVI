//! An effect of the title's turned down with its own means, live in `BAREMETAL_AB_SCHEDULE`.
//!
//! `BAREMETAL_SUN_SHADOW_CHECKER=1`: the sun's shadow is worked out for one pixel of each pair. The title
//! sorts its 16x16 tiles between a program for every pixel and one that fills the second pixel of a pair
//! from the first where their depths differ by under 1%, and works both out elsewhere. It takes the second
//! program for tiles where little sun is left; one byte of its settings (`baremetal_loader::sun_shadow`)
//! makes it take it for all. Nothing of an earlier picture is used.

use super::ab::Switch;
use baremetal_metal::frame_time::{Metric, count};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

struct Sun {
    /// The pointer to the title's settings, null before it makes them and after it let them go.
    settings: &'static AtomicUsize,
    /// The byte's offset there.
    byte: usize,
    /// The title's own value and what the last look left, for the settings at this address.
    held: Mutex<Option<(usize, u8, u8)>>,
}

static SUN: OnceLock<Sun> = OnceLock::new();

/// Holds the byte `byte` past where `pointer` points to, from the next present on.
///
/// # Safety
/// The address of an aligned pointer of the title's, readable for as long as the process lives, to an object
/// with a writable byte there for as long as it is not null.
pub unsafe fn hold_sun((pointer, byte): (usize, usize)) {
    // SAFETY: the caller's promise.
    let settings = unsafe { AtomicUsize::from_ptr(pointer as *mut usize) };
    let _ = SUN.set(Sun {
        settings,
        byte,
        held: Mutex::new(None),
    });
}

/// Whether this run was started with the switch on and the settings were found.
pub(super) fn sun_held() -> bool {
    SUN.get().is_some()
}

/// What belongs in the byte that holds `found`, and what is held then.
fn look(held: Option<(usize, u8, u8)>, object: usize, found: u8, on: bool) -> (usize, u8, u8) {
    let own = match held {
        Some((at, own, left)) if at == object && left == found => own,
        _ => found,
    };
    (object, own, if on { 1 } else { own })
}

/// Once a present, after `ab::present` has set the phase.
// shortcut: the title lets its settings go as it ends, a moment before it clears the pointer; a present in
// that moment writes a byte it no longer owns. Stop at the title's exit if that ever shows.
pub(super) fn present() {
    let Some(sun) = SUN.get() else { return };
    let object = sun.settings.load(Relaxed);
    if object == 0 {
        return;
    }
    // SAFETY: `hold_sun`'s promise.
    let byte = unsafe { AtomicU8::from_ptr((object + sun.byte) as *mut u8) };
    let mut held = sun.held.lock().unwrap_or_else(PoisonError::into_inner);
    let now = look(
        *held,
        object,
        byte.load(Relaxed),
        Switch::SunShadowChecker.enabled(true),
    );
    if now.2 != byte.load(Relaxed) {
        byte.store(now.2, Relaxed);
    }
    *held = Some(now);
    count(Metric::SunShadowChecker, u64::from(now.2 != now.1));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_goes_back_to_the_titles_own() {
        let (a, b) = (0x1000, 0x2000);
        let held = look(None, a, 0, true);
        assert_eq!(held, (a, 0, 1));
        assert_eq!(look(Some(held), a, 1, true), (a, 0, 1));
        assert_eq!(
            look(Some(held), a, 1, false),
            (a, 0, 0),
            "a phase without it"
        );
        // Settings made anew hold the title's own, whatever it is.
        assert_eq!(look(Some(held), b, 1, false), (b, 1, 1));
        // The title stored a value of its own in between.
        assert_eq!(look(Some((a, 1, 0)), a, 1, true), (a, 1, 1));
    }
}

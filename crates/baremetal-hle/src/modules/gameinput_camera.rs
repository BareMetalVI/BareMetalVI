//! The mouse as the camera itself (the controls file's option `mouse_camera`, #1245): the mouse's travel waits here for
//! the title to ask for its look input, and the host adds it to the heading and pitch the title read from the
//! stick. While the title asks, the mouse is kept from the right stick. Ported from the Silvex engine
//! (GPL-3.0-or-later, see NOTICE.md), where it follows earlier GPL-3.0-or-later projects.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// The camera counts as live while the title asked for it this recently (microseconds).
const LIVE_US: u64 = 100_000;
/// A second look camera that asks within this time gets the same motion.
const BLEND_US: u64 = 1_500;

static HOOKED: AtomicBool = AtomicBool::new(false);
static ON: AtomicBool = AtomicBool::new(false);
static PAUSED: AtomicBool = AtomicBool::new(false);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static SPEED_BITS: AtomicU32 = AtomicU32::new(0x3f80_0000);
static LAST_ASKED_US: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Travel {
    /// The mouse's travel not yet handed out, in the host's counts.
    waiting: (f64, f64),
    /// The last hand-out: who asked, when, and what it got.
    last: (usize, u64, f32, f32),
}

static TRAVEL: Mutex<Travel> = Mutex::new(Travel {
    waiting: (0.0, 0.0),
    last: (0, 0, 0.0, 0.0),
});

fn travel() -> std::sync::MutexGuard<'static, Travel> {
    TRAVEL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The host stands where the title asks for its look input, and calls [`asked`] there.
pub fn hooked() {
    HOOKED.store(true, Ordering::Release);
}

/// The mouse moved by (`dx`, `dy`) counts.
pub(super) fn add_motion(dx: f64, dy: f64) {
    if HOOKED.load(Ordering::Relaxed)
        && ON.load(Ordering::Relaxed)
        && dx.is_finite()
        && dy.is_finite()
    {
        let mut travel = travel();
        travel.waiting.0 += dx;
        travel.waiting.1 += dy;
    }
}

/// Drops the travel not yet given to the camera (the mouse was let go).
pub(super) fn drop_motion() {
    travel().waiting = (0.0, 0.0);
}

/// What the bindings ask of the camera: `on` the file's option, `paused` while the mouse is on a wheel, a stick or
/// the map, the look's `speed`, and whether up and down are swapped.
pub(super) fn set_look(on: bool, paused: bool, speed: f32, invert_y: bool) {
    ON.store(on, Ordering::Relaxed);
    PAUSED.store(paused, Ordering::Relaxed);
    SPEED_BITS.store(speed.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(invert_y, Ordering::Relaxed);
}

/// The mouse turns the camera directly at `now`; otherwise it goes to the right stick.
pub(super) fn live(now: u64) -> bool {
    let last = LAST_ASKED_US.load(Ordering::Relaxed);
    HOOKED.load(Ordering::Relaxed)
        && ON.load(Ordering::Relaxed)
        && !PAUSED.load(Ordering::Relaxed)
        && last != 0
        && now.saturating_sub(last) < LIVE_US
}

/// What a camera is turned by: the mouse's travel in counts, right and down positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    pub dx: f32,
    pub dy: f32,
    /// The look's speed, over the title's own.
    pub speed: f32,
    pub invert_y: bool,
}

/// The title asks for its look input for the camera `block`: the travel since the last hand-out, if any.
pub fn asked(block: usize) -> Option<Turn> {
    asked_at(block, super::now().max(1))
}

/// As [`asked`], at `now`. The same travel goes to a second camera that asks within [`BLEND_US`] (the title blends
/// two). Travel gathered while no camera asked (menus, the map) is dropped, so the view does not jump.
fn asked_at(block: usize, now: u64) -> Option<Turn> {
    if !ON.load(Ordering::Relaxed) {
        return None;
    }
    let last = LAST_ASKED_US.swap(now, Ordering::Relaxed);
    let mut travel = travel();
    if PAUSED.load(Ordering::Relaxed) {
        travel.waiting = (0.0, 0.0);
        return None;
    }
    let (last_block, last_us, last_dx, last_dy) = travel.last;
    let (dx, dy) =
        if block != last_block && last_block != 0 && now.saturating_sub(last_us) < BLEND_US {
            (last_dx, last_dy)
        } else {
            let (dx, dy) = std::mem::take(&mut travel.waiting);
            let (dx, dy) = if last == 0 || now.saturating_sub(last) >= LIVE_US {
                (0.0, 0.0)
            } else {
                (dx as f32, dy as f32)
            };
            travel.last = (block, now, dx, dy);
            (dx, dy)
        };
    (dx != 0.0 || dy != 0.0).then(|| Turn {
        dx,
        dy,
        speed: f32::from_bits(SPEED_BITS.load(Ordering::Relaxed)),
        invert_y: INVERT_Y.load(Ordering::Relaxed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test, as the state is the process's.
    #[test]
    fn travel_waits_for_the_title_and_goes_to_each_camera_that_asks_together() {
        add_motion(5.0, 5.0);
        assert_eq!(
            asked_at(0x1000, 10),
            None,
            "off: nothing gathered, nothing handed out"
        );
        hooked();
        set_look(true, false, 2.0, true);
        assert!(!live(20), "the title has not asked yet");
        add_motion(3.0, -1.0);
        assert_eq!(
            asked_at(0x1000, 1_000),
            None,
            "gathered while no camera asked: dropped"
        );
        assert!(live(1_500));
        add_motion(3.5, -1.0);
        add_motion(0.5, 0.0);
        let turn = Turn {
            dx: 4.0,
            dy: -1.0,
            speed: 2.0,
            invert_y: true,
        };
        assert_eq!(asked_at(0x1000, 9_000), Some(turn));
        assert_eq!(
            asked_at(0x2000, 9_400),
            Some(turn),
            "the second camera of a blend"
        );
        assert_eq!(asked_at(0x1000, 17_000), None, "nothing since");
        // On a wheel or the map the travel is not the camera's.
        set_look(true, true, 1.0, false);
        add_motion(9.0, 9.0);
        assert!(!live(17_500));
        assert_eq!(asked_at(0x1000, 25_000), None);
        set_look(true, false, 1.0, false);
        assert_eq!(asked_at(0x1000, 33_000), None);
        // After a menu (no camera for a while) the first frame turns nothing.
        add_motion(7.0, 0.0);
        assert!(!live(500_000));
        assert_eq!(asked_at(0x1000, 500_000), None);
        set_look(false, false, 1.0, false);
    }
}

//! Numbers of the title's held at a scale of what the title itself puts there
//! (`BAREMETAL_DRAW_DISTANCE`, `BAREMETAL_CROWD_DENSITY`, `BAREMETAL_TRAFFIC_DENSITY`). The loader finds
//! them (`baremetal_loader::world_detail`), the app hands them over before the title starts, and each
//! present looks at them once. With none handed over, nothing of the title's is read or written.
//!
//! What a look finds is the title's own value unless the last look left it there. A 0 is the title
//! turning something off, and stays.
// Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), `DetailHold` in
// crates/winmac-hle/src/population.rs, which looks from a thread, 60 times a second.

use super::ab::Switch;
use baremetal_core::switches;
use baremetal_metal::frame_time::{self, Metric};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

struct Hold {
    name: &'static str,
    /// Its place in `BAREMETAL_AB_SCHEDULE`.
    switch: Option<Switch>,
    number: &'static AtomicU32,
    scale: f32,
    /// The title's own value.
    own: f32,
    /// What the last look left in `number`.
    left: Option<u32>,
}

static HOLDS: OnceLock<Mutex<Vec<Hold>>> = OnceLock::new();

fn holds() -> Option<MutexGuard<'static, Vec<Hold>>> {
    HOLDS
        .get()
        .map(|h| h.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Holds each number from the next present on: the switch that asks for it, its address, its scale.
///
/// # Safety
/// Each address is an aligned `f32` of the title's, readable and writable for as long as the process lives.
pub unsafe fn hold(asked: &[(switches::Switch, usize, f32)]) {
    if asked.is_empty() {
        return;
    }
    let holds = asked.iter().map(|&(switch, at, scale)| Hold {
        name: switch.name,
        switch: Switch::named(switch.name),
        // SAFETY: the caller's promise.
        number: unsafe { AtomicU32::from_ptr(at as *mut u32) },
        scale,
        own: 0.0,
        left: None,
    });
    let _ = HOLDS.set(Mutex::new(holds.collect()));
}

/// Whether this run was started with a number held by the switch called `name`.
pub(super) fn holds_for(name: &str) -> bool {
    holds().is_some_and(|holds| holds.iter().any(|h| h.name == name))
}

impl Hold {
    /// What belongs where `found` is now, at `scale` of the title's own value.
    fn look(&mut self, found: u32, scale: f32) -> u32 {
        if self.left != Some(found) {
            self.own = f32::from_bits(found);
        }
        let on = self.own.is_finite() && self.own > 0.0;
        let want = if on {
            (self.own * scale).to_bits()
        } else {
            found
        };
        self.left = Some(want);
        want
    }
}

/// Once a present, after `ab::present` has set the phase.
pub(super) fn present() {
    let Some(mut holds) = holds() else { return };
    let mut held = 0;
    for h in holds.iter_mut() {
        let on = h.switch.is_none_or(|s| s.enabled(true));
        let found = h.number.load(Relaxed);
        let want = h.look(found, if on { h.scale } else { 1.0 });
        // Lost to a store of the title's just now: the next look finds that one.
        if want != found
            && h.number
                .compare_exchange(found, want, Relaxed, Relaxed)
                .is_ok()
        {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Relaxed) < 32 {
                tracing::info!(
                    switch = h.name,
                    title = h.own,
                    held = f32::from_bits(want),
                    "title scale"
                );
            }
        }
        held += u64::from(want != h.own.to_bits());
    }
    frame_time::count(Metric::TitleScalesHeld, held);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hold_follows_the_titles_own_value() {
        static NUMBER: AtomicU32 = AtomicU32::new(0);
        let mut h = Hold {
            name: "",
            switch: None,
            number: &NUMBER,
            scale: 0.5,
            own: 0.0,
            left: None,
        };
        let mut look = |found: f32, scale| f32::from_bits(h.look(found.to_bits(), scale));
        // Nothing of the title's yet, then its 1: half of it, and left there.
        assert_eq!(look(0.0, 0.5), 0.0);
        assert_eq!(look(1.0, 0.5), 0.5);
        assert_eq!(look(0.5, 0.5), 0.5);
        // The title stores again, the same or another value.
        assert_eq!(look(1.0, 0.5), 0.5);
        assert_eq!(look(2.0, 0.5), 1.0);
        // A phase at the title's own value, and back.
        assert_eq!(look(1.0, 1.0), 2.0);
        assert_eq!(look(2.0, 1.0), 2.0);
        assert_eq!(look(2.0, 0.5), 1.0);
        // The title turns it off, and on again.
        assert_eq!(look(0.0, 0.5), 0.0);
        assert_eq!(look(0.0, 0.5), 0.0);
        assert_eq!(look(1.0, 0.5), 0.5);
        // A scale of 0 keeps the title's own value to go back to.
        assert_eq!(look(1.0, 0.0), 0.0);
        assert_eq!(look(0.0, 0.0), 0.0);
        assert_eq!(look(0.0, 1.0), 1.0);
        // At 1 every value stays as it is, to the bit.
        for bits in [
            0,
            0x8000_0000,
            1,
            0x3f33_3333,
            0x3f80_0000,
            0x7f80_0000,
            0x7fc0_0001,
            0xbf80_0000,
        ] {
            assert_eq!(h.look(bits, 1.0), bits, "{bits:#x}");
        }
    }

    /// Any switch will do as the name; `ab`'s tests rely on this one not being `DRAW_DISTANCE`.
    #[test]
    fn a_present_writes_the_scaled_value() {
        static NUMBER: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
        // SAFETY: a static.
        unsafe { hold(&[(switches::RENDER_SCALE, NUMBER.as_ptr() as usize, 0.7)]) };
        present();
        assert_eq!(f32::from_bits(NUMBER.load(Relaxed)), 0.7);
        assert!(holds_for("BAREMETAL_RENDER_SCALE") && !holds_for("BAREMETAL_DRAW_DISTANCE"));
    }
}

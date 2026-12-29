//! `BAREMETAL_LIGHT_SAMPLES`: more sample points a pixel in passes without targets (#1236).
//!
//! The title draws its light volumes into a grid of screen tiles with conservative
//! rasterization: a tile a volume touches anywhere takes the light. Metal has none, and four
//! sample positions a pixel stand in for it ([`super::targetless_samples`]). A volume that lies
//! between them is missed: on an M4 (macOS 27.2) a triangle 0.2 of a tile wide at a tile's centre
//! ran no pixel program. The grid is 27 by 15, so that is a lamp about 6 pixels wide on screen.
//!
//! With the switch such a pass is encoded several times, each time with four sample positions of
//! its own (`MTLRenderPassDescriptor.setSamplePositions`), which together are an even lattice of
//! 16, 64 or 256 points a pixel. The pixel programs of these passes set bits and widen bounds, so
//! running one again changes nothing (as it runs once a covered sample already).
// shortcut: still no conservative rasterization. A volume narrower than the lattice's step (a
// quarter, an eighth or a sixteenth of a tile) can lie between its points; expanding the
// primitives in the vertex program is the whole answer. Every pass runs the vertex programs
// again.

use objc2_metal::{MTLRenderPassDescriptor, MTLSamplePosition};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// One encoding of a pass: the lattice's points a side, and which four of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Phase {
    side: u8,
    pass: u8,
}

thread_local! {
    /// The phase of the pass this thread is encoding.
    static PHASE: Cell<Option<Phase>> = const { Cell::new(None) };
}

/// The lattice's side a test or a schedule asks for, plus one; 0: the switch decides.
static CHOSEN: AtomicU8 = AtomicU8::new(0);

/// The lattice's side for `BAREMETAL_LIGHT_SAMPLES` set to `value`: 4, 8 or 16 for 16, 64 or 256
/// points a pixel, else 0 (Metal's own four positions, one pass).
pub(super) fn side_for(value: &str) -> u8 {
    match value.trim() {
        "16" => 4,
        "64" => 8,
        "256" => 16,
        _ => 0,
    }
}

fn side() -> u8 {
    static SET: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match CHOSEN.load(Relaxed) {
        0 => *SET.get_or_init(|| side_for(&baremetal_core::switches::LIGHT_SAMPLES.value())),
        chosen => chosen - 1,
    }
}

/// Sets the sample points a pixel (16, 64, 256; anything else: Metal's four) whatever the
/// switch says; `None` gives it back to the switch.
pub fn set_light_samples(points: Option<u32>) {
    CHOSEN.store(points.map_or(0, |p| side_for(&p.to_string()) + 1), Relaxed);
}

/// The encodings of a pass: one, as Metal has it, or for a pass without targets with the switch
/// on those of the lattice.
pub(super) fn phases(targetless: bool) -> impl Iterator<Item = Option<Phase>> {
    let side = if targetless { side() } else { 0 };
    let passes = (u16::from(side) * u16::from(side) / 4).max(1) as u8;
    (0..passes).map(move |pass| (side != 0).then_some(Phase { side, pass }))
}

/// Until dropped, this thread encodes `phase`.
pub(super) struct Entered(Option<Phase>);

pub(super) fn enter(phase: Option<Phase>) -> Entered {
    Entered(PHASE.replace(phase))
}

impl Drop for Entered {
    fn drop(&mut self) {
        PHASE.set(self.0);
    }
}

/// The phase this thread encodes, for a pass that goes to another thread.
pub(super) fn current() -> Option<Phase> {
    PHASE.get()
}

/// The four positions of `phase`, in sixteenths of a pixel as Metal takes them: point `n` of the
/// lattice is in column `n % side` and row `n / side`, at the middle of its cell (side 16: its
/// corner, the positions being sixteenths).
fn positions(phase: Phase) -> [MTLSamplePosition; 4] {
    let side = usize::from(phase.side);
    let (step, first) = (16 / side, 16 / side / 2);
    std::array::from_fn(|k| {
        let n = usize::from(phase.pass) * 4 + k;
        let at = |cell: usize| (cell * step + first) as f32 / 16.0;
        MTLSamplePosition {
            x: at(n % side),
            y: at(n / side),
        }
    })
}

/// Gives a pass without targets the sample positions of the phase this thread encodes.
pub(super) fn apply(desc: &MTLRenderPassDescriptor) {
    if let Some(phase) = current() {
        let at = positions(phase);
        // SAFETY: four positions, the pass's sample count; Metal copies them.
        unsafe { desc.setSamplePositions_count(at.as_ptr(), at.len()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_the_points_a_pixel() {
        assert_eq!(["16", " 64 ", "256"].map(side_for), [4, 8, 16]);
        assert_eq!(["", "4", "0", "1", "32", "on"].map(side_for), [0; 6]);
    }

    #[test]
    fn the_passes_of_a_lattice_hold_each_point_once() {
        for side in [4u8, 8, 16] {
            let passes = u16::from(side) * u16::from(side) / 4;
            let mut seen = std::collections::BTreeSet::new();
            for pass in 0..passes as u8 {
                for p in positions(Phase { side, pass }) {
                    let (x, y) = (p.x * 16.0, p.y * 16.0);
                    assert!(
                        x.fract() == 0.0 && y.fract() == 0.0 && x < 16.0 && y < 16.0,
                        "{side}: {x} {y}"
                    );
                    assert!(seen.insert((x as u8, y as u8)), "{side}: {x} {y} twice");
                }
            }
            assert_eq!(seen.len(), usize::from(side) * usize::from(side));
            // Evenly: every column and row of the lattice, a step apart.
            let columns: std::collections::BTreeSet<_> = seen.iter().map(|p| p.0).collect();
            let step = 16 / side;
            assert!(
                columns
                    .iter()
                    .zip(columns.iter().skip(1))
                    .all(|(a, b)| b - a == step)
            );
        }
    }

    #[test]
    fn a_pass_with_targets_and_a_switch_left_alone_are_encoded_once() {
        set_light_samples(Some(64));
        assert_eq!(phases(true).count(), 16);
        assert_eq!(phases(false).collect::<Vec<_>>(), [None]);
        set_light_samples(Some(4));
        assert_eq!(phases(true).collect::<Vec<_>>(), [None]);
        set_light_samples(None);
    }

    #[test]
    fn a_phase_lasts_until_its_guard_goes() {
        let phase = Some(Phase { side: 4, pass: 2 });
        {
            let _outer = enter(phase);
            assert_eq!(current(), phase);
            drop(enter(None));
            assert_eq!(current(), phase);
        }
        assert_eq!(current(), None);
    }
}

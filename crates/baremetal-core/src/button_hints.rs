//! Which pictures the title's button prompts show now (`BAREMETAL_BUTTON_HINTS`).
//!
//! The choice is the switch's at the start and the View menu's afterwards. With `Auto` the
//! pictures follow the device last used, which the input code notes here as it reads it.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// What the player asked the prompts to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Hints {
    /// The pictures of the device last used.
    Auto = 0,
    /// Keys and mouse buttons.
    Keyboard = 1,
    /// A PlayStation pad's symbols.
    PlayStation = 2,
    /// Nintendo labels.
    Nintendo = 3,
    /// The title's own console pictures.
    Xbox = 4,
}

impl Hints {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Keyboard,
        Self::PlayStation,
        Self::Nintendo,
        Self::Xbox,
    ];

    /// The switch's value: `auto`, `keyboard`, `playstation`, `nintendo` or `xbox`; `None` for any other text.
    #[must_use]
    pub fn named(value: &str) -> Option<Self> {
        Some(match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "keyboard" => Self::Keyboard,
            "playstation" => Self::PlayStation,
            "nintendo" => Self::Nintendo,
            "xbox" => Self::Xbox,
            _ => return None,
        })
    }

    fn of(number: u8) -> Self {
        Self::ALL
            .into_iter()
            .find(|&hints| hints as u8 == number)
            .unwrap_or(Self::Xbox)
    }
}

/// The pictures to show for a choice and the device last used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    Keys,
    PlayStation,
    Nintendo,
    Xbox,
}

/// A device the player gave input with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Device {
    Keys = 0,
    Pad = 1,
}

static CHOSEN: AtomicU8 = AtomicU8::new(Hints::Xbox as u8);
static LAST: AtomicU8 = AtomicU8::new(Device::Keys as u8);
static PLAYSTATION_PAD: AtomicU8 = AtomicU8::new(0);

/// Sets the choice: at the start from the switch, later from the menu.
pub fn choose(hints: Hints) {
    CHOSEN.store(hints as u8, Relaxed);
}

#[must_use]
pub fn chosen() -> Hints {
    Hints::of(CHOSEN.load(Relaxed))
}

/// The player has just used `device`.
pub fn used(device: Device) {
    LAST.store(device as u8, Relaxed);
}

/// Whether the connected pad is a PlayStation one (it has a touchpad).
pub fn playstation_pad(is: bool) {
    PLAYSTATION_PAD.store(u8::from(is), Relaxed);
}

/// What the prompts show now.
#[must_use]
pub fn look() -> Look {
    look_for(
        chosen(),
        LAST.load(Relaxed) == Device::Pad as u8,
        PLAYSTATION_PAD.load(Relaxed) != 0,
    )
}

fn look_for(hints: Hints, pad_last: bool, playstation_pad: bool) -> Look {
    match hints {
        Hints::Keyboard => Look::Keys,
        Hints::PlayStation => Look::PlayStation,
        Hints::Nintendo => Look::Nintendo,
        Hints::Xbox => Look::Xbox,
        Hints::Auto if !pad_last => Look::Keys,
        Hints::Auto if playstation_pad => Look::PlayStation,
        Hints::Auto => Look::Xbox,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_choice_ignores_the_device_and_auto_follows_it() {
        for hints in [
            Hints::Keyboard,
            Hints::PlayStation,
            Hints::Nintendo,
            Hints::Xbox,
        ] {
            let looks = [look_for(hints, false, false), look_for(hints, true, true)];
            assert_eq!(looks[0], looks[1], "{hints:?}");
        }
        assert_eq!(look_for(Hints::Auto, false, true), Look::Keys);
        assert_eq!(look_for(Hints::Auto, true, true), Look::PlayStation);
        assert_eq!(look_for(Hints::Auto, true, false), Look::Xbox);
    }

    #[test]
    fn the_switch_names_every_choice_and_nothing_else() {
        for hints in Hints::ALL {
            assert_eq!(Hints::of(hints as u8), hints);
        }
        assert_eq!(Hints::named(" PlayStation "), Some(Hints::PlayStation));
        assert_eq!(Hints::named("auto"), Some(Hints::Auto));
        assert_eq!(Hints::named("1"), None);
        assert_eq!(Hints::named(""), None);
    }
}

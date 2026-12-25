//! How much of its world the title draws and fills (`BAREMETAL_DRAW_DISTANCE`,
//! `BAREMETAL_CROWD_DENSITY`, `BAREMETAL_TRAFFIC_DENSITY`), as a part of its own: numbers the title
//! keeps in its data, which `baremetal_gpu::native::title_scales` holds at a scale while it runs. No
//! code is changed, so it works with every lift.
//!
//! Each number is found from code that uses it (image offsets, title 1.0.2.1), compared byte for byte
//! first. A setting with any place that differs is left alone whole, said so.
//!
//! - The draw distance is the title's scale for the distance its world's detail is drawn to. Its
//!   settings set it (+0x22434a0) and nothing writes it back to them. In some states (+0x45f460) the
//!   title takes at least 1 for it, so a smaller one does nothing there.
//! - The crowd is a factor for people around the player, one for people at set places, both from the
//!   title's settings (+0x3b68b60), and the share of them that is active (+0x40580). A mission that sets
//!   its own share keeps it.
//! - Traffic is the last factor and the cap of the number on the road (+0x513f300), and the last factor
//!   of the number parked (+0x4f566a0). Scripts set the cap, to 0 for none.
// Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later): crates/winmac-hle/src/population.rs and
// crates/winmac-game/src/hooks.rs.

use crate::resolution::{Patched, Site, matches};
use baremetal_core::switches::{self, Switch};

/// A switch and the numbers it scales, each named by an instruction that ends in its RIP-relative
/// displacement.
struct Setting {
    switch: Switch,
    what: &'static str,
    least: f32,
    sites: &'static [Site],
}

/// The largest scale of any setting.
const MOST: f32 = 1.5;

/// The number for the share of people active. Never scaled above 1, so the title's pool of people is
/// not overrun.
const ACTIVE_SHARE: usize = 0x6d31b58;

static SETTINGS: [Setting; 3] = [
    Setting {
        switch: switches::DRAW_DISTANCE,
        what: "draw distance",
        least: 0.2,
        sites: &[Site {
            at: 0x1df504d,
            what: "the draw distance",
            bytes: &[0xc5, 0xf8, 0x11, 0x05, 0xab, 0x91, 0x36, 0x08],
        }],
    },
    Setting {
        switch: switches::CROWD_DENSITY,
        what: "crowd",
        least: 0.0,
        sites: &[
            Site {
                at: 0x4ed4f08,
                what: "people around the player",
                bytes: &[0xc5, 0xfa, 0x59, 0x05, 0x60, 0x09, 0xf0, 0x01],
            },
            Site {
                at: 0xe9f48,
                what: "people at set places",
                bytes: &[0xc5, 0xfa, 0x59, 0x05, 0x28, 0xb9, 0xce, 0x06],
            },
            Site {
                at: 0x405c3,
                what: "the share of people active",
                bytes: &[0xc5, 0xfa, 0x10, 0x05, 0x8d, 0x15, 0xcf, 0x06],
            },
        ],
    },
    Setting {
        switch: switches::TRAFFIC_DENSITY,
        what: "traffic",
        least: 0.0,
        sites: &[
            Site {
                at: 0x513f340,
                what: "vehicles on the road",
                bytes: &[0xc5, 0xfa, 0x59, 0x05, 0xf8, 0x89, 0x36, 0x05],
            },
            Site {
                at: 0x513f348,
                what: "the cap of vehicles on the road",
                bytes: &[0xc5, 0xfa, 0x5d, 0x05, 0xcc, 0x89, 0x36, 0x05],
            },
            Site {
                at: 0x4f566c0,
                what: "parked vehicles",
                bytes: &[0xc5, 0xfa, 0x59, 0x05, 0x74, 0x16, 0x55, 0x05],
            },
        ],
    },
];

/// The numbers the switches ask to hold in the title's image of `size` bytes at `base`: the switch, the
/// address and the scale. Prints what is held and what is refused.
///
/// # Safety
/// The image is mapped.
pub unsafe fn asked(base: usize, size: usize) -> Vec<(Switch, usize, f32)> {
    let mut held = Vec::new();
    for s in &SETTINGS {
        // SAFETY: the caller's mapped image.
        match unsafe { find(s, &s.switch.value(), base, size) } {
            Ok(found) => {
                if let Some((_, scale)) = found.first() {
                    println!(
                        "{:<14} {scale} of the title's own, places held: {}",
                        s.what,
                        found.len()
                    );
                }
                held.extend(found.into_iter().map(|(at, scale)| (s.switch, at, scale)));
            }
            Err(why) => eprintln!(
                "baremetal: {}: {why}; left at the title's own",
                s.switch.name
            ),
        }
    }
    held
}

/// The addresses of the setting's numbers, each with the scale `spec` asks for (none at 1), or why not.
///
/// # Safety
/// The image is mapped.
unsafe fn find(
    s: &Setting,
    spec: &str,
    base: usize,
    size: usize,
) -> Result<Vec<(usize, f32)>, String> {
    let scale = parse_scale(spec, s.least)
        .ok_or_else(|| format!("{spec:?}: expected {} to {MOST}, or a percentage", s.least))?;
    let sites = if scale == 1.0 { &[] } else { s.sites };
    let numbers = sites.iter().map(|site| {
        // SAFETY: the caller's mapped image; `matches` checks the bounds.
        match unsafe { matches(base, size, site) } {
            Patched::Done => Ok(match number(site) {
                ACTIVE_SHARE => (base + ACTIVE_SHARE, scale.min(1.0)),
                number => (base + number, scale),
            }),
            _ => Err(format!(
                "the code for {} at title+{:#x} is not the one expected (another build?)",
                site.what, site.at
            )),
        }
    });
    numbers.collect()
}

/// The image offset of the number `site` uses.
pub(crate) fn number(site: &Site) -> usize {
    let displacement = site.bytes.last_chunk().expect("a displacement");
    let next = site.at + site.bytes.len();
    next.wrapping_add_signed(i32::from_le_bytes(*displacement) as isize)
}

/// A part of 1 (`0.7`) or a percentage (`70%`), from `least` to [`MOST`].
fn parse_scale(spec: &str, least: f32) -> Option<f32> {
    let spec = spec.trim();
    let scale = match spec.strip_suffix('%') {
        Some(percent) => percent.trim().parse::<f32>().ok()? / 100.0,
        None => spec.parse().ok()?,
    };
    (least..=MOST).contains(&scale).then_some(scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_is_a_part_or_a_percentage_in_range() {
        for (spec, scale) in [
            ("0.7", 0.7),
            (" 70% ", 0.7),
            ("1", 1.0),
            ("0.2", 0.2),
            ("150%", 1.5),
        ] {
            assert_eq!(parse_scale(spec, 0.2), Some(scale), "{spec}");
        }
        for spec in [
            "", "0", "0.1", "19%", "1.6", "-0.5", "half", "%", "NaN", "inf",
        ] {
            assert_eq!(parse_scale(spec, 0.2), None, "{spec}");
        }
        assert_eq!(parse_scale("0", 0.0), Some(0.0));
    }

    /// The numbers of each setting in an image that holds only the code compared, by image offset.
    #[test]
    fn the_numbers_are_found_from_the_code() {
        let expected: [&[usize]; 3] = [
            &[0xa15e200],
            &[0x6dd5870, 0x6dd5878, ACTIVE_SHARE],
            &[0xa4a7d40, 0xa4a7d1c, 0xa4a7d3c],
        ];
        // Zeroed, so only the pages written to take memory.
        let mut image = vec![0u8; 0xb00_0000];
        let find = |image: &[u8], s: &Setting, spec: &str| {
            let base = image.as_ptr() as usize;
            // SAFETY: a byte array of that length.
            let mut found = unsafe { find(s, spec, base, image.len()) }?;
            found.iter_mut().for_each(|(at, _)| *at -= base);
            Ok::<_, String>(found)
        };
        for (s, expected) in SETTINGS.iter().zip(expected) {
            assert!(
                find(&image, s, "0.5")
                    .unwrap_err()
                    .contains("another build"),
                "{}",
                s.what
            );
            for site in s.sites {
                image[site.at..][..site.bytes.len()].copy_from_slice(site.bytes);
            }
            let held = |scale: f32, share: f32| {
                let at = |&n: &usize| (n, if n == ACTIVE_SHARE { share } else { scale });
                Ok(expected.iter().map(at).collect())
            };
            assert_eq!(find(&image, s, "0.5"), held(0.5, 0.5), "{}", s.what);
            assert_eq!(find(&image, s, "1.5"), held(1.5, 1.0), "{}", s.what);
            assert_eq!(find(&image, s, s.switch.default), Ok(vec![]), "{}", s.what);
            assert!(
                find(&image, s, "2").unwrap_err().contains("expected"),
                "{}",
                s.what
            );
            // One place that differs, and the setting is left alone whole.
            image[s.sites[s.sites.len() - 1].at] ^= 1;
            assert!(find(&image, s, "0.5").is_err(), "{}", s.what);
        }
    }
}

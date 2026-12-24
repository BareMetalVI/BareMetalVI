//! How much of its world the title draws (`BAREMETAL_DRAW_DISTANCE`), as a part of its own: numbers
//! the title keeps in its data, which `baremetal_gpu::native::title_scales` holds at a scale while it
//! runs. No code is changed, so it works with every lift.
//!
//! Each number is found from code that uses it (image offsets, title 1.0.2.1), compared byte for byte
//! first. A setting with any place that differs is left alone whole, said so.
//!
//! The draw distance is the title's scale for the distance its world's detail is drawn to. Its settings
//! set it (+0x22434a0) and nothing writes it back to them. In some states (+0x45f460) the title takes at
//! least 1 for it, so a smaller one does nothing there.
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

static SETTINGS: [Setting; 1] = [Setting {
    switch: switches::DRAW_DISTANCE,
    what: "draw distance",
    least: 0.2,
    sites: &[Site {
        at: 0x1df504d,
        what: "the draw distance",
        bytes: &[0xc5, 0xf8, 0x11, 0x05, 0xab, 0x91, 0x36, 0x08],
    }],
}];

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
            Ok((_, found)) if found.is_empty() => {}
            Ok((scale, found)) => {
                println!(
                    "{:<14} {scale} of the title's own, places held: {}",
                    s.what,
                    found.len()
                );
                held.extend(found.into_iter().map(|at| (s.switch, at, scale)));
            }
            Err(why) => eprintln!(
                "baremetal: {}: {why}; left at the title's own",
                s.switch.name
            ),
        }
    }
    held
}

/// The scale `spec` asks for and the addresses of the setting's numbers (none at 1), or why not.
///
/// # Safety
/// The image is mapped.
unsafe fn find(
    s: &Setting,
    spec: &str,
    base: usize,
    size: usize,
) -> Result<(f32, Vec<usize>), String> {
    let scale = parse_scale(spec, s.least)
        .ok_or_else(|| format!("{spec:?}: expected {} to {MOST}, or a percentage", s.least))?;
    let sites = if scale == 1.0 { &[] } else { s.sites };
    let numbers = sites.iter().map(|site| {
        // SAFETY: the caller's mapped image; `matches` checks the bounds.
        match unsafe { matches(base, size, site) } {
            Patched::Done => Ok(base + number(site)),
            _ => Err(format!(
                "the code for {} at title+{:#x} is not the one expected (another build?)",
                site.what, site.at
            )),
        }
    });
    Ok((scale, numbers.collect::<Result<_, _>>()?))
}

/// The image offset of the number `site` uses.
fn number(site: &Site) -> usize {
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
    }

    /// The numbers of each setting in an image that holds only the code compared, by image offset.
    #[test]
    fn the_numbers_are_found_from_the_code() {
        let expected: [&[usize]; 1] = [&[0xa15e200]];
        // Zeroed, so only the pages written to take memory.
        let mut image = vec![0u8; 0xb00_0000];
        let find = |image: &[u8], s: &Setting, spec: &str| {
            let base = image.as_ptr() as usize;
            // SAFETY: a byte array of that length.
            let (scale, found) = unsafe { find(s, spec, base, image.len()) }?;
            Ok::<_, String>((scale, found.iter().map(|at| at - base).collect::<Vec<_>>()))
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
            assert_eq!(
                find(&image, s, "0.5"),
                Ok((0.5, expected.to_vec())),
                "{}",
                s.what
            );
            assert_eq!(
                find(&image, s, s.switch.default),
                Ok((1.0, vec![])),
                "{}",
                s.what
            );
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

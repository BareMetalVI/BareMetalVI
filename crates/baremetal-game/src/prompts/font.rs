//! Glyph outlines from the Mac's fonts, for the key caps' labels. It reads outlines through
//! Core Text and draws nothing.
//!
//! Stands where the Windows GDI reader of the projects this was ported from stood (see
//! NOTICE.md): the same `Fonts` and `Glyph`, another source of outlines.

use std::ffi::c_void;

use baremetal_formats::gfx::{Contour, Edge};

use super::{EmPoint, Glyph};

/// The faces asked for, by PostScript name, in order: a heavy face for letters and arrows, like
/// the letters of the title's own button pictures, then faces that have the signs of Enter and
/// Backspace. All ship with macOS.
const FACES: [&str; 5] = [
    "HelveticaNeue-Bold",
    "Arial-BoldMT",
    "AppleSymbols",
    "ArialUnicodeMS",
    "Menlo-Bold",
];
/// The size outlines are taken at.
const EM_POINTS: f64 = 1024.0;
/// The glyph Core Text gives a character the font lacks.
const MISSING_GLYPH: u16 = 0;
const UTF8: u32 = 0x0800_0100;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CgPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
struct PathElement {
    kind: i32,
    points: *const CgPoint,
}

#[link(name = "CoreText", kind = "framework")]
unsafe extern "C" {
    fn CTFontCreateWithName(name: *const c_void, size: f64, matrix: *const c_void)
    -> *const c_void;
    fn CTFontCopyPostScriptName(font: *const c_void) -> *const c_void;
    fn CTFontGetGlyphsForCharacters(
        font: *const c_void,
        characters: *const u16,
        glyphs: *mut u16,
        count: isize,
    ) -> bool;
    fn CTFontCreatePathForGlyph(
        font: *const c_void,
        glyph: u16,
        matrix: *const c_void,
    ) -> *const c_void;
    fn CTFontGetAdvancesForGlyphs(
        font: *const c_void,
        orientation: u32,
        glyphs: *const u16,
        advances: *mut CgPoint,
        count: isize,
    ) -> f64;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPathApply(
        path: *const c_void,
        info: *mut c_void,
        each: unsafe extern "C" fn(*mut c_void, *const PathElement),
    );
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithBytes(
        allocator: *const c_void,
        bytes: *const u8,
        len: isize,
        encoding: u32,
        external: u8,
    ) -> *const c_void;
    fn CFEqual(a: *const c_void, b: *const c_void) -> u8;
    fn CFRelease(object: *const c_void);
}

/// An object of Core Foundation that is released when dropped.
struct Owned(*const c_void);

impl Owned {
    fn new(object: *const c_void) -> Option<Self> {
        (!object.is_null()).then_some(Self(object))
    }

    fn text(text: &str) -> Option<Self> {
        // SAFETY: the bytes and their length; the string copies them.
        Self::new(unsafe {
            CFStringCreateWithBytes(
                std::ptr::null(),
                text.as_ptr(),
                text.len() as isize,
                UTF8,
                0,
            )
        })
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: ours, and not used after this.
        unsafe { CFRelease(self.0) }
    }
}

/// The faces labels are drawn with, those the Mac has, in the order asked for.
pub(super) struct Fonts(Vec<Owned>);

// SAFETY: a Core Text font is immutable and may be used from any thread.
unsafe impl Send for Fonts {}
// SAFETY: as above.
unsafe impl Sync for Fonts {}

impl Fonts {
    pub(super) fn open() -> Self {
        Self(FACES.iter().filter_map(|face| open(face)).collect())
    }

    /// The character's outline from the first face that has it.
    pub(super) fn glyph(&self, character: char) -> Option<Glyph> {
        self.0.iter().find_map(|font| glyph(font, character))
    }
}

/// The face of that name; `None` when the Mac lacks it and Core Text gave another in its place.
fn open(face: &str) -> Option<Owned> {
    let name = Owned::text(face)?;
    // SAFETY: a string of ours; no matrix.
    let font = Owned::new(unsafe { CTFontCreateWithName(name.0, EM_POINTS, std::ptr::null()) })?;
    // SAFETY: the font just made.
    let got = Owned::new(unsafe { CTFontCopyPostScriptName(font.0) })?;
    // SAFETY: two strings of ours.
    (unsafe { CFEqual(got.0, name.0) } != 0).then_some(font)
}

/// The character's outline; `None` when the font has no glyph for it.
fn glyph(font: &Owned, character: char) -> Option<Glyph> {
    let mut units = [0u16; 2];
    let [unit] = *character.encode_utf16(&mut units) else {
        return None;
    };
    let mut index = MISSING_GLYPH;
    // SAFETY: one UTF-16 unit in and one glyph out.
    let found = unsafe { CTFontGetGlyphsForCharacters(font.0, &raw const unit, &raw mut index, 1) };
    if !found || index == MISSING_GLYPH {
        return None;
    }
    // SAFETY: a glyph of this font; no matrix. A glyph without an outline (a space) has no path.
    let path = Owned::new(unsafe { CTFontCreatePathForGlyph(font.0, index, std::ptr::null()) })?;
    let mut steps = Vec::new();
    // SAFETY: `each` gets `steps` back and reads each element's points while the path lives.
    unsafe { CGPathApply(path.0, (&raw mut steps).cast(), each) };
    // SAFETY: one glyph in, its total advance out; no array of advances asked for.
    let advance =
        unsafe { CTFontGetAdvancesForGlyphs(font.0, 0, &raw const index, std::ptr::null_mut(), 1) };
    Some(Glyph {
        contours: contours(&steps)?,
        advance_ems: advance / EM_POINTS,
    })
}

/// A step of a path, its points in ems.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Move(EmPoint),
    Line(EmPoint),
    Curve(EmPoint, EmPoint),
    Cubic(EmPoint, EmPoint, EmPoint),
    Close,
}

unsafe extern "C" fn each(steps: *mut c_void, element: *const PathElement) {
    // SAFETY: the vector `glyph` passed, and an element with as many points as its kind has.
    unsafe {
        let steps = &mut *steps.cast::<Vec<Step>>();
        let point = |i: usize| {
            let p = *(*element).points.add(i);
            [p.x / EM_POINTS, p.y / EM_POINTS]
        };
        steps.push(match (*element).kind {
            0 => Step::Move(point(0)),
            1 => Step::Line(point(0)),
            2 => Step::Curve(point(0), point(1)),
            3 => Step::Cubic(point(0), point(1), point(2)),
            _ => Step::Close,
        });
    }
}

/// The contours of a path, each closed back to its start. The UI movie's shapes have lines and
/// curves of one control point, so a curve of two (a PostScript face's) becomes two of one,
/// split at its middle: close enough at a label's size.
fn contours(steps: &[Step]) -> Option<Vec<Contour<EmPoint>>> {
    let mid = |a: EmPoint, b: EmPoint| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let mut found: Vec<Contour<EmPoint>> = Vec::new();
    let mut open = false;
    let mut at = [0.0, 0.0];
    for &step in steps {
        if let Step::Move(start) = step {
            found.push(Contour {
                start,
                edges: Vec::new(),
            });
            (open, at) = (true, start);
            continue;
        }
        let contour = found.last_mut().filter(|_| open)?;
        match step {
            Step::Line(to) => contour.edges.push(Edge::Line(to)),
            Step::Curve(control, to) => contour.edges.push(Edge::Curve { control, to }),
            Step::Cubic(c1, c2, to) => {
                // de Casteljau at one half, each half's control where its two tangents meet.
                let (a, b, c) = (mid(at, c1), mid(c1, c2), mid(c2, to));
                let (d, e) = (mid(a, b), mid(b, c));
                let middle = mid(d, e);
                let lerp = |p: EmPoint, q: EmPoint, t: f64| {
                    [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
                };
                contour.edges.push(Edge::Curve {
                    control: mid(lerp(at, a, 1.5), lerp(middle, d, 1.5)),
                    to: middle,
                });
                contour.edges.push(Edge::Curve {
                    control: mid(lerp(middle, e, 1.5), lerp(to, c, 1.5)),
                    to,
                });
            }
            Step::Close | Step::Move(_) => {
                if at != contour.start {
                    contour.edges.push(Edge::Line(contour.start));
                }
                (open, at) = (false, contour.start);
                continue;
            }
        }
        at = contour.edges.last().map_or(at, |edge| edge.points()[1]);
    }
    // A contour the path left open is closed too.
    if let Some(contour) = found.last_mut().filter(|_| open) {
        if at != contour.start {
            contour.edges.push(Edge::Line(contour.start));
        }
    }
    found.retain(|contour| !contour.edges.is_empty());
    Some(found)
}

#[cfg(test)]
mod tests {
    use baremetal_core::pad::fallback_key;

    use super::super::{ICONS, key_label};
    use baremetal_formats::gfx::{Contour, Edge};

    use super::{Fonts, Step, contours};

    #[test]
    fn the_host_font_has_every_nintendo_button_label() {
        let fonts = Fonts::open();
        for character in "BAYXLRZ+-".chars() {
            let glyph = fonts
                .glyph(character)
                .unwrap_or_else(|| panic!("{character}"));
            assert!(!glyph.contours.is_empty(), "{character}");
        }
    }

    #[test]
    fn the_host_font_outlines_every_label_character_within_its_advance() {
        let fonts = Fonts::open();
        let characters: Vec<char> = ICONS
            .iter()
            .flat_map(|(_, controls)| controls.iter())
            .filter_map(|&control| key_label(fallback_key(control)))
            .flat_map(str::chars)
            .collect();

        for character in characters {
            let glyph = fonts
                .glyph(character)
                .unwrap_or_else(|| panic!("{character}"));
            let advance = glyph.advance_ems;
            assert!(advance > 0.1 && advance < 1.5, "{character} {advance}");
            assert!(!glyph.contours.is_empty(), "{character}");
            // Ems, not the font's design units: the outline stays within the pen's advance and
            // about an em of height.
            for contour in &glyph.contours {
                for [x, y] in contour.points() {
                    assert!((-0.1..=advance + 0.1).contains(&x), "{character} x {x}");
                    assert!((-0.4..=1.2).contains(&y), "{character} y {y}");
                }
            }
        }
    }

    #[test]
    fn a_path_of_a_line_and_a_curve_is_closed_back_to_its_start() {
        let steps = [
            Step::Move([0.0, 0.0]),
            Step::Line([1.0, 0.0]),
            Step::Curve([1.0, 1.0], [0.5, 1.0]),
            Step::Close,
            Step::Move([2.0, 2.0]),
            Step::Line([3.0, 2.0]),
            Step::Line([2.0, 2.0]),
            Step::Close,
        ];
        assert_eq!(
            contours(&steps),
            Some(vec![
                Contour {
                    start: [0.0, 0.0],
                    edges: vec![
                        Edge::Line([1.0, 0.0]),
                        Edge::Curve {
                            control: [1.0, 1.0],
                            to: [0.5, 1.0]
                        },
                        Edge::Line([0.0, 0.0]),
                    ],
                },
                Contour {
                    start: [2.0, 2.0],
                    edges: vec![Edge::Line([3.0, 2.0]), Edge::Line([2.0, 2.0])]
                },
            ])
        );
    }

    #[test]
    fn a_curve_of_two_control_points_becomes_two_that_meet_at_its_middle() {
        // A quarter circle's usual cubic: its middle is on the circle within a thousandth.
        let k = 0.552_284_75;
        let steps = [
            Step::Move([1.0, 0.0]),
            Step::Cubic([1.0, k], [k, 1.0], [0.0, 1.0]),
            Step::Close,
        ];
        let found = contours(&steps).unwrap();
        let Edge::Curve { to, .. } = found[0].edges[0] else {
            panic!()
        };
        assert!((to[0].hypot(to[1]) - 1.0).abs() < 1e-3, "{to:?}");
        assert_eq!(found[0].edges.len(), 3);
    }

    #[test]
    fn a_step_before_any_start_is_refused() {
        assert_eq!(contours(&[Step::Line([1.0, 1.0])]), None);
    }
}

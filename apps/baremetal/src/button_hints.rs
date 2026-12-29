//! `BAREMETAL_BUTTON_HINTS`: the title's button prompts show keys and mouse buttons, a PlayStation pad's symbols or
//! Nintendo labels in place of its console pictures, and change while it runs (#1243; image offsets, title 1.0.2.1).
//!
//! The prompts are icons of one UI movie. `baremetal_game::prompts` redraws that movie in every look and decides
//! which one each icon shows; this puts it where the title loads the movie and where it looks an icon's class up:
//!
//! - the UI runtime asks one title function, through a pointer, for the address of every movie it loads. A host
//!   function goes into that pointer, runs the title's own and then answers for the icon movie with the redrawn one;
//! - a movie looks up each icon's class by name as it shows it, through a function the script runtime calls by a
//!   pointer in a table. A host function goes there too: for an icon class it looks up the class of the look picked
//!   now, and anything else goes to the title's own function. So prompts already on screen follow the choice.
//!
//! No code is changed, so it works with every lift. Off (`xbox`, the default) nothing is placed.
//!
//! Method and the two places of the supported build: the prompt port of WinMac by sahib453 and the WinMac
//! contributors (https://github.com/sahib453/WinMac), by way of the Silvex engine (see NOTICE.md).

use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering::*};

use anyhow::Result;
use baremetal_core::button_hints::{self, Hints, Look};
use baremetal_core::pad::{PadControl, fallback_key};
use baremetal_core::switches::BUTTON_HINTS;
use baremetal_game::prompts::{self, Style, hook};
use baremetal_loader::resolution::{Patched, Place, matches};
use baremetal_rt::Binding;

/// The function that builds a movie's address from a request, and the pointer the UI runtime calls it through.
const MOVIE_ADDRESS: Place = Place {
    at: 0x1a3_0040,
    what: "the movie address function",
    len: 0x40,
    sum: 0x2503_7aaa_0084_9a6d,
};
const MOVIE_ADDRESS_POINTER: usize = 0x62f_3388;
/// The function that assigns C text to a UI runtime string.
const STRING_ASSIGN: Place = Place {
    at: 0xeb_ba60,
    what: "the UI string assignment",
    len: 0x40,
    sum: 0x8bca_d1e3_3eb0_918c,
};
/// The script runtime's lookup of a class by name in a domain.
const CLASS_LOOKUP: Place = Place {
    at: 0x58f_2b90,
    what: "the class lookup",
    len: 0x40,
    sum: 0x0c35_26c6_d902_1a98,
};
/// The script method that takes the name out of its argument and calls [`CLASS_LOOKUP`], whole, and its entry in the
/// table of the domain's methods. The lifted code calls the lookup itself directly, so this is where a call is seen.
const LOOKUP_METHOD: Place = Place {
    at: 0x58f_2af0,
    what: "the class lookup's script method",
    len: 0x9a,
    sum: 0xbee7_fa3b_8ff4_f691,
};
const LOOKUP_METHOD_POINTER: usize = 0x672_9be0;

/// What [`LOOKUP_METHOD`] reads to make the lookup's arguments (read from its code): a script value's object at +0x10; a string object's text at +0 and length at +0x20; the method's
/// third argument leads to the virtual machine and the domain.
const VALUE_OBJECT_AT: usize = 0x10;
const STRING_LENGTH_AT: usize = 0x20;
const CALLER_BUSY_AT: usize = 0xb8;
const TRAITS_AT: usize = 0x10;
const TRAITS_FILE_AT: usize = 0x28;
const TRAITS_DOMAIN_AT: usize = 0x40;
const FILE_VM_AT: usize = 0x98;

static BASE: AtomicUsize = AtomicUsize::new(0);

/// Places the two host functions in the main image of `size` bytes at `base`, if the switch asks. Prints what was
/// refused.
///
/// # Safety
/// The image is mapped and writable, and no thread runs its code yet.
pub unsafe fn install(base: usize, size: usize) -> Result<()> {
    let hints = match BUTTON_HINTS.var() {
        Ok(value) => Hints::named(&value).unwrap_or_else(|| {
            eprintln!(
                "baremetal: {}={value:?} is none of auto, keyboard, playstation, nintendo, xbox",
                BUTTON_HINTS.name
            );
            Hints::Xbox
        }),
        Err(_) => Hints::Xbox,
    };
    if hints == Hints::Xbox {
        return Ok(());
    }
    // SAFETY: the caller's mapped image.
    if let Some(place) = unsafe { unknown(base, size) } {
        eprintln!(
            "baremetal: {}: {} at title+{:#x} is not the one expected (another build?); the title's own pictures stay",
            BUTTON_HINTS.name, place.what, place.at
        );
        return Ok(());
    }
    BASE.store(base, Release);
    button_hints::choose(hints);
    // The controls file's keys where there is one, else the fixed table's.
    let (play, menu) = baremetal_hle::modules::gameinput::bound_keys()
        .unwrap_or_else(|| bound_keys(baremetal_hle::modules::gameinput::mouse_look_on()));
    prompts::use_bound_keys(play, menu);
    if let Some(spin) = baremetal_hle::modules::gameinput::spin_key() {
        prompts::use_spin_key(spin);
    }
    let pick = || match button_hints::look() {
        Look::Keys => Some(Style::KeyCaps),
        Look::PlayStation => Some(Style::PlayStation),
        Look::Nintendo => Some(Style::Nintendo),
        Look::Xbox => None,
    };
    let styles = vec![Style::KeyCaps, Style::PlayStation, Style::Nintendo];
    // SAFETY: the three functions below have the arguments the hook calls them with; nothing runs yet.
    unsafe {
        hook::install(
            titles_movie_address as *const () as usize,
            titles_string_assign as *const () as usize,
            Some(titles_class_lookup as *const () as usize),
            styles,
            Box::new(pick),
        )?;
    }
    let movie = baremetal_rt::import_thunk(
        "button hints: movie address",
        Binding::Typed(movie_address as *const c_void, "iii>v"),
    )?;
    let lookup = baremetal_rt::import_thunk(
        "button hints: class lookup",
        Binding::Typed(lookup_method as *const c_void, "iiiiii>v"),
    )?;
    // SAFETY: in the image, whose code and pointers are the known ones.
    unsafe {
        AtomicUsize::from_ptr((base + MOVIE_ADDRESS_POINTER) as *mut usize)
            .store(movie as usize, Release);
        AtomicUsize::from_ptr((base + LOOKUP_METHOD_POINTER) as *mut usize)
            .store(lookup as usize, Release);
    }
    println!("button hints   {hints:?}: the prompts' pictures follow the View menu");
    Ok(())
}

/// The first place that is not the one expected, if any: the four functions and the two pointers to them.
///
/// # Safety
/// The image is mapped.
unsafe fn unknown(base: usize, size: usize) -> Option<Place> {
    let points_to = |pointer: usize, place: Place| {
        // SAFETY: inside the mapped image (checked first).
        pointer + 8 <= size && unsafe { *((base + pointer) as *const usize) } == base + place.at
    };
    // SAFETY: the caller's mapped image; `matches` checks the bounds.
    [MOVIE_ADDRESS, STRING_ASSIGN, CLASS_LOOKUP, LOOKUP_METHOD]
        .into_iter()
        .find(|&place| unsafe { matches(base, size, place) } != Patched::Done)
        .or_else(|| (!points_to(MOVIE_ADDRESS_POINTER, MOVIE_ADDRESS)).then_some(MOVIE_ADDRESS))
        .or_else(|| (!points_to(LOOKUP_METHOD_POINTER, LOOKUP_METHOD)).then_some(LOOKUP_METHOD))
}

fn title(place: Place) -> u64 {
    (BASE.load(Acquire) + place.at) as u64
}

/// The title's own movie address function, for the hook.
unsafe extern "system" fn titles_movie_address(
    this: *mut c_void,
    out: *mut c_void,
    location: *const c_void,
) {
    baremetal_rt::call_guest(
        title(MOVIE_ADDRESS),
        &[this as u64, out as u64, location as u64],
        0,
    );
}

/// The title's own string assignment, for the hook.
unsafe extern "system" fn titles_string_assign(string: *mut c_void, text: *const c_char) {
    baremetal_rt::call_guest(title(STRING_ASSIGN), &[string as u64, text as u64], 0);
}

/// The title's own class lookup, for the hook.
unsafe extern "system" fn titles_class_lookup(
    vm: usize,
    domain: usize,
    out: *mut u32,
    name: *const u8,
    len: u32,
) {
    baremetal_rt::call_guest(
        title(CLASS_LOOKUP),
        &[
            vm as u64,
            domain as u64,
            out as u64,
            name as u64,
            u64::from(len),
        ],
        0,
    );
}

/// In the pointer the UI runtime calls the movie address function through.
unsafe extern "C" fn movie_address(this: u64, out: u64, location: u64) {
    // SAFETY: the title's own arguments.
    unsafe { hook::on_movie_address(this as usize, out as usize, location as usize) }
}

/// In the table entry of [`LOOKUP_METHOD`], with its six arguments: the fourth is where the answer goes and the sixth
/// the script value that names the class.
unsafe extern "C" fn lookup_method(a: u64, caller: u64, this: u64, out: u64, e: u64, name: u64) {
    // SAFETY: the title's own arguments, read as the method reads them.
    let answered = unsafe { lookup(caller as usize, this as usize, name as usize) }
        // SAFETY: as above; the hook checks the name and the answer.
        .is_some_and(|(vm, domain, text, len)| unsafe {
            hook::on_class_lookup(vm, domain, out as usize, text, len)
        });
    if !answered {
        baremetal_rt::call_guest(title(LOOKUP_METHOD), &[a, caller, this, out, e, name], 0);
    }
}

/// The lookup's arguments as [`LOOKUP_METHOD`] makes them on its usual path: the virtual machine, the domain, the
/// name's text and its length. `None` on its other paths (no name, or a caller that is being unloaded), which stay
/// the method's own.
///
/// # Safety
/// The method's second, third and sixth arguments.
unsafe fn lookup(caller: usize, this: usize, name: usize) -> Option<(usize, usize, usize, u32)> {
    let word = |at: usize| (at != 0).then(|| unsafe { (at as *const usize).read_unaligned() });
    if name == 0 || caller == 0 || this == 0 {
        return None;
    }
    // SAFETY: the script value and the objects it and the arguments lead to, alive for the call.
    unsafe {
        let string = word(name + VALUE_OBJECT_AT)?;
        if string == 0 || *((caller + CALLER_BUSY_AT) as *const u8) != 0 {
            return None;
        }
        let traits = word(this + TRAITS_AT)?;
        let vm = word(word(traits + TRAITS_FILE_AT)? + FILE_VM_AT)?;
        let domain = word(traits + TRAITS_DOMAIN_AT)?;
        let len = ((string + STRING_LENGTH_AT) as *const u32).read_unaligned();
        Some((vm, domain, word(string)?, len))
    }
}

/// The keys the prompts show for each control: the stand-in pad's (`gameinput.rs`), and with mouse look the mouse
/// buttons on the triggers and the mouse itself (no key) on the right stick. In play and in menus alike.
fn bound_keys(mouse_look: bool) -> (Vec<(PadControl, Vec<u8>)>, Vec<(PadControl, Vec<u8>)>) {
    use PadControl as C;
    const LEFT_BUTTON: u8 = 1;
    const RIGHT_BUTTON: u8 = 2;
    let keys: Vec<_> = PadControl::ALL
        .iter()
        .map(|&control| {
            let key = fallback_key(control);
            let keys = match control {
                C::LeftTrigger if mouse_look => vec![LEFT_BUTTON, key],
                C::RightTrigger if mouse_look => vec![RIGHT_BUTTON, key],
                C::RightStickUp | C::RightStickDown | C::RightStickLeft | C::RightStickRight
                    if mouse_look =>
                {
                    vec![]
                }
                _ => vec![key],
            };
            (control, keys)
        })
        .collect();
    (keys.clone(), keys)
}

/// For the View menu (`launcher_settings.m`): the choice now, as [`Hints`]' number, or -1 when the prompts are the
/// title's own for this run.
#[unsafe(no_mangle)]
extern "C" fn bm_button_hints_get() -> i32 {
    if BASE.load(Acquire) == 0 {
        -1
    } else {
        button_hints::chosen() as i32
    }
}

/// For the View menu: the player's new choice.
#[unsafe(no_mangle)]
extern "C" fn bm_button_hints_set(choice: i32) {
    if let Some(hints) = Hints::ALL.into_iter().find(|&hints| hints as i32 == choice) {
        button_hints::choose(hints);
        tracing::info!(?hints, "button hints: chosen in the menu");
    }
}

/// For the View menu: the controls file's path as UTF-8 into `out` of `len` bytes, and its length; 0 without one.
#[unsafe(no_mangle)]
extern "C" fn bm_controls_file(out: *mut u8, len: usize) -> usize {
    let Some(path) = baremetal_hle::modules::gameinput::controls_file() else {
        return 0;
    };
    let path = path.to_string_lossy();
    if out.is_null() || path.len() > len {
        return 0;
    }
    // SAFETY: `out` holds `len` bytes, the caller's, and the path is no longer.
    unsafe { std::ptr::copy_nonoverlapping(path.as_ptr(), out, path.len()) };
    path.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_image_is_not_known() {
        // Zeroed, so it takes no memory.
        let image = vec![0u8; LOOKUP_METHOD_POINTER + 8];
        // SAFETY: the vector, whole and in part.
        unsafe {
            assert!(unknown(image.as_ptr() as usize, image.len()).is_some());
            assert!(unknown(image.as_ptr() as usize, MOVIE_ADDRESS.at).is_some());
        }
    }

    #[test]
    fn with_mouse_look_the_triggers_are_mouse_buttons_and_the_right_stick_the_mouse() {
        let of = |keys: &[(PadControl, Vec<u8>)], control| {
            keys.iter().find(|(c, _)| *c == control).unwrap().1.clone()
        };
        let (mouse, _) = bound_keys(true);
        assert_eq!(of(&mouse, PadControl::RightTrigger), [2, b'C']);
        assert_eq!(of(&mouse, PadControl::LeftTrigger), [1, b'Z']);
        assert!(of(&mouse, PadControl::RightStickUp).is_empty());
        let (keys, menu) = bound_keys(false);
        assert_eq!(of(&keys, PadControl::RightTrigger), [b'C']);
        assert_eq!(of(&keys, PadControl::RightStickUp), [b'I']);
        assert_eq!(keys, menu);
    }

    #[test]
    fn the_lookups_arguments_are_read_as_the_method_reads_them() {
        let mut words = [0usize; 64];
        let at = words.as_mut_ptr() as usize;
        let text = b"Class";
        // A value at word 0 whose object is the string at word 8; `this` at word 16 leads to the traits at word 24.
        words[2] = at + 8 * 8;
        words[8] = text.as_ptr() as usize;
        words[12] = text.len();
        words[16 + 2] = at + 24 * 8;
        words[24 + 5] = at + 40 * 8;
        words[24 + 8] = 0xd0;
        words[40 + 0x98 / 8] = 0x77;
        std::hint::black_box(&mut words);
        let caller = [0u8; 256];
        // SAFETY: every address read is in the arrays above.
        unsafe {
            let got = lookup(caller.as_ptr() as usize, at + 16 * 8, at);
            assert_eq!(got, Some((0x77, 0xd0, text.as_ptr() as usize, 5)));
            assert_eq!(
                lookup(caller.as_ptr() as usize, at + 16 * 8, at + 32 * 8),
                None,
                "a value with no string"
            );
            let mut busy = [0u8; 256];
            busy[CALLER_BUSY_AT] = 1;
            assert_eq!(lookup(busy.as_ptr() as usize, at + 16 * 8, at), None);
        }
    }
}

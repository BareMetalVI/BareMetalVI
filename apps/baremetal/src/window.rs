//! The window of the native macOS host: an `NSWindow` (1920x1080 content, "baremetal") whose view
//! is the `CAMetalLayer` the GPU presents into, driven by an AppKit event loop on the process
//! main thread while the title runs on its own threads. Closing the window ends the process.
//!
//! AppKit is reached through the Objective-C runtime (`objc2`'s `msg_send!`), with no binding
//! crate for it. The loop is `nextEventMatchingMask:` by hand rather than `[NSApp run]`, so the
//! title finishing is noticed without a delegate class.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// No binding crate links AppKit or GameController, so their classes would not be registered
// without this.
#[link(name = "AppKit", kind = "framework")]
#[link(name = "GameController", kind = "framework")]
unsafe extern "C" {}

/// `CGColorRef`'s target, opaque, encoded as Core Animation's setters expect.
#[repr(C)]
struct CGColor([u8; 0]);
// SAFETY: the encoding of a `CGColorRef` (`^{CGColor=}`).
unsafe impl objc2::encode::RefEncode for CGColor {
    const ENCODING_REF: objc2::encode::Encoding =
        objc2::encode::Encoding::Pointer(&objc2::encode::Encoding::Struct("CGColor", &[]));
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGColorCreateSRGB(red: f64, green: f64, blue: f64, alpha: f64) -> *mut CGColor;
    fn CGColorRelease(color: *mut CGColor);
}

use anyhow::{Context, Result};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool};
use objc2::{class, msg_send};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

/// Content size in points.
pub const WIDTH: usize = 1920;
pub const HEIGHT: usize = 1080;

/// Shows a window over `layer` (a `CAMetalLayer`) and runs `title` on a thread of its own until
/// it returns, or the window is closed (then the process exits). Call on the main thread.
pub fn run<T: Send + 'static>(
    layer: *mut std::ffi::c_void,
    title: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<Option<T>> {
    anyhow::ensure!(
        // SAFETY: a plain libc query.
        unsafe { pthread_main_np() } != 0,
        "the window needs the process main thread"
    );
    // SAFETY: AppKit calls on the main thread with objects of the right classes.
    let window = unsafe { open(layer) }?;
    let done: Arc<Mutex<Option<Result<T>>>> = Arc::default();
    let slot = done.clone();
    std::thread::Builder::new()
        .name("title-launch".into())
        .spawn(move || {
            let result = title();
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        })
        .context("starting the title")?;
    // SAFETY: as above.
    unsafe { event_loop(&window, || done.lock().is_ok_and(|d| d.is_some())) };
    let finished = done.lock().unwrap_or_else(|e| e.into_inner()).take();
    match finished {
        Some(result) => result.map(Some),
        None => {
            // The window was closed.
            use std::io::Write;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
    }
}

unsafe extern "C" {
    fn pthread_main_np() -> i32;
}

/// Header prefix for the window title (`baremetal  |  Series S (41d6563)`).
fn window_prefix(console: baremetal_hle::console::Console, commit: &str) -> String {
    let model = match console {
        baremetal_hle::console::Console::SeriesX => "Series X",
        baremetal_hle::console::Console::SeriesS => "Series S",
    };
    match commit {
        "" | "unknown" => format!("baremetal  |  {model}"),
        short => format!("baremetal  |  {model} ({short})"),
    }
}

/// The application, its menu (Quit) and the window, shown.
unsafe fn open(layer: *mut std::ffi::c_void) -> Result<Retained<AnyObject>> {
    // SAFETY: documented AppKit calls; every receiver is a class or an object just made.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        anyhow::ensure!(!app.is_null(), "no NSApplication");
        let _: Bool = msg_send![app, setActivationPolicy: 0isize]; // regular: a Dock icon and menu
        let menubar: Retained<AnyObject> = msg_send![class!(NSMenu), new];
        let item: Retained<AnyObject> = msg_send![class!(NSMenuItem), new];
        let _: () = msg_send![&*menubar, addItem: &*item];
        let menu: Retained<AnyObject> = msg_send![class!(NSMenu), new];
        let quit: Retained<AnyObject> = msg_send![
            msg_send![class!(NSMenuItem), alloc],
            initWithTitle: &*NSString::from_str("Quit baremetal"),
            action: objc2::sel!(terminate:),
            keyEquivalent: &*NSString::from_str("q")
        ];
        let _: () = msg_send![&*menu, addItem: &*quit];
        let _: () = msg_send![&*item, setSubmenu: &*menu];
        let _: () = msg_send![app, setMainMenu: &*menubar];

        let rect = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(WIDTH as f64, HEIGHT as f64),
        );
        // titled | closable | miniaturizable | resizable; buffered.
        let window: Retained<AnyObject> = msg_send![
            msg_send![class!(NSWindow), alloc],
            initWithContentRect: rect,
            styleMask: 15usize,
            backing: 2usize,
            defer: Bool::NO
        ];
        let title = window_prefix(baremetal_hle::console::current(), env!("BAREMETAL_GIT_COMMIT"));
        let _: () = msg_send![&*window, setTitle: &*NSString::from_str(&title)];
        // NSWindowCollectionBehaviorFullScreenPrimary (1 << 7): enables Full Screen Spaces so
        // macOS Game Mode engages when the bundled host enters full screen (#29).
        let _: () = msg_send![&*window, setCollectionBehavior: 1usize << 7];
        // The view hosts our layer: set the layer first, then ask for layers.
        let view: *mut AnyObject = msg_send![&*window, contentView];
        let layer = layer.cast::<AnyObject>();
        let _: () = msg_send![layer, setFrame: rect];
        let _: () = msg_send![layer, setAutoresizingMask: 18u32]; // width and height sizable
        let _: () = msg_send![view, setLayer: layer];
        let _: () = msg_send![view, setWantsLayer: Bool::YES];
        let _: () = msg_send![&*window, center];
        let _: () = msg_send![&*window, makeKeyAndOrderFront: std::ptr::null::<AnyObject>()];
        let _: () = msg_send![app, finishLaunching];
        let _: () = msg_send![app, activateIgnoringOtherApps: Bool::YES];
        Ok(window)
    }
}

/// macOS Carbon virtual key code (`kVK_*`) to Windows virtual key (`VK_*`).
fn virtual_key(code: u16) -> Option<u8> {
    Some(match code {
        0 => b'A',
        1 => b'S',
        2 => b'D',
        3 => b'F',
        4 => b'H',
        5 => b'G',
        6 => b'Z',
        7 => b'X',
        8 => b'C',
        9 => b'V',
        11 => b'B',
        12 => b'Q',
        13 => b'W',
        14 => b'E',
        15 => b'R',
        16 => b'Y',
        17 => b'T',
        18 => b'1',
        19 => b'2',
        20 => b'3',
        21 => b'4',
        22 => b'6',
        23 => b'5',
        24 => 0xBB, // =
        25 => b'9',
        26 => b'7',
        27 => 0xBD, // -
        28 => b'8',
        29 => b'0',
        30 => 0xDD, // ]
        31 => b'O',
        32 => b'U',
        33 => 0xDB, // [
        34 => b'I',
        35 => b'P',
        36 | 76 => 0x0D, // Return, keypad Enter
        37 => b'L',
        38 => b'J',
        39 => 0xDE, // '
        40 => b'K',
        41 => 0xBA, // ;
        42 => 0xDC, // \
        43 => 0xBC, // ,
        44 => 0xBF, // /
        45 => b'N',
        46 => b'M',
        47 => 0xBE, // .
        48 => 0x09, // Tab
        49 => 0x20, // Space
        51 => 0x08, // Delete (Backspace)
        53 => 0x1B, // Escape
        96 => 0x74, // F5
        97 => 0x75, // F6
        98 => 0x76, // F7
        99 => 0x72, // F3
        100 => 0x77, // F8
        101 => 0x78, // F9
        103 => 0x7A, // F11
        109 => 0x79, // F10
        111 => 0x7B, // F12
        115 => 0x24, // Home
        116 => 0x21, // Page Up
        117 => 0x2E, // Forward Delete
        118 => 0x73, // F4
        119 => 0x23, // End
        120 => 0x71, // F2
        121 => 0x22, // Page Down
        122 => 0x70, // F1
        123 => 0x25, // Left Arrow
        124 => 0x27, // Right Arrow
        125 => 0x28, // Down Arrow
        126 => 0x26, // Up Arrow
        _ => return None,
    })
}

/// Maps a macOS Carbon modifier key code (`kVK_*`) to its Windows virtual key
/// and corresponding `NSEventModifierFlags` bit.
fn modifier_key(code: u16) -> Option<(u8, usize)> {
    match code {
        0x38 => Some((0xA0, 1 << 17)), // Left Shift
        0x3C => Some((0xA1, 1 << 17)), // Right Shift
        0x3B => Some((0xA2, 1 << 18)), // Left Control
        0x3E => Some((0xA3, 1 << 18)), // Right Control
        0x3A => Some((0xA4, 1 << 19)), // Left Option -> Left Alt
        0x3D => Some((0xA5, 1 << 19)), // Right Option -> Right Alt
        _ => None,
    }
}

/// Hands a key-down, key-up or modifier flags-changed event to `GameInput`.
/// Returns `true` when it was a gameplay key-down/key-up (Command shortcuts
/// such as Cmd+Q and flags-changed events are left to AppKit), so the caller
/// does not forward it and AppKit does not beep.
unsafe fn key_event(event: *mut AnyObject) -> bool {
    // SAFETY: `event` is a live NSEvent; `type` is valid for every event.
    let kind: usize = unsafe { msg_send![event, type] };
    if kind == 12 {
        // NSEventTypeFlagsChanged: modifier key pressed or released.
        // SAFETY: `keyCode` and `modifierFlags` are valid on flags-changed events.
        let (code, flags): (u16, usize) =
            unsafe { (msg_send![event, keyCode], msg_send![event, modifierFlags]) };
        if let Some((vk, mask)) = modifier_key(code) {
            baremetal_hle::modules::gameinput::set_live_key(vk, flags & mask != 0);
        }
        return false;
    }
    if !matches!(kind, 10 | 11) {
        return false;
    }
    // Only key events have a key code: NSEvent raises for any other kind.
    // SAFETY: a key-down or key-up NSEvent; these are its plain getters.
    let (code, flags): (u16, usize) =
        unsafe { (msg_send![event, keyCode], msg_send![event, modifierFlags]) };
    if flags & (1 << 20) != 0 {
        return false;
    }
    // F9 (kVK_F9) opens a pass-trace window instead of reaching the title
    // (`BAREMETAL_TRACE_PASSES_KEY=1`, docs/native-host-2.md).
    if code == 101 && pass_key_on() {
        // A held key repeats its key-down: only the first opens a window.
        // SAFETY: `isARepeat` is valid on key-down events.
        if kind == 10 && !unsafe { msg_send![event, isARepeat] } {
            baremetal_gpu::native::pass_key();
        }
        return true;
    }
    if let Some(vk) = virtual_key(code) {
        baremetal_hle::modules::gameinput::set_live_key(vk, kind == 10);
    }
    true
}

/// `BAREMETAL_TRACE_PASSES_KEY=1`, read once.
fn pass_key_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_TRACE_PASSES_KEY").is_ok_and(|v| v.trim() == "1"))
}

/// A step of a `BAREMETAL_SCRIPT_INPUT` script.
#[derive(Debug, PartialEq)]
enum ScriptStep {
    /// A key held down for `ms`, then released.
    Hold { code: u16, ms: u64 },
    /// A key-down and key-up with nothing between them.
    Tap { code: u16 },
    /// Nothing pressed, for `ms` of wall-clock.
    Wait(u64),
    /// Nothing pressed until the title has presented `N` frames (#282: the first frames take
    /// as long as the shader warm-up takes, so wall-clock fires into them).
    WaitFrames(u64),
}

/// The raw code a script names a key by (`w`, `f9`, `up`...), the same codes `key_event` reads.
fn script_code(name: &str) -> Option<u16> {
    Some(match name.trim() {
        "a" => 0,
        "s" => 1,
        "d" => 2,
        "f" => 3,
        "h" => 4,
        "z" => 6,
        "x" => 7,
        "c" => 8,
        "v" => 9,
        "b" => 11,
        "q" => 12,
        "w" => 13,
        "e" => 14,
        "r" => 15,
        "y" => 16,
        "t" => 17,
        "1" => 18,
        "2" => 19,
        "3" => 20,
        "4" => 21,
        "5" => 23,
        "6" => 22,
        "7" => 26,
        "8" => 28,
        "9" => 25,
        "0" => 29,
        "escape" => 53,
        "enter" | "return" => 36,
        "space" => 49,
        "left" => 123,
        "right" => 124,
        "down" => 125,
        "up" => 126,
        "shift" => 0x38,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        _ => return None,
    })
}

/// Parses a script: one step per line, `#` starts a comment. `w:5000` holds `w` for 5000 ms,
/// `f9` taps it, `wait:1000` presses nothing for 1000 ms of wall-clock, and `wait_frames:60`
/// presses nothing until the title has presented 60 frames — the step a script begins with, so
/// its keys land once frames are flowing instead of inside the shader warm-up. Every line a
/// parser cannot read is an error naming its line, so a script that silently does half its
/// steps cannot hide.
fn parse_script(text: &str) -> Result<Vec<ScriptStep>, String> {
    let mut steps = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (name, ms) = match line.split_once(':') {
            Some((name, ms)) => (name, Some(ms)),
            None => (line, None),
        };
        let bad_number =
            |what: &str| format!("line {}: \"{}\" is not a number of {what}", n + 1, line);
        let step = match name {
            "wait" => ScriptStep::Wait(
                ms.ok_or_else(|| format!("line {}: wait needs a duration", n + 1))?
                    .trim()
                    .parse()
                    .map_err(|_| bad_number("ms"))?,
            ),
            "wait_frames" => ScriptStep::WaitFrames(
                ms.ok_or_else(|| format!("line {}: wait_frames needs a frame count", n + 1))?
                    .trim()
                    .parse()
                    .map_err(|_| bad_number("frames"))?,
            ),
            _ => {
                let code = script_code(name).ok_or_else(|| {
                    format!(
                        "line {}: \"{}\" is not a key this script knows",
                        n + 1,
                        name
                    )
                })?;
                match ms {
                    Some(ms) => ScriptStep::Hold {
                        code,
                        ms: ms.trim().parse().map_err(|_| bad_number("ms"))?,
                    },
                    None => ScriptStep::Tap { code },
                }
            }
        };
        steps.push(step);
    }
    Ok(steps)
}

/// A synthetic key NSEvent of `kind` (10 down, 11 up) for `code`, like the ones the tests build.
unsafe fn synthetic_key(kind: usize, code: u16) -> *mut AnyObject {
    let empty = NSString::from_str("");
    let null: *mut AnyObject = std::ptr::null_mut();
    // SAFETY: the documented AppKit factory for synthetic key NSEvents; the same shape the
    // `key_event` tests use.
    unsafe {
        msg_send![
            class!(NSEvent),
            keyEventWithType: kind,
            location: NSPoint::new(0.0, 0.0),
            modifierFlags: 0usize,
            timestamp: 0.0f64,
            windowNumber: 0isize,
            context: null,
            characters: &*empty,
            charactersIgnoringModifiers: &*empty,
            isARepeat: Bool::NO,
            keyCode: code
        ]
    }
}

/// `BAREMETAL_SCRIPT_INPUT=<script file>`: replays the script's keys through [`key_event`] on a
/// thread of their own, so a bug that needs the camera to move can be reproduced with nobody at
/// the keyboard (#282). Off unless the variable names a readable file; a bad script logs and does
/// nothing rather than running half its steps. A script that should begin once the title is
/// presenting starts with `wait_frames:N`; `wait:ms` stays wall-clock for those who want it.
fn script_input() {
    let Some(path) = std::env::var_os("BAREMETAL_SCRIPT_INPUT") else {
        return;
    };
    let warn = |what: std::fmt::Arguments| tracing::warn!("script input: {what}");
    let Ok(text) = std::fs::read_to_string(&path) else {
        warn(format_args!("cannot read {:?}; no keys scripted", path));
        return;
    };
    let steps = match parse_script(&text) {
        Ok(steps) if !steps.is_empty() => steps,
        Ok(_) => {
            warn(format_args!("{:?} holds no steps; no keys scripted", path));
            return;
        }
        Err(e) => {
            warn(format_args!("{e}; no keys scripted"));
            return;
        }
    };
    tracing::info!(steps = steps.len(), "script input: starting");
    let _ = std::thread::Builder::new()
        .name("script-input".into())
        .spawn(move || {
            for step in steps {
                let (code, ms) = match step {
                    ScriptStep::Hold { code, ms } => (code, ms),
                    ScriptStep::Tap { code } => (code, 1),
                    ScriptStep::Wait(ms) => {
                        std::thread::sleep(std::time::Duration::from_millis(ms));
                        continue;
                    }
                    ScriptStep::WaitFrames(frames) => {
                        // The title's first frames take as long as its shader warm-up takes, so
                        // wall-clock fires the script into them (two runs: 150 s, 0 frames).
                        // Poll the presented count instead (#282): the first real step begins
                        // when frames are flowing.
                        if baremetal_gpu::queue::presented() < frames {
                            tracing::info!(frames, "script input: waiting for presented frames");
                        }
                        while baremetal_gpu::queue::presented() < frames {
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                        continue;
                    }
                };
                autoreleasepool(|_| {
                    // SAFETY: both events are made by `synthetic_key` just above their use.
                    unsafe {
                        key_event(synthetic_key(10, code));
                        std::thread::sleep(std::time::Duration::from_millis(ms));
                        key_event(synthetic_key(11, code));
                    }
                });
            }
            tracing::info!("script input: done");
        });
}

/// The controller `poll_controller` read last (its address, 0 for none), so
/// that a change of controller is logged once.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// The `GCController` that drives the pad: the one used last
/// (`GCController.current`) when it has an extended gamepad, otherwise the
/// first connected one that has. Null when none is connected.
unsafe fn active_controller() -> *mut AnyObject {
    // SAFETY: documented GameController class methods and getters.
    unsafe {
        let current: *mut AnyObject = msg_send![class!(GCController), current];
        if !current.is_null() {
            let gp: *mut AnyObject = msg_send![current, extendedGamepad];
            if !gp.is_null() {
                return current;
            }
        }
        let controllers: *mut AnyObject = msg_send![class!(GCController), controllers];
        if controllers.is_null() {
            return std::ptr::null_mut();
        }
        let count: usize = msg_send![controllers, count];
        for i in 0..count {
            let ctrl: *mut AnyObject = msg_send![controllers, objectAtIndex: i];
            if ctrl.is_null() {
                continue;
            }
            let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
            if !gp.is_null() {
                return ctrl;
            }
        }
        std::ptr::null_mut()
    }
}

/// Whether `gamepad` is a PlayStation profile (`GCDualShockGamepad` or
/// `GCDualSenseGamepad`), which add a touchpad to the extended gamepad.
unsafe fn has_touchpad(gamepad: *mut AnyObject) -> bool {
    // SAFETY: `respondsToSelector:` is valid on every NSObject.
    let responds: Bool =
        unsafe { msg_send![gamepad, respondsToSelector: objc2::sel!(touchpadButton)] };
    responds.as_bool()
}

/// Reads a `GCExtendedGamepad` (Xbox, DualShock 4, DualSense or MFi) into a
/// snapshot in the Xbox layout. On a DualShock 4, Cross/Circle/Square/Triangle
/// are A/B/X/Y, Options is Menu, and Share and the touchpad click are View.
unsafe fn snapshot_of(gp: *mut AnyObject) -> baremetal_hle::modules::gameinput::ControllerSnapshot {
    use baremetal_hle::modules::gameinput::ControllerSnapshot;
    // SAFETY: documented GameController getters on a live extended gamepad;
    // every element is checked for null before use.
    unsafe {
        let pressed = |btn: *mut AnyObject| -> bool {
            !btn.is_null() && {
                let b: Bool = msg_send![btn, isPressed];
                b.as_bool()
            }
        };
        let trigger = |btn: *mut AnyObject| -> f32 {
            if btn.is_null() { 0.0 } else { msg_send![btn, value] }
        };
        let axis = |dpad: *mut AnyObject| -> (f32, f32) {
            if dpad.is_null() {
                return (0.0, 0.0);
            }
            let x_axis: *mut AnyObject = msg_send![dpad, xAxis];
            let y_axis: *mut AnyObject = msg_send![dpad, yAxis];
            let x: f32 = if x_axis.is_null() { 0.0 } else { msg_send![x_axis, value] };
            let y: f32 = if y_axis.is_null() { 0.0 } else { msg_send![y_axis, value] };
            (x, y)
        };
        let dpad: *mut AnyObject = msg_send![gp, dpad];
        let (up, down, left, right) = if dpad.is_null() {
            (false, false, false, false)
        } else {
            (
                pressed(msg_send![dpad, up]),
                pressed(msg_send![dpad, down]),
                pressed(msg_send![dpad, left]),
                pressed(msg_send![dpad, right]),
            )
        };
        let (left_x, left_y) = axis(msg_send![gp, leftThumbstick]);
        let (right_x, right_y) = axis(msg_send![gp, rightThumbstick]);
        let touchpad = has_touchpad(gp) && pressed(msg_send![gp, touchpadButton]);
        ControllerSnapshot {
            a: pressed(msg_send![gp, buttonA]),
            b: pressed(msg_send![gp, buttonB]),
            x: pressed(msg_send![gp, buttonX]),
            y: pressed(msg_send![gp, buttonY]),
            up,
            down,
            left,
            right,
            left_shoulder: pressed(msg_send![gp, leftShoulder]),
            right_shoulder: pressed(msg_send![gp, rightShoulder]),
            left_stick: pressed(msg_send![gp, leftThumbstickButton]),
            right_stick: pressed(msg_send![gp, rightThumbstickButton]),
            menu: pressed(msg_send![gp, buttonMenu]),
            view: pressed(msg_send![gp, buttonOptions]),
            touchpad,
            left_trigger: trigger(msg_send![gp, leftTrigger]),
            right_trigger: trigger(msg_send![gp, rightTrigger]),
            left_x,
            left_y,
            right_x,
            right_y,
        }
    }
}

/// `s` (an `NSString`, or null) as text.
unsafe fn text(s: *mut AnyObject) -> String {
    if s.is_null() {
        return "unknown".into();
    }
    // SAFETY: the caller passes an NSString.
    unsafe { (*s.cast::<NSString>()).to_string() }
}

/// Logs, once per change, which controller now drives the pad, so a tester
/// can see in the run log that their controller was recognised.
unsafe fn note_controller(ctrl: *mut AnyObject) {
    let id = ctrl as usize;
    if ACTIVE.swap(id, Ordering::Relaxed) == id {
        return;
    }
    if ctrl.is_null() {
        tracing::info!("controller: none connected, the keyboard drives the pad");
        return;
    }
    // SAFETY: documented GCController getters on a live controller.
    unsafe {
        let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
        let vendor = text(msg_send![ctrl, vendorName]);
        let category = text(msg_send![ctrl, productCategory]);
        let touchpad = !gp.is_null() && has_touchpad(gp);
        tracing::info!(vendor, category, touchpad, "controller: drives the pad");
    }
}

/// Polls the active `GCController` (see `active_controller`) and updates
/// `GameInput`. Releases controller state when no extended gamepad is
/// connected.
unsafe fn poll_controller() {
    // SAFETY: GameController queries on the main thread.
    unsafe {
        let ctrl = active_controller();
        note_controller(ctrl);
        if ctrl.is_null() {
            baremetal_hle::modules::gameinput::release_live_pad();
            return;
        }
        let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
        baremetal_hle::modules::gameinput::set_live_pad(snapshot_of(gp));
    }
}

/// The window title's frame rate and frame times, refreshed twice a second.
#[derive(Default)]
struct TitleStats {
    since: Option<(std::time::Instant, u64)>,
}

impl TitleStats {
    fn update(&mut self) -> Option<String> {
        let now = std::time::Instant::now();
        let secs = self.since.map(|(then, _)| now.duration_since(then).as_secs_f64());
        if secs.is_some_and(|s| s < 0.5) {
            // Not before: reading the stats resets the worst frame time.
            return None;
        }
        let (frames, worst_ms) = baremetal_gpu::native::frame_stats();
        let (Some(secs), Some((_, before))) = (secs, self.since) else {
            self.since = Some((now, frames));
            return None;
        };
        self.since = Some((now, frames));
        Some(title_text(frames - before, secs, worst_ms))
    }
}

/// "baremetal  |  Series S (41d6563)  |  2.9 fps  |  345.0 ms avg  |  610.0 ms worst"
/// (no frame times before the first frame).
fn title_text_for(
    console: baremetal_hle::console::Console,
    commit: &str,
    frames: u64,
    secs: f64,
    worst_ms: f64,
) -> String {
    let prefix = window_prefix(console, commit);
    if frames == 0 {
        return format!("{prefix}  |  0 fps");
    }
    let fps = frames as f64 / secs;
    format!(
        "{prefix}  |  {fps:.1} fps  |  {:.1} ms avg  |  {worst_ms:.1} ms worst",
        1000.0 / fps
    )
}

fn title_text(frames: u64, secs: f64, worst_ms: f64) -> String {
    title_text_for(
        baremetal_hle::console::current(),
        env!("BAREMETAL_GIT_COMMIT"),
        frames,
        secs,
        worst_ms,
    )
}

/// The prewarm before the title (`warm::PROGRESS`) drawn over the layer, before the title draws
/// anything: a line of text over a bar, as Core Animation sublayers of the `CAMetalLayer`.
struct Bar {
    track: Retained<AnyObject>,
    fill: Retained<AnyObject>,
    text: Retained<AnyObject>,
}

impl Bar {
    /// The bar's layers, added to `layer`.
    unsafe fn new(layer: &AnyObject) -> Bar {
        // SAFETY: Core Animation classes and setters; each color is retained by the layer it is
        // set on before ours is released.
        unsafe {
            let colored = |grey: f64| -> Retained<AnyObject> {
                let l: Retained<AnyObject> = msg_send![class!(CALayer), layer];
                let color = CGColorCreateSRGB(grey, grey, grey, 1.0);
                let _: () = msg_send![&*l, setBackgroundColor: color];
                CGColorRelease(color);
                let _: () = msg_send![&*l, setCornerRadius: 4.0f64];
                let _: () = msg_send![layer, addSublayer: &*l];
                l
            };
            let (track, fill) = (colored(0.25), colored(0.9));
            let text: Retained<AnyObject> = msg_send![class!(CATextLayer), layer];
            let white = CGColorCreateSRGB(0.9, 0.9, 0.9, 1.0);
            let _: () = msg_send![&*text, setForegroundColor: white];
            CGColorRelease(white);
            let _: () = msg_send![&*text, setFontSize: 28.0f64];
            let _: () = msg_send![&*text, setAlignmentMode: &*NSString::from_str("center")];
            let _: () = msg_send![&*text, setContentsScale: 2.0f64];
            let _: () = msg_send![layer, addSublayer: &*text];
            Bar { track, fill, text }
        }
    }

    /// Shows `text` over a bar `fraction` full, in the middle of `layer`.
    unsafe fn show(&self, layer: &AnyObject, text: &str, fraction: f64) {
        // SAFETY: as in `new`.
        unsafe {
            let bounds: NSRect = msg_send![layer, bounds];
            let (w, h) = (bounds.size.width, bounds.size.height);
            let rect = |x: f64, y: f64, width: f64, height: f64| NSRect::new(NSPoint::new(x, y), NSSize::new(width, height));
            let _: () = msg_send![class!(CATransaction), begin];
            let _: () = msg_send![class!(CATransaction), setDisableActions: Bool::YES];
            let _: () = msg_send![&*self.track, setFrame: rect(w * 0.25, h * 0.45, w * 0.5, 8.0)];
            let _: () = msg_send![&*self.fill, setFrame: rect(w * 0.25, h * 0.45, w * 0.5 * fraction.clamp(0.0, 1.0), 8.0)];
            let _: () = msg_send![&*self.text, setFrame: rect(0.0, h * 0.45 + 24.0, w, 40.0)];
            let _: () = msg_send![&*self.text, setString: &*NSString::from_str(text)];
            let _: () = msg_send![class!(CATransaction), commit];
        }
    }

    unsafe fn remove(self) {
        for l in [&self.track, &self.fill, &self.text] {
            // SAFETY: a layer we added.
            let _: () = unsafe { msg_send![&**l, removeFromSuperlayer] };
        }
    }
}

/// Runs the loop until `finished`, or the window is gone.
unsafe fn event_loop(window: &AnyObject, finished: impl Fn() -> bool) {
    let mode = NSString::from_str("kCFRunLoopDefaultMode"); // NSDefaultRunLoopMode
    let mut stats = TitleStats::default();
    // The scripted keys replay once the window's loop is live (#282).
    script_input();
    // SAFETY: the window's content view hosts our layer (`open`).
    let layer: *mut AnyObject = unsafe {
        let view: *mut AnyObject = msg_send![window, contentView];
        msg_send![view, layer]
    };
    let mut bar: Option<(Bar, std::time::Instant)> = None;
    loop {
        let go_on = autoreleasepool(|_| {
            // SAFETY: AppKit calls on the main thread.
            unsafe {
                let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
                let until: *mut AnyObject =
                    msg_send![class!(NSDate), dateWithTimeIntervalSinceNow: 0.01f64];
                let event: *mut AnyObject = msg_send![
                    app,
                    nextEventMatchingMask: u64::MAX,
                    untilDate: until,
                    inMode: &*mode,
                    dequeue: Bool::YES
                ];
                if !event.is_null() && !key_event(event) {
                    let _: () = msg_send![app, sendEvent: event];
                }
                let key: Bool = msg_send![window, isKeyWindow];
                if !key.as_bool() {
                    // A key-up or release sent to another window never reaches us.
                    baremetal_hle::modules::gameinput::release_live_keys();
                    baremetal_hle::modules::gameinput::release_live_pad();
                } else {
                    poll_controller();
                }
                let _: () = msg_send![app, updateWindows];
                let shown: Bool = msg_send![window, isVisible];
                let minimized: Bool = msg_send![window, isMiniaturized];
                // NSWindowOcclusionStateVisible (1 << 1): some of the window can be seen.
                let occlusion: usize = msg_send![window, occlusionState];
                baremetal_gpu::set_window_hidden(minimized.as_bool() || occlusion & 2 == 0);
                match (crate::warm::PROGRESS.shown(), layer.as_ref()) {
                    // Ten times a second: the counts change thousands of times.
                    (Some((text, fraction)), Some(layer)) => {
                        if bar.as_ref().is_none_or(|b| b.1.elapsed().as_millis() >= 100) {
                            let b = bar.take().map_or_else(|| Bar::new(layer), |b| b.0);
                            b.show(layer, &text, fraction);
                            let _: () = msg_send![window, setTitle: &*NSString::from_str(&format!("baremetal  |  {text}"))];
                            bar = Some((b, std::time::Instant::now()));
                        }
                    }
                    _ => {
                        if let Some((b, _)) = bar.take() {
                            b.remove();
                        }
                        if let Some(title) = stats.update() {
                            let _: () = msg_send![window, setTitle: &*NSString::from_str(&title)];
                        }
                    }
                }
                (shown.as_bool() || minimized.as_bool()) && !finished()
            }
        });
        if !go_on {
            baremetal_hle::modules::gameinput::release_live_keys();
            baremetal_hle::modules::gameinput::release_live_pad();
            // SAFETY: as above.
            let shown: Bool = unsafe { msg_send![window, isVisible] };
            if shown.as_bool() {
                // The title ended with the window still up: close it.
                // SAFETY: as above.
                unsafe {
                    let _: () = msg_send![window, close];
                }
            }
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    /// The bar's layers go on a layer, take a text and a fraction, and come off again.
    #[test]
    fn the_prewarm_bar_draws_over_a_layer_and_comes_off() {
        use objc2::rc::Retained;
        use objc2::runtime::AnyObject;
        use objc2::{class, msg_send};
        // SAFETY: Core Animation calls on a layer of our own.
        unsafe {
            let layer: Retained<AnyObject> = msg_send![class!(CALayer), layer];
            let rect = objc2_foundation::NSRect::new(objc2_foundation::NSPoint::new(0.0, 0.0), objc2_foundation::NSSize::new(1920.0, 1080.0));
            let _: () = msg_send![&*layer, setFrame: rect];
            let bar = super::Bar::new(&layer);
            bar.show(&layer, "Preparing shaders: 1 / 4", 0.25);
            let fill: objc2_foundation::NSRect = msg_send![&*bar.fill, frame];
            assert_eq!((fill.origin.x, fill.size.width), (480.0, 240.0));
            let count = |l: &AnyObject| -> usize {
                let subs: *mut AnyObject = msg_send![l, sublayers];
                if subs.is_null() { 0 } else { msg_send![subs, count] }
            };
            assert_eq!(count(&layer), 3);
            bar.remove();
            assert_eq!(count(&layer), 0);
        }
    }

    #[test]
    fn title_shows_console_commit_fps_and_frame_times() {
        use baremetal_hle::console::Console;
        assert_eq!(
            super::title_text_for(Console::SeriesS, "41d6563", 30, 1.0, 50.0),
            "baremetal  |  Series S (41d6563)  |  30.0 fps  |  33.3 ms avg  |  50.0 ms worst"
        );
        assert_eq!(
            super::title_text_for(Console::SeriesX, "41d6563", 0, 0.5, 0.0),
            "baremetal  |  Series X (41d6563)  |  0 fps"
        );
        assert_eq!(
            super::title_text_for(Console::SeriesS, "unknown", 0, 0.5, 0.0),
            "baremetal  |  Series S  |  0 fps"
        );
    }

    use super::*;

    #[test]
    fn keys_map_to_the_pad_keys() {
        // Return, Space, Esc, Delete, Tab, Left; W (13), A (0), D (2), Q (12), E (14), Z (6), C (8).
        let got = [36, 49, 53, 51, 48, 123, 13, 0, 2, 12, 14, 6, 8].map(virtual_key);
        let want = [0x0D, 0x20, 0x1B, 0x08, 0x09, 0x25, b'W', b'A', b'D', b'Q', b'E', b'Z', b'C'];
        assert_eq!(got, want.map(Some));
        assert_eq!(virtual_key(10), None); // section sign: not mapped
        assert_eq!(virtual_key(50), None);
        // Full keyboard additions: digits, function keys, navigation, modifiers.
        assert_eq!(virtual_key(18), Some(b'1'));
        assert_eq!(virtual_key(122), Some(0x70)); // F1
        assert_eq!(virtual_key(117), Some(0x2E)); // Forward Delete
        assert_eq!(modifier_key(0x38), Some((0xA0, 1 << 17)));
    }

    /// Exercises `key_event` with real AppKit `NSEvent` objects: key-down,
    /// key-up, Cmd+Q forwarding, `FlagsChanged` modifiers, and non-key events
    /// (verifying `keyCode` is never called on non-key events).
    #[test]
    fn real_nsevents_update_live_keys_and_ignore_non_key_events() {
        autoreleasepool(|_| {
            baremetal_hle::modules::gameinput::release_live_keys();
            let make_key = |kind: usize, flags: usize, code: u16| -> *mut AnyObject {
                let empty = NSString::from_str("");
                let null: *mut AnyObject = std::ptr::null_mut();
                // SAFETY: documented AppKit factory for synthetic key NSEvents.
                unsafe {
                    msg_send![
                        class!(NSEvent),
                        keyEventWithType: kind,
                        location: NSPoint::new(0.0, 0.0),
                        modifierFlags: flags,
                        timestamp: 0.0f64,
                        windowNumber: 0isize,
                        context: null,
                        characters: &*empty,
                        charactersIgnoringModifiers: &*empty,
                        isARepeat: Bool::NO,
                        keyCode: code
                    ]
                }
            };

            // Gameplay key-down (Return = 36 -> 0x0D) is consumed (returns true).
            let ret_down = make_key(10, 0, 36);
            assert!(!ret_down.is_null());
            // SAFETY: real NSEvent just constructed.
            assert!(unsafe { key_event(ret_down) });
            assert!(baremetal_hle::modules::gameinput::is_live_key_down(0x0D));

            // Key-up releases it.
            let ret_up = make_key(11, 0, 36);
            // SAFETY: real NSEvent just constructed.
            assert!(unsafe { key_event(ret_up) });
            assert!(!baremetal_hle::modules::gameinput::is_live_key_down(0x0D));

            // Cmd+Q (code 12, Command = 1 << 20) is left to AppKit (returns false).
            let cmd_q = make_key(10, 1 << 20, 12);
            // SAFETY: real NSEvent just constructed.
            assert!(!unsafe { key_event(cmd_q) });
            assert!(!baremetal_hle::modules::gameinput::is_live_key_down(b'Q'));

            // FlagsChanged for Left Shift (0x38 -> 0xA0) down then up.
            let shift_down = make_key(12, 1 << 17, 0x38);
            // SAFETY: real NSEvent just constructed.
            assert!(!unsafe { key_event(shift_down) });
            assert!(baremetal_hle::modules::gameinput::is_live_key_down(0xA0));
            let shift_up = make_key(12, 0, 0x38);
            // SAFETY: real NSEvent just constructed.
            assert!(!unsafe { key_event(shift_up) });
            assert!(!baremetal_hle::modules::gameinput::is_live_key_down(0xA0));

            // Non-key event (NSApplicationDefined = 15) must not raise on keyCode.
            // SAFETY: documented AppKit factory for synthetic other NSEvents.
            let other: *mut AnyObject = unsafe {
                msg_send![
                    class!(NSEvent),
                    otherEventWithType: 15usize,
                    location: NSPoint::new(0.0, 0.0),
                    modifierFlags: 0usize,
                    timestamp: 0.0f64,
                    windowNumber: 0isize,
                    context: std::ptr::null_mut::<AnyObject>(),
                    subtype: 0i16,
                    data1: 0isize,
                    data2: 0isize
                ]
            };
            assert!(!other.is_null());
            // SAFETY: real NSEvent just constructed.
            assert!(!unsafe { key_event(other) });

            baremetal_hle::modules::gameinput::release_live_keys();
        });
    }

    /// Sets a button of a software gamepad (`controllerWithExtendedGamepad`).
    unsafe fn press(button: *mut AnyObject, value: f32) {
        assert!(!button.is_null());
        // SAFETY: `setValue:` is documented for snapshot controllers' elements.
        unsafe {
            let _: () = msg_send![button, setValue: value];
        }
    }

    /// Sets a stick or D-pad of a software gamepad.
    unsafe fn push(pad: *mut AnyObject, x: f32, y: f32) {
        assert!(!pad.is_null());
        // SAFETY: as in `press`.
        unsafe {
            let _: () = msg_send![pad, setValueForXAxis: x, yAxis: y];
        }
    }

    /// Reads a software extended gamepad, made without any hardware, through
    /// the same path a real Xbox pad or DualShock 4 takes. It has no
    /// touchpad, so `touchpad` stays up.
    #[test]
    fn snapshot_reads_a_software_extended_gamepad() {
        super::autoreleasepool(|_| {
            // SAFETY: documented GameController factory and getters; the
            // controller lives until the pool drains.
            unsafe {
                let ctrl: *mut AnyObject =
                    msg_send![class!(GCController), controllerWithExtendedGamepad];
                assert!(!ctrl.is_null());
                let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
                assert!(!gp.is_null());
                assert!(!has_touchpad(gp));

                let idle = snapshot_of(gp);
                assert_eq!(idle, Default::default());

                press(msg_send![gp, buttonA], 1.0);
                press(msg_send![gp, buttonY], 1.0);
                press(msg_send![gp, rightShoulder], 1.0);
                press(msg_send![gp, buttonMenu], 1.0);
                press(msg_send![gp, leftTrigger], 0.5);
                push(msg_send![gp, leftThumbstick], -0.25, 0.75);
                push(msg_send![gp, rightThumbstick], 1.0, -1.0);
                push(msg_send![gp, dpad], 0.0, 1.0); // up

                let s = snapshot_of(gp);
                assert!(s.a && s.y && s.right_shoulder && s.menu && s.up);
                assert!(!s.b && !s.x && !s.left_shoulder && !s.down && !s.left && !s.right);
                assert!(!s.view && !s.touchpad);
                assert_eq!(s.left_trigger, 0.5);
                assert_eq!(s.right_trigger, 0.0);
                assert_eq!((s.left_x, s.left_y), (-0.25, 0.75));
                assert_eq!((s.right_x, s.right_y), (1.0, -1.0));
            }
        });
    }

    /// Smoke-tests linking `GameController.framework` and querying
    /// `[GCController controllers]` via `poll_controller` without panicking.
    #[test]
    fn poll_controller_queries_game_controller_framework_cleanly() {
        super::autoreleasepool(|_| {
            // SAFETY: plain GameController query.
            unsafe { super::poll_controller() };
            baremetal_hle::modules::gameinput::release_live_pad();
        });
    }

    #[test]
    fn staged_bundle_exposes_game_mode_info_dictionary_to_nsbundle() {
        let dir = std::env::temp_dir().join(format!("baremetal-bundle-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("baremetal");
        std::fs::write(&bin, b"#!/bin/sh\nexit 0\n").unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/macos/native-binary.sh");
        let out = std::process::Command::new("/bin/bash")
            .args([
                "-c",
                "chmod +x \"$1\" && source \"$2\" && stage_native_bundle \"$1\"",
                "bash",
                bin.to_str().unwrap(),
                script.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let bundle_path = dir.join("baremetal.app");
        super::autoreleasepool(|_| {
            // SAFETY: documented Foundation NSBundle queries on a real bundle folder on disk.
            unsafe {
                let ns_path = NSString::from_str(bundle_path.to_str().unwrap());
                let bundle: *mut AnyObject = msg_send![class!(NSBundle), bundleWithPath: &*ns_path];
                assert!(!bundle.is_null());
                let id: *mut NSString = msg_send![bundle, bundleIdentifier];
                assert_eq!((&*id).to_string(), "dev.baremetal.native");
                let cat_key = NSString::from_str("LSApplicationCategoryType");
                let cat: *mut NSString =
                    msg_send![bundle, objectForInfoDictionaryKey: &*cat_key];
                assert_eq!((&*cat).to_string(), "public.app-category.games");
                let gm_key = NSString::from_str("LSSupportsGameMode");
                let gm: *mut AnyObject = msg_send![bundle, objectForInfoDictionaryKey: &*gm_key];
                assert!(!gm.is_null());
                let gm_bool: Bool = msg_send![gm, boolValue];
                assert!(gm_bool.as_bool());
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_script_parses_into_holds_taps_and_waits() {
        let steps = parse_script(
            "# wait for the title to present, walk forward, turn, tap the trace key\n\
             wait_frames: 60  # frames, not wall-clock: the warm-up takes as long as it takes\n\
             wait: 1000  # then let the world settle\n\
             w:5000\nd\nf9\nf9\n",
        )
        .expect("every line is valid");
        assert_eq!(
            steps,
            vec![
                ScriptStep::WaitFrames(60),
                ScriptStep::Wait(1000),
                ScriptStep::Hold { code: 13, ms: 5000 },
                ScriptStep::Tap { code: 2 },
                ScriptStep::Tap { code: 101 },
                ScriptStep::Tap { code: 101 },
            ]
        );
        // Empty lines and comments only.
        assert_eq!(parse_script("# nothing\n\n   \n"), Ok(Vec::new()));
        // Unknown key, and a duration that is not a number: named by line, no steps.
        assert!(parse_script("nope").unwrap_err().starts_with("line 1"));
        assert!(parse_script("w:soon").unwrap_err().starts_with("line 1"));
        assert!(parse_script("wait").unwrap_err().starts_with("line 1"));
        // The frame wait needs its own number: `wait_frames:0` waits for none (the step a
        // wall-clock script begins with is `wait`).
        assert!(parse_script("wait_frames").unwrap_err().starts_with("line 1"));
        assert!(parse_script("wait_frames:soon").unwrap_err().starts_with("line 1"));
        assert_eq!(parse_script("wait_frames:0"), Ok(vec![ScriptStep::WaitFrames(0)]));
        // The keys the scripts name are the codes key_event reads.
        assert_eq!(script_code("w"), Some(13));
        assert_eq!(script_code("f9"), Some(101));
        assert_eq!(script_code("up"), Some(126));
        assert_eq!(script_code("Q"), None, "names are lowercase");
    }
}

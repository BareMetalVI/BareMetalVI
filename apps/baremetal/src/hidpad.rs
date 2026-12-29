//! Steam Link's virtual Xbox pad, read through HID.
//!
//! While a Steam Link client is connected, macOS carries the client's pad as a
//! virtual Xbox 360 gamepad. `GCController.controllers` lists an
//! extended-gamepad profile for it, but the profile never reports a press or a
//! stick move, so `poll_controller` takes this reader's state when the
//! GameController snapshot is idle (#1114).

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use baremetal_hle::modules::gameinput::ControllerSnapshot;
use objc2_core_foundation::{CFBoolean, CFDictionary, CFNumber, CFRunLoop, CFString};
use objc2_io_kit::{IOHIDDevice, IOHIDManager, IOHIDValue, IOReturn};

/// HID usage pages and usages of the pad (Xbox 360 layout).
const PAGE_GENERIC_DESKTOP: u32 = 0x01;
const PAGE_BUTTON: u32 = 0x09;

/// Latest state of the virtual pad; `None` while none is attached.
static PAD: Mutex<Option<ControllerSnapshot>> = Mutex::new(None);

/// The attached virtual pad the reader follows (its address, 0 for none).
static VIRTUAL: AtomicUsize = AtomicUsize::new(0);

/// `PAD` without a panic on a poisoned lock: the callbacks never unwind.
fn pad() -> std::sync::MutexGuard<'static, Option<ControllerSnapshot>> {
    PAD.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// The virtual pad's state when one is attached.
pub(crate) fn snapshot() -> Option<ControllerSnapshot> {
    *pad()
}

/// Starts the reader on a thread of its own. Call once, from any thread.
///
/// The host's event loop is `nextEventMatchingMask:` by hand and never runs
/// the main `CFRunLoop`, so a manager scheduled there would never get a
/// callback: the reader runs its own loop instead.
pub(crate) fn start() {
    let spawned = std::thread::Builder::new()
        .name("hidpad".into())
        .spawn(read_virtual_pads);
    if let Err(error) = spawned {
        tracing::warn!(%error, "controller: HID pad reader did not start");
    }
}

/// Reads virtual gamepads on this thread's run loop until the process exits.
fn read_virtual_pads() {
    // SAFETY: the manager is created, scheduled and opened on this thread's
    // run loop; it lives for the process (forgotten below) and its callbacks
    // only touch `PAD` and `VIRTUAL`.
    unsafe {
        let manager = IOHIDManager::new(None, 0);
        let page_key = CFString::from_static_str("DeviceUsagePage");
        let usage_key = CFString::from_static_str("DeviceUsage");
        let page = CFNumber::new_i32(0x01); // Generic Desktop
        let usage = CFNumber::new_i32(0x05); // Game Pad
        let matching = CFDictionary::from_slices(&[&*page_key, &*usage_key], &[&*page, &*usage]);
        let matching: &CFDictionary = AsRef::as_ref(&*matching);
        manager.set_device_matching(Some(matching));
        manager.register_device_matching_callback(Some(device_matched), std::ptr::null_mut());
        manager.register_device_removal_callback(Some(device_removed), std::ptr::null_mut());
        let Some(run_loop) = CFRunLoop::current() else {
            tracing::warn!("controller: no run loop for the HID pad reader");
            return;
        };
        let mode = CFString::from_static_str("kCFRunLoopDefaultMode");
        manager.schedule_with_run_loop(&run_loop, &mode);
        manager.open(0);
        // The reader lives as long as the process.
        std::mem::forget(manager);
        CFRunLoop::run();
    }
}

/// Whether `device` is a virtual gamepad: Steam Link's pad carries the IOKit
/// `HIDVirtualDevice` property.
fn is_virtual(device: &IOHIDDevice) -> bool {
    let key = CFString::from_static_str("HIDVirtualDevice");
    let Some(value) = device.property(&key) else {
        return false;
    };
    if let Some(flag) = value.downcast_ref::<CFBoolean>() {
        return flag.as_bool();
    }
    value
        .downcast_ref::<CFNumber>()
        .and_then(CFNumber::as_i32)
        .is_some_and(|n| n != 0)
}

/// A gamepad appeared: a virtual one is followed through its input values.
unsafe extern "C-unwind" fn device_matched(
    _context: *mut c_void,
    _result: IOReturn,
    _sender: *mut c_void,
    device: NonNull<IOHIDDevice>,
) {
    // SAFETY: the callback receives a live device.
    unsafe {
        let device = device.as_ref();
        if !is_virtual(device) {
            return;
        }
        device.register_input_value_callback(Some(value_changed), std::ptr::null_mut());
        VIRTUAL.store(device as *const IOHIDDevice as usize, Ordering::Relaxed);
        *pad() = Some(ControllerSnapshot::default());
        tracing::info!("controller: virtual pad attached, read through HID (Steam Link)");
    }
}

/// The followed virtual pad was removed: its state is dropped.
unsafe extern "C-unwind" fn device_removed(
    _context: *mut c_void,
    _result: IOReturn,
    _sender: *mut c_void,
    device: NonNull<IOHIDDevice>,
) {
    let gone = device.as_ptr() as usize;
    if VIRTUAL.swap(0, Ordering::Relaxed) != gone {
        return;
    }
    *pad() = None;
    tracing::info!("controller: virtual pad removed");
}

/// One input value from the virtual pad.
unsafe extern "C-unwind" fn value_changed(
    _context: *mut c_void,
    result: IOReturn,
    _sender: *mut c_void,
    value: NonNull<IOHIDValue>,
) {
    if result != 0 {
        return;
    }
    // SAFETY: the callback receives a live value and its element.
    unsafe {
        let value = value.as_ref();
        let element = value.element();
        let (page, usage) = (element.usage_page(), element.usage());
        let integer = value.integer_value() as i64;
        let min = element.logical_min() as i64;
        let max = element.logical_max() as i64;
        let mut guard = pad();
        apply(
            guard.get_or_insert_with(ControllerSnapshot::default),
            page,
            usage,
            integer,
            min,
            max,
        );
    }
}

/// Applies one HID input value to `state`, in the Xbox 360 layout the virtual
/// pad reports: buttons 1-10, hat switch, sticks X/Y and Rx/Ry, triggers Z and
/// Rz.
fn apply(state: &mut ControllerSnapshot, page: u32, usage: u32, value: i64, min: i64, max: i64) {
    match (page, usage) {
        (PAGE_BUTTON, 1) => state.a = value != 0,
        (PAGE_BUTTON, 2) => state.b = value != 0,
        (PAGE_BUTTON, 3) => state.x = value != 0,
        (PAGE_BUTTON, 4) => state.y = value != 0,
        (PAGE_BUTTON, 5) => state.left_shoulder = value != 0,
        (PAGE_BUTTON, 6) => state.right_shoulder = value != 0,
        (PAGE_BUTTON, 7) => state.view = value != 0,
        (PAGE_BUTTON, 8) => state.menu = value != 0,
        (PAGE_BUTTON, 9) => state.left_stick = value != 0,
        (PAGE_BUTTON, 10) => state.right_stick = value != 0,
        (PAGE_GENERIC_DESKTOP, 0x30) => state.left_x = axis(value, min, max),
        (PAGE_GENERIC_DESKTOP, 0x31) => state.left_y = -axis(value, min, max),
        (PAGE_GENERIC_DESKTOP, 0x33) => state.right_x = axis(value, min, max),
        (PAGE_GENERIC_DESKTOP, 0x34) => state.right_y = -axis(value, min, max),
        (PAGE_GENERIC_DESKTOP, 0x32) => state.left_trigger = trigger(value, min, max),
        (PAGE_GENERIC_DESKTOP, 0x35) => state.right_trigger = trigger(value, min, max),
        (PAGE_GENERIC_DESKTOP, 0x39) => {
            let (up, down, left, right) = hat(value);
            (state.up, state.down, state.left, state.right) = (up, down, left, right);
        }
        _ => {}
    }
}

/// A stick axis from its logical range to -1.0..=1.0 around the middle.
/// HID Y grows downwards; the snapshot's Y is up positive, hence the negation.
fn axis(value: i64, min: i64, max: i64) -> f32 {
    if max <= min {
        return 0.0;
    }
    let middle = (min + max) as f64 / 2.0;
    let half = (max - min) as f64 / 2.0;
    (((value as f64 - middle) / half) as f32).clamp(-1.0, 1.0)
}

/// A trigger from its logical range to 0.0..=1.0.
fn trigger(value: i64, min: i64, max: i64) -> f32 {
    if max <= min {
        return 0.0;
    }
    (((value - min) as f64 / (max - min) as f64) as f32).clamp(0.0, 1.0)
}

/// The hat switch's direction: 0 is up, then clockwise; 8 (or anything else)
/// is centred.
fn hat(value: i64) -> (bool, bool, bool, bool) {
    match value {
        0 => (true, false, false, false),
        1 => (true, false, false, true),
        2 => (false, false, false, true),
        3 => (false, true, false, true),
        4 => (false, true, false, false),
        5 => (false, true, true, false),
        6 => (false, false, true, false),
        7 => (true, false, true, false),
        _ => (false, false, false, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buttons_follow_the_xbox_360_usages() {
        let mut s = ControllerSnapshot::default();
        apply(&mut s, PAGE_BUTTON, 1, 1, 0, 1);
        apply(&mut s, PAGE_BUTTON, 6, 1, 0, 1);
        apply(&mut s, PAGE_BUTTON, 8, 1, 0, 1);
        assert!(s.a && s.right_shoulder && s.menu);
        assert!(!s.b && !s.x && !s.y && !s.left_shoulder && !s.view);
        apply(&mut s, PAGE_BUTTON, 1, 0, 0, 1);
        apply(&mut s, PAGE_BUTTON, 6, 0, 0, 1);
        apply(&mut s, PAGE_BUTTON, 8, 0, 0, 1);
        assert_eq!(s, ControllerSnapshot::default());
    }

    #[test]
    fn sticks_centre_and_keep_up_positive() {
        let mut s = ControllerSnapshot::default();
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x30, 128, 0, 255);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x31, 128, 0, 255);
        assert!(s.left_x.abs() < 0.02 && s.left_y.abs() < 0.02);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x30, 255, 0, 255);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x31, 255, 0, 255); // down on the wire
        assert!((s.left_x - 1.0).abs() < 0.02);
        assert!((s.left_y + 1.0).abs() < 0.02);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x33, 0, 0, 255);
        assert!((s.right_x + 1.0).abs() < 0.02);
    }

    #[test]
    fn triggers_run_from_zero_to_one() {
        let mut s = ControllerSnapshot::default();
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x32, 0, 0, 255);
        assert_eq!(s.left_trigger, 0.0);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x32, 255, 0, 255);
        assert_eq!(s.left_trigger, 1.0);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x35, 128, 0, 255);
        assert!((s.right_trigger - 0.502).abs() < 0.01);
    }

    #[test]
    fn hat_directions_and_centre() {
        let mut s = ControllerSnapshot::default();
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x39, 0, 0, 7);
        assert!(s.up && !s.down && !s.left && !s.right);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x39, 3, 0, 7);
        assert!(s.down && s.right && !s.up && !s.left);
        apply(&mut s, PAGE_GENERIC_DESKTOP, 0x39, 8, 0, 7);
        assert!(!s.up && !s.down && !s.left && !s.right);
    }

    #[test]
    fn other_usages_are_ignored() {
        let mut s = ControllerSnapshot::default();
        apply(&mut s, 0x0c, 0xe9, 1, 0, 1);
        apply(&mut s, PAGE_BUTTON, 20, 1, 0, 1);
        assert_eq!(s, ControllerSnapshot::default());
    }
}

//! The stand-in pad from the controls file's bindings (`BAREMETAL_CONTROLS_FILE`, #1245). Ported from the Silvex
//! engine (GPL-3.0-or-later, see NOTICE.md), where the pc layout follows earlier GPL-3.0-or-later projects. The
//! bindings are [`super::bind`]'s. What depends on the title (the wheel, the pilot's seat, the map) is told by the
//! host ([`super::title_state_from`]) and used only with the option `title_modes`, which the pc layout sets.
//!
//! In the pc layout:
//! - At the wheel: W / S are gas / brake, A / D steer, Space the handbrake, Shift / Ctrl lean, the left button RB,
//!   N horn, Q radio, H headlights. F5 switches the on-foot keys back on and off.
//! - In a plane or helicopter: the `flight_*` keys.
//! - 1 to 8, top row or keypad: opens the weapon wheel, points at that slot and lets go.
//! - While Tab holds the wheel open the mouse points the stick, and it stays where you leave it.
//! - Held, the drag keys give a stick to the mouse (puzzles).
//! - On the map the mouse pans, the wheel zooms, left click is A, right click A at the cursor, middle click X.
//!
//! - The mouse turns the camera itself ([`super::camera`], option `mouse_camera`) where the host knows the build.
//!
//! Not ported: the aim zoom, which changes the title's field of view.

use std::sync::LazyLock;

use super::bind::Bindings;
use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

/// The title as the last input poll saw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Title {
    /// In the driver's seat of a car, boat or bike (not an aircraft).
    pub driving: bool,
    /// In the pilot's seat of a plane or helicopter.
    pub flying: bool,
    /// The world map is open.
    pub map: bool,
    /// Holding no weapon.
    pub unarmed: bool,
    /// Not in the front end or a pause menu.
    pub playing: bool,
}

impl Default for Title {
    /// In play and on foot: what holds when nothing is known of the title.
    fn default() -> Self {
        Title {
            driving: false,
            flying: false,
            map: false,
            unarmed: false,
            playing: true,
        }
    }
}

const MOUSE_LEFT: u8 = 0x01;
const MOUSE_RIGHT: u8 = 0x02;
const MOUSE_MIDDLE: u8 = 0x04;
const F5: u8 = 0x74;
const BRACKET_LEFT: u8 = 0xDB;
const BRACKET_RIGHT: u8 = 0xDD;

/// (action, buttons), on foot.
const BUTTONS: &[(&str, u32)] = &[
    ("menu", MENU),
    ("pause", MENU),
    ("view", VIEW),
    ("map", VIEW),
    ("sprint", A),
    ("confirm", A),
    ("jump", X),
    ("melee", X),
    ("reload", B),
    ("cancel", B),
    ("enter_vehicle", Y),
    ("interact", RIGHT),
    ("weapon_wheel", LEFT_SHOULDER),
    ("cover", RIGHT_SHOULDER),
    ("crouch", LEFT_STICK),
    ("look_behind", RIGHT_STICK),
    ("focus", LEFT_STICK | RIGHT_STICK),
    ("dpad_up", UP),
    ("dpad_down", DOWN),
    ("dpad_left", LEFT),
    ("dpad_right", RIGHT),
];

/// The wheel's slot a digit asks for, 0 to 7: the top row or the keypad.
fn slot_of(vk: u8) -> Option<usize> {
    match vk {
        b'1'..=b'8' => Some(usize::from(vk - b'1')),
        0x61..=0x68 => Some(usize::from(vk - 0x61)),
        _ => None,
    }
}

const DEFAULT_SLOTS: [f32; 8] = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0];

fn parse_slots(value: Option<&str>) -> [f32; 8] {
    let mut slots = DEFAULT_SLOTS;
    for (slot, text) in slots.iter_mut().zip(value.unwrap_or_default().split(',')) {
        if let Ok(v) = text.trim().parse::<f32>()
            && v.is_finite()
        {
            *slot = v;
        }
    }
    slots
}

static SLOTS: LazyLock<[f32; 8]> = LazyLock::new(|| parse_slots(None));

/// Times of a number key's run, in µs from the press: the wheel opens, then the stick points, then LB is let go,
/// then the stick.
const POINT_AT: u64 = 200_000;
const RELEASE_AT: u64 = 500_000;
const DONE_AT: u64 = 580_000;

/// What one notch of the scroll wheel does to the aim zoom, and the most it zooms.
const ZOOM_STEP: f32 = 1.25;
const ZOOM_MOST: f32 = 4.0;

/// Mouse counts from the wheel's centre to a full stick.
const WHEEL_RANGE: f32 = 120.0;
/// Mouse counts per poll that are a full stick on the map and in flight.
const PAN_RANGE: f32 = 12.0;
/// A click on the map: the left button let go within this (microseconds) of going down, the mouse moved at most
/// MAP_CLICK_SLOP points; its A is held for MAP_CLICK_HOLD.
const MAP_CLICK_MOST: u64 = 300_000;
const MAP_CLICK_SLOP: f32 = 6.0;
const MAP_CLICK_HOLD: u64 = 120_000;
/// A drag's least stick (past the dead zone) and the share of PAN_RANGE each poll pays out.
const MAP_PAN_LEAST: f32 = 0.25;
const MAP_PAN_PAY: f32 = 0.35;

/// Mouse counts from the flying stick's centre to full, and how fast it returns there, in µs.
const FLY_RANGE: f32 = 150.0;
const FLY_RETURN: f32 = 350_000.0;

/// What a poll asks of the mouse look.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Look {
    /// The camera does not turn: the mouse is on the wheel, a stick or the map.
    pub paused: bool,
    /// The camera's speed, over the settings menu's.
    pub speed: f32,
    /// How far the scroll wheel has zoomed the aim; 0 or 1 not at all.
    pub zoom: f32,
}

#[derive(Default)]
pub(super) struct Play {
    pub(super) bindings: Bindings,
    /// The keys held at the last poll.
    last: Vec<u8>,
    /// The number key's run: its slot and when it began.
    run: Option<(usize, u64)>,
    /// Where the mouse has put the stick while Tab holds the wheel.
    wheel: (f32, f32),
    /// Where each drag has put its stick.
    left_drag: Option<(f32, f32)>,
    right_drag: Option<(f32, f32)>,
    /// F5: the on-foot keys at the wheel and in the pilot's seat.
    on_foot_keys: bool,
    /// The aim zoom the scroll wheel has set; 0 not aiming.
    zoom: f32,
    /// What the menu key (Escape) means while it is held, fixed when it went down: `Some(true)` is back
    /// (B), as it went down in a menu or on the map; `Some(false)` the Menu button, as in play.
    menu_back: Option<bool>,
    /// On the map: when the left button went down and how far the mouse has gone since (a drag pans, a short
    /// click with little travel is A), and until when a click's A is held.
    map_drag: Option<(u64, f32)>,
    map_click_until: u64,
    /// The drag's travel not yet given to the stick (mouse points), so a drag moves the map steadily.
    map_pan: (f32, f32),
    /// Where the mouse has put the flying stick, and when.
    fly: ((f32, f32), u64),
    /// Where the mouse has turned the sticks while `spin` is held; `None` until it moves in this hold.
    spin: Option<(f32, f32)>,
}

/// A stick from a place in the unit square: its direction, past the title's dead zone.
fn past_dead_zone((x, y): (f32, f32)) -> (f32, f32) {
    let len = x.hypot(y);
    if len < 0.02 {
        return (0.0, 0.0);
    }
    let out = 0.24 + 0.76 * len.min(1.0);
    (x / len * out, y / len * out)
}

impl Play {
    pub(super) fn with(bindings: Bindings) -> Play {
        Play {
            bindings,
            ..Default::default()
        }
    }

    fn travel(from: (f32, f32), motion: (f32, f32), range: f32) -> (f32, f32) {
        let (x, y) = (from.0 + motion.0 / range, from.1 - motion.1 / range);
        let len = x.hypot(y);
        if len > 1.0 {
            (x / len, y / len)
        } else {
            (x, y)
        }
    }

    /// The pad from the keys and mouse buttons `down`, the mouse's travel `motion` since the last poll, and `pad`
    /// as the mouse left it (the look's right stick; the scroll wheel as d-pad left / right).
    pub(super) fn apply(
        &mut self,
        mut pad: PadState,
        down: &[u8],
        title: Title,
        motion: (f32, f32),
        now: u64,
    ) -> (PadState, Look) {
        let title = if self.bindings.option("title_modes") != 0.0 {
            title
        } else {
            Title::default()
        };
        let pressed = |vk: u8| down.contains(&vk) && !self.last.contains(&vk);
        if pressed(F5) {
            self.on_foot_keys = !self.on_foot_keys;
        }
        for (vk, factor) in [(BRACKET_LEFT, 1.0 / 1.15), (BRACKET_RIGHT, 1.15)] {
            if pressed(vk) && self.bindings.layout == super::bind::Layout::Pc {
                let speed = (self.bindings.option("sensitivity") * factor).clamp(0.05, 10.0);
                self.bindings.set_option("sensitivity", speed);
                tracing::info!(speed, "controls: mouse look speed");
            }
        }
        let digits: Vec<usize> = down
            .iter()
            .filter(|&&vk| pressed(vk))
            .filter_map(|&vk| slot_of(vk))
            .collect();
        self.last = down.to_vec();

        // Escape is back (B) in the menus and on the map, and the Menu button (pause) in play. What it means is
        // taken when it goes down, so the press that opens the pause menu does not go on to close it.
        if !self.bindings.held("menu", down) {
            self.menu_back = None;
        } else if self.menu_back.is_none() {
            self.menu_back = Some(title.map || !title.playing);
        }
        let menu_back = self.menu_back == Some(true);
        let map = &self.bindings;
        let held = |action: &str| map.held(action, down);
        let value = |action: &str| f32::from(u8::from(map.held(action, down)));
        let axis = |plus: &str, minus: &str| value(plus) - value(minus);
        let scroll = pad.buttons & (LEFT | RIGHT);
        pad.buttons &= !(LEFT | RIGHT);
        let mouse_stick = (pad.right_x, pad.right_y);

        let flying = title.flying && !self.on_foot_keys;
        let modes = map.option("title_modes") != 0.0;
        let driving = title.driving && !self.on_foot_keys && map.option("keyboard_driving") != 0.0;
        let tab = modes && held("weapon_wheel");
        let mut look = Look {
            paused: false,
            speed: map.option("sensitivity"),
            zoom: 1.0,
        };

        if title.map {
            // The mouse pans, the wheel zooms, the buttons are A / B / X.
            let mut buttons = 0;
            for &(action, bits) in BUTTONS {
                let bits = if action == "menu" && menu_back {
                    B
                } else {
                    bits
                };
                // Keep the gameplay-only reload binding out of the map.
                if action == "reload" {
                    continue;
                }
                // The mouse's own bindings give way to the map's.
                if map
                    .keys(action)
                    .iter()
                    .any(|&vk| vk > MOUSE_MIDDLE + 2 && down.contains(&vk))
                {
                    buttons |= bits;
                }
            }
            // As on a web map: the right button places the waypoint (A at the map's cursor), the middle one is X;
            // Escape and Backspace go back.
            for (vk, bits) in [(MOUSE_RIGHT, A), (MOUSE_MIDDLE, X)] {
                if down.contains(&vk) {
                    buttons |= bits;
                }
            }
            // The left button held drags the map; let go soon after going down, with the mouse hardly moved, it is
            // a click: A (a waypoint, a pick). The mouse moved with no button held leaves the map where it is.
            let left = down.contains(&MOUSE_LEFT);
            match (left, self.map_drag) {
                (true, None) => self.map_drag = Some((now, motion.0.hypot(motion.1))),
                (true, Some((since, moved))) => {
                    self.map_drag = Some((since, moved + motion.0.hypot(motion.1)))
                }
                (false, Some((since, moved))) => {
                    if now.saturating_sub(since) <= MAP_CLICK_MOST && moved < MAP_CLICK_SLOP {
                        self.map_click_until = now + MAP_CLICK_HOLD;
                    }
                    self.map_drag = None;
                }
                (false, None) => {}
            }
            if now < self.map_click_until {
                buttons |= A;
            }
            // The drag's travel is stored and paid out over the next polls: each poll's stick is the stored travel
            // over PAN_RANGE (never under MAP_PAN_LEAST, the stick's dead zone, and never over 1), and that poll
            // pays MAP_PAN_PAY of a range. Letting go stops the map.
            let (pan_x, pan_y) = if left {
                let speed = map.option("map_drag_speed").clamp(0.1, 5.0);
                let most = PAN_RANGE * 3.0;
                let pan = |stored: &mut f32, moved: f32| {
                    *stored = (*stored + moved * speed).clamp(-most, most);
                    let mut stick = (*stored / PAN_RANGE).clamp(-1.0, 1.0);
                    if stored.abs() < 0.5 {
                        stick = 0.0;
                    } else if stick.abs() < MAP_PAN_LEAST {
                        stick = MAP_PAN_LEAST.copysign(stick);
                    }
                    let paid = stick * PAN_RANGE * MAP_PAN_PAY;
                    *stored = if paid.abs() >= stored.abs() {
                        0.0
                    } else {
                        *stored - paid
                    };
                    stick
                };
                let (mut x, mut y) = self.map_pan;
                let out = (pan(&mut x, motion.0), -pan(&mut y, motion.1));
                self.map_pan = (x, y);
                out
            } else {
                self.map_pan = (0.0, 0.0);
                (0.0, 0.0)
            };
            let out = PadState {
                buttons,
                right_trigger: f32::from(u8::from(scroll & LEFT != 0)),
                left_trigger: f32::from(u8::from(scroll & RIGHT != 0)),
                left_x: (axis("move_right", "move_left") - pan_x).clamp(-1.0, 1.0),
                left_y: (axis("move_up", "move_down") - pan_y).clamp(-1.0, 1.0),
                ..Default::default()
            };
            return (
                out,
                Look {
                    paused: true,
                    ..look
                },
            );
        }

        // The keys a mode takes from their on-foot actions.
        let mut claimed: Vec<u8> = Vec::new();
        let claim = |claimed: &mut Vec<u8>, actions: &[&str]| {
            for action in actions {
                claimed.extend_from_slice(map.keys(action));
            }
        };
        if flying {
            claim(
                &mut claimed,
                &[
                    "flight_throttle_up",
                    "flight_throttle_down",
                    "flight_yaw_left",
                    "flight_yaw_right",
                    "flight_pitch_down",
                    "flight_pitch_up",
                    "flight_roll_left",
                    "flight_roll_right",
                    "flight_fire",
                    "flight_gear",
                ],
            );
        } else if driving && !tab {
            claim(
                &mut claimed,
                &[
                    "handbrake",
                    "horn",
                    "radio_wheel",
                    "headlights",
                    "drive_gas",
                    "drive_brake",
                    "drive_left",
                    "drive_right",
                ],
            );
            claimed.extend([0xA0, 0xA1, 0xA2, 0xA3]); // Shift / Ctrl lean
        }

        let mut buttons = 0;
        for &(action, bits) in BUTTONS {
            let bits = if action == "menu" && menu_back {
                B
            } else {
                bits
            };
            // The phone and other overlays keep playing=true. Always send the
            // cancel binding shown by the B prompt, even behind the wheel.
            if action == "reload" && !title.playing {
                continue;
            }
            if map
                .keys(action)
                .iter()
                .any(|vk| down.contains(vk) && !claimed.contains(vk))
            {
                buttons |= bits;
            }
        }
        // The scroll wheel cycles weapons; over the open wheel it can turn its pages instead.
        let mut scroll = scroll;
        if map.option("wheel_invert") != 0.0 {
            scroll = (if scroll & LEFT != 0 { RIGHT } else { 0 })
                | (if scroll & RIGHT != 0 { LEFT } else { 0 });
        }
        if tab && map.option("wheel_radial_panels") != 0.0 {
            scroll = (if scroll & LEFT != 0 { LEFT_SHOULDER } else { 0 })
                | (if scroll & RIGHT != 0 {
                    RIGHT_SHOULDER
                } else {
                    0
                });
        }
        // Aiming on foot, the wheel zooms the camera instead of changing weapon; letting go of aim ends it.
        if held("aim_key") && !driving && !flying && !tab && map.option("scroll_zoom") != 0.0 {
            let mut zoom = self.zoom.max(1.0);
            if scroll != 0 {
                zoom *= if scroll & LEFT != 0 {
                    ZOOM_STEP
                } else {
                    1.0 / ZOOM_STEP
                };
                scroll = 0;
            }
            self.zoom = zoom.clamp(1.0, ZOOM_MOST);
            look.zoom = self.zoom;
            // Turn slower the closer the view.
            look.speed /= self.zoom;
        } else {
            self.zoom = 0.0;
        }
        if map.option("wheel_shoulders") != 0.0 {
            scroll = (if scroll & LEFT != 0 { LEFT_SHOULDER } else { 0 })
                | (if scroll & RIGHT != 0 {
                    RIGHT_SHOULDER
                } else {
                    0
                });
        }
        buttons |= scroll;

        let walking = !driving && !flying && held("walk");
        let walk = if walking {
            map.option("walk_scale").clamp(0.1, 0.95)
        } else {
            1.0
        };
        let mut out = PadState {
            buttons,
            left_trigger: value("aim_key"),
            right_trigger: value("shoot_key"),
            left_x: axis("move_right", "move_left") * walk,
            left_y: axis("move_up", "move_down") * walk,
            right_x: mouse_stick.0,
            right_y: if map.option("invert_y") != 0.0 {
                -mouse_stick.1
            } else {
                mouse_stick.1
            },
        };
        // With the mouse flying, I / J / K / L are neither the camera nor the stick.
        let mouse_flies = map.option("flight_mouse") != 0.0;
        let free: Vec<u8> = down
            .iter()
            .copied()
            .filter(|vk| !(mouse_flies && b"IJKL".contains(vk)))
            .collect();
        let free_value = |action: &str| f32::from(u8::from(map.held(action, &free)));
        let free_axis = |plus: &str, minus: &str| free_value(plus) - free_value(minus);
        let right_keys = (
            free_axis("right_stick_right", "right_stick_left"),
            free_axis("right_stick_up", "right_stick_down"),
        );
        if !flying && right_keys != (0.0, 0.0) {
            (out.right_x, out.right_y) = right_keys;
        }
        if held("soft_trigger") {
            let scale = map.option("soft_trigger_scale").clamp(0.05, 1.0);
            out.left_trigger *= scale;
            out.right_trigger *= scale;
        }
        if out.left_trigger > 0.5 {
            look.speed *= map.option("ads_sensitivity").clamp(0.1, 2.0);
        }
        if map.option("lmb_melee") != 0.0
            && title.unarmed
            && !driving
            && !flying
            && down.contains(&MOUSE_LEFT)
        {
            out.buttons |= X;
        }

        if flying {
            out.right_trigger =
                value("flight_throttle_up").max(f32::from(u8::from(down.contains(&MOUSE_LEFT))));
            out.left_trigger =
                value("flight_throttle_down").max(f32::from(u8::from(down.contains(&MOUSE_RIGHT))));
            out.left_x = free_axis("flight_roll_right", "flight_roll_left");
            // Forward (stick up) is nose down.
            out.left_y = free_axis("flight_pitch_down", "flight_pitch_up");
            for (action, bits) in [
                ("flight_yaw_left", X),
                ("flight_yaw_right", B),
                ("flight_fire", RIGHT_SHOULDER),
                ("flight_gear", LEFT_STICK),
            ] {
                if held(action) {
                    out.buttons |= bits;
                }
            }
            // The mouse is a stick that springs back: pulled down (towards the player) it raises the nose. With
            // the look-around key held it moves the camera instead.
            if mouse_flies && !held("right_stick_mouse") {
                let (at, since) = self.fly;
                let kept = (-(now.saturating_sub(since) as f32) / FLY_RETURN).exp();
                let place = Self::travel((at.0 * kept, at.1 * kept), motion, FLY_RANGE);
                self.fly = (place, now);
                let (x, y) = past_dead_zone(place);
                out.left_x = (out.left_x + x).clamp(-1.0, 1.0);
                out.left_y = (out.left_y + y).clamp(-1.0, 1.0);
                (out.right_x, out.right_y) = (0.0, 0.0);
                look.paused = true;
            } else {
                self.fly = ((0.0, 0.0), now);
            }
        } else if driving && !tab {
            // W / S drive by default. Optional drive bindings supplement the movement keys.
            if down.contains(&MOUSE_LEFT) {
                out.buttons |= RIGHT_SHOULDER;
            }
            out.right_trigger = value("move_up").max(value("drive_gas"));
            out.left_trigger = value("move_down").max(value("drive_brake"));
            out.left_x = (out.left_x + axis("drive_right", "drive_left")).clamp(-1.0, 1.0);
            out.left_y = f32::from(
                i8::from(down.contains(&0xA0) || down.contains(&0xA1))
                    - i8::from(down.contains(&0xA2) || down.contains(&0xA3)),
            );
            for (action, bits) in [
                ("handbrake", A),
                ("horn", LEFT_STICK),
                ("radio_wheel", LEFT),
                ("headlights", X),
            ] {
                if held(action) {
                    out.buttons |= bits;
                }
            }
        }

        // Shift + C is a prompt of its own (both sticks pressed), also where Shift leans or does nothing.
        if held("crouch") && held("look_behind") {
            out.buttons |= LEFT_STICK | RIGHT_STICK;
        }

        // Drags: a held key's stick follows the mouse and stays where it is left.
        let range = map.option("stick_drag_range").clamp(50.0, 5000.0);
        let (drag_left, drag_right) = (held("left_stick_drag"), held("right_stick_drag"));
        self.left_drag =
            drag_left.then(|| Self::travel(self.left_drag.unwrap_or_default(), motion, range));
        self.right_drag =
            drag_right.then(|| Self::travel(self.right_drag.unwrap_or_default(), motion, range));
        if let Some(place) = self.left_drag {
            (out.left_x, out.left_y) = past_dead_zone(place);
            (out.right_x, out.right_y) = (0.0, 0.0);
            look.paused = true;
        }
        if let Some(place) = self.right_drag {
            (out.right_x, out.right_y) = past_dead_zone(place);
            look.paused = true;
        }
        if held("right_stick_mouse") {
            look.paused = true;
        }

        if tab {
            self.run = None;
            self.wheel = Self::travel(self.wheel, motion, WHEEL_RANGE);
            if right_keys == (0.0, 0.0) {
                let (x, y) = self.wheel;
                let len = x.hypot(y);
                (out.right_x, out.right_y) = if len > 0.25 {
                    (x / len, y / len)
                } else {
                    (0.0, 0.0)
                };
            }
            look.paused = true;
            return (out, look);
        }
        self.wheel = (0.0, 0.0);

        if !flying
            && map.option("number_keys") != 0.0
            && title.playing
            && let Some(&slot) = digits.first()
        {
            self.run = Some((slot, now));
        }
        if let Some((slot, since)) = self.run {
            let at = now.saturating_sub(since);
            if at >= DONE_AT {
                self.run = None;
            } else {
                if at < RELEASE_AT {
                    out.buttons |= LEFT_SHOULDER;
                }
                let angle = SLOTS[slot].to_radians();
                (out.right_x, out.right_y) = if at >= POINT_AT {
                    (angle.sin(), angle.cos())
                } else {
                    (0.0, 0.0)
                };
                look.paused = true;
            }
        }
        // `spin` held (V): the sticks pushed towards each other (left right, right left), whatever seat the player is in,
        // for the hotwire prompt's two gauges, which the keys cannot do at the wheel
        // (W / S are the triggers there) and the mouse cannot do while it turns the camera.
        // A break-in's single gauge fills as the right stick is turned. With the mouse moving while `spin` is held,
        // `spin` is the right stick's drag (as `right_stick_drag`): the stick follows the mouse and stays where it is
        // left, and the left stick stays the movement keys' (moving it walks away from the door).
        if held("spin") {
            if motion != (0.0, 0.0) || self.spin.is_some() {
                let range = map.option("stick_drag_range").clamp(50.0, 5000.0);
                let place = Self::travel(self.spin.unwrap_or_default(), motion, range);
                self.spin = Some(place);
                (out.right_x, out.right_y) = past_dead_zone(place);
            } else {
                // The hotwire's two gauges fill with the sticks pushed towards each other and held: the left one
                // right, the right one left (`spin_flip` swaps them).
                let x = if map.option("spin_flip") != 0.0 {
                    -1.0
                } else {
                    1.0
                };
                (out.left_x, out.left_y) = (x, 0.0);
                (out.right_x, out.right_y) = (-x, 0.0);
            }
            look.paused = true;
        } else {
            self.spin = None;
        }
        (out, look)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOOT: Title = Title {
        driving: false,
        flying: false,
        map: false,
        unarmed: false,
        playing: true,
    };
    const WHEEL: Title = Title {
        driving: true,
        ..FOOT
    };
    const PILOT: Title = Title {
        flying: true,
        ..FOOT
    };
    const MAP: Title = Title { map: true, ..FOOT };

    /// The pc layout, with the aim zoom its tests are about.
    fn pc_bindings(text: &str) -> Bindings {
        Bindings::parse(&format!("layout = pc\nscroll_zoom = 1\n{text}"))
    }

    fn pc() -> Play {
        Play {
            bindings: pc_bindings(""),
            ..Default::default()
        }
    }

    #[test]
    fn the_classic_layout_presses_one_control_a_key_whatever_the_title_shows() {
        let mut play = Play::default();
        let notch = PadState {
            buttons: LEFT,
            ..Default::default()
        };
        for title in [
            FOOT,
            WHEEL,
            PILOT,
            MAP,
            Title {
                playing: false,
                ..FOOT
            },
        ] {
            // Z aims, the right button shoots, W walks, Q is LB with the mouse still the camera, Esc is B.
            let down = [b'Z', MOUSE_RIGHT, b'W', b'Q', 0x1B, b'3'];
            let mouse = PadState {
                right_x: 0.5,
                ..notch
            };
            let (pad, _) = play.apply(mouse, &down, title, (40.0, 0.0), 1_000_000);
            assert_eq!(pad.buttons, LEFT_SHOULDER | B, "{title:?}");
            assert_eq!(
                (pad.left_trigger, pad.right_trigger, pad.left_y, pad.right_x),
                (1.0, 1.0, 1.0, 0.5)
            );
        }
    }

    fn poll(down: &[u8], title: Title) -> (PadState, Look) {
        pc().apply(PadState::default(), down, title, (0.0, 0.0), 0)
    }

    #[test]
    fn v_pushes_the_sticks_together_even_at_the_wheel() {
        let driver = Title {
            driving: true,
            ..FOOT
        };
        let mut play = pc();
        // Held: the left stick right, the right stick left, all the time.
        for t in [0, 350_000] {
            let (pad, look) = play.apply(PadState::default(), b"V", driver, (0.0, 0.0), t);
            assert!(look.paused);
            assert_eq!(
                (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
                (1.0, 0.0, -1.0, 0.0)
            );
        }
        let (pad, _) = play.apply(PadState::default(), &[], driver, (0.0, 0.0), 400_000);
        assert_eq!((pad.left_x, pad.right_x, pad.right_y), (0.0, 0.0, 0.0));
        // V no longer changes the view; M does.
        assert_eq!(poll(b"V", FOOT).0.buttons & VIEW, 0);
        assert_eq!(poll(b"M", FOOT).0.buttons & VIEW, VIEW);
    }

    #[test]
    fn v_with_the_mouse_moving_drags_the_right_stick_as_r_does() {
        let mut play = pc();
        // Held still, V pushes the sticks together (the hotwire).
        let (pad, _) = play.apply(PadState::default(), b"V", FOOT, (0.0, 0.0), 0);
        assert_eq!((pad.left_x, pad.right_x), (1.0, -1.0));
        // With the mouse moving, V is R's drag: the right stick follows, the left one is left alone.
        let (pad, look) = play.apply(PadState::default(), b"V", FOOT, (0.0, -1000.0), 8_000);
        let (r, _) = pc().apply(PadState::default(), b"R", FOOT, (0.0, -1000.0), 8_000);
        assert!(look.paused);
        assert_eq!((pad.left_x, pad.left_y), (0.0, 0.0));
        assert_eq!((pad.right_x, pad.right_y), (r.right_x, r.right_y));
        assert!(pad.right_y > 0.9);
        // Still, it stays where it was left; let go, and the next hold starts as the hotwire's again.
        let (still, _) = play.apply(PadState::default(), b"V", FOOT, (0.0, 0.0), 24_000);
        assert_eq!((still.right_x, still.right_y), (pad.right_x, pad.right_y));
        play.apply(PadState::default(), &[], FOOT, (0.0, 0.0), 32_000);
        let (pad, _) = play.apply(PadState::default(), b"V", FOOT, (0.0, 0.0), 40_000);
        assert_eq!((pad.left_x, pad.right_x), (1.0, -1.0));
    }

    #[test]
    fn backspace_matches_the_b_prompt_even_during_gameplay() {
        let menu = Title {
            playing: false,
            ..FOOT
        };
        for title in [menu, MAP, FOOT, WHEEL, PILOT] {
            assert_eq!(poll(&[0x08], title).0.buttons, B);
            assert_eq!(poll(b"Y", title).0.buttons, 0);
        }
        assert_eq!(poll(&[0xA2], menu).0.buttons, 0);
        assert_eq!(poll(&[0xA2], MAP).0.buttons, 0);
    }

    #[test]
    fn escape_pauses_in_play_and_goes_back_in_menus_and_on_the_map() {
        const ESC: u8 = 0x1B;
        let menu = Title {
            playing: false,
            ..FOOT
        };
        assert_eq!(poll(&[ESC], FOOT).0.buttons & (MENU | B), MENU);
        assert_eq!(poll(&[ESC], menu).0.buttons & (MENU | B), B);
        assert_eq!(poll(&[ESC], MAP).0.buttons & (MENU | B), B);
        // Held from play into the pause menu it opened, it stays the Menu button until let go.
        let mut play = pc();
        let first = play
            .apply(PadState::default(), &[ESC], FOOT, (0.0, 0.0), 0)
            .0
            .buttons;
        let held = play
            .apply(PadState::default(), &[ESC], menu, (0.0, 0.0), 16)
            .0
            .buttons;
        assert_eq!((first & (MENU | B), held & (MENU | B)), (MENU, MENU));
        play.apply(PadState::default(), &[], menu, (0.0, 0.0), 32);
        let again = play
            .apply(PadState::default(), &[ESC], menu, (0.0, 0.0), 48)
            .0
            .buttons;
        assert_eq!(again & (MENU | B), B);
    }

    #[test]
    fn on_foot_the_mouse_buttons_are_the_triggers_and_shift_sprints() {
        let (pad, look) = poll(&[b'W', 0xA0, MOUSE_LEFT, MOUSE_RIGHT], FOOT);
        assert_eq!(
            (pad.left_y, pad.right_trigger, pad.left_trigger, pad.buttons),
            (1.0, 1.0, 1.0, LEFT_STICK)
        );
        assert!(!look.paused);
    }

    #[test]
    fn at_the_wheel_w_and_s_are_the_triggers_and_the_left_button_shoots() {
        let (pad, _) = poll(&[b'W', b'A', 0xA0, 0x20, MOUSE_LEFT], WHEEL);
        assert_eq!(
            (pad.right_trigger, pad.left_trigger, pad.left_x, pad.left_y),
            (1.0, 0.0, -1.0, 1.0)
        );
        assert_eq!(pad.buttons, A | RIGHT_SHOULDER);
        let (pad, _) = poll(b"SN", WHEEL);
        assert_eq!(
            (pad.right_trigger, pad.left_trigger, pad.left_y, pad.buttons),
            (0.0, 1.0, 0.0, LEFT_STICK)
        );
    }

    #[test]
    fn in_the_pilots_seat_the_keypad_flies_and_opens_no_wheel() {
        let (pad, _) = poll(&[b'W', 0x68, 0x64], PILOT);
        assert_eq!(
            (pad.right_trigger, pad.left_x, pad.left_y, pad.buttons),
            (1.0, -1.0, 1.0, 0)
        );
    }

    #[test]
    fn on_the_map_a_drag_pans_and_a_click_is_a() {
        let mut play = pc();
        let mut at = |down: &[u8], motion: (f32, f32), t: u64| {
            play.apply(PadState::default(), down, MAP, motion, t)
        };
        // The mouse alone moves nothing.
        let (pad, look) = at(&[], (6.0, 0.0), 0);
        assert_eq!((pad.buttons, pad.left_x), (0, 0.0));
        assert!(look.paused);
        // Held and moved: the map is dragged, no A; a small move still gets past the dead zone, and the stored
        // travel keeps paying out while the button is held.
        let (pad, _) = at(&[MOUSE_LEFT], (6.0, 0.0), 10_000);
        assert_eq!((pad.buttons & A, pad.left_x), (0, -0.5));
        let (pad, _) = at(&[MOUSE_LEFT], (1.0, 0.0), 20_000);
        assert!(pad.left_x <= -0.25, "{}", pad.left_x);
        let (pad, _) = at(&[MOUSE_LEFT], (0.0, 0.0), 30_000);
        assert!(pad.left_x < 0.0);
        let (pad, _) = at(&[MOUSE_LEFT], (6.0, 0.0), 50_000);
        assert!(pad.left_x < 0.0);
        // Let go after a drag: no A.
        assert_eq!(at(&[], (0.0, 0.0), 80_000).0.buttons & A, 0);
        // A short click with no travel: A for a moment.
        at(&[MOUSE_LEFT], (0.0, 0.0), 1_000_000);
        assert_eq!(at(&[], (0.0, 0.0), 1_100_000).0.buttons & A, A);
        assert_eq!(at(&[], (0.0, 0.0), 1_150_000).0.buttons & A, A);
        assert_eq!(at(&[], (0.0, 0.0), 1_300_000).0.buttons & A, 0);
        // The right button places the waypoint: A, not back.
        assert_eq!(
            at(&[MOUSE_RIGHT], (0.0, 0.0), 2_000_000).0.buttons & (A | B),
            A
        );
    }

    #[test]
    fn a_number_key_opens_the_wheel_points_and_lets_go() {
        for vk in [b'3', 0x63] {
            let mut play = pc();
            let mut at = |t: u64, down: &[u8]| {
                let (pad, look) = play.apply(PadState::default(), down, FOOT, (0.0, 0.0), t);
                (
                    look.paused,
                    pad.buttons & LEFT_SHOULDER != 0,
                    pad.right_x,
                    pad.right_y.abs(),
                )
            };
            assert_eq!(at(0, &[vk]), (true, true, 0.0, 0.0));
            let (paused, lb, x, y) = at(POINT_AT, &[]);
            assert!(
                paused && lb && (x - 1.0).abs() < 1e-6 && y < 1e-6,
                "slot 3 is to the right"
            );
            let (paused, lb, x, _) = at(RELEASE_AT, &[]);
            assert!(paused && !lb && x > 0.99);
            assert_eq!(at(DONE_AT, &[]), (false, false, 0.0, 0.0));
        }
    }

    #[test]
    fn a_number_key_does_nothing_in_a_menu() {
        let (pad, _) = poll(
            b"1",
            Title {
                playing: false,
                ..FOOT
            },
        );
        assert_eq!(pad.buttons, 0);
    }

    #[test]
    fn with_tab_held_the_stick_stays_where_the_mouse_left_it() {
        let mut play = pc();
        play.apply(PadState::default(), &[0x09], FOOT, (60.0, 0.0), 0);
        let (pad, _) = play.apply(PadState::default(), &[0x09], FOOT, (0.0, 0.0), 8_000);
        assert_eq!(
            (pad.right_x, pad.right_y, pad.buttons),
            (1.0, 0.0, LEFT_SHOULDER)
        );
        let (pad, _) = play.apply(PadState::default(), &[], FOOT, (0.0, 0.0), 16_000);
        assert_eq!(pad.right_x, 0.0);
    }

    #[test]
    fn a_line_in_the_file_replaces_that_actions_keys() {
        let mut play = Play {
            bindings: pc_bindings("reload = R\ncover = none ; off\nsensitivity = 2\n"),
            ..Default::default()
        };
        let (pad, look) = play.apply(PadState::default(), b"RQ", FOOT, (0.0, 0.0), 0);
        assert_eq!((pad.buttons, look.speed), (B, 2.0));
        assert_eq!(
            Bindings::parse(&Bindings::template(super::super::bind::Layout::Pc)).keys("jump"),
            [b'B']
        );
    }

    #[test]
    fn scrolling_while_aiming_zooms_and_keeps_the_weapon() {
        let mut play = pc();
        let notch = PadState {
            buttons: LEFT,
            ..Default::default()
        };
        let (pad, look) = play.apply(notch, &[MOUSE_RIGHT], FOOT, (0.0, 0.0), 0);
        assert_eq!((pad.buttons, pad.left_y, look.zoom), (0, 0.0, ZOOM_STEP));
        assert!(look.speed < 1.0);
        let (_, look) = play.apply(PadState::default(), &[MOUSE_RIGHT], FOOT, (0.0, 0.0), 1);
        assert_eq!(look.zoom, ZOOM_STEP);
        let (pad, look) = play.apply(notch, &[], FOOT, (0.0, 0.0), 2);
        assert_eq!((pad.buttons, look.zoom), (LEFT, 1.0));
    }

    #[test]
    fn ctrl_crouches_on_foot() {
        let (pad, _) = poll(&[0xA2], FOOT);
        assert_eq!(pad.buttons, B);
    }

    #[test]
    fn the_mouse_flies_and_pulling_it_down_raises_the_nose() {
        let mut play = pc();
        let (pad, look) = play.apply(PadState::default(), b"IJ", PILOT, (0.0, 90.0), 0);
        assert!(pad.left_y < -0.5 && pad.left_x == 0.0 && pad.right_x == 0.0 && look.paused);
        // Left alone it springs back.
        let (pad, _) = play.apply(PadState::default(), &[], PILOT, (0.0, 0.0), 3_000_000);
        assert_eq!(pad.left_y, 0.0);
        let mut play = Play {
            bindings: pc_bindings("flight_mouse = 0"),
            ..Default::default()
        };
        let (pad, _) = play.apply(PadState::default(), b"K", PILOT, (0.0, 90.0), 0);
        assert_eq!(pad.left_y, -1.0);
    }

    #[test]
    fn arrows_navigate_the_phone_without_driving() {
        for (key, direction) in [(0x25, LEFT), (0x26, UP), (0x27, RIGHT), (0x28, DOWN)] {
            for title in [FOOT, WHEEL] {
                let pad = poll(&[key], title).0;
                assert_eq!(pad.buttons, direction);
                assert_eq!(
                    (pad.left_x, pad.left_y, pad.left_trigger, pad.right_trigger),
                    (0.0, 0.0, 0.0, 0.0)
                );
            }
        }
        // Navigate right while accelerating and steering left, then back out.
        let pad = poll(&[b'W', b'A', 0x27], WHEEL).0;
        assert_eq!(
            (pad.buttons, pad.right_trigger, pad.left_x),
            (RIGHT, 1.0, -1.0)
        );
        let pad = poll(&[b'S', b'D', 0x08], WHEEL).0;
        assert_eq!((pad.buttons, pad.left_trigger, pad.left_x), (B, 1.0, 1.0));
    }

    #[test]
    fn custom_cancel_and_extra_driving_keys_still_work() {
        let mut play = Play {
            bindings: pc_bindings("cancel = R\ndrive_gas = I"),
            ..Default::default()
        };
        let (pad, _) = play.apply(PadState::default(), b"RI", WHEEL, (0.0, 0.0), 0);
        assert_eq!((pad.buttons, pad.right_trigger), (B, 1.0));
        let (pad, _) = play.apply(PadState::default(), &[0x08], WHEEL, (0.0, 0.0), 1);
        assert_eq!(pad.buttons, 0);
    }

    #[test]
    fn left_click_fights_only_with_no_weapon_out() {
        let unarmed = Title {
            unarmed: true,
            ..FOOT
        };
        assert_eq!(poll(&[MOUSE_LEFT], unarmed).0.buttons & X, X);
        assert_eq!(poll(&[MOUSE_LEFT], FOOT).0.buttons & X, 0);
    }

    #[test]
    fn at_the_wheel_the_arrows_are_the_d_pad_and_shift_c_is_still_both_sticks() {
        let driver = Title {
            driving: true,
            ..FOOT
        };
        assert_eq!(poll(&[0x28], driver).0.buttons, DOWN);
        let sticks = LEFT_STICK | RIGHT_STICK;
        assert_eq!(poll(&[0xA0, b'C'], driver).0.buttons & sticks, sticks);
    }

    #[test]
    fn slot_angles_can_be_given() {
        assert_eq!(parse_slots(None), DEFAULT_SLOTS);
        assert_eq!(parse_slots(Some("90, x,10"))[..3], [90.0, 45.0, 10.0]);
    }
}

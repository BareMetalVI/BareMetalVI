//! The translator's switches: each switch this crate reads with `Switch::on` follows the one on/off rule of the
//! registry (#513): `1`, `true` or `on` is on, `0`, `false` or `off` is off, unset is the default.

use std::ffi::OsStr;

use baremetal_core::switches::{self as switches, Kind, Switch};

/// The switches this crate reads with `on()` or `switch_on!`.
const READ_WITH_ON: &[Switch] = &[
    switches::DEBUG_MISSING,
    switches::DEBUG_PS_RED,
    switches::DEBUG_VS_POS,
    switches::DEBUG_VS_TRI,
    switches::EXPORT_INTERLEAVED,
    switches::NO_CONSOLE_FLOW,
    switches::NO_ORDERED_ATOMICS,
    switches::PAIRED_WAVES,
    switches::RECT,
    switches::STALE_JOINS,
    switches::TRACE_CONSOLE_FLOW,
    switches::WARP,
    switches::WAVE32,
];

#[test]
fn switches_read_with_on_follow_the_one_rule() {
    for s in READ_WITH_ON {
        let on = |v: &str| s.on_for(Some(OsStr::new(v)));
        if s.kind == Kind::Bool {
            assert!(on("1") && on("true") && on("on"), "{}", s.name);
            assert!(!on("0") && !on("false") && !on("off"), "{}", s.name);
            assert_eq!(s.on_for(None), s.default == "on", "{}", s.name);
            assert_eq!(
                on(""),
                s.default == "on",
                "{}: empty is the default",
                s.name
            );
        } else {
            // A value switch read with on() is on when set, whatever the value.
            assert!(on("0") && !s.on_for(None), "{}", s.name);
        }
    }
}

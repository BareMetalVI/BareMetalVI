//! The translator's switches: each switch this crate reads with `Switch::on` answers as
//! the expression the crate used before the registry (#513), for the values testers type.

use std::ffi::OsStr;

use baremetal_core::switches::Switch;

/// `env_on` / `env_flag` before the registry: a non-zero number is on, empty or zero is off,
/// unset or other text gives the default.
fn number(v: Option<&OsStr>, default: bool) -> bool {
    let Some(text) = v.and_then(OsStr::to_str).map(str::trim) else {
        return default;
    };
    if text.is_empty() {
        return false;
    }
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return default;
    }
    digits.bytes().any(|b| b != b'0')
}

#[test]
fn reads_keep_their_rule() {
    #[allow(clippy::type_complexity)]
    let old: &[(Switch, fn(Option<&OsStr>) -> bool)] = &[
        (baremetal_core::switches::DEBUG_MISSING, |v| v.is_some()),
        (baremetal_core::switches::DEBUG_PS_RED, |v| v.is_some()),
        (baremetal_core::switches::DEBUG_VS_POS, |v| v.is_some()),
        (baremetal_core::switches::DEBUG_VS_TRI, |v| v.is_some()),
        (baremetal_core::switches::EXPORT_INTERLEAVED, |v| {
            v.is_some()
        }),
        (baremetal_core::switches::NO_CONSOLE_FLOW, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::NO_LOCKSTEP, |v| v.is_some()),
        (baremetal_core::switches::NO_ORDERED_ATOMICS, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::RECT, |v| v.is_some()),
        (baremetal_core::switches::STALE_JOINS, |v| number(v, false)),
        (baremetal_core::switches::TRACE_CONSOLE_FLOW, |v| {
            v.is_some()
        }),
        (baremetal_core::switches::WARP, |v| number(v, false)),
        (baremetal_core::switches::WAVE32, |v| v.is_some()),
    ];
    let values = [
        None,
        Some(""),
        Some("0"),
        Some("1"),
        Some("2"),
        Some("00"),
        Some(" 0"),
        Some("true"),
        Some("off"),
    ];
    for (switch, before) in old {
        for value in values {
            let raw = value.map(OsStr::new);
            assert_eq!(switch.on_for(raw), before(raw), "{}={value:?}", switch.name);
        }
    }
}

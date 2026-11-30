//! The loader's switches: each switch this crate reads with `Switch::on` answers as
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
        (baremetal_core::switches::CRASH_BREAKPOINTS, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::DUMP_REGS, |v| v.is_some()),
        (baremetal_core::switches::DUMP_STACK, |v| v.is_some()),
        (baremetal_core::switches::EXIT_CHILD, |v| v.is_some()),
        (baremetal_core::switches::FAULT_STACK, |v| {
            v.is_some_and(|v| v != "0")
        }),
        (baremetal_core::switches::PATCH_ROSETTA_LOOPS, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::TRACE_CALLBACKS, |v| v.is_some()),
        (baremetal_core::switches::TRACE_IMPORTS, |v| {
            v.is_some_and(|v| v != "0")
        }),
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

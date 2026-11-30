//! On/off environment switches (`BAREMETAL_*`).
//!
//! A switch is on when its value is a non-zero number, and off when it is unset, empty or `0`.
//! Any other value (`yes`, `true`, `12x`) is not accepted: the switch keeps its default and a
//! warning goes to stderr once per variable, so a tester who typed the wrong thing is told
//! instead of seeing a run that looks the same as "the switch costs nothing" (#276).
//!
//! Switches whose value means something besides on/off (a list, a mode name, an interval)
//! do not use this.
//!
//! Every switch has a row in [`SWITCHES`] (`table.rs`); asking for a name without one trips a
//! `debug_assert!`, so the tests catch it. `cargo xtask policy` keeps the table and the sources in
//! step, and `cargo xtask switches` writes docs/switches.md from it.

mod table;
pub use table::{Kind, Row, SWITCHES};

use std::collections::HashSet;
use std::ffi::OsStr;
use std::sync::Mutex;

/// What a switch's raw value says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    /// Unset, empty or a zero number.
    Off,
    /// A non-zero number.
    On,
    /// Anything else.
    Unknown,
}

/// Reads one raw value (surrounding whitespace ignored; a leading `-` or `+` is allowed).
pub fn parse(raw: Option<&OsStr>) -> Switch {
    let Some(text) = raw else { return Switch::Off };
    let Some(text) = text.to_str() else { return Switch::Unknown };
    let text = text.trim();
    if text.is_empty() {
        return Switch::Off;
    }
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Switch::Unknown;
    }
    if digits.bytes().any(|b| b != b'0') { Switch::On } else { Switch::Off }
}

/// Decides one switch and returns the warning to print the first time `name` carries a value that
/// is not accepted (`seen` remembers which names have warned). `default` is what an unaccepted
/// value leaves the switch at, and what unset means.
fn decide(name: &str, raw: Option<&OsStr>, default: bool, seen: &Mutex<HashSet<String>>) -> (bool, Option<String>) {
    match parse(raw) {
        Switch::On => (true, None),
        Switch::Off if raw.is_none() => (default, None),
        Switch::Off => (false, None),
        Switch::Unknown => {
            let first = seen.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_owned());
            let warning = first.then(|| {
                format!(
                    "baremetal: {name}={:?} is not a switch value (use 1 for on, 0 or unset for off); \
                     keeping it {}",
                    raw.unwrap_or_default(),
                    if default { "on" } else { "off" },
                )
            });
            (default, warning)
        }
    }
}

/// Whether `name` has a row in the registry (the table is sorted by name).
pub fn registered(name: &str) -> bool {
    SWITCHES.binary_search_by_key(&name, |row| row.name).is_ok()
}

/// Whether switch `name` is on, with `default` for unset. An empty or `0` value is off even when
/// `default` is on. Warns once on stderr when the value is not accepted.
pub fn env_flag(name: &str, default: bool) -> bool {
    debug_assert!(registered(name), "{name} is not in the switch registry (crates/baremetal-core/src/switch/table.rs)");
    static WARNED: std::sync::OnceLock<Mutex<HashSet<String>>> = std::sync::OnceLock::new();
    let seen = WARNED.get_or_init(Default::default);
    let raw = std::env::var_os(name);
    let (on, warning) = decide(name, raw.as_deref(), default, seen);
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    on
}

/// [`env_flag`] with no default: whether switch `name` is on.
pub fn env_on(name: &str) -> bool {
    env_flag(name, false)
}

/// Whether switch `$name` is on, read once per call site (draws ask per draw). See [`switch`](crate::switch).
#[macro_export]
macro_rules! env_on {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| $crate::switch::env_on($name))
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(s: &str) -> Option<&OsStr> {
        Some(OsStr::new(s))
    }

    #[test]
    fn numbers_are_on_when_non_zero() {
        assert_eq!(parse(os("1")), Switch::On);
        assert_eq!(parse(os("2")), Switch::On);
        assert_eq!(parse(os("12")), Switch::On);
        assert_eq!(parse(os(" 1 ")), Switch::On);
        assert_eq!(parse(os("99999999999999999999999")), Switch::On);
        assert_eq!(parse(os("0")), Switch::Off);
        assert_eq!(parse(os("000")), Switch::Off);
        assert_eq!(parse(os("")), Switch::Off);
        assert_eq!(parse(os("  ")), Switch::Off);
        assert_eq!(parse(None), Switch::Off);
    }

    #[test]
    fn other_values_are_not_accepted() {
        for v in ["yes", "true", "on", "12x", "-", "1.5", "1,2"] {
            assert_eq!(parse(os(v)), Switch::Unknown, "{v}");
        }
    }

    #[test]
    fn decisions_for_one_and_unset_do_not_change() {
        let seen = Mutex::default();
        assert_eq!(decide("TEST_A", os("1"), false, &seen), (true, None));
        assert_eq!(decide("TEST_A", None, false, &seen), (false, None));
        assert_eq!(decide("TEST_A", None, true, &seen), (true, None));
        assert_eq!(decide("TEST_A", os("0"), true, &seen), (false, None));
        assert_eq!(decide("TEST_A", os(""), true, &seen), (false, None));
        assert_eq!(decide("TEST_A", os("2"), false, &seen), (true, None));
    }

    #[test]
    fn an_unaccepted_value_keeps_the_default_and_warns_once() {
        let seen = Mutex::default();
        let (on, warning) = decide("TEST_A", os("yes"), false, &seen);
        assert!(!on);
        let warning = warning.expect("first use warns");
        assert!(warning.contains("TEST_A") && warning.contains("\"yes\"") && warning.contains("off"), "{warning}");
        assert_eq!(decide("TEST_A", os("yes"), false, &seen), (false, None));
        assert_eq!(decide("TEST_A", os("true"), false, &seen), (false, None), "once per variable");
        // Another variable has its own warning, and a default-on switch stays on.
        let (on, warning) = decide("TEST_B", os("yes"), true, &seen);
        assert!(on && warning.is_some_and(|w| w.contains("on")));
    }

    /// The one rule, for a default-off and a default-on switch.
    #[test]
    fn one_rule_for_every_switch() {
        let seen = Mutex::default();
        // (value, default off gives, default on gives, warns)
        let cases = [
            (None, false, true, false),
            (Some(""), false, false, false),
            (Some("0"), false, false, false),
            (Some("1"), true, true, false),
            (Some("7"), true, true, false),
            (Some("true"), false, true, true),
        ];
        for (value, off_default, on_default, warns) in cases {
            let raw = value.map(OsStr::new);
            let name = format!("TEST_RULE_{value:?}");
            let (on, warning) = decide(&name, raw, false, &seen);
            assert_eq!((on, warning.is_some()), (off_default, warns), "{value:?} with default off");
            let (on, _) = decide(&name, raw, true, &seen);
            assert_eq!(on, on_default, "{value:?} with default on");
        }
    }

    #[test]
    fn the_table_is_sorted_unique_and_dated() {
        for pair in SWITCHES.windows(2) {
            assert!(pair[0].name < pair[1].name, "{} must come before {}", pair[0].name, pair[1].name);
        }
        for row in SWITCHES {
            assert!(row.name.starts_with("BAREMETAL_"), "{}", row.name);
            assert!(!row.about.is_empty() && !row.about.contains(['"', '|']), "{}: description", row.name);
            assert!(row.added.len() == 10 && row.expires.is_none_or(|d| d.len() == 10), "{}: dates", row.name);
        }
        assert!(registered("BAREMETAL_TRACE_KIT") && !registered("NO_SUCH_SWITCH"));
    }

    #[test]
    fn env_on_reads_the_environment() {
        // One test owns this name, so setting it cannot race another test.
        let name = "BAREMETAL_TEST_ENV_ON_SWITCH";
        // SAFETY: no other test or thread reads this variable.
        unsafe {
            std::env::set_var(name, "2");
            assert!(env_on(name));
            std::env::set_var(name, "0");
            assert!(!env_on(name));
            std::env::set_var(name, "yes");
            assert!(!env_on(name));
            assert!(env_flag(name, true));
            std::env::remove_var(name);
        }
        assert!(!env_on(name));
        assert!(env_flag(name, true));
    }
}

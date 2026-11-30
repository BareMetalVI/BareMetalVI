//! The registry of every `BAREMETAL_*` environment switch.
//!
//! Each switch is one entry in [`list`]: its name, the kind of value it takes, what unset means,
//! the part of the program it changes, its status, the rule that decides whether it is on, and a
//! one-line purpose. `cargo xtask switches` writes `docs/switches.md` from this table, and
//! `cargo xtask switches --check` lists names that code reads but the table lacks.
//!
//! The [`Rule`] of each entry records how the code reads the switch today, quirks included: the
//! code base has grown several rules for "on" (#513). Reading a switch through [`Switch::on`] keeps
//! the recorded rule, so code can move to the registry without a change in behaviour.
//!
//! Names that are not switches are not here: build-time values that `build.rs` passes to `env!`
//! (`BAREMETAL_GIT_COMMIT`, `BAREMETAL_SHADER_SOURCE_HASH`) and names that unit tests invent to
//! exercise environment functions. `xtask/src/switches.rs` lists them.

use std::ffi::{OsStr, OsString};

mod list;

pub use list::*;

/// The kind of value a switch takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// On or off.
    Bool,
    /// A whole number (a count, a size, seconds).
    Int,
    /// A number with a fraction (a rate, a share).
    Float,
    /// One of a fixed set of words or numbers, each with its own meaning.
    Enum,
    /// Free text: a path, a file, a filter.
    String,
    /// A comma-separated list (hashes, addresses, times).
    List,
}

/// The part of the program a switch changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// The process: paths, configuration, logging, threads.
    Host,
    /// `baremetal-gpu`: the title's Direct3D objects and the native host.
    Gpu,
    /// `baremetal-metal`: the Metal backend.
    Metal,
    /// `baremetal-shader`: the shader translator.
    Shader,
    /// `baremetal-hle`: the system calls.
    Hle,
    /// `baremetal-loader`: the image loader, threads and exceptions.
    Loader,
    /// `apps/baremetal`: the command-line front end.
    App,
    /// Only a test, an example or a tool reads it; the shipped program never does.
    Diag,
}

/// How settled a switch is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// A supported setting.
    Stable,
    /// An opt-in feature or a tuning knob.
    Experimental,
    /// A trace, a dump, a bisection aid, or a test or tool input.
    Diagnostic,
    /// Read only by retired code (the Windows D3D12 host).
    Deprecated,
    /// On by default; turning it off brings back the path a landed change replaced.
    KillSwitch,
}

/// The rule that decides whether a switch is on, as today's code applies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// [`crate::env_flag`]: a non-zero number is on; empty or a zero number is off; unset gives the
    /// default; any other value warns once and keeps the default.
    Number,
    /// On when the variable exists, whatever its value: `=0` and an empty value are on too.
    Set,
    /// On when set and not exactly `0`: an empty value is on.
    SetNotZero,
    /// On when set, not empty and not exactly `0`.
    SetNotEmptyNotZero,
    /// On unless the value is exactly `0`: unset is on.
    UnlessZero,
    /// On only when the value is exactly `1`.
    OnlyOne,
    /// The code that reads it parses a value; the purpose says which values it takes.
    Value,
}

/// One `BAREMETAL_*` switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Switch {
    /// The full variable name, `BAREMETAL_` included.
    pub name: &'static str,
    pub kind: Kind,
    /// What unset means, in words (`off`, `on`, `unset`, `8192`).
    pub default: &'static str,
    pub scope: Scope,
    pub status: Status,
    pub rule: Rule,
    /// What the switch does, in one line.
    pub purpose: &'static str,
    /// A switch this one has no effect without.
    pub requires: Option<&'static str>,
}

impl Switch {
    /// [`std::env::var`] of this switch.
    pub fn var(&self) -> Result<String, std::env::VarError> {
        std::env::var(self.name)
    }

    /// [`std::env::var_os`] of this switch: the raw value, or `None` when it is unset.
    pub fn var_os(&self) -> Option<OsString> {
        std::env::var_os(self.name)
    }

    /// Whether the variable is set, to any value.
    pub fn is_set(&self) -> bool {
        std::env::var_os(self.name).is_some()
    }

    /// Whether the switch is on under its [`Rule`]. A [`Rule::Value`] switch is on when it is set.
    /// Reads the environment at each call; [`switch_on!`](crate::switch_on) reads it once.
    pub fn on(&self) -> bool {
        match self.rule {
            Rule::Number => crate::env_flag(self.name, self.default == "on"),
            _ => self.on_for(self.var_os().as_deref()),
        }
    }

    /// What [`Switch::on`] answers when the variable holds `raw` (`None`: unset), without reading
    /// the environment and without a warning. Tests use it to try several values in one process.
    pub fn on_for(&self, raw: Option<&OsStr>) -> bool {
        use crate::switch::Switch as Parsed;
        let default = self.default == "on";
        match self.rule {
            Rule::Number => match crate::switch::parse(raw) {
                Parsed::On => true,
                Parsed::Off if raw.is_none() => default,
                Parsed::Off => false,
                Parsed::Unknown => default,
            },
            rule => decide(rule, raw.map(OsStr::as_encoded_bytes)),
        }
    }
}

/// [`Switch::on`] read once per call site, for code that asks per draw or per dispatch.
#[macro_export]
macro_rules! switch_on {
    ($switch:expr) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| $switch.on())
    }};
}

/// [`Switch::on`] for every rule but [`Rule::Number`], which also warns: `raw` is the value's bytes.
fn decide(rule: Rule, raw: Option<&[u8]>) -> bool {
    match rule {
        Rule::Set | Rule::Value => raw.is_some(),
        Rule::SetNotZero => raw.is_some_and(|v| v != b"0"),
        Rule::SetNotEmptyNotZero => raw.is_some_and(|v| !v.is_empty() && v != b"0"),
        Rule::UnlessZero => raw.is_none_or(|v| v != b"0"),
        Rule::OnlyOne => raw == Some(b"1"),
        Rule::Number => unreachable!("Number reads through env_flag"),
    }
}

/// The switch called `name` (with or without the `BAREMETAL_` prefix).
pub fn find(name: &str) -> Option<&'static Switch> {
    let full = name.strip_prefix("BAREMETAL_").unwrap_or(name);
    ALL.iter().find(|s| &s.name["BAREMETAL_".len()..] == full)
}

/// Declares the registry: one `const` per switch and [`ALL`].
///
/// `NAME: Kind = "default", Scope, Status, Rule, "purpose"` with an optional
/// `, requires OTHER` before the `;`.
macro_rules! switches {
    ($( $name:ident: $kind:ident = $default:literal, $scope:ident, $status:ident, $rule:ident, $purpose:literal
        $(, requires $req:ident)? ; )*) => {
        $(
            #[doc = $purpose]
            pub const $name: $crate::switches::Switch = $crate::switches::Switch {
                name: concat!("BAREMETAL_", stringify!($name)),
                kind: $crate::switches::Kind::$kind,
                default: $default,
                scope: $crate::switches::Scope::$scope,
                status: $crate::switches::Status::$status,
                rule: $crate::switches::Rule::$rule,
                purpose: $purpose,
                requires: $crate::switches::switches!(@requires $($req)?),
            };
        )*
        /// Every switch, in the order of the table.
        pub const ALL: &[$crate::switches::Switch] = &[$($name),*];
    };
    (@requires) => { None };
    (@requires $req:ident) => { Some(concat!("BAREMETAL_", stringify!($req))) };
}
pub(crate) use switches;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn names_are_unique_and_prefixed() {
        let mut seen = HashSet::new();
        for s in ALL {
            assert!(s.name.starts_with("BAREMETAL_"), "{}", s.name);
            assert!(seen.insert(s.name), "{} is declared twice", s.name);
        }
    }

    #[test]
    fn every_requirement_is_a_switch() {
        for s in ALL {
            if let Some(req) = s.requires {
                assert!(
                    find(req).is_some(),
                    "{} requires {req}, which is not a switch",
                    s.name
                );
                assert_ne!(req, s.name, "{} requires itself", s.name);
            }
        }
    }

    #[test]
    fn entries_are_consistent() {
        for s in ALL {
            assert!(
                !s.purpose.is_empty() && s.purpose.len() <= 120,
                "{}: purpose length {}",
                s.name,
                s.purpose.len()
            );
            assert!(
                !s.purpose.ends_with('.'),
                "{}: purpose ends with a full stop",
                s.name
            );
            match s.rule {
                Rule::Value => {}
                Rule::UnlessZero => {
                    assert_eq!(s.default, "on", "{}: unless-zero is on when unset", s.name)
                }
                Rule::Set | Rule::SetNotZero | Rule::SetNotEmptyNotZero | Rule::OnlyOne => {
                    assert_eq!(s.default, "off", "{}: this rule is off when unset", s.name)
                }
                Rule::Number => assert!(
                    matches!(s.default, "on" | "off"),
                    "{}: default {}",
                    s.name,
                    s.default
                ),
            }
            if s.rule != Rule::Value {
                assert_eq!(
                    s.kind,
                    Kind::Bool,
                    "{}: an on/off rule on a {:?} switch",
                    s.name,
                    s.kind
                );
            }
            if s.status == Status::KillSwitch {
                assert_eq!(s.kind, Kind::Bool, "{}: a kill switch is on or off", s.name);
            }
        }
    }

    #[test]
    fn switch_on_reads_once_per_site() {
        const ONCE: Switch = Switch {
            name: "BAREMETAL_TEST_REGISTRY_ONCE",
            kind: Kind::Bool,
            default: "off",
            scope: Scope::Diag,
            status: Status::Diagnostic,
            rule: Rule::Set,
            purpose: "Test input",
            requires: None,
        };
        let read = || crate::switch_on!(ONCE);
        // SAFETY: no other test or thread reads this variable.
        unsafe { std::env::set_var(ONCE.name, "0") };
        assert!(read(), "a set switch is on");
        // SAFETY: as above.
        unsafe { std::env::remove_var(ONCE.name) };
        assert!(read(), "the first answer stays");
        assert!(!ONCE.on(), "on() reads again");
    }

    #[test]
    fn on_for_matches_on() {
        let number_on = Switch {
            name: "BAREMETAL_TEST_REGISTRY_ON_FOR",
            rule: Rule::Number,
            default: "on",
            ..switch_for_tests()
        };
        fn os(s: &str) -> Option<&OsStr> {
            Some(OsStr::new(s))
        }
        assert!(number_on.on_for(None) && number_on.on_for(os("yes")) && number_on.on_for(os("2")));
        assert!(!number_on.on_for(os("")) && !number_on.on_for(os("0")));
        let only_one = Switch {
            rule: Rule::OnlyOne,
            default: "off",
            ..number_on
        };
        assert!(only_one.on_for(os("1")) && !only_one.on_for(os("2")) && !only_one.on_for(None));
    }

    fn switch_for_tests() -> Switch {
        Switch {
            name: "BAREMETAL_TEST_REGISTRY",
            kind: Kind::Bool,
            default: "off",
            scope: Scope::Diag,
            status: Status::Diagnostic,
            rule: Rule::Set,
            purpose: "Test input",
            requires: None,
        }
    }

    #[test]
    fn find_takes_either_spelling() {
        assert_eq!(
            find("BAREMETAL_GAME_DIR").map(|s| s.name),
            Some("BAREMETAL_GAME_DIR")
        );
        assert_eq!(find("GAME_DIR").map(|s| s.name), Some("BAREMETAL_GAME_DIR"));
        assert!(find("BAREMETAL_NOT_A_SWITCH").is_none());
    }

    /// Each rule's answer for the values testers type, pinned so a change to a rule is deliberate.
    #[test]
    fn rules_decide_as_recorded() {
        let values: [Option<&[u8]>; 7] = [
            None,
            Some(b""),
            Some(b"0"),
            Some(b"1"),
            Some(b"2"),
            Some(b"true"),
            Some(b"00"),
        ];
        let table: [(Rule, [bool; 7]); 6] = [
            //                          unset  ""     "0"    "1"   "2"    "true" "00"
            (Rule::Set, [false, true, true, true, true, true, true]),
            (
                Rule::SetNotZero,
                [false, true, false, true, true, true, true],
            ),
            (
                Rule::SetNotEmptyNotZero,
                [false, false, false, true, true, true, true],
            ),
            (
                Rule::UnlessZero,
                [true, true, false, true, true, true, true],
            ),
            (
                Rule::OnlyOne,
                [false, false, false, true, false, false, false],
            ),
            (Rule::Value, [false, true, true, true, true, true, true]),
        ];
        for (rule, want) in table {
            for (value, want) in values.iter().zip(want) {
                assert_eq!(decide(rule, *value), want, "{rule:?} with {value:?}");
            }
        }
    }

    #[test]
    fn on_reads_the_environment_under_the_rule() {
        // One test owns these names, so setting them cannot race another test.
        const UNLESS_ZERO: Switch = Switch {
            name: "BAREMETAL_TEST_REGISTRY_UNLESS_ZERO",
            kind: Kind::Bool,
            default: "on",
            scope: Scope::Diag,
            status: Status::Diagnostic,
            rule: Rule::UnlessZero,
            purpose: "Test input",
            requires: None,
        };
        const NUMBER: Switch = Switch {
            name: "BAREMETAL_TEST_REGISTRY_NUMBER",
            rule: Rule::Number,
            ..UNLESS_ZERO
        };
        // SAFETY: no other test or thread reads these variables.
        unsafe {
            std::env::remove_var(UNLESS_ZERO.name);
            assert!(UNLESS_ZERO.on() && !UNLESS_ZERO.is_set());
            std::env::set_var(UNLESS_ZERO.name, "0");
            assert!(!UNLESS_ZERO.on() && UNLESS_ZERO.is_set());
            assert_eq!(UNLESS_ZERO.var().as_deref(), Ok("0"));
            assert_eq!(
                UNLESS_ZERO.var_os().as_deref(),
                Some(std::ffi::OsStr::new("0"))
            );
            std::env::set_var(UNLESS_ZERO.name, "false");
            assert!(UNLESS_ZERO.on(), "only 0 turns an unless-zero switch off");
            std::env::remove_var(UNLESS_ZERO.name);

            std::env::remove_var(NUMBER.name);
            assert!(NUMBER.on(), "unset gives the default");
            std::env::set_var(NUMBER.name, "");
            assert!(!NUMBER.on());
            std::env::set_var(NUMBER.name, "yes");
            assert!(NUMBER.on(), "an unaccepted value keeps the default");
            std::env::remove_var(NUMBER.name);
        }
    }
}

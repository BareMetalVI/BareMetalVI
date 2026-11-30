//! The Metal backend's switches: each switch this crate reads with `Switch::on` answers as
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
        (baremetal_core::switches::BUFFER_FAST, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::COMPUTE_BATCH_GATES, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::COMPUTE_BUFFER_BARRIERS, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::CONCURRENT_COMPUTE, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::COUNT_GREEN, |v| v.is_some()),
        (baremetal_core::switches::DEBUG_MESH_DEPTH_ONLY, |v| {
            v.is_some()
        }),
        (baremetal_core::switches::DENSE_ENTRIES, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::FENCE_ON_BARRIER, |v| {
            v.is_some_and(|v| v == "1")
        }),
        (baremetal_core::switches::METAL_REQUEST_RESIDENCY, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::MSC_UNALIGNED_TYPED, |v| {
            v.is_none_or(|v| v != "0")
        }),
        (baremetal_core::switches::NO_PIPELINE_ARCHIVE, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::REPORT_HDR, |v| {
            v.is_some_and(|v| v == "1")
        }),
        (baremetal_core::switches::TRACE_ARCHIVE, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::TRACE_COMMITS, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::TRACE_FRAME_TIME, |v| {
            number(v, false)
        }),
        (baremetal_core::switches::TRACE_GATE, |v| number(v, false)),
        (baremetal_core::switches::TRACE_RESIDENCY, |v| {
            number(v, false)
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

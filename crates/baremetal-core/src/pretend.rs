//! `BAREMETAL_PRETEND_MEMORY_GB`: the host decides as if the Mac had that much memory (#8), so that a
//! large Mac can show what a small one would do. Whoever asks for the Mac's memory, for what is free of
//! it or for what Metal recommends asks here first.

use std::sync::OnceLock;

/// The pretended Mac's memory in bytes; `None` with the switch off.
pub fn memory() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| bytes(crate::switches::PRETEND_MEMORY_GB.var().ok().as_deref()))
}

fn bytes(value: Option<&str>) -> Option<u64> {
    value?
        .trim()
        .parse()
        .ok()
        .filter(|gb| (1..=1024).contains(gb))
        .map(|gb: u64| gb << 30)
}

/// What Metal recommends to hold at once on a Mac with `memory` bytes: 74 % of it, as measured on Macs
/// with 16 GB (11.84 GiB) and 24 GB (18,186 MiB). Larger Macs get a little more.
pub fn working_set(memory: u64) -> u64 {
    memory / 100 * 74
}

/// What the title may take of `memory` bytes: macOS with a browser needs 4 to 5 GB for itself.
pub fn for_the_title(memory: u64) -> u64 {
    memory.saturating_sub(5 << 30)
}

#[test]
fn a_pretended_mac_has_the_limits_testers_reported() {
    assert_eq!(
        [
            None,
            Some(""),
            Some("0"),
            Some("all"),
            Some("-1"),
            Some("2000")
        ]
        .map(bytes),
        [None; 6]
    );
    let [small, large] = [Some("16"), Some(" 24 ")].map(|v| bytes(v).unwrap());
    assert_eq!((small, large), (16 << 30, 24 << 30));
    assert_eq!(
        (working_set(small) >> 20, working_set(large) >> 20),
        (12_124, 18_186)
    );
    assert_eq!(for_the_title(small), 11 << 30);
}

//! The `BAREMETAL_*` on/off switches: one rule, in `baremetal_core::switch`.

/// Whether the environment variable `name` switches something on.
pub(crate) fn on(name: &str) -> bool {
    baremetal_core::env_on(name)
}

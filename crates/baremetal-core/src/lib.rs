//! Shared plumbing for every baremetal crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`pretend`]: a Mac with less memory (`BAREMETAL_PRETEND_MEMORY_GB`).
//! * [`switch`]: on/off `BAREMETAL_*` environment switches (`env_on!`).
//! * [`switches`]: the registry of every `BAREMETAL_*` switch (`docs/switches.md`).
//! * [`trace_counters`]: counters one crate keeps for another's trace.
//! * `wait_trace`: who waits for whom, step by step (`BAREMETAL_TRACE_WAITS`).

pub mod button_hints;
pub mod config;
pub mod fast_hash;
pub mod logging;
pub mod pad;
pub mod policy;
pub mod pretend;
pub mod switch;
pub mod switches;
pub mod trace_counters;
#[cfg(target_os = "macos")]
pub mod wait_trace;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
pub use switch::{env_flag, env_on};

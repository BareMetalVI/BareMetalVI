//! Shared plumbing for every baremetal crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`switch`]: on/off `BAREMETAL_*` environment switches (`env_on!`).

pub mod config;
pub mod logging;
pub mod policy;
pub mod switch;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
pub use switch::{env_flag, env_on};

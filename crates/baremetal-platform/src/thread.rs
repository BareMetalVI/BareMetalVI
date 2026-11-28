//! Threads: start with a chosen stack size, join for an exit code, identify.

#[cfg(windows)]
#[path = "win32/thread.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos/thread.rs"]
mod imp;

pub use imp::*;

/// Which title threads are promoted to `QOS_CLASS_USER_INTERACTIVE` on macOS
/// (`BAREMETAL_TITLE_QOS`, #29).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleQos {
    /// `0` / `off`: leave title threads at the OS default QoS class.
    Off,
    /// Default (`frame` or unset): promote `title-main` and the thread that presents frames.
    Frame,
    /// `all` / `1`: also promote every `CreateThread` worker.
    All,
}

impl TitleQos {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("off") => Self::Off,
            Some(v) if v.eq_ignore_ascii_case("all") || v == "1" => Self::All,
            _ => Self::Frame,
        }
    }

    pub fn configured() -> Self {
        static MODE: std::sync::OnceLock<TitleQos> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            Self::from_env_value(std::env::var("BAREMETAL_TITLE_QOS").ok().as_deref())
        })
    }
}

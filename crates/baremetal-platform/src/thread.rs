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
    /// Default (`0`, `off`, or unset): leave title threads at the OS default QoS class.
    Off,
    /// `frame`: promote `title-main` and the thread that presents frames.
    Frame,
    /// `all` / `1`: also promote every `CreateThread` worker.
    All,
}

impl TitleQos {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("frame") => Self::Frame,
            Some(v) if v.eq_ignore_ascii_case("all") || v == "1" => Self::All,
            _ => Self::Off,
        }
    }

    pub fn configured() -> Self {
        static MODE: std::sync::OnceLock<TitleQos> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            Self::from_env_value(baremetal_core::switches::TITLE_QOS.var().ok().as_deref())
        })
    }
}

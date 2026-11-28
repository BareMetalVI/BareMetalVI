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

static TEST_QOS_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl TitleQos {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("frame") => Self::Frame,
            Some(v) if v.eq_ignore_ascii_case("all") || v == "1" => Self::All,
            _ => Self::Off,
        }
    }

    pub fn configured() -> Self {
        match TEST_QOS_OVERRIDE.load(std::sync::atomic::Ordering::Acquire) {
            1 => return Self::Off,
            2 => return Self::Frame,
            3 => return Self::All,
            _ => {}
        }
        static MODE: std::sync::OnceLock<TitleQos> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            Self::from_env_value(std::env::var("BAREMETAL_TITLE_QOS").ok().as_deref())
        })
    }

    #[doc(hidden)]
    pub fn set_override_for_test(mode: Option<Self>) {
        let code = match mode {
            None => 0,
            Some(Self::Off) => 1,
            Some(Self::Frame) => 2,
            Some(Self::All) => 3,
        };
        TEST_QOS_OVERRIDE.store(code, std::sync::atomic::Ordering::Release);
    }
}

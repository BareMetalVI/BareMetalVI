//! The open-file limit (#709). World entry holds about 400 descriptors at once, and a process that
//! starts with the macOS default soft limit of 256 (what a new Terminal window gives) runs out:
//! shader conversions fail with `EMFILE` and their work is dropped. So `main` raises the soft limit
//! first, up to `min(OPEN_MAX, hard limit)` as setrlimit(2) recommends, and never lowers it.

/// `RLIMIT_NOFILE` in `<sys/resource.h>`.
const RLIMIT_NOFILE: i32 = 8;

/// `OPEN_MAX` in `<sys/syslimits.h>`: setrlimit(2) asks for at most `min(OPEN_MAX, rlim_max)`.
const OPEN_MAX: u64 = 10240;

/// `struct rlimit`: `rlim_t` is a `u64`.
#[repr(C)]
struct Rlimit {
    cur: u64,
    max: u64,
}

unsafe extern "C" {
    fn getrlimit(resource: i32, limit: *mut Rlimit) -> i32;
    fn setrlimit(resource: i32, limit: *const Rlimit) -> i32;
}

/// The soft limit to ask for, or `None` when `soft` is already at the target or above it.
fn wanted(soft: u64, hard: u64) -> Option<u64> {
    let target = OPEN_MAX.min(hard);
    (soft < target).then_some(target)
}

/// Raises the soft open-file limit ([`wanted`]) and logs it. A failure is logged, and the run goes
/// on with the limit it had.
pub(crate) fn raise() {
    let mut limit = Rlimit { cur: 0, max: 0 };
    // SAFETY: `limit` is a writable `struct rlimit`.
    if unsafe { getrlimit(RLIMIT_NOFILE, &mut limit) } != 0 {
        let error = std::io::Error::last_os_error();
        tracing::warn!("open files: the soft limit could not be read ({error})");
        return;
    }
    let Some(target) = wanted(limit.cur, limit.max) else {
        return;
    };
    let from = limit.cur;
    limit.cur = target;
    // SAFETY: `limit` is a valid `struct rlimit` whose soft limit is within its hard limit.
    if unsafe { setrlimit(RLIMIT_NOFILE, &limit) } != 0 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(
            "open files: the soft limit could not be raised from {from} to {target} ({error})"
        );
        return;
    }
    tracing::info!("open files: soft limit raised from {from} to {target}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `RLIM_INFINITY` on macOS.
    const UNLIMITED: u64 = i64::MAX as u64;

    #[test]
    fn a_low_soft_limit_is_raised_to_open_max_within_the_hard_limit() {
        assert_eq!(wanted(256, UNLIMITED), Some(OPEN_MAX));
        assert_eq!(wanted(256, 4096), Some(4096));
        assert_eq!(wanted(OPEN_MAX - 1, UNLIMITED), Some(OPEN_MAX));
    }

    #[test]
    fn a_soft_limit_at_the_target_or_above_is_left_alone() {
        assert_eq!(wanted(256, 256), None);
        assert_eq!(wanted(OPEN_MAX, UNLIMITED), None);
        assert_eq!(wanted(1_048_575, UNLIMITED), None);
    }
}

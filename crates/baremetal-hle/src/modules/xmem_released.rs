//! `BAREMETAL_FAULT_STACK`: the last title memory the host gave back (a released or decommitted
//! range, an unmapped physical-page view), so a fault on such an address says which call gave it
//! back, from where in the title, and how long before the fault (#366).
//!
//! The loader's dispatcher asks [`describe`] about the address of an access violation (see
//! `baremetal_loader::native::seh::fault_stack`). Off by default; off, [`note`] is one read of
//! the switch.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use baremetal_loader::native::seh::fault_stack;

/// How many releases are kept. A world frame unmaps a few hundred views at most, so this covers
/// the seconds before a fault.
const KEPT: usize = 1 << 16;
/// At most this many releases over one address are named, newest first.
const NAMED: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Release {
    what: &'static str,
    /// The outermost public call the thread was in (empty if none was entered).
    call: &'static str,
    base: usize,
    len: usize,
    /// The title's return address from the host call (0 if none).
    ret: usize,
    when: Instant,
}

static RECENT: Mutex<VecDeque<Release>> = Mutex::new(VecDeque::new());

/// Whether releases are kept (always in tests, as owners are).
pub(crate) fn on() -> bool {
    cfg!(test) || fault_stack::on()
}

/// Lets the dispatcher ask about faulting addresses, if the switch is on.
pub(crate) fn install() {
    if on() {
        fault_stack::set_address_describer(describe);
    }
}

/// The host gave back `[base, base + len)` of title memory (`what` says how).
pub(crate) fn note(what: &'static str, base: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let release = Release {
        what,
        call: super::xmem_physical::current_call(),
        base,
        len,
        ret: super::xmem_physical::title_return(),
        when: Instant::now(),
    };
    keep(
        &mut RECENT.lock().unwrap_or_else(|e| e.into_inner()),
        release,
    );
}

fn keep(recent: &mut VecDeque<Release>, release: Release) {
    if recent.len() == KEPT {
        recent.pop_front();
    }
    recent.push_back(release);
}

/// The releases over `at`, newest first, at most [`NAMED`].
fn over(recent: &VecDeque<Release>, at: usize) -> Vec<Release> {
    recent
        .iter()
        .rev()
        .filter(|r| (r.base..r.base + r.len).contains(&at))
        .take(NAMED)
        .copied()
        .collect()
}

/// What the HLE knows about `at`: the `VirtualAlloc` region holding it, if any, the releases
/// over it, and how far back the releases kept go.
pub(crate) fn describe(at: usize) -> String {
    let now = Instant::now();
    let region = match crate::host_posix::region_containing(at) {
        Some((base, len)) => format!("region {base:#x}+{len:#x}"),
        None => "no region".to_string(),
    };
    let recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    let named: Vec<String> = over(&recent, at)
        .iter()
        .map(|r| {
            let ago = now.saturating_duration_since(r.when).as_secs_f64() * 1000.0;
            let from = if r.ret == 0 {
                "-".to_string()
            } else {
                fault_stack::location(r.ret)
            };
            let call = if r.call.is_empty() { "" } else { r.call };
            format!(
                "{} {:#x}+{:#x} {ago:.1} ms ago in {call} from {from}",
                r.what, r.base, r.len
            )
        })
        .collect();
    let span = recent
        .front()
        .map_or(0.0, |r| now.saturating_duration_since(r.when).as_secs_f64());
    format!(
        "{region} released={named:?} (kept {} over {span:.1} s)",
        recent.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(base: usize, len: usize) -> Release {
        Release {
            what: "unmap",
            call: "",
            base,
            len,
            ret: 0,
            when: Instant::now(),
        }
    }

    /// The ring keeps the newest releases, and the ones over an address come newest first.
    #[test]
    fn the_releases_over_an_address_come_newest_first() {
        let mut recent = VecDeque::new();
        for i in 0..KEPT + 3 {
            keep(&mut recent, release(0x1000 * (i % 8), 0x1000));
        }
        assert_eq!(recent.len(), KEPT);
        keep(&mut recent, release(0x10_0000, 0x2_0000));
        keep(&mut recent, release(0x11_0000, 0x1000));
        let got: Vec<usize> = over(&recent, 0x11_0800).iter().map(|r| r.base).collect();
        assert_eq!(got, vec![0x11_0000, 0x10_0000]);
        assert!(over(&recent, 0x12_0000).is_empty());
        // At most NAMED of many.
        assert_eq!(over(&recent, 0x800).len(), NAMED);
    }

    /// A fault on memory the title released with `VirtualFree` names that release and the call
    /// it was made in; while the region lived, the region was named instead.
    #[test]
    fn a_released_range_is_described() {
        use crate::host_posix::{VirtualAlloc, VirtualFree};
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_READWRITE: u32 = 0x04;
        let p = VirtualAlloc(
            std::ptr::null_mut(),
            0x1_0000,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        assert!(!p.is_null());
        let at = p as usize + 0x3d0;
        let live = describe(at);
        assert!(
            live.starts_with(&format!("region {:#x}+0x10000 released=", p as usize)),
            "{live}"
        );
        assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        let got = describe(at);
        let want = format!(
            "no region released=[\"VirtualFree release {:#x}+0x10000 ",
            p as usize
        );
        assert!(got.starts_with(&want), "{got}");
        assert!(got.contains(" ms ago in VirtualFree from "), "{got}");
    }
}

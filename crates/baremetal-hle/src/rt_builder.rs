//! `BAREMETAL_METAL_RT`: the title's calls into its ray-tracing structure builder DLL go to the
//! DLL as before, and are then read by the GPU host (`baremetal_gpu::native::rt`), which builds
//! Metal's own structures from the same descriptions. `BAREMETAL_BVH_SKIP` keeps the builds of
//! every frame from the DLL, or all it does (`baremetal_gpu::native::bvh_skip`).
//!
//! The DLL is lifted with the title, so an import of it is bound straight to the lifted function's
//! address: [`observed`] gives the import slot a function of ours instead.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/bvh.rs.

use crate::title::arm64::call_win64;
use baremetal_gpu::frame_time::{Metric, count};
use baremetal_gpu::native::{bvh_skip, rt};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const DLL: &str = "XboxBvhBuilder";

/// The DLL's own functions, in the order of [`NAMES`].
static OWN: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
const NAMES: [&str; 3] = [
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@",
];

fn hooked(dll: &str, symbol: &str) -> Option<usize> {
    let name = dll
        .get(..DLL.len())
        .filter(|n| n.eq_ignore_ascii_case(DLL))?;
    let rest = &dll[name.len()..];
    (rest.is_empty() || rest.eq_ignore_ascii_case(".dll")).then_some(())?;
    NAMES.iter().position(|n| symbol.starts_with(n))
}

/// The function of ours to bind the import `dll!symbol` to, whose own is the lifted function at
/// `address`; `None` leaves the import as it is.
pub(crate) fn observed(dll: &str, symbol: &str, address: usize) -> Option<usize> {
    let at = hooked(dll, symbol).filter(|_| rt::on())?;
    OWN[at].store(address, Relaxed);
    tracing::info!(symbol, "metal rt: the structure builder's calls are read");
    Some(match at {
        0 => crate::fn_addr!(build),
        1 => crate::fn_addr!(rehydrate),
        _ => crate::fn_addr!(copy),
    })
}

fn own(at: usize, args: &[u64]) -> u64 {
    count(Metric::BvhOwnCalls, 1);
    // SAFETY: the lifted function stored when the import was bound, with its caller's arguments.
    unsafe { call_win64(OWN[at].load(Relaxed), args) }
}

extern "system" fn build(this: u64, list: u64, count: u32, descs: u64) {
    let after = rt::last_call(list);
    match bvh_skip::kept(list, count, descs) {
        None => own(0, &[this, list, u64::from(count), descs]),
        Some(kept) if kept.is_empty() => 0,
        Some(kept) => own(0, &[this, list, kept.len() as u64, kept.as_ptr() as u64]),
    };
    rt::built(list, after, count, descs);
}

extern "system" fn rehydrate(this: u64, list: u64, count: u32, descs: u64, cpu: u64) -> i32 {
    let after = rt::last_call(list);
    let result = if bvh_skip::loads_left_out(count) {
        0
    } else {
        own(1, &[this, list, u64::from(count), descs, cpu]) as i32
    };
    if result >= 0 {
        rt::rehydrated(list, after, count, descs);
    }
    result
}

extern "system" fn copy(this: u64, list: u64, dest: u64, source: u64, mode: u32) {
    let after = rt::last_call(list);
    if !bvh_skip::copy_left_out(dest, source) {
        own(2, &[this, list, dest, source, u64::from(mode)]);
    }
    rt::copied(list, after, dest, source);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_builders_own_calls_are_read() {
        let build = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAX";
        assert_eq!(hooked("xboxbvhbuilder.DLL", build), Some(0));
        assert_eq!(hooked("XboxBvhBuilder", NAMES[2]), Some(2));
        assert_eq!(hooked("XboxBvhBuilder2.dll", build), None);
        assert_eq!(hooked("other.dll", build), None);
        assert_eq!(
            hooked(
                "XboxBvhBuilder.dll",
                "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@"
            ),
            None
        );
        // The signatures the import thunks are made with.
        for (name, sig) in [
            ("build", "iiii>v"),
            ("rehydrate", "iiiii>w"),
            ("copy", "iiiii>v"),
        ] {
            assert_eq!(
                crate::abi::declared("src/rt_builder.rs", name),
                Some(sig),
                "{name}"
            );
        }
    }
}

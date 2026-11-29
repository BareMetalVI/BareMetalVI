//! The native host: baremetal-gpu's work for a host GPU API reached through `baremetal_backend`'s
//! traits instead of `windows::Win32::Graphics::Direct3D12`. Platform neutral and generic over the
//! backend, so it builds (and is linted) on the Windows target too; on macOS it is instantiated with
//! `baremetal_metal::metal::Metal` ([`Host`]). The D3D12 host (`host.rs`, `draw.rs`, ...) is untouched.
//!
//! Module selection is by `cfg`, not at run time: `crate::host` and everything under it exist only
//! with `cfg(windows)`, and this module is what a macOS build links the title-facing objects
//! (`list.rs`, `queue.rs`, `fence.rs`) to.
//!
//! [`memory`] title memory as zero-copy pools (no shadow, watch or copy-back), [`descriptors`]
//! the title's views for the backend, [`list`] a command list, [`host`] queues, pipelines, heaps and
//! submission, [`title`] the title's queues, fences and lists on top of them; `glue` (macOS) is
//! the one instance the title-facing objects call, and its [`pool_observer`] is what the runtime's
//! physical-memory observer forwards to.

/// Whether environment variable `$name` is set, read once per call site (draws ask per draw).
macro_rules! env_set {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os($name).is_some())
    }};
}

/// Whether the pass trace's window is open (`BAREMETAL_TRACE_PASSES`, see `glue::pass_present`):
/// false unless that variable is set, so every pass-trace line costs one relaxed load otherwise.
static PASS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn pass_on() -> bool {
    PASS_ON.load(std::sync::atomic::Ordering::Relaxed)
}

pub mod addr;
pub mod console_state;
pub(crate) mod content_hash;
pub mod cpu_kind;
pub mod cpu_watch;
pub(crate) mod descriptor_trace;
pub mod descriptors;
pub mod freed;
mod entries;
#[cfg(target_os = "macos")]
pub(crate) mod glue;
#[cfg(target_os = "macos")]
pub(crate) mod rec_trace;
pub mod host;
#[cfg(target_os = "macos")]
pub(crate) mod ic_trace;
pub mod list;
#[cfg(target_os = "macos")]
pub(crate) mod list_local;
pub mod memory;
pub use memory::set_pool_release_hook;
#[cfg(target_os = "macos")]
pub mod offline;
pub mod shaders;
pub mod silent;
pub mod state;
pub mod textures;
pub mod title;
pub(crate) mod twin;

#[cfg(target_os = "macos")]
pub type Host = host::NativeHost<baremetal_metal::metal::Metal>;

#[cfg(target_os = "macos")]
pub use glue::{
    PreparedCompute, create_layer, frame_stats, frames_presented, last_frame, pass_key,
    pool_observer, pools, prepare_compute, set_event_hook, set_layer, shader_stats,
};

/// Reads `out.len()` bytes at `at` from this process, false if they cannot be read (unmapped
/// memory: the kernel checks, nothing faults).
pub fn safe_read(at: *const u8, out: &mut [u8]) -> bool {
    #[cfg(target_os = "macos")]
    {
        // Under Rosetta each kernel read is a trap (295 ms a frame in all): title memory a pool
        // backs is copied from the pool's own mapping instead; anything else falls through.
        static POOL_READS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *POOL_READS.get_or_init(|| std::env::var_os("BAREMETAL_POOL_READS").is_none_or(|v| v != "0"))
            && glue::pools().copy_mapped(at as usize, out)
        {
            return true;
        }
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_read_overwrite(
                task: u32,
                address: u64,
                size: u64,
                data: u64,
                out_size: *mut u64,
            ) -> i32;
        }
        let mut got = 0u64;
        // SAFETY: `out` is writable for its length; the kernel validates the source range.
        let r = unsafe {
            mach_vm_read_overwrite(
                mach_task_self_,
                at as u64,
                out.len() as u64,
                out.as_mut_ptr() as u64,
                &mut got,
            )
        };
        r == 0 && got == out.len() as u64
    }
    #[cfg(windows)]
    {
        crate::host::read_into(at, out)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = (at, out);
        false
    }
}

/// Whether all of `[at, at + len)` is mapped readable in this process now (one kernel query a
/// region; nothing is read). `false` where the host cannot ask.
pub fn readable(at: u64, len: u64) -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_region(
                task: u32,
                address: *mut u64,
                size: *mut u64,
                flavor: i32,
                info: *mut i32,
                count: *mut u32,
                object_name: *mut u32,
            ) -> i32;
        }
        /// `VM_REGION_BASIC_INFO_64` and its count of 32-bit words; `VM_PROT_READ`.
        const BASIC_INFO_64: i32 = 9;
        const BASIC_INFO_COUNT_64: u32 = 9;
        const PROT_READ: i32 = 1;
        let Some(end) = at.checked_add(len) else { return false };
        let mut next = at;
        while next < end {
            let (mut address, mut size, mut info, mut count, mut name) = (next, 0u64, [0i32; 16], BASIC_INFO_COUNT_64, 0u32);
            // SAFETY: out-parameters of the sizes the call writes; the kernel validates the address.
            let r = unsafe {
                mach_vm_region(mach_task_self_, &mut address, &mut size, BASIC_INFO_64, info.as_mut_ptr(), &mut count, &mut name)
            };
            // The region at or after `next`: a later start is a hole. `info[0]` is `protection`.
            if r != 0 || address > next || info[0] & PROT_READ == 0 || size == 0 {
                return false;
            }
            let Some(region_end) = address.checked_add(size) else { return true };
            next = region_end;
        }
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, len);
        false
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;

#[cfg(test)]
mod vertex_tests;

/// A hasher for the host's address-keyed sets and maps: each word is folded with a 128-bit
/// multiply. `BAREMETAL_FAST_HASH=0` gives SipHash instead (fixed keys). SipHash of one `usize`
/// showed as 5% of the submitting thread under Rosetta.
#[derive(Clone, Copy, Default)]
pub struct IdState;

pub struct IdHasher {
    fast: u64,
    sip: Option<std::hash::DefaultHasher>,
}

fn fast_hash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BAREMETAL_FAST_HASH").is_none_or(|v| v != "0"))
}

impl std::hash::BuildHasher for IdState {
    type Hasher = IdHasher;
    fn build_hasher(&self) -> IdHasher {
        IdHasher { fast: 0x243f_6a88_85a3_08d3, sip: (!fast_hash()).then(std::hash::DefaultHasher::new) }
    }
}

impl IdHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        let m = u128::from(self.fast ^ word) * 0x9e37_79b9_7f4a_7c15u128;
        self.fast = (m as u64) ^ ((m >> 64) as u64);
    }
}

impl std::hash::Hasher for IdHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if let Some(sip) = &mut self.sip {
            return sip.write(bytes);
        }
        let (words, rest) = bytes.as_chunks::<8>();
        for &c in words {
            self.mix(u64::from_le_bytes(c));
        }
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.mix(u64::from_le_bytes(w) ^ ((rest.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        match &mut self.sip {
            Some(sip) => sip.write_u64(n),
            None => self.mix(n),
        }
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        match &self.sip {
            Some(sip) => sip.finish(),
            None => self.fast,
        }
    }
}

/// Address-keyed sets and maps hashed with [`IdState`].
pub type IdSet<K> = std::collections::HashSet<K, IdState>;
pub type IdMap<K, V> = std::collections::HashMap<K, V, IdState>;

#[cfg(test)]
#[test]
fn id_hasher_spreads_aligned_addresses() {
    use std::hash::BuildHasher;
    // Page-aligned keys must not land in a few buckets.
    let mut buckets = std::collections::HashSet::new();
    for i in 0..4096u64 {
        let mut h = IdHasher { fast: 0x243f_6a88_85a3_08d3, sip: None };
        std::hash::Hasher::write_u64(&mut h, 0x7000_0000 + i * 0x1_0000);
        buckets.insert(std::hash::Hasher::finish(&h) & 4095);
    }
    assert!(buckets.len() > 2048, "{}", buckets.len());
    let mut s: IdSet<usize> = IdSet::default();
    s.extend([1, 2, 2, 0x1000]);
    assert_eq!(s.len(), 3);
    assert_eq!(IdState.hash_one(5usize), IdState.hash_one(5usize));
}

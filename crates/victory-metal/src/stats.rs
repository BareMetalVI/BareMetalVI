//! Counts for the window title bar: GPU memory, pipelines being built in the background and
//! failed command buffers. Reading them takes no lock the GPU host holds, so the window thread
//! can ask while the host is stalled.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

static DEVICE: OnceLock<Retained<ProtocolObject<dyn MTLDevice>>> = OnceLock::new();

/// Pipelines queued for a `pipeline-compile` thread or being built on one.
static COMPILING: AtomicUsize = AtomicUsize::new(0);
/// Background pipeline builds (conversion or compile) that ended in an error.
static COMPILE_FAILED: AtomicU64 = AtomicU64::new(0);
/// Command buffers Metal reported an error for, and those of them that ran out of memory. The
/// "command buffer failed" log lines stop after the first few; these do not.
static GPU_ERRORS: AtomicU64 = AtomicU64::new(0);
static GPU_OUT_OF_MEMORY: AtomicU64 = AtomicU64::new(0);

/// `kMTLCommandBufferErrorOutOfMemory`.
const OUT_OF_MEMORY: isize = 8;

/// What [`snapshot`] reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// The device's `currentAllocatedSize` and `recommendedMaxWorkingSetSize` in bytes; `None`
    /// before the first device.
    pub memory: Option<(u64, u64)>,
    pub compiling: usize,
    pub compile_failed: u64,
    pub gpu_errors: u64,
    pub gpu_out_of_memory: u64,
}

pub fn snapshot() -> Snapshot {
    Snapshot {
        memory: DEVICE.get().map(|d| (d.currentAllocatedSize() as u64, d.recommendedMaxWorkingSetSize())),
        compiling: COMPILING.load(Relaxed),
        compile_failed: COMPILE_FAILED.load(Relaxed),
        gpu_errors: GPU_ERRORS.load(Relaxed),
        gpu_out_of_memory: GPU_OUT_OF_MEMORY.load(Relaxed),
    }
}

pub(crate) fn set_device(device: &Retained<ProtocolObject<dyn MTLDevice>>) {
    let _ = DEVICE.set(device.clone());
}

/// One pipeline in [`Snapshot::compiling`] for as long as this lives.
pub(crate) struct Compile(());

impl Compile {
    pub(crate) fn queued() -> Compile {
        COMPILING.fetch_add(1, Relaxed);
        Compile(())
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        COMPILING.fetch_sub(1, Relaxed);
    }
}

/// `made`, counted if it is a failure.
pub(crate) fn built<T, E>(made: Result<T, E>) -> Result<T, E> {
    if made.is_err() {
        COMPILE_FAILED.fetch_add(1, Relaxed);
    }
    made
}

/// A command buffer ended with the `MTLCommandBufferError` code `code`.
pub(crate) fn command_buffer_failed(code: isize) {
    GPU_ERRORS.fetch_add(1, Relaxed);
    if code == OUT_OF_MEMORY {
        GPU_OUT_OF_MEMORY.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_device_reports_its_memory() {
        crate::metal::Metal::new().unwrap();
        let (_, recommended) = snapshot().memory.unwrap();
        assert!(recommended > 1 << 30, "{recommended}");
    }

    // One test: the counters are the process's, and other tests build pipelines.
    #[test]
    fn failures_are_counted_and_out_of_memory_apart() {
        assert_eq!(OUT_OF_MEMORY, objc2_metal::MTLCommandBufferError::OutOfMemory.0 as isize);
        let before = snapshot();
        command_buffer_failed(OUT_OF_MEMORY);
        command_buffer_failed(2);
        let _ = built::<(), ()>(Err(()));
        let after = snapshot();
        assert!(after.gpu_errors >= before.gpu_errors + 2);
        assert!(after.gpu_out_of_memory > before.gpu_out_of_memory);
        assert!(after.compile_failed > before.compile_failed);
        let one = Compile::queued();
        assert!(snapshot().compiling >= 1);
        drop(one);
    }
}

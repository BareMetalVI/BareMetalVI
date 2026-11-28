//! The live numbers in the window's title bar: frames per second, frames presented, RAM (the
//! game process's footprint and the whole Mac's use), GPU memory, how far shader translation
//! has got, pipelines being built and GPU errors.

use std::time::{Duration, Instant};

use victory_gpu::WindowStats;

/// How often the title changes; also the span the frame rate is averaged over.
const EVERY: Duration = Duration::from_secs(1);

const GIB: f64 = (1u64 << 30) as f64;

pub struct Meter {
    at: Instant,
    frames: u64,
}

impl Meter {
    pub fn new() -> Self {
        Meter { at: Instant::now(), frames: 0 }
    }

    /// The new title, once [`EVERY`] has passed since the last one.
    pub fn tick(&mut self) -> Option<String> {
        let span = self.at.elapsed();
        if span < EVERY {
            return None;
        }
        let stats = victory_gpu::window_stats();
        let fps = stats.frames.saturating_sub(self.frames) as f64 / span.as_secs_f64();
        self.at = Instant::now();
        self.frames = stats.frames;
        Some(text(fps, stats, footprint(), mac_used(), mac_total()))
    }
}

/// The title; a RAM figure that could not be read is shown as "?". It is kept short: the
/// system cuts off what does not fit the window.
fn text(fps: f64, s: WindowStats, game: Option<u64>, used: Option<u64>, total: Option<u64>) -> String {
    let gb = |b: Option<u64>| b.map_or_else(|| "?".into(), |b| format!("{:.1}", b as f64 / GIB));
    let shaders = if s.shaders == 0 {
        "waiting".into()
    } else {
        let state = if s.translated >= s.shaders { "loaded" } else { "loading" };
        format!("{state} {}/{} ({} refused)", s.translated.min(s.shaders), s.shaders, s.refused)
    };
    let m = s.metal;
    // "OVER": more than Metal recommends keeping resident.
    let gpu = m.memory.map_or_else(
        || "?".into(),
        |(now, limit)| format!("{}/{} GB{}", gb(Some(now)), gb(Some(limit)), if now > limit { " OVER" } else { "" }),
    );
    let oom = if m.gpu_out_of_memory > 0 { format!(" (OOM {})", m.gpu_out_of_memory) } else { String::new() };
    format!(
        "VIctory | {fps:.1} FPS | Frame {} | RAM {} GB (Mac {}/{}) | GPU {gpu} | Shaders {shaders} | \
         Compiling {} ({} failed) | GPU errors {}{oom}",
        s.frames,
        gb(game),
        gb(used),
        gb(total),
        m.compiling,
        m.compile_failed,
        m.gpu_errors,
    )
}

/// The game process's memory footprint in bytes.
fn footprint() -> Option<u64> {
    // SAFETY: all zeroes is a valid `rusage_info_v2`.
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: the flavour names the struct passed.
    let ok = unsafe {
        libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, (&raw mut info).cast())
    } == 0;
    ok.then_some(info.ri_phys_footprint)
}

fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
    let mut value = 0u64;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: a NUL-terminated name and an output of `len` bytes.
    let ok = unsafe {
        libc::sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0)
    } == 0;
    ok.then_some(value)
}

fn mac_total() -> Option<u64> {
    sysctl_u64(c"hw.memsize")
}

/// The Mac's memory in use, as Activity Monitor adds it up: app memory (internal less
/// purgeable), wired and compressed.
#[allow(deprecated)] // libc points to the `mach2` crate for `mach_host_self`.
fn mac_used() -> Option<u64> {
    // SAFETY: all zeroes is a valid `vm_statistics64`.
    let mut v: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: a buffer of `count` 32-bit words for `HOST_VM_INFO64`.
    let kr = unsafe {
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            (&raw mut v).cast(),
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return None;
    }
    let pages = u64::from(v.internal_page_count.saturating_sub(v.purgeable_count))
        + u64::from(v.wire_count)
        + u64::from(v.compressor_page_count);
    // The counts are in the kernel's pages. `vm.pagesize` says 16 KiB under Rosetta too, where
    // `sysconf` and `hw.pagesize` say this process's 4 KiB. (An int: the high half stays zero.)
    sysctl_u64(c"vm.pagesize").map(|page| pages * page)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_title_says_whether_the_shaders_are_loaded() {
        let mut s = WindowStats { frames: 1234, shaders: 200, translated: 50, refused: 3, ..Default::default() };
        let gib = |n: u64| Some(n << 30);
        s.metal.memory = Some((11 << 30, 17 << 30));
        s.metal.compiling = 7;
        assert_eq!(
            text(29.94, s, gib(6), gib(18), gib(24)),
            "VIctory | 29.9 FPS | Frame 1234 | RAM 6.0 GB (Mac 18.0/24.0) | GPU 11.0/17.0 GB | \
             Shaders loading 50/200 (3 refused) | Compiling 7 (0 failed) | GPU errors 0"
        );
        s.translated = 200;
        assert!(text(0.0, s, None, None, None).contains("Shaders loaded 200/200 (3 refused)"));
        let none = text(0.0, WindowStats::default(), None, None, None);
        assert!(none.contains("GPU ? | Shaders waiting"), "{none}");
    }

    #[test]
    fn the_title_flags_gpu_memory_over_the_limit_and_out_of_memory_errors() {
        let mut s = WindowStats::default();
        s.metal.memory = Some((19 << 30, 17 << 30));
        s.metal.compile_failed = 2;
        s.metal.gpu_errors = 31;
        s.metal.gpu_out_of_memory = 20;
        let title = text(0.3, s, None, None, None);
        assert!(title.contains("GPU 19.0/17.0 GB OVER"), "{title}");
        assert!(title.ends_with("Compiling 0 (2 failed) | GPU errors 31 (OOM 20)"), "{title}");
    }

    #[test]
    fn the_ram_figures_are_plausible() {
        let (game, used, total) = (footprint().unwrap(), mac_used().unwrap(), mac_total().unwrap());
        assert!(game > 1 << 20 && game < total);
        assert!(used > 1 << 30 && used <= total, "{used} of {total}");
        // Apple silicon's page, not the 4 KiB a Rosetta process is told it has.
        assert_eq!(sysctl_u64(c"vm.pagesize"), Some(16384));
        println!("game {game} used {used} total {total}");
    }
}

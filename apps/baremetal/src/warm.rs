//! The native host's warm-up: the containers earlier runs kept
//! (`baremetal_gpu::native::shaders::keep`) are translated into the cache a run reads
//! (`<cache>/native-shaders`), by the run's own code, with no title running. It is for the first
//! run after the translator changed, whose cache is empty. Two ways in: `baremetal translate
//! --cache` on a Mac ([`native`]: every kept container), and a run itself, before it starts the
//! title ([`before_title`]: the containers the last runs used, then the compute pipelines of
//! those a run bound).
//!
//! It goes from what runs saw, not from the game's files: the title hands the native host pieces
//! and the container is put together there, so a container found in a file has another cache key.
//! Only the plain translation is made (`native::shaders::translate`, what a run's prewarm asks
//! for): the translations a run asks for by how a shader is drawn (rectangle lists, extra
//! parameters, thread counts) and the render pipelines, which need a run's state, are still the
//! run's.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

use baremetal_gpu::native::shaders;
use baremetal_shader::HwStage;
use baremetal_shader::emit::HostShader;

pub fn native(jobs: Option<usize>) -> anyhow::Result<()> {
    let dir = baremetal_core::Config::load()?.cache_subdir("native-shaders")?;
    let Some(cache) = baremetal_gpu::shader_cache::use_native_cache(dir.clone()) else {
        anyhow::bail!("no native shader cache in {}", dir.display());
    };
    let files = shaders::kept();
    anyhow::ensure!(
        !files.is_empty(),
        "no containers kept in {} yet: run the title once, then warm up after the translator changes",
        dir.join("containers").display()
    );
    let threads = jobs.unwrap_or_else(cores);
    let started = Instant::now();
    // Each translation's Metal library is made on its worker, as a run converts it; the compute
    // shaders a run bound also get their pipelines in the archive afterwards. Render and mesh
    // pipelines need a run's state (targets, blend, vertex layout), which no file records.
    let first = first_binds();
    let bound: std::collections::HashSet<&str> = first.lines().map(str::trim).collect();
    let compute = Bound::default();
    let libraries = [const { AtomicUsize::new(0) }; 3];
    let each = |name: &str, h: HostShader| {
        let k = match shaders::convert_ahead(&h) {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(_) => 2,
        };
        libraries[k].fetch_add(1, Ordering::Relaxed);
        compute.keep(&bound, name, h);
    };
    let [cached, translated, refused, damaged] =
        translate(&files, threads, true, &Progress::new(), Some(&each));
    println!("cache        {}", cache.display());
    println!(
        "containers   {} in {:.1} s: {cached} already cached, {translated} translated, {refused} refused, {damaged} damaged",
        files.len(),
        started.elapsed().as_secs_f64()
    );
    let [libs, none, failed] = libraries.map(AtomicUsize::into_inner);
    let (hits, misses) = shaders::library_counts();
    println!(
        "libraries    {libs} ({hits} already on disk, {misses} converted), {failed} failed, {none} with no library (refused or another stage)"
    );
    let compute = compute.take();
    let compiling = Instant::now();
    let (made, failed) = shaders::compile_compute_ahead(&compute, &AtomicUsize::new(0)).map_err(anyhow::Error::msg)?;
    println!(
        "compute      {} of the first binds in {:.1} s: {made} pipelines in the archive, {failed} failed",
        compute.len(),
        compiling.elapsed().as_secs_f64()
    );
    println!("total        {:.1} s", started.elapsed().as_secs_f64());
    Ok(())
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Containers a run used within this long of the newest one are the last runs': a run dates each
/// container it uses (`prewarm::keep`), and each change to how the host puts containers together
/// leaves a set of about 20,000 no run asks for again. shortcut: a fixed span, so containers used
/// only in a session more than this before the last one are left to that run's prewarm; keep a
/// list per run if that ever matters.
const RECENT: Duration = Duration::from_secs(6 * 3600);

/// Where the prewarm before the title is, for the window: the step (0 none, 1 translating, 2
/// compiling compute pipelines), how many of how many are done, how many were refused, since when.
pub struct Progress {
    step: AtomicUsize,
    total: AtomicUsize,
    done: AtomicUsize,
    refused: AtomicUsize,
    since: Mutex<Option<Instant>>,
}

pub static PROGRESS: Progress = Progress::new();

impl Progress {
    const fn new() -> Self {
        Progress {
            step: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            refused: AtomicUsize::new(0),
            since: Mutex::new(None),
        }
    }

    fn start(&self, step: usize, total: usize) {
        *self.since.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        self.done.store(0, Ordering::Relaxed);
        self.refused.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
        self.step.store(step, Ordering::Relaxed);
    }

    /// What to show, and how far along the bar is (0 to 1); `None` when nothing is being prepared.
    pub fn shown(&self) -> Option<(String, f64)> {
        let elapsed = (*self.since.lock().unwrap_or_else(|e| e.into_inner()))?.elapsed();
        let [step, done, total, refused] =
            [&self.step, &self.done, &self.total, &self.refused].map(|a| a.load(Ordering::Relaxed));
        progress_text(step, done, total, refused, elapsed)
    }
}

/// "Preparing shaders: 5000 / 21596, 12 refused, about 40 s left": the ETA once a fiftieth is done.
fn progress_text(
    step: usize,
    done: usize,
    total: usize,
    refused: usize,
    elapsed: Duration,
) -> Option<(String, f64)> {
    let what = match step {
        1 => "Preparing shaders",
        2 => "Compiling compute pipelines",
        _ => return None,
    };
    let done = done.min(total);
    let mut text = format!("{what}: {done} / {total}");
    if refused > 0 {
        text += &format!(", {refused} refused");
    }
    if done > 0 && done < total && done * 50 >= total {
        let left = elapsed.as_secs_f64() * (total - done) as f64 / done as f64;
        text += &format!(", about {} s left", left.ceil() as u64);
    }
    Some((
        text,
        if total == 0 {
            1.0
        } else {
            done as f64 / total as f64
        },
    ))
}

/// The kept containers to prepare before the title: those used within [`RECENT`] of the newest,
/// the ones in the list of first binds (`first`, in its order) first, then the others by name.
fn select(files: Vec<(PathBuf, SystemTime)>, first: &[&str]) -> Vec<PathBuf> {
    let Some(newest) = files.iter().map(|f| f.1).max() else {
        return Vec::new();
    };
    let rank: std::collections::HashMap<&str, usize> =
        first.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let mut recent: Vec<(usize, PathBuf)> = files
        .into_iter()
        .filter(|f| newest.duration_since(f.1).is_ok_and(|age| age <= RECENT))
        .map(|(p, _)| {
            (
                p.file_name()
                    .and_then(|n| n.to_str())
                    .and_then(|n| rank.get(n))
                    .copied()
                    .unwrap_or(usize::MAX),
                p,
            )
        })
        .collect();
    recent.sort();
    recent.into_iter().map(|(_, p)| p).collect()
}

/// Before a run starts the title (`BAREMETAL_PREWARM_FIRST=0` turns it off): the containers the
/// last runs used are translated on every core, then the compute pipelines of those a run bound
/// are made into the host's library, while the window shows [`PROGRESS`]. The title's own timers
/// start with it, and it trips its watchdog after 30 s without a frame, so this cannot wait inside
/// the title. A warm cache makes it a few seconds of reading. Refusals are counted and shown, never fatal.
pub fn before_title() {
    if std::env::var_os("BAREMETAL_PREWARM_FIRST").is_some_and(|v| v == "0") {
        tracing::info!("no prewarm before the title (BAREMETAL_PREWARM_FIRST=0)");
        return;
    }
    let dated = shaders::kept()
        .into_iter()
        .filter_map(|p| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)));
    let first = first_binds();
    let first: Vec<&str> = first.lines().map(str::trim).collect();
    let files = select(dated.map(|(t, p)| (p, t)).collect(), &first);
    if files.is_empty() {
        return;
    }
    let started = Instant::now();
    PROGRESS.start(1, files.len());
    // Only those a run bound: a run makes a few hundred compute pipelines of some 2,700 compute
    // shaders it registers, and the others cost about 1 s of Metal's compiler each.
    let bound: std::collections::HashSet<&str> = first.iter().copied().collect();
    let compute = Bound::default();
    let [cached, translated, refused, damaged] =
        translate(&files, cores(), true, &PROGRESS, Some(&|name, h| compute.keep(&bound, name, h)));
    let compute = compute.take();
    tracing::info!(
        containers = files.len(),
        cached,
        translated,
        refused,
        damaged,
        secs = started.elapsed().as_secs(),
        "shaders translated before the title"
    );
    let compiling = Instant::now();
    PROGRESS.start(2, compute.len());
    let (made, failed) = baremetal_gpu::native::prepare_compute(&compute, &PROGRESS.done);
    *PROGRESS.since.lock().unwrap_or_else(|e| e.into_inner()) = None;
    tracing::info!(
        shaders = compute.len(),
        made,
        failed,
        secs = compiling.elapsed().as_secs(),
        total_secs = started.elapsed().as_secs(),
        "compute pipelines made before the title; starting it"
    );
}

/// Translates the kept containers in `files` on `threads` workers, counting each in `progress`.
/// Returns how many the cache held already, were translated now, were refused now, and did not
/// read back. With `each`, every translation is also handed to it on its worker, with the
/// container's file name (its short hash, as the list of first binds names it).
fn translate(
    files: &[PathBuf],
    threads: usize,
    log: bool,
    progress: &Progress,
    each: Option<&(dyn Fn(&str, HostShader) + Sync)>,
) -> [usize; 4] {
    let counts = [const { AtomicUsize::new(0) }; 4];
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.clamp(1, files.len().max(1)))
            .map(|_| {
                s.spawn(|| {
                    while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let k = match shaders::read_kept(file) {
                            None => 3,
                            Some(container) => {
                                let cached = shaders::cached(&container);
                                if cached && each.is_none() {
                                    0
                                } else {
                                    match shaders::translate(&container) {
                                        Ok(h) => {
                                            if let Some(each) = each {
                                                let name = file.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                                                each(&name, h);
                                            }
                                            usize::from(!cached)
                                        }
                                        Err(_) if cached => 0,
                                        Err(_) => 2,
                                    }
                                }
                            }
                        };
                        counts[k].fetch_add(1, Ordering::Relaxed);
                        if k >= 2 {
                            progress.refused.fetch_add(1, Ordering::Relaxed);
                        }
                        progress.done.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        // A line every 10 s: a cold cache takes minutes.
        let mut shown = Instant::now();
        while log && !workers.iter().all(|w| w.is_finished()) {
            std::thread::sleep(Duration::from_millis(100));
            if shown.elapsed() >= Duration::from_secs(10) {
                shown = Instant::now();
                let done: usize = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum();
                eprintln!(
                    "{done} of {} containers, {:.0} s",
                    files.len(),
                    started.elapsed().as_secs_f64()
                );
            }
        }
    });
    counts.map(AtomicUsize::into_inner)
}

/// The compute shaders of the list of first binds, named as a dispatch names them, gathered by
/// [`translate`]'s `each`.
#[derive(Default)]
struct Bound(Mutex<Vec<(String, HostShader)>>);

impl Bound {
    fn keep(&self, first: &std::collections::HashSet<&str>, name: &str, h: HostShader) {
        if h.stage == HwStage::Cs && first.contains(name) {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push((format!("compute {name}"), h));
        }
    }

    fn take(self) -> Vec<(String, HostShader)> {
        self.0.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

fn first_binds() -> String {
    baremetal_gpu::shader_cache::first_binds_file()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container a run kept is, after the warm-up, where the run looks for
    /// its translation; a second warm-up finds it there, and a damaged file
    /// is counted, not translated.
    #[test]
    fn the_warm_up_translates_what_a_run_kept() {
        let dir = std::env::temp_dir().join(format!("baremetal-warm-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        baremetal_gpu::shader_cache::use_native_cache(dir.clone()).expect("a cache folder");

        // A synthetic pixel program: v_mov_b32 v0, 1; an export; s_endpgm.
        let code: Vec<u8> = [0x7E00_0281u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let container = baremetal_shader::emit::graphics::container(
            baremetal_shader::HwStage::Ps,
            &code,
            &[0; 0x10],
        )
        .unwrap();
        assert!(shaders::kept().is_empty());
        shaders::keep(&container);
        std::fs::write(
            dir.join("containers").join("00000000000000aa"),
            b"cut short",
        )
        .unwrap();
        let files = shaders::kept();
        assert_eq!(files.len(), 2);

        assert!(!shaders::cached(&container));
        let progress = Progress::new();
        let (compute, bound) = (Bound::default(), std::collections::HashSet::from([""]));
        let [cached, translated, refused, damaged] =
            translate(&files, 2, false, &progress, Some(&|_, h| compute.keep(&bound, "", h)));
        assert_eq!((cached, translated + refused, damaged), (0, 1, 1));
        assert!(compute.take().is_empty(), "a pixel shader");
        assert_eq!(
            progress.done.load(Ordering::Relaxed),
            2,
            "every file counts once"
        );
        assert!(
            shaders::cached(&container),
            "where a run's `translate` looks"
        );
        assert_eq!(
            translate(&files, 2, false, &progress, None),
            [1, 0, 0, 1]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The last runs' containers only (dated by their use), the list of first binds first and in
    /// its order, then the rest by name.
    #[test]
    fn the_last_runs_containers_go_first_binds_first() {
        let now = SystemTime::now();
        let hour = Duration::from_secs(3600);
        let file = |name: &str, age: u32| (PathBuf::from("kept").join(name), now - hour * age);
        let files = vec![
            file("00000000000000dd", 0),
            file("00000000000000aa", 1),
            file("00000000000000cc", 5),
            file("00000000000000bb", 2),
            // An older host's set, used a day before the last run.
            file("00000000000000ee", 30),
        ];
        let names: Vec<String> = select(
            files,
            &["00000000000000cc", "00000000000000ee", "00000000000000bb"],
        )
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            names,
            [
                "00000000000000cc",
                "00000000000000bb",
                "00000000000000aa",
                "00000000000000dd"
            ]
        );
        assert!(select(Vec::new(), &[]).is_empty());
        // The span counts from the newest container, not from now: a week off changes nothing.
        let week = vec![
            file("00000000000000aa", 24 * 7),
            file("00000000000000bb", 24 * 7 + 1),
        ];
        assert_eq!(select(week, &[]).len(), 2);
    }

    #[test]
    fn progress_counts_shows_refusals_and_a_time_left() {
        let secs = Duration::from_secs;
        assert_eq!(progress_text(0, 0, 0, 0, secs(0)), None);
        // No time left before a fiftieth is done.
        assert_eq!(
            progress_text(1, 10, 1000, 0, secs(1)).unwrap(),
            ("Preparing shaders: 10 / 1000".to_owned(), 0.01)
        );
        assert_eq!(
            progress_text(1, 250, 1000, 3, secs(10)).unwrap(),
            (
                "Preparing shaders: 250 / 1000, 3 refused, about 30 s left".to_owned(),
                0.25
            )
        );
        assert_eq!(
            progress_text(2, 40, 40, 0, secs(5)).unwrap(),
            ("Compiling compute pipelines: 40 / 40".to_owned(), 1.0)
        );
        assert_eq!(
            progress_text(2, 0, 0, 0, secs(0)).unwrap().1,
            1.0,
            "nothing to compile is done"
        );
        // A running count shown with the step it belongs to.
        let p = Progress::new();
        assert_eq!(p.shown(), None, "not started");
        p.start(1, 4);
        p.done.fetch_add(1, Ordering::Relaxed);
        assert!(
            p.shown()
                .unwrap()
                .0
                .starts_with("Preparing shaders: 1 / 4, about ")
        );
        p.start(2, 2);
        assert_eq!(p.shown().unwrap().0, "Compiling compute pipelines: 0 / 2");
    }
}

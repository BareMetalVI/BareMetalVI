//! Metal libraries kept on disk: the converter's output (a metallib and its shader stage) for a
//! DXIL container, its root layout and the converter itself, so a later run skips the conversion.
//! Shared across translator builds under `<native-shaders>/metal`: entries are content-addressed by
//! the translated DXIL and layout, so a translator change only re-converts shaders whose DXIL
//! changed. One file per key, written to a temporary name and renamed (a reader sees all of it or
//! none); a file that is damaged, or made by another format, reads as a miss. The folder is the
//! user's cache folder (`baremetal_gpu::shader_cache::use_native_cache`), never the repo.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

/// Names the file format: part of every key, and the start of every file.
const MAGIC: &[u8; 4] = b"VML1";

/// Converted library files kept when [`prune`] runs: several times what a world run converts, so
/// libraries shared across translator builds stay while abandoned outputs are eventually removed.
const KEEP_LIBRARIES: usize = 8_192;

/// Entries modified within this window are never deleted by [`prune`], and [`read`] restamps an
/// older entry at most once per window so active libraries stay ahead of abandoned ones without
/// touching metadata on every hit.
const IN_USE: Duration = Duration::from_secs(60 * 60);

static DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps converted libraries in `dir` from now on.
pub fn use_dir(dir: PathBuf) {
    match std::fs::create_dir_all(&dir) {
        Ok(()) => {
            let _ = DIR.set(dir);
        }
        Err(e) => eprintln!("metal: no library cache at {}: {e}", dir.display()),
    }
}

/// The folder, if libraries are kept.
pub fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

/// The key of a conversion: every part that its output depends on.
pub fn key(parts: &[&[u8]]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(MAGIC);
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finalize().to_hex().to_string()
}

/// The payload stored under `key` in `dir`; `None` if there is none or it is damaged. Counted
/// in [`counts`].
pub fn read(dir: &Path, key: &str) -> Option<Vec<u8>> {
    read_at(dir, key, SystemTime::now())
}

fn read_at(dir: &Path, key: &str, now: SystemTime) -> Option<Vec<u8>> {
    let path = dir.join(key);
    let mut file = std::fs::File::open(&path).ok();
    let found = file.as_mut().and_then(|f| {
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes).ok()?;
        let rest = bytes.strip_prefix(MAGIC.as_slice())?;
        let (sum, payload) = rest.split_at_checked(32)?;
        (blake3::hash(payload).as_bytes() == sum).then(|| payload.to_vec())
    });
    if found.is_some()
        && is_library_name(key)
        && file
            .and_then(|f| f.metadata().ok())
            .and_then(|m| m.modified().ok())
            .is_some_and(|used| now.duration_since(used).is_ok_and(|age| age >= IN_USE))
        && let Ok(w) = std::fs::OpenOptions::new().write(true).open(&path)
    {
        let _ = w.set_modified(now);
    }
    (if found.is_some() { &HITS } else { &MISSES }).fetch_add(1, Ordering::Relaxed);
    found
}

/// Lookups since the start that found their entry, and those that did not: the slow-conversion
/// log line shows only conversions of 20 ms or more, which a hit never is.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Stores `payload` under `key` in `dir`, atomically. Failures are not fatal: the next run converts again.
pub fn write(dir: &Path, key: &str, payload: &[u8]) {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{key}.{}-{n}.tmp", std::process::id()));
    let bytes = [MAGIC.as_slice(), blake3::hash(payload).as_bytes(), payload].concat();
    if std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, dir.join(key))).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn is_library_name(name: &str) -> bool {
    name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Deletes converted library files in `dir` beyond the [`KEEP_LIBRARIES`] used most recently,
/// keeping any modified within [`IN_USE`] so another running slot is never disturbed. Pipeline
/// archives and crash markers are left alone.
pub fn prune(dir: &Path) {
    prune_at(dir, KEEP_LIBRARIES, SystemTime::now());
}

fn prune_at(dir: &Path, keep: usize, now: SystemTime) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut libs: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(is_library_name)
        })
        .map(|p| {
            let used = std::fs::metadata(&p)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (used, p)
        })
        .collect();
    libs.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut kept = 0usize;
    for (used, p) in libs {
        if now.duration_since(used).is_ok_and(|age| age < IN_USE) {
            kept += 1;
            continue;
        }
        if kept < keep {
            kept += 1;
            continue;
        }
        let _ = std::fs::remove_file(&p);
    }
}

/// Whether compiling the pipeline `key` names crashed Metal's compiler service on an earlier run
/// on this OS build ([`remember_crash`]).
pub fn crashed(key: &[u8]) -> bool {
    dir().is_some_and(|d| crashed_in(d, key))
}

/// Whether compiling the pipeline `key` names is recorded as crashed in `dir`.
pub fn crashed_in(dir: &Path, key: &[u8]) -> bool {
    dir.join(crash_name(key)).exists()
}

/// Remembers that compiling the pipeline `key` names crashed Metal's compiler service
/// (`XPC_ERROR_CONNECTION_INTERRUPTED`), so later runs refuse it at once instead of waiting through
/// Metal's retries again (about 30 s a pipeline on macOS 15). An OS update forgets it.
pub fn remember_crash(key: &[u8]) {
    if let Some(d) = dir() {
        remember_crash_in(d, key);
    }
}

/// Records in `dir` that compiling the pipeline `key` names crashed Metal's compiler service.
pub fn remember_crash_in(dir: &Path, key: &[u8]) {
    write(dir, &crash_name(key), b"");
}

fn crash_name(k: &[u8]) -> String {
    format!("crash-{}", &key(&[b"compiler crash", os_build().as_bytes(), k])[..32])
}

/// The OS build (`kern.osversion`), empty if it cannot be read.
#[cfg(not(target_os = "macos"))]
fn os_build() -> String {
    String::new()
}

/// The OS build (`kern.osversion`), empty if it cannot be read.
#[cfg(target_os = "macos")]
fn os_build() -> String {
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    // SAFETY: the name is NUL-terminated and `buf` holds `len` bytes.
    let ok = unsafe {
        libc::sysctlbyname(c"kern.osversion".as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0)
    } == 0;
    let s = if ok { &buf[..len.min(buf.len())] } else { &[][..] };
    String::from_utf8_lossy(s).trim_end_matches('\0').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_compiler_crash_is_remembered_for_its_pipeline_only() {
        let d = tempfile::tempdir().unwrap();
        // The folder is set once per process; this test is the only one that sets it.
        use_dir(d.path().to_path_buf());
        assert!(cfg!(not(target_os = "macos")) || !os_build().is_empty());
        assert!(!crashed(b"pipeline a"));
        remember_crash(b"pipeline a");
        assert!(crashed(b"pipeline a"));
        assert!(!crashed(b"pipeline b"));
    }

    #[test]
    fn payloads_round_trip() {
        let d = tempfile::tempdir().unwrap();
        let k = key(&[b"dxil", b"layout"]);
        assert_eq!(read(d.path(), &k), None);
        write(d.path(), &k, b"metallib bytes");
        assert_eq!(read(d.path(), &k).as_deref(), Some(&b"metallib bytes"[..]));
        // No temporary file is left behind.
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1);
    }

    #[test]
    fn lookups_are_counted() {
        let d = tempfile::tempdir().unwrap();
        let k = key(&[b"counted"]);
        let (hits, misses) = counts();
        assert_eq!(read(d.path(), &k), None);
        write(d.path(), &k, b"payload");
        assert!(read(d.path(), &k).is_some());
        // Other tests read too, at the same time: at least these two.
        let (h, m) = counts();
        assert!(h > hits && m > misses);
    }

    #[test]
    fn another_version_or_input_misses() {
        // Every part is in the key, and where one ends and the next starts counts.
        assert_ne!(key(&[b"ab", b"c"]), key(&[b"a", b"bc"]));
        assert_ne!(key(&[b"a", b"converter 1"]), key(&[b"a", b"converter 2"]));
        // A file of another format under the right name is a miss.
        let d = tempfile::tempdir().unwrap();
        let k = key(&[b"x"]);
        write(d.path(), &k, b"payload");
        let mut bytes = std::fs::read(d.path().join(&k)).unwrap();
        bytes[3] = b'0';
        std::fs::write(d.path().join(&k), bytes).unwrap();
        assert_eq!(read(d.path(), &k), None);
    }

    #[test]
    fn damaged_files_miss() {
        let d = tempfile::tempdir().unwrap();
        let k = key(&[b"x"]);
        write(d.path(), &k, b"payload");
        let good = std::fs::read(d.path().join(&k)).unwrap();
        for bad in [&good[..good.len() - 1], &good[..10], &[][..], b"VML1"] {
            std::fs::write(d.path().join(&k), bad).unwrap();
            assert_eq!(read(d.path(), &k), None);
        }
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        std::fs::write(d.path().join(&k), flipped).unwrap();
        assert_eq!(read(d.path(), &k), None);
    }

    #[test]
    fn old_unused_libraries_are_pruned_while_recent_and_non_library_files_stay() {
        let d = tempfile::tempdir().unwrap();
        let t = |s: u64| SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 + s);
        let keys: Vec<String> = (0..5u8).map(|n| key(&[&[n]])).collect();
        for (n, k) in keys.iter().enumerate() {
            write(d.path(), k, &[n as u8]);
            std::fs::OpenOptions::new()
                .write(true)
                .open(d.path().join(k))
                .unwrap()
                .set_modified(t(n as u64))
                .unwrap();
        }
        let archive = d.path().join("pipelines-deadbeef.metalarchive");
        std::fs::write(&archive, b"archive").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&archive)
            .unwrap()
            .set_modified(t(0))
            .unwrap();
        remember_crash_in(d.path(), b"bad-pso");
        let crash = d.path().join(crash_name(b"bad-pso"));
        std::fs::OpenOptions::new()
            .write(true)
            .open(&crash)
            .unwrap()
            .set_modified(t(0))
            .unwrap();

        // Within the hour of their modification, nothing is pruned.
        prune_at(d.path(), 3, t(10));
        assert!(keys.iter().all(|k| d.path().join(k).exists()));

        // A later build whose DXIL is unchanged reads keys[0] after IN_USE: its timestamp refreshes.
        assert_eq!(read_at(d.path(), &keys[0], t(2 * 3600)).as_deref(), Some(&[0u8][..]));

        // Two hours after that read, the three most recently used libraries (keys[0], keys[3], keys[4])
        // stay, unused keys[1] and keys[2] go, and the archive and crash marker are untouched.
        prune_at(d.path(), 3, t(4 * 3600));
        let left: Vec<bool> = keys.iter().map(|k| d.path().join(k).exists()).collect();
        assert_eq!(left, [true, false, false, true, true]);
        assert!(archive.exists());
        assert!(crashed_in(d.path(), b"bad-pso"));
    }
}

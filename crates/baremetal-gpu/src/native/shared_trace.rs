//! `BAREMETAL_TRACE_SHARED=<every>[,<hash>...]` (diagnostic, off unless set; #14): every
//! `<every>` presents (default 30), and at each present whose targets `BAREMETAL_DUMP_TARGETS`
//! dumps, the buffers that frame's G-buffer work shares, summed whole once the GPU has finished
//! it. Collected while each frame is recorded (and forgotten at a present not summed):
//!
//! - `rd` / `wr`: the buffers the tables of mesh dispatches into five or more targets (the
//!   G-buffer) name, read or unordered-access (the global table's `0.x`, host `:buf` buffers);
//! - `rec` / `cnt`: those dispatches' indirect argument records and count dwords;
//! - `cw`: the unordered-access buffers of compute programs whose hash starts with one of the
//!   `<hash>` given (8 digits or more).
//!
//! At the next present the host waits for every piece of work submitted so far (at most 2 s,
//! once per `<every>` presents), then logs a line per range, the same range once:
//! `SHARED present=<n> t=<s> kind=<kind> label=<slot.entry> progs=<first programs>+<more> at=<addr>
//! len=<bytes> hash=<16 digits> chg=<0|1 against the last sample> nz=<share of non-zero dwords>
//! fmin=<..> fmax=<..> nonfinite=<dwords> bad=<unreadable bytes>`, and `SHAREDSUM` with the counts.
//! `t` counts seconds from the first present, as `BAREMETAL_DUMP_TARGETS` names its files.
//!
//! `BAREMETAL_TRACE_SHARED_DUMP=<dir>,<label>[,<label>...]` also writes each range of those labels
//! (4 MiB or less) whose hash is new to it, as `<dir>/p<present>_<label>_<address>.bin`.

use super::glue::{MetalList, MetalTitle};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

struct Config {
    every: u64,
    writers: Vec<String>,
}

fn parse(v: &str) -> Config {
    let mut parts = v.split(',').map(str::trim);
    let every = parts.next().and_then(|s| s.parse().ok()).filter(|&e| e > 0).unwrap_or(30);
    let writers = parts
        .filter(|h| h.len() >= 8 && h.chars().all(|c| c.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .collect();
    Config { every, writers }
}

fn config() -> Option<&'static Config> {
    static C: OnceLock<Option<Config>> = OnceLock::new();
    C.get_or_init(|| std::env::var("BAREMETAL_TRACE_SHARED").ok().filter(|v| !v.is_empty() && v != "0").map(|v| parse(&v)))
        .as_ref()
}

pub(super) fn is_enabled() -> bool {
    config().is_some()
}

/// Whether ranges are collected: from the first present on, with the switch.
static COLLECTING: AtomicBool = AtomicBool::new(false);
/// `BAREMETAL_DUMP_TARGETS` dumped the targets of the frame being presented.
static DUMPED: AtomicBool = AtomicBool::new(false);

pub(super) fn target_dump() {
    DUMPED.store(true, Ordering::Relaxed);
}

/// Whether present `n` is summed: every `every`th, and one whose targets were dumped.
fn sums(n: u64, every: u64, dumped: bool) -> bool {
    dumped || n % every == 0
}

struct Range {
    kind: &'static str,
    label: String,
    progs: Vec<String>,
}

/// (address, bytes) -> what names it, for the frame collected.
static RANGES: Mutex<BTreeMap<(u64, u64), Range>> = Mutex::new(BTreeMap::new());

fn note(kind: &'static str, label: String, prog: &str, addr: u64, len: u64) {
    let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let r = ranges.entry((addr, len)).or_insert(Range { kind, label, progs: Vec::new() });
    if !r.progs.iter().any(|p| p == prog) {
        r.progs.push(prog.to_owned());
    }
}

/// The first 8 digits of a stage hash as `stage_hashes` gives it (`vertex <hash>`).
fn short(hash: &str) -> &str {
    let h = hash.rsplit(' ').next().unwrap_or(hash);
    &h[..h.len().min(8)]
}

/// A mesh dispatch being recorded: `record` its first indirect record, `stride` and `n` the
/// records of one `ExecuteIndirect`, `count` its count buffer.
pub(super) fn note_mesh(t: &MetalTitle, l: &MetalList, record: Option<u64>, count: Option<u64>, (stride, n): (u32, u32)) {
    if !COLLECTING.load(Ordering::Relaxed) || l.target_keys.len() < 5 {
        return;
    }
    let hashes = super::glue::stage_hashes(l.pipeline);
    let prog = hashes.first().map_or("?", |h| short(h));
    let (root, binding) = l.list.graphics_args();
    let mut limits: Vec<(u8, usize)> = Vec::new();
    if let Some(b) = binding {
        limits.extend(b.table_entries.iter().copied());
        if let Some(ps) = &b.ps {
            limits.extend(ps.table_entries.iter().copied());
        }
    }
    if limits.is_empty() {
        limits.push((255, 0));
    }
    for (label, uav, addr, len) in t.host.table_buffers(root, &limits) {
        note(if uav { "wr" } else { "rd" }, label, prog, addr, len);
    }
    if let Some(r) = record {
        // A mesh record is three dwords (group counts).
        note("rec", "-".into(), prog, r, u64::from(stride) * u64::from(n.saturating_sub(1)) + 12);
    }
    if let Some(c) = count {
        note("cnt", "-".into(), prog, c, 4);
    }
}

/// A compute dispatch being recorded (`entries`: its program's table entries per slot): its
/// unordered-access buffers if it is a named writer.
pub(super) fn note_dispatch(t: &MetalTitle, l: &MetalList, entries: Option<&[(u8, usize)]>) {
    let Some(c) = config() else { return };
    if !COLLECTING.load(Ordering::Relaxed) || c.writers.is_empty() {
        return;
    }
    let hashes = super::glue::stage_hashes(l.pipeline);
    let Some(prog) = hashes.iter().map(|h| short(h)).find(|h| c.writers.iter().any(|w| w.starts_with(*h) || h.starts_with(w.as_str()))) else {
        return;
    };
    for (label, uav, addr, len) in t.host.table_buffers(l.list.compute_args(), entries.unwrap_or_default()) {
        if uav {
            note("cw", label, prog, addr, len);
        }
    }
}

/// What a range holds: a hash of all its bytes, and of its dwords the non-zero share, the
/// finite float range and the count that are not finite floats.
#[derive(Default)]
struct Summary {
    hasher: blake3::Hasher,
    dwords: u64,
    nonzero: u64,
    nonfinite: u64,
    min: f32,
    max: f32,
    bad: u64,
}

impl Summary {
    fn new() -> Self {
        Summary { min: f32::INFINITY, max: f32::NEG_INFINITY, ..Default::default() }
    }

    fn add(&mut self, bytes: &[u8]) {
        self.hasher.update(bytes);
        for d in bytes.chunks_exact(4) {
            let d = u32::from_le_bytes(d.try_into().unwrap());
            self.dwords += 1;
            if d == 0 {
                continue;
            }
            self.nonzero += 1;
            let f = f32::from_bits(d);
            if f.is_finite() {
                self.min = self.min.min(f);
                self.max = self.max.max(f);
            } else {
                self.nonfinite += 1;
            }
        }
    }

    /// Bytes that could not be read: counted, and hashed as their count so a hole shows.
    fn unreadable(&mut self, n: u64) {
        self.bad += n;
        self.hasher.update(&n.to_le_bytes());
    }

    fn line(&self, hash: &str, chg: bool) -> String {
        let nz = self.nonzero as f64 / self.dwords.max(1) as f64;
        let (min, max) = if self.min <= self.max { (self.min, self.max) } else { (0.0, 0.0) };
        format!("hash={hash} chg={} nz={nz:.4} fmin={min:e} fmax={max:e} nonfinite={} bad={}", u8::from(chg), self.nonfinite, self.bad)
    }
}

fn hash_hex(s: &Summary) -> String {
    s.hasher.finalize().to_hex()[..16].to_string()
}

/// Reads `len` bytes at `at` (a host pointer) in pieces, as the GPU left them.
fn summarize(at: u64, len: u64) -> Summary {
    const PIECE: u64 = 1 << 20;
    let mut s = Summary::new();
    let mut buf = vec![0u8; PIECE.min(len) as usize];
    let mut off = 0;
    while off < len {
        let n = PIECE.min(len - off) as usize;
        if super::safe_read((at + off) as *const u8, &mut buf[..n]) {
            s.add(&buf[..n]);
        } else {
            s.unreadable(n as u64);
        }
        off += n as u64;
    }
    s
}

/// `BAREMETAL_TRACE_SHARED_DUMP`: the folder and the labels whose ranges are written.
fn dump_config() -> Option<&'static (String, Vec<String>)> {
    static C: OnceLock<Option<(String, Vec<String>)>> = OnceLock::new();
    C.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_SHARED_DUMP").ok()?;
        let mut parts = v.split(',').map(str::trim);
        let dir = parts.next().filter(|d| !d.is_empty())?.to_owned();
        Some((dir, parts.filter(|l| !l.is_empty()).map(str::to_owned).collect()))
    })
    .as_ref()
}

fn progs_text(progs: &[String]) -> String {
    let shown = progs.iter().take(3).cloned().collect::<Vec<_>>().join(",");
    match progs.len() {
        0..=3 => shown,
        n => format!("{shown}+{}", n - 3),
    }
}

/// At each present, after it is queued: sum the ranges of the frame presented once its work is
/// done when its turn comes, and start collecting the next frame.
pub(super) fn present(t: &mut MetalTitle) {
    use baremetal_backend::backend::ComputeBackend;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<HashMap<(u64, u64), String>>> = Mutex::new(None);
    let Some(c) = config() else { return };
    let start = *START.get_or_init(std::time::Instant::now);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dumped = DUMPED.swap(false, Ordering::Relaxed);
    if !COLLECTING.swap(true, Ordering::Relaxed) {
        // The first present: no frame collected yet.
    } else if !sums(n, c.every, dumped) {
        RANGES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    } else {
        let began = std::time::Instant::now();
        let mark = t.host.backend.work_mark();
        let mut done = true;
        if let Some(mark) = mark {
            while !t.host.backend.work_done(mark) {
                if began.elapsed().as_millis() > 2000 {
                    done = false;
                    break;
                }
                t.pump();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let waited = began.elapsed().as_millis();
        let ranges = std::mem::take(&mut *RANGES.lock().unwrap_or_else(|e| e.into_inner()));
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let last = last.get_or_insert_default();
        let secs = start.elapsed().as_secs();
        let (mut changed, mut bytes) = (0, 0u64);
        for ((addr, len), r) in &ranges {
            let at = t.host.resolve(*addr, *len).map_or(*addr, |(_, p)| p as u64);
            let s = summarize(at, *len);
            let hash = hash_hex(&s);
            let before = last.insert((*addr, *len), hash.clone());
            let chg = before.as_ref().is_some_and(|h| *h != hash);
            if before.as_ref() != Some(&hash)
                && *len <= 1 << 22
                && let Some((dir, labels)) = dump_config()
                && labels.contains(&r.label)
            {
                let mut bytes = vec![0u8; *len as usize];
                if super::safe_read(at as *const u8, &mut bytes) {
                    super::glue::write_dump(dir, &format!("p{n}_{}_{addr:x}.bin", r.label), &bytes);
                }
            }
            changed += usize::from(chg);
            bytes += len;
            eprintln!("SHARED present={n} t={secs} kind={} label={} progs={} at={addr:#x} len={len} {}", r.kind, r.label, progs_text(&r.progs), s.line(&hash, chg));
        }
        eprintln!(
            "SHAREDSUM present={n} t={secs} dumped={dumped} ranges={} changed={changed} bytes={bytes} gpu_done={done} held={} waited_ms={waited} ms={}",
            ranges.len(),
            t.holds(),
            began.elapsed().as_millis()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_takes_a_period_and_writer_hashes() {
        let c = parse("10,983E9558,caaaa0b4abcd,xyz,123");
        assert_eq!(c.every, 10);
        assert_eq!(c.writers, ["983e9558", "caaaa0b4abcd"]);
        assert_eq!(parse("0").every, 30);
        assert_eq!(parse("").every, 30);
    }

    #[test]
    fn a_summary_counts_dwords_and_tells_changed_bytes_apart() {
        let words = [0u32, 1.5f32.to_bits(), (-2.0f32).to_bits(), f32::NAN.to_bits()];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut a = Summary::new();
        a.add(&bytes);
        assert_eq!((a.dwords, a.nonzero, a.nonfinite), (4, 3, 1));
        assert_eq!((a.min, a.max), (-2.0, 1.5));
        let line = a.line(&hash_hex(&a), false);
        assert!(line.contains("nz=0.7500 fmin=-2e0 fmax=1.5e0 nonfinite=1 bad=0"), "{line}");
        let mut b = Summary::new();
        let mut other = bytes.clone();
        other[0] = 1;
        b.add(&other);
        assert_ne!(hash_hex(&a), hash_hex(&b));
        assert_eq!(hash_hex(&a).len(), 16);
    }

    #[test]
    fn an_unreadable_piece_changes_the_hash_and_is_counted() {
        let (mut a, mut b) = (Summary::new(), Summary::new());
        a.add(&[0; 8]);
        b.add(&[0; 8]);
        b.unreadable(4096);
        assert_ne!(hash_hex(&a), hash_hex(&b));
        assert!(b.line("x", true).ends_with("chg=1 nz=0.0000 fmin=0e0 fmax=0e0 nonfinite=0 bad=4096"));
    }

    #[test]
    fn summarize_reads_memory_in_pieces() {
        let v: Vec<u8> = (0..3_000_000u32).map(|i| i as u8).collect();
        let mut whole = Summary::new();
        whole.add(&v);
        let s = summarize(v.as_ptr() as u64, v.len() as u64);
        assert_eq!(hash_hex(&s), hash_hex(&whole));
        assert_eq!(s.bad, 0);
    }

    #[test]
    fn a_present_is_summed_in_its_turn_or_when_its_targets_were_dumped() {
        assert!(sums(30, 30, false));
        assert!(!sums(31, 30, false));
        assert!(sums(31, 30, true));
        assert!(sums(7, 1, false));
    }

    #[test]
    fn programs_and_hashes_are_shortened() {
        assert_eq!(short("vertex 3ca7b326a71d3c52"), "3ca7b326");
        assert_eq!(progs_text(&["a".into(), "b".into(), "c".into(), "d".into(), "e".into()]), "a,b,c+2");
        assert_eq!(progs_text(&["a".into()]), "a");
    }

    #[test]
    fn nothing_is_collected_without_the_switch() {
        assert!(!is_enabled());
        assert!(!COLLECTING.load(Ordering::Relaxed));
    }
}

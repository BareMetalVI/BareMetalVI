//! `BAREMETAL_CAPTURE_DISPATCH=<shader hash>[:<nth>]`: one compute dispatch written to disk, to
//! replay it offline on Metal through the translator and the host and compare what it writes
//! (docs/native-host-2.md, "Capturing one dispatch"). A wrong translation or binding is then
//! bisected in seconds, without the game.
//!
//! Ported from bulbulogludemir's VIctory-Metal fork (https://github.com/bulbulogludemir/VIctory-Metal),
//! with his permission: his capture-and-replay method. GPL-3.0, as this repository.
//!
//! The `<nth>` direct dispatch (from 1) of a pipeline with that shader is captured: its container,
//! group counts, root constants, root view addresses, the views of its descriptor tables, and the
//! title memory those name (root views up to [`MOST`] bytes, buffer views up to their size or
//! [`MOST`]) copied on the GPU in queue order right before and right after it. Two presents later
//! the copies are read back and the capture written to `<BAREMETAL_CAPTURE_DIR>/dispatch-capture-<hash>-<nth>`.
//! Not captured: textures, memory the program reaches through pointers it loads, views it takes
//! from the heap by index, indirect dispatches and dispatches of thread counts.

use super::glue::{MetalList, MetalTitle};
use super::host::EntryView;
use super::list::Root;
use crate::descriptor::View;
use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc};
use baremetal_metal::metal::Metal;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Bytes of one region copied at most.
pub const MOST: u64 = 16 << 20;
/// Bytes of one row of a copy texture (`R32Uint`, 16384 wide).
const ROW: usize = 65536;
/// What a copy texture holds before the copy lands.
const UNWRITTEN: u8 = 0xA5;

/// A descriptor table root parameter: its views from its first entry (`None`: no view, or a view
/// of a resource object, which a replay cannot make).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Table {
    pub sampler: bool,
    pub entries: Vec<Option<View>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Arg {
    Constants(Vec<u32>),
    View(u64),
    Table(Table),
}

/// Title memory at `addr`, before and after the dispatch (the same length; `after` empty if not
/// known).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Region {
    pub addr: u64,
    pub before: Vec<u8>,
    pub after: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Capture {
    /// The shader's short hash, as logged.
    pub shader: String,
    pub container: Vec<u8>,
    pub groups: [u32; 3],
    /// Root parameters by slot.
    pub args: Vec<(usize, Arg)>,
    pub regions: Vec<Region>,
}

fn hex(w: &[u32]) -> String {
    w.iter().map(|w| format!(" {w:x}")).collect()
}

fn view_text(v: &Option<View>) -> String {
    match v {
        None => "none".into(),
        Some(View::Constant(a, n)) => format!("constant {a:x} {n:x}"),
        Some(View::Placed(u, r, d)) => format!("placed {:x}{}{}", u8::from(*u), hex(r), hex(d)),
        Some(View::Sampler(w)) => format!("sampler{}", hex(w)),
        Some(View::ConsoleSampler(w)) => format!("console-sampler{}", hex(w)),
        Some(View::Shader(..) | View::Unordered(..)) => "object".into(),
    }
}

#[cfg(test)]
fn num(t: Option<&&str>) -> Result<u64, String> {
    let t = t.ok_or("line too short")?;
    u64::from_str_radix(t, 16).map_err(|e| format!("{t}: {e}"))
}

#[cfg(test)]
fn words<const N: usize>(t: &[&str]) -> Result<[u32; N], String> {
    let w: Vec<u32> = t.iter().map(|t| num(Some(t)).map(|v| v as u32)).collect::<Result<_, _>>()?;
    w.try_into().map_err(|w: Vec<u32>| format!("{} words, not {N}", w.len()))
}

#[cfg(test)]
fn parse_view(t: &[&str]) -> Result<Option<View>, String> {
    Ok(match t.first().copied() {
        Some("none" | "object") => None,
        Some("constant") => Some(View::Constant(num(t.get(1))?, num(t.get(2))? as u32)),
        Some("placed") if t.len() == 32 => Some(View::Placed(num(t.get(1))? != 0, words(&t[2..16])?, words(&t[16..])?)),
        Some("sampler") => Some(View::Sampler(words(&t[1..])?)),
        Some("console-sampler") => Some(View::ConsoleSampler(words(&t[1..])?)),
        _ => return Err(format!("bad entry {t:?}")),
    })
}

fn region_file(dir: &Path, addr: u64, what: &str) -> PathBuf {
    dir.join(format!("region-{addr:x}-{what}.bin"))
}

impl Capture {
    /// `dir/dispatch.txt` (numbers in hex), `dir/shader.bin` and two files a region.
    pub fn write(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut s = String::from("# baremetal dispatch capture (docs/native-host-2.md); numbers in hex\n");
        let _ = writeln!(s, "shader {}", self.shader);
        let _ = writeln!(s, "groups{}", hex(&self.groups));
        for (slot, a) in &self.args {
            let _ = match a {
                Arg::Constants(c) => writeln!(s, "constants {slot:x}{}", hex(c)),
                Arg::View(at) => writeln!(s, "view {slot:x} {at:x}"),
                Arg::Table(t) => {
                    let kind = if t.sampler { "sampler" } else { "resource" };
                    let _ = writeln!(s, "table {slot:x} {kind} {:x}", t.entries.len());
                    t.entries.iter().try_for_each(|e| writeln!(s, "entry {}", view_text(e)))
                }
            };
        }
        for r in &self.regions {
            let _ = writeln!(s, "region {:x} {:x}", r.addr, r.before.len());
            std::fs::write(region_file(dir, r.addr, "before"), &r.before)?;
            if !r.after.is_empty() {
                std::fs::write(region_file(dir, r.addr, "after"), &r.after)?;
            }
        }
        std::fs::write(dir.join("shader.bin"), &self.container)?;
        std::fs::write(dir.join("dispatch.txt"), s)
    }

    #[cfg(test)]
    pub fn read(dir: &Path) -> Result<Capture, String> {
        let file = |p: PathBuf| std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()));
        let text = String::from_utf8(file(dir.join("dispatch.txt"))?).map_err(|e| e.to_string())?;
        let mut c = Capture { shader: String::new(), container: file(dir.join("shader.bin"))?, groups: [0; 3], args: Vec::new(), regions: Vec::new() };
        for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let t: Vec<&str> = line.split_whitespace().collect();
            match t[0] {
                "shader" => c.shader = t.get(1).ok_or("no shader hash")?.to_string(),
                "groups" => c.groups = words(&t[1..])?,
                "constants" => c.args.push((num(t.get(1))? as usize, Arg::Constants(t[2..].iter().map(|w| num(Some(w)).map(|v| v as u32)).collect::<Result<_, _>>()?))),
                "view" => c.args.push((num(t.get(1))? as usize, Arg::View(num(t.get(2))?))),
                "table" => c.args.push((num(t.get(1))? as usize, Arg::Table(Table { sampler: t.get(2) == Some(&"sampler"), entries: Vec::new() }))),
                "entry" => match c.args.last_mut() {
                    Some((_, Arg::Table(table))) => table.entries.push(parse_view(&t[1..])?),
                    _ => return Err("an entry outside a table".into()),
                },
                "region" => {
                    let addr = num(t.get(1))?;
                    let before = file(region_file(dir, addr, "before"))?;
                    if before.len() as u64 != num(t.get(2))? {
                        return Err(format!("region {addr:x}: its file is not {} bytes", t[2]));
                    }
                    let after = std::fs::read(region_file(dir, addr, "after")).unwrap_or_default();
                    c.regions.push(Region { addr, before, after });
                }
                w => return Err(format!("unknown line {w}")),
            }
        }
        Ok(c)
    }
}

/// The shader hash and dispatch number `BAREMETAL_CAPTURE_DISPATCH` names; `None` when unset.
pub fn target() -> Option<&'static (String, u64)> {
    static T: OnceLock<Option<(String, u64)>> = OnceLock::new();
    T.get_or_init(|| {
        let v = std::env::var("BAREMETAL_CAPTURE_DISPATCH").ok().filter(|v| !v.is_empty())?;
        let t = parse_target(&v);
        if t.is_none() {
            tracing::warn!(value = v, "BAREMETAL_CAPTURE_DISPATCH wants <16-digit shader hash>[:<nth, from 1>]; off");
        }
        t
    })
    .as_ref()
}

fn parse_target(v: &str) -> Option<(String, u64)> {
    let (hash, nth) = v.trim().split_once(':').unwrap_or((v.trim(), "1"));
    let hash = hash.to_ascii_lowercase();
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some(())?;
    Some((hash, nth.parse().ok().filter(|&n| n > 0)?))
}

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Where captures go (the app checks it is outside the repository first).
pub fn use_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// A capture whose copies are recorded, to read back once the GPU is done with them.
pub(super) struct Taken {
    capture: Capture,
    /// Each region's length and its before and after copies.
    copies: Vec<(usize, Rc<Texture>, Rc<Texture>)>,
    frame: u64,
}

type Texture = <Metal as ResourceBackend>::Texture;

struct Pending(Option<Taken>);
// SAFETY: only touched while the title is held (`with_title`), like the title's own `Rc`s.
unsafe impl Send for Pending {}

static PENDING: Mutex<Pending> = Mutex::new(Pending(None));
static SEEN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Right before the direct dispatch of `groups` on `l` is encoded: if it is the one to capture,
/// its arguments and the "before" copies of the memory they name.
pub(super) fn before(t: &MetalTitle, l: &mut MetalList, groups: [u32; 3], entries: Option<&[(u8, usize)]>) -> Option<Taken> {
    let (hash, nth) = target()?;
    let (stages, _) = crate::pipeline::native_stages(l.pipeline as crate::object::This)?;
    let shader = stages.iter().find(|(_, s)| s.hash == *hash)?.1.clone();
    if SEEN.fetch_add(1, Ordering::Relaxed) + 1 != *nth {
        return None;
    }
    let container = match shader.container_again() {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(hash, "BAREMETAL_CAPTURE_DISPATCH: no container to capture: {e}");
            return None;
        }
    };
    let memory = t.host.memory();
    let covered = |addr: u64, most: u64| super::glue::root_mapped(|n| memory.resolve(addr, n).is_some(), most);
    let root = l.list.compute_args().to_vec();
    let (mut args, mut ranges) = (Vec::new(), Vec::new());
    for (slot, r) in root.iter().enumerate() {
        match r {
            Some(Root::Constants(c)) => args.push((slot, Arg::Constants(c.clone()))),
            Some(Root::View(a)) => {
                args.push((slot, Arg::View(*a)));
                ranges.push((*a, covered(*a, MOST)));
            }
            Some(Root::Table(h, at)) => {
                let sampler = h.kind == baremetal_backend::resources::HeapKind::Sampler;
                let step = u64::from(crate::descriptor::increment(u32::from(sampler)).unwrap_or(32));
                let wanted = entries.map_or(8, |e| e.iter().filter(|e| usize::from(e.0) == slot).map(|e| e.1).max().unwrap_or(8));
                let n = wanted.min(h.count.saturating_sub(*at));
                let views = (0..n).map(|k| crate::descriptor::view(h.start + (at + k) as u64 * step).filter(|v| !matches!(v, View::Shader(..) | View::Unordered(..))));
                args.push((slot, Arg::Table(Table { sampler, entries: views.collect() })));
                for k in 0..n as u64 {
                    if let Some(EntryView::Buffer { addr, size, .. }) = t.host.entry_view(&root, slot, k) {
                        ranges.push((addr, covered(addr, u64::from(size).min(MOST))));
                    }
                }
            }
            None => {}
        }
    }
    // 16-byte units, overlapping ones merged: each byte is copied once.
    let mut spans: Vec<(u64, u64)> = ranges.into_iter().filter(|r| r.1 > 0).map(|(a, n)| (a & !15, (a + n + 15) & !15)).collect();
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let mut copies = Vec::new();
    let mut regions = Vec::new();
    for (a, b) in merged {
        let len = (b - a) as usize;
        let tex = || {
            let mut desc = TextureDesc::d2(Format::R32Uint, ROW / 4, len.div_ceil(ROW));
            desc.mips = 1;
            let tex = t.host.texture(&desc).ok()?;
            let fill = vec![UNWRITTEN; len.div_ceil(ROW) * ROW];
            t.host.backend.upload_texture(&tex, 0, 0, &fill, ROW, fill.len());
            Some(tex)
        };
        let (Some(before), Some(after)) = (tex(), tex()) else { continue };
        copy(&mut l.list, a, len, &before);
        copies.push((len, before, after));
        regions.push(Region { addr: a, before: Vec::new(), after: Vec::new() });
    }
    tracing::info!(hash, nth, regions = regions.len(), "BAREMETAL_CAPTURE_DISPATCH: dispatch captured; written two presents from now");
    let capture = Capture { shader: hash.clone(), container, groups, args, regions };
    Some(Taken { capture, copies, frame: PRESENTS.load(Ordering::Relaxed) })
}

/// Right after the captured dispatch is encoded: the "after" copies.
pub(super) fn after(l: &mut MetalList, taken: Taken) {
    for (r, (len, _, after)) in taken.capture.regions.iter().zip(&taken.copies) {
        copy(&mut l.list, r.addr, *len, after);
    }
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).0 = Some(taken);
}

/// `len` bytes of title memory at `addr` (16-byte units) into the rows of `tex`.
fn copy(list: &mut super::list::NativeList<Metal>, addr: u64, len: usize, tex: &Rc<Texture>) {
    let rows = len / ROW;
    if rows > 0 {
        list.copy_buffer_to_texture(addr, rows * ROW, ROW, rows * ROW, [ROW / 4, rows, 1], tex, 0, 0, [0, 0, 0]);
    }
    let rest = len % ROW;
    if rest > 0 {
        list.copy_buffer_to_texture(addr + (rows * ROW) as u64, rest, rest, rest, [rest / 4, 1, 1], tex, 0, 0, [0, rows, 0]);
    }
}

/// At each present: the capture written once the GPU is done with its copies (two presents on).
pub(super) fn present(t: &MetalTitle) {
    if target().is_none() {
        return;
    }
    let frame = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if !pending.0.as_ref().is_some_and(|p| p.frame + 2 <= frame) {
        return;
    }
    let Some(Taken { mut capture, copies, .. }) = pending.0.take() else { return };
    drop(pending);
    let read = |tex: &Texture, len: usize| {
        let mut raw = vec![0u8; len.div_ceil(ROW) * ROW];
        let n = raw.len();
        t.host.backend.read_texture(tex, 0, 0, &mut raw, ROW, n);
        raw.truncate(len);
        raw
    };
    for (r, (len, before, after)) in capture.regions.iter_mut().zip(&copies) {
        (r.before, r.after) = (read(before, *len), read(after, *len));
        if r.after.iter().all(|&b| b == UNWRITTEN) {
            tracing::warn!(addr = format!("{:#x}", r.addr), "BAREMETAL_CAPTURE_DISPATCH: a copy did not land (the list was not run?)");
        }
    }
    let Some(dir) = DIR.get() else {
        tracing::warn!("BAREMETAL_CAPTURE_DISPATCH: no capture folder set; nothing written");
        return;
    };
    let (hash, nth) = target().expect("checked above");
    let dir = dir.join(format!("dispatch-capture-{hash}-{nth}"));
    match capture.write(&dir) {
        Ok(()) => tracing::info!(dir = %dir.display(), "BAREMETAL_CAPTURE_DISPATCH: capture written"),
        Err(e) => tracing::warn!(dir = %dir.display(), "BAREMETAL_CAPTURE_DISPATCH: not written: {e}"),
    }
}

/// Replays `c` on `t`'s GPU: its memory regions shown at their title addresses (from `before`),
/// its tables in heaps of its own, the dispatch run; returns each region's bytes after it.
#[cfg(test)]
pub(super) fn replay(t: &mut super::title::Title<Metal>, c: &Capture) -> Result<Vec<Vec<u8>>, String> {
    use super::memory::{PoolInfo, PoolObserver};
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_backend::resources::HeapKind;
    let shader = super::shaders::translate(&c.container)?;
    let super::title::Pipe::Compute(pso) = t.compute_pipe(&shader, &c.shader) else {
        return Err(format!("no pipeline: {:?}", t.shaders));
    };
    // One pool; each region at an offset of the same 16 KiB phase as its address.
    let mut at = Vec::new();
    let mut len = 0usize;
    for r in &c.regions {
        let o = len.next_multiple_of(16384) + (r.addr % 16384) as usize;
        at.push(o);
        len = o + r.before.len();
    }
    let mem = baremetal_metal::mem::Alias::new(len.next_multiple_of(16384).max(16384)).map_err(|e| format!("alias: {e}"))?;
    let info = PoolInfo { id: 0xCA97, base: mem.primary as usize, len: mem.len, memory_entry: None };
    let memory = t.host.memory();
    memory.pool_created(&info);
    for (r, o) in c.regions.iter().zip(&at) {
        // SAFETY: inside the pool's own mapping; the GPU is idle.
        unsafe { std::ptr::copy_nonoverlapping(r.before.as_ptr(), mem.primary.add(*o), r.before.len()) };
        memory.mapped(r.addr as usize, r.before.len(), &info, *o);
    }
    // The tables of a kind one after another in a heap of their own.
    let mut slots: [Vec<u32>; 2] = Default::default();
    let mut first = Vec::new();
    for (_, a) in &c.args {
        if let Arg::Table(tb) = a {
            let k = usize::from(tb.sampler);
            first.push(slots[k].len() / 8);
            slots[k].resize(slots[k].len() + 8 * tb.entries.len().max(1), 0);
        }
    }
    let mut heaps: [Option<Rc<super::list::NativeHeap<Metal>>>; 2] = [None, None];
    for (k, s) in slots.iter().enumerate().filter(|(_, s)| !s.is_empty()) {
        let kind = if k == 1 { HeapKind::Sampler } else { HeapKind::Resource };
        heaps[k] = Some(t.host.heap(kind, s.as_ptr() as u64, s.len() / 8)?);
    }
    let mut tables = first.iter();
    let mut l = super::list::NativeList::default();
    l.set_heaps(heaps[0].as_ref(), heaps[1].as_ref());
    l.set_compute_pipeline(&pso);
    for (slot, a) in &c.args {
        match a {
            Arg::Constants(w) => l.set_compute_root_constants(*slot, w),
            Arg::View(v) => l.set_compute_root_view(*slot, *v),
            Arg::Table(tb) => {
                let start = *tables.next().expect("counted above");
                let k = usize::from(tb.sampler);
                let base = slots[k].as_ptr() as u64;
                for (i, v) in tb.entries.iter().enumerate() {
                    if let Some(v) = v {
                        let handle = base + ((start + i) * 32) as u64;
                        crate::descriptor::record(handle, v.clone());
                        t.host.mirror(handle)?;
                    }
                }
                l.set_compute_root_table(*slot, heaps[k].as_ref().expect("made above"), start);
            }
        }
    }
    let [x, y, z] = c.groups;
    l.dispatch(x, y, z)?;
    let q = t.host.backend.create_queue()?;
    let f = t.host.backend.create_fence(0)?;
    t.host.execute(&q, &[&l], &[], &[(&f, 1)])?;
    if !t.host.backend.wait(&f, 1, 10_000) {
        return Err("the GPU did not finish".into());
    }
    let out = c.regions.iter().zip(&at).map(|(r, o)| {
        // SAFETY: inside the pool's own mapping; read after the fence wait.
        unsafe { std::slice::from_raw_parts(mem.primary.add(*o), r.before.len()) }.to_vec()
    });
    Ok(out.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A title on this Mac's GPU; `None` (skipped) without the Metal Shader Converter.
    fn title() -> Option<super::super::title::Title<Metal>> {
        if !Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists() && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none() {
            eprintln!("skipped: Metal Shader Converter not installed");
            return None;
        }
        Some(super::super::title::Title::new(Metal::new().unwrap(), std::sync::Arc::new(super::super::memory::PoolTable::default())))
    }

    #[test]
    fn the_switch_names_a_hash_and_a_dispatch() {
        assert_eq!(parse_target("0123456789ABCDEF"), Some(("0123456789abcdef".into(), 1)));
        assert_eq!(parse_target("0123456789abcdef:3"), Some(("0123456789abcdef".into(), 3)));
        assert_eq!(parse_target("0123456789abcdef:0"), None);
        assert_eq!(parse_target("0123456789abcde"), None);
    }

    /// A program storing 0x1234 at the start of the raw UAV in entry 0 of the table its user SGPR 4
    /// names (wave32, 32 threads, 5 user SGPRs), as a console container.
    fn store_program() -> Vec<u8> {
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let code = words(&[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E02_02FF,
            0x0000_1234, // v_mov_b32 v1, 0x1234
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let registers = words(&[0, 0, 0, 32 | 1 << 16, 1 | 1 << 4 << 16, 1, 5 << 1]);
        let mut uav = [0u8; 32];
        uav[0] = 0x41;
        uav[4..6].copy_from_slice(&[3, 3]);
        uav[16] = 1;
        uav[20..23].copy_from_slice(&[4, 4, 0]);
        let mut metadata = words(&[0x403, 0, code.len() as u32 / 4, 0, 0]);
        metadata.extend([0x40, 4, 1, 0]);
        metadata.extend(uav);
        metadata.extend([0x43].into_iter().chain([0; 31]));
        let size = metadata.len() as u32 - 0x14;
        metadata[4..8].copy_from_slice(&size.to_le_bytes());
        let pieces = [registers, vec![0; 0x14], code, metadata];
        let mut record = Vec::new();
        for p in &pieces {
            record.extend((p.as_ptr() as u64).to_le_bytes());
            record.extend((p.len() as u64).to_le_bytes());
        }
        // SAFETY: four pairs over live vectors.
        unsafe { crate::pipeline::compute_container(None, record.as_ptr()) }.expect("a container")
    }

    /// A capture of the program above written, read back the same, and replayed: the program's
    /// store lands in the region and nothing else changes.
    #[test]
    fn a_written_capture_reads_back_and_replays_its_dispatch() {
        let container = store_program();
        let shader = super::super::shaders::translate(&container).expect("translated");
        let binding = super::super::list::Binding::of(&shader);
        let slot = binding.user_data.iter().find(|u| u.root == baremetal_shader::RootType::Table).expect("a table").slot;
        // A raw UAV of 64 dwords at a title address nothing in this process is at.
        let va = 0x12_3450_0000u64;
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut desc = [0u32; 16];
        (desc[1], desc[4], desc[8], desc[10], desc[11]) = (1, 64, 1, va as u32, (va >> 32) as u32);
        let mut expect = vec![0xEEu8; 4096];
        expect[..4].copy_from_slice(&0x1234u32.to_le_bytes());
        let c = Capture {
            shader: blake3::hash(&container).to_hex()[..16].to_owned(),
            container,
            groups: [1, 1, 1],
            args: vec![(usize::from(slot), Arg::Table(Table { sampler: false, entries: vec![Some(View::Placed(true, resource, desc))] }))],
            regions: vec![Region { addr: va, before: vec![0xEE; 4096], after: expect.clone() }],
        };
        let dir = tempfile::tempdir().unwrap();
        c.write(dir.path()).unwrap();
        let back = Capture::read(dir.path()).unwrap();
        assert_eq!(back, c);
        let Some(mut t) = title() else { return };
        let out = replay(&mut t, &back).unwrap();
        assert_eq!(out, [expect]);
    }

    /// `BAREMETAL_REPLAY_DISPATCH=<capture folder>`: replays a capture and compares each region with
    /// what the game's GPU left there; the replay's bytes go beside (`region-<addr>-replay.bin`).
    #[test]
    #[ignore = "needs a capture: BAREMETAL_REPLAY_DISPATCH=<folder>"]
    fn replay_captured_dispatch() {
        let dir = PathBuf::from(std::env::var_os("BAREMETAL_REPLAY_DISPATCH").expect("BAREMETAL_REPLAY_DISPATCH=<capture folder>"));
        baremetal_core::ensure_outside_repo(&dir).unwrap();
        let c = Capture::read(&dir).unwrap();
        let mut t = title().expect("the Metal Shader Converter");
        let out = replay(&mut t, &c).unwrap();
        let mut same = true;
        for (r, got) in c.regions.iter().zip(&out) {
            std::fs::write(region_file(&dir, r.addr, "replay"), got).unwrap();
            let differ: Vec<usize> = (0..got.len()).filter(|&i| r.after.get(i) != got.get(i)).collect();
            let changed = (0..got.len()).filter(|&i| r.before[i] != got[i]).count();
            println!("region {:#x} +{:#x}: {changed} bytes written, {} differ from the capture{}", r.addr, got.len(), differ.len(),
                differ.first().map(|i| format!(", first at +{i:#x}")).unwrap_or_default());
            same &= differ.is_empty() || r.after.is_empty();
        }
        assert!(same, "the replay wrote other bytes than the game's GPU");
    }
}

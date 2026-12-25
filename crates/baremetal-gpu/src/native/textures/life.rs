//! `BAREMETAL_TRACE_TEXTURE_LIFE=<w>x<h>[x<DXGI format>],...`: what fills the title's textures of
//! these sizes, and when. One `texture life` line for every present in which such a texture, its
//! title memory or its notes changed. Both contents are drawn as a grid of cells: `.` is all zero,
//! else a letter that names the content, so a tile keeps its letter where it is moved to, and a
//! letter in `title` that never shows in `host` is a write of the title's CPU that got lost. The
//! notes since the line before: made, GPU writes (with the place in `glue.rs` that noted them),
//! dispatches that bind it for unordered access, copies with their places, `Map` and `Unmap`, and
//! the CPU writes the host was told of (`write_watch.rs`).
//!
//! One `texture life dispatch` line for each of the first [`DISPATCHES_LOGGED`] dispatches of a
//! program that may write such a texture: the first words of its constants, and each texture its
//! tables read with what the host and the title's memory hold of it when the submission is encoded.
//! A source the host held nothing of is logged once more at the next present.
//!
//! shortcut: the host texture is read while the GPU may write it, so a cell can show one present
//! late; order fences around the read when a tile is to be timed within a frame.

use super::super::host::{DescriptorBackend, NativeHost, record_at};
use super::super::list::{Binding, Root};
use super::*;
use crate::descriptor::View;
use baremetal_backend::resources::HeapKind;
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

struct Life {
    at: usize,
    size: usize,
    memory: Option<crate::native::content_hash::Hash>,
    title: String,
    host: String,
    uploads: u64,
    /// What happened to it, with how often since its last line.
    notes: Vec<(String, u64)>,
}

static LIVES: Mutex<BTreeMap<usize, Life>> = Mutex::new(BTreeMap::new());

const DISPATCHES_LOGGED: u64 = 100;

/// A prepared dispatch that may write a texture asked for.
struct Dispatch {
    /// The submissions encoded before it.
    submission: u64,
    program: String,
    constants: Vec<u32>,
    /// `reads` or `writes`, the texture, its address if no resource object describes it, and the
    /// texture the host's entry shows.
    views: Vec<(&'static str, usize, u64, Option<usize>)>,
}

#[derive(Default)]
struct Dispatches {
    submissions: u64,
    logged: BTreeMap<String, u64>,
    new: Vec<Dispatch>,
    /// Sources the host held nothing of, and the present that was so.
    empty: Vec<(u64, usize)>,
}

static DISPATCHES: Mutex<Dispatches> = Mutex::new(Dispatches { submissions: 0, logged: BTreeMap::new(), new: Vec::new(), empty: Vec::new() });

/// Width, height and DXGI format (0: any) of each shape in `value`.
fn parse(value: &str) -> Vec<[u32; 3]> {
    let shape = |s: &str| {
        let mut n = s.trim().split('x').map(|n| n.parse().ok());
        Some([n.next()??, n.next()??, n.next().unwrap_or(Some(0))?])
    };
    value.split(',').filter_map(shape).collect()
}

fn shapes() -> &'static [[u32; 3]] {
    static SHAPES: OnceLock<Vec<[u32; 3]>> = OnceLock::new();
    SHAPES.get_or_init(|| parse(&baremetal_core::switches::TRACE_TEXTURE_LIFE.value()))
}

fn asked(info: &TextureInfo) -> bool {
    shapes().iter().any(|&[w, h, f]| (w, h) == (info.width, info.height) && (f == 0 || f == info.format))
}

/// The title made texture `key`.
pub(super) fn made(key: usize, info: &TextureInfo) {
    if !asked(info) {
        return;
    }
    let desc = &info.layout.desc;
    let note = format!("made flags={} mips={} {:?} layers={}", info.flags, desc.mips, desc.swizzle, info.depth_or_layers);
    let mut lives = LIVES.lock().unwrap_or_else(|e| e.into_inner());
    lives.insert(key, Life {
        at: info.memory as usize,
        size: info.size,
        memory: None,
        title: String::new(),
        host: String::new(),
        uploads: 0,
        notes: vec![(note, 1)],
    });
}

/// Whether texture `key` is one asked for, which gets the note.
fn add(key: usize, what: impl FnOnce() -> String) -> bool {
    let mut lives = LIVES.lock().unwrap_or_else(|e| e.into_inner());
    let life = lives.get_mut(&key);
    let asked = life.is_some();
    if let Some(life) = life {
        push(life, what());
    }
    asked
}

fn push(life: &mut Life, what: String) {
    if let Some((_, times)) = life.notes.iter_mut().find(|(n, _)| *n == what) {
        *times += 1;
    } else if life.notes.len() < 64 {
        life.notes.push((what, 1));
    }
}

/// Something happened to texture `key`, noted at `from`.
pub(crate) fn note(key: usize, what: &str, from: &Location<'_>) {
    if !shapes().is_empty() {
        add(key, || format!("{what} {}:{}", from.file().rsplit('/').next().unwrap_or(""), from.line()));
    }
}

/// A dispatch with these root arguments was prepared: its tables have unordered access views of
/// `keys`.
pub(in crate::native) fn bound<B: DescriptorBackend>(
    host: &NativeHost<B>, root: &[Option<Root<B>>], binding: Option<&Binding>, keys: &[usize],
) {
    if shapes().is_empty() {
        return;
    }
    let program = binding.map_or("?", |b| &*b.name);
    let asked = keys.iter().filter(|&&k| add(k, || format!("bound by {program}"))).count();
    let mut all = DISPATCHES.lock().unwrap_or_else(|e| e.into_inner());
    let logged = all.logged.entry(program.into()).or_default();
    if asked == 0 || *logged == DISPATCHES_LOGGED {
        return;
    }
    *logged += 1;
    let mut d = Dispatch { submission: all.submissions, program: program.into(), constants: Vec::new(), views: Vec::new() };
    for (slot, r) in root.iter().enumerate() {
        let Some(Root::Table(h, at)) = r else { continue };
        if h.kind != HeapKind::Resource {
            continue;
        }
        let declared = binding.and_then(|b| b.table_entries.iter().find(|e| usize::from(e.0) == slot)).map_or(4, |e| e.1);
        for i in *at..(at + declared.min(16)).min(h.count) {
            let record = record_at(h.start + i as u64 * NativeHost::<B>::step(h.kind));
            let view = crate::descriptor::view_records().get(record).cloned();
            let (how, key, address) = match view {
                Ok(View::Constant(at, _)) => {
                    let bytes = read_memory(at as *const u8, 32);
                    d.constants.extend(bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)));
                    continue;
                }
                Ok(View::Shader(key, _)) => ("reads", key, 0),
                Ok(View::Unordered(key, ..)) => ("writes", key, 0),
                Ok(View::Placed(writes, res, desc)) => {
                    let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    (if writes { "writes" } else { "reads" }, placed_key(at, &res), at)
                }
                _ => continue,
            };
            d.views.push((how, key, address, host.shows_at(h, i)));
        }
    }
    all.new.push(d);
}

/// `CopyTextureRegion` as the title records it.
pub(in crate::native) fn copy(dst: &crate::list::CopyLocation, to: [u32; 3], src: &crate::list::CopyLocation, from: Option<[u32; 6]>) {
    if shapes().is_empty() {
        return;
    }
    let place = |l: &crate::list::CopyLocation| {
        let f = &l.footprint;
        if l.kind == 0 {
            format!("{:#x} sub {}", l.resource as usize, f.offset as u32)
        } else {
            format!("{:#x}+{:#x} f{} {}x{}x{} row {}", l.resource as usize, f.offset, f.format, f.width, f.height, f.depth, f.row_pitch)
        }
    };
    let what = || format!("copy {} box {from:?} -> {} at {to:?}", place(src), place(dst));
    add(dst.resource as usize, what);
    add(src.resource as usize, what);
}

/// The title's CPU wrote `len` bytes at `at`, noted at `from`.
pub(super) fn cpu_wrote(at: usize, len: usize, from: &Location<'_>) {
    if shapes().is_empty() {
        return;
    }
    for life in LIVES.lock().unwrap_or_else(|e| e.into_inner()).values_mut() {
        let (lo, hi) = (at.max(life.at), (at + len).min(life.at + life.size));
        if lo < hi {
            let place = format!("{}:{}", from.file().rsplit('/').next().unwrap_or(""), from.line());
            push(life, format!("CPU wrote {:#x}..{:#x} {place}", lo - life.at, hi - life.at));
        }
    }
}

/// The rows of `texels` (`width` elements of `element` bytes each) as a grid of at most 8 x 8
/// cells (see the head of this file).
fn cells(texels: &[u8], width: usize, element: usize) -> String {
    const LETTERS: &[u8; 52] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let row = width * element;
    let height = texels.len() / row.max(1);
    let cell = (width.max(height).div_ceil(8)).next_power_of_two();
    let mut grid = String::new();
    for y0 in (0..height).step_by(cell) {
        if y0 > 0 {
            grid.push('/');
        }
        for x0 in (0..width).step_by(cell) {
            let (mut any, mut hash) = (false, DefaultHasher::new());
            for y in y0..(y0 + cell).min(height) {
                let part = &texels[y * row + x0 * element..y * row + (x0 + cell).min(width) * element];
                any |= !is_all_zero(part);
                crate::native::content_hash::hash(part).hash(&mut hash);
            }
            grid.push(if any { LETTERS[(hash.finish() % 52) as usize] as char } else { '.' });
        }
    }
    grid
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Logs the textures asked for whose content or notes changed since the present before.
    pub(super) fn log_lives(&self) {
        static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
        let present = crate::native::glue::presents();
        if shapes().is_empty() || LAST.swap(present, Ordering::Relaxed) == present {
            return;
        }
        let before: Vec<_> = DISPATCHES.lock().unwrap_or_else(|e| e.into_inner()).empty.extract_if(.., |e| e.0 < present).collect();
        for (then, key) in before {
            tracing::info!(present, then, key = format!("{key:#x}"), now = %self.source_state(key).1, "texture life source empty before");
        }
        let pools = self.host.memory();
        let mut tiled = Vec::new();
        for (key, life) in LIVES.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
            let owner = self.owner_of(*key);
            let Some(t) = self.textures.get(&owner) else { continue };
            tiled.resize(t.info.size, 0);
            read_into(Some(&pools), t.info.memory as usize, &mut tiled, false);
            let memory = crate::native::content_hash::hash(&tiled);
            let (m, element) = (&t.info.layout.mips[0], t.info.layout.desc.element_bytes as usize);
            let (row, height) = (m.width as usize * element, m.height as usize);
            let mut changed = !life.notes.is_empty() || life.uploads != t.uploads;
            if life.memory.replace(memory) != Some(memory) {
                let (levels, _) = detile(&t.info.layout, t.info.dimension, t.info.format, &tiled, 0);
                let grid = levels.first().map_or("?".into(), |l| cells(&l.texels[..row * height], m.width as usize, element));
                changed |= grid != life.title;
                life.title = grid;
            }
            if t.dropped == 0 {
                let mut texels = vec![0u8; row * height * t.info.layout.subresource_depth(0).max(1) as usize];
                self.host.backend.read_texture(&t.texture, 0, 0, &mut texels, row, row * height);
                let grid = cells(&texels[..row * height], m.width as usize, element);
                changed |= grid != life.host;
                life.host = grid;
            }
            if !changed {
                continue;
            }
            life.uploads = t.uploads;
            let notes: Vec<String> = life.notes.drain(..)
                .map(|(n, times)| if times > 1 { format!("{n} ({times} times)") } else { n })
                .collect();
            tracing::info!(
                present, key = format!("{key:#x}"), shares = (owner != *key).then(|| format!("{owner:#x}")),
                size = format!("{}x{} f{}", t.info.width, t.info.height, t.info.format), at = format!("{:#x}", life.at),
                gpu_written = t.gpu_written, uploads = t.uploads, title = %life.title, host = %life.host, ?notes, "texture life"
            );
        }
    }

    /// The work of a submission is encoded: logs its dispatches that may write a texture asked
    /// for, with the state of what they read.
    pub(in crate::native) fn log_dispatches(&self) {
        if shapes().is_empty() {
            return;
        }
        let mut all = DISPATCHES.lock().unwrap_or_else(|e| e.into_inner());
        all.submissions += 1;
        let present = crate::native::glue::presents();
        for d in std::mem::take(&mut all.new) {
            let mut views = Vec::new();
            for (how, key, address, shown) in d.views {
                let (held, state) = self.source_state(key);
                let shows = match shown {
                    Some(s) if s == key => "itself".into(),
                    Some(s) => format!("{s:#x}"),
                    None => "nothing".into(),
                };
                views.push(format!("{how} {key:#x} placed at {address:#x}, entry shows {shows}, {state}"));
                if how == "reads" && !held {
                    all.empty.push((present, key));
                }
            }
            tracing::info!(
                present, submission = d.submission, held = all.submissions - 1 - d.submission,
                program = %d.program, constants = ?d.constants, ?views, "texture life dispatch"
            );
        }
    }

    /// Whether the host holds texels of texture `key`, and all that is known of it.
    fn source_state(&self, key: usize) -> (bool, String) {
        let own = self.owner_of(key);
        let owner = self.sharing_object(own).unwrap_or(own);
        let flags = format!(
            "covered={} evicted={} waiting={}",
            self.host.is_covered(key), self.host.is_evicted(key), self.unloaded.contains(&owner)
        );
        let Some(t) = self.textures.get(&owner) else {
            return (false, format!("host has no texture, known={} pending={} {flags}", self.host.knows(key), self.pending.contains_key(&key)));
        };
        let of = format!("{}x{} f{} mips={} at {:#x}", t.info.width, t.info.height, t.info.format, t.info.layout.mips.len(), t.info.memory as usize);
        // Targets and large images are what the frame draws, not what streaming fills.
        if t.info.render_target() || t.info.desc().is_none_or(|d| d.format.is_depth()) || t.info.size > 1 << 20 {
            return (true, of);
        }
        let memory = !is_all_zero(&read_memory(t.info.memory, t.info.size));
        let m = &t.info.layout.mips[t.dropped.min(t.info.layout.mips.len() - 1)];
        let (row, height) = (m.width as usize * t.info.layout.desc.element_bytes as usize, m.height as usize);
        let mut texels = vec![0u8; row * height * t.info.layout.subresource_depth(0).max(1) as usize];
        self.host.backend.read_texture(&t.texture, 0, 0, &mut texels, row, row * height);
        let held = !is_all_zero(&texels);
        let text = |any| if any { "texels" } else { "zeros" };
        (held, format!(
            "{of}: host {}, title memory {}, uploads={} gpu_written={} blank={} partial={} dropped={} {flags}",
            text(held), text(memory), t.uploads, t.gpu_written, t.blank, t.partial, t.dropped
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moved_tile_keeps_its_letter_and_an_empty_one_is_a_dot() {
        // 16 x 8 texels of one byte: cells of 2 x 2.
        let mut a = vec![0u8; 16 * 8];
        (a[0], a[17]) = (3, 5);
        let first = cells(&a, 16, 1);
        let mut b = vec![0u8; 16 * 8];
        (b[2 + 32], b[2 + 32 + 17]) = (3, 5);
        let second = cells(&b, 16, 1);
        let letter = first.chars().next().unwrap();
        assert!(letter != '.');
        assert_eq!(first, format!("{letter}......./......../......../........"));
        assert_eq!(second, format!("......../.{letter}....../......../........"));
    }

    #[test]
    fn shapes_take_an_optional_format_and_junk_is_none() {
        assert_eq!(parse("384x384x10, 512x1056"), [[384, 384, 10], [512, 1056, 0]]);
        assert!(parse("").is_empty() && parse("1").is_empty() && parse("axb").is_empty());
    }
}

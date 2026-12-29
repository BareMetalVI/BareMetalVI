//! `BAREMETAL_DUMP_PRESENTS=<dir>[,real],<frame>[,<frame>...]`: the picture each listed present shows,
//! saved as `<dir>/present_<frame>.ppm` (#59). Frames count presents from 1, as the `present=`
//! field of the `frame targets` and `targets dumped of this frame` log lines does, so a dump can
//! be asked for by frame number instead of by seconds (`BAREMETAL_DUMP_TARGETS`).
//!
//! The dump runs on the submit thread: an internal host-only fence signal queued behind that
//! present's work says when the GPU has finished, and only then is the captured host texture read,
//! so the image is the finished frame. It is read at the next present, before the title's work
//! after that one can draw over it: by then the GPU has mostly finished (waiting for it at the
//! present itself made each listed frame 17 ms longer), so a run's last present is not saved. Only
//! the first plane of a present is saved (the title's own picture, not an overlay plane); with
//! `BAREMETAL_INTERFACE_PLANE` the second one, the title's interface, lies over it as in the window.
//!
//! With `BAREMETAL_PRESENT_INTERPOLATION=check` or `on`, two neighbours in the list also save the
//! picture generated between them: `<n - 1>,<n>` writes `generated_<n>.interp.ppm` and beside it
//! the real pictures it was made from, `.interp-prev.ppm` and `.interp-next.ppm`. Frames there are
//! the ones the interpolation was given, counted from 1; one it could not make is not saved. In
//! `scene` that is seven files, 40 MB at 1080p, a frame: `real` after the folder leaves them out.
//!
//! Off, it costs one read of a value made once per run; the switch is read once.
//!
//! The title's own screenshot call (`photo`) takes its picture here too, with or without the
//! switch. That one is read at its present, not at the next one: the title waits for it.

use super::glue::with_title;
use baremetal_backend::resources::{Format, ResourceBackend};
use baremetal_metal::gfx::Texture;
use std::cell::Cell;
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The folder and the frames of `BAREMETAL_DUMP_PRESENTS`.
#[derive(Debug, PartialEq, Eq)]
struct Asked {
    dir: String,
    /// Only the pictures the title made, not those generated between them.
    real: bool,
    frames: BTreeSet<u64>,
}

/// `<dir>[,real],<frame>[,<frame>...]`; an error, with the reason, for no folder or no frame. A part that
/// is not a frame number (1 or more) makes the whole value invalid: a typo must not silently
/// dump nothing.
fn parse(value: &str) -> Result<Asked, String> {
    let mut parts = value.split(',').map(str::trim);
    let dir = parts
        .next()
        .filter(|d| !d.is_empty())
        .ok_or("no folder")?
        .to_owned();
    let mut parts = parts.filter(|p| !p.is_empty()).peekable();
    let real = parts.next_if_eq(&"real").is_some();
    let mut frames = BTreeSet::new();
    for p in parts {
        match p.parse::<u64>() {
            Ok(n) if n > 0 => frames.insert(n),
            _ => return Err(format!("`{p}` is not a frame number (1 or more)")),
        };
    }
    if frames.is_empty() {
        return Err("no frame number".into());
    }
    Ok(Asked { dir, real, frames })
}

/// The switch, read once.
fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let v = baremetal_core::switches::DUMP_PRESENTS.var().ok()?;
            let asked = parse(&v)
                .map_err(|e| tracing::warn!(value = v, "BAREMETAL_DUMP_PRESENTS ignored: {e}"))
                .ok()?;
            if !asked.real {
                let second = second_neighbours(&asked.frames);
                baremetal_metal::present::dump_generated_before(asked.dir.as_str().into(), second);
            }
            Some(asked)
        })
        .as_ref()
}

/// The listed frames whose predecessor is listed too.
fn second_neighbours(frames: &BTreeSet<u64>) -> BTreeSet<u64> {
    frames.iter().copied().filter(|n| frames.contains(&(n - 1))).collect()
}

/// Presents seen so far: the frame number of the present being run. One `Job::Present` runs per
/// title present, in order, so this follows `PRESENTS`.
static SEEN: AtomicU64 = AtomicU64::new(0);

/// The interface over a picture, if the title has it on a plane of its own, or why the file is without it.
type Interface = Option<Result<Rc<Texture>, &'static str>>;

/// A listed present's picture, not read yet: its number, width, height, format and texture, and the
/// interface over it.
type Pending = (u64, usize, usize, Format, Rc<Texture>, Interface);

thread_local! {
    static PENDING: Cell<Option<Pending>> = const { Cell::new(None) };
}

/// How long a dump waits for the GPU to finish its frame before it reads what is there.
const GPU_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// 8-bit RGBA/BGRA and R10G10B10A2: four bytes a texel, read back straight into RGB.
fn supported_format(format: Format) -> bool {
    matches!(
        format,
        Format::Rgb10a2Unorm
            | Format::Rgba8Unorm
            | Format::Rgba8UnormSrgb
            | Format::Bgra8Unorm
            | Format::Bgra8UnormSrgb
    )
}

/// Why an interface in `format` (`None`: it has no texture) stays out of the file.
fn left_out(on: bool, format: Option<Format>) -> Option<&'static str> {
    match format {
        _ if !on => Some("BAREMETAL_INTERFACE_PLANE is off"),
        None => Some("texture not found"),
        Some(Format::Rgb10a2Unorm) => Some("ten bits a colour leave no alpha to speak of"),
        Some(format) if !supported_format(format) => Some("unsupported format"),
        Some(_) => None,
    }
}

enum Prepared {
    Dump {
        w: usize,
        h: usize,
        format: Format,
        tex: Rc<Texture>,
        over: Interface,
    },
    NotFound,
    UnsupportedFormat {
        w: usize,
        h: usize,
        format: Format,
    },
    SizeMismatch {
        w: usize,
        h: usize,
        host_w: usize,
        host_h: usize,
        format: Format,
    },
    SignalFailed(String),
}

/// A present of title textures `keys` on title queue `queue` was handed to the title
/// (`glue::present_now`). Dumps it at the next one if its frame is listed, or answers the title's
/// screenshot call with it.
pub(crate) fn presented(queue: usize, keys: &[usize]) {
    let asked = asked();
    if let Some(asked) = asked
        && let Some(pending) = PENDING.take()
    {
        save(&asked.dir, pending);
    }
    let frame = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    let listed = asked.is_some_and(|a| a.frames.contains(&frame));
    // A listed frame leaves the title's screenshot to the next one.
    let photo = if listed { None } else { super::photo::claim() };
    if !listed && photo.is_none() {
        return;
    }
    let Some(&key) = keys.first() else { return };
    // Capture texture metadata and clone the host `Rc<Texture>` under TITLE before releasing the
    // lock to wait: `key` is never dereferenced after waiting.
    let Some(prepared) = with_title(|t| {
        let Some(tex) = t.texture_of(key) else {
            return Prepared::NotFound;
        };
        let Some(desc) = t.title_desc(key) else {
            return Prepared::NotFound;
        };
        let (w, h) = (desc.width, desc.height);
        let format = tex.format();
        if !supported_format(desc.format) || !supported_format(format) {
            return Prepared::UnsupportedFormat {
                w,
                h,
                format: desc.format,
            };
        }
        let (host_w, host_h) = tex.dimensions();
        if w == 0
            || h == 0
            || (host_w, host_h) != (w, h)
            || w.checked_mul(h).and_then(|n| n.checked_mul(4)).is_none()
        {
            return Prepared::SizeMismatch {
                w,
                h,
                host_w,
                host_h,
                format,
            };
        }
        let over = keys.get(1).map(|&key| {
            let over = t.texture_of(key);
            let on = baremetal_core::switches::INTERFACE_PLANE.on();
            left_out(on, over.as_ref().map(|o| o.format())).map_or_else(|| over.ok_or("texture not found"), Err)
        });
        if let Err(e) = t.signal_internal(queue, frame) {
            return Prepared::SignalFailed(e);
        }
        Prepared::Dump { w, h, format, tex, over }
    }) else {
        return;
    };
    match prepared {
        Prepared::Dump { w, h, format, tex, over } => {
            let pending = (frame, w, h, format, tex, over);
            let Some(photo) = photo else {
                PENDING.set(Some(pending));
                return;
            };
            if let Some(mut read) = read(pending).filter(|r| r.finished) {
                let rgb = read.ppm.split_off(read.ppm.len() - w * h * 3);
                // Nobody receives it once the title's wait has ended.
                let _ = photo.send(super::photo::Picture { width: w, height: h, rgb });
            }
        }
        Prepared::NotFound => {
            tracing::info!(
                present = frame,
                key = format!("{key:#x}"),
                "presented frame not dumped (texture not found)"
            );
        }
        Prepared::UnsupportedFormat { w, h, format } => {
            tracing::info!(
                present = frame,
                w,
                h,
                format = ?format,
                "presented frame not dumped (unsupported format)"
            );
        }
        Prepared::SizeMismatch {
            w,
            h,
            host_w,
            host_h,
            format,
        } => {
            tracing::info!(
                present = frame,
                w,
                h,
                host_w,
                host_h,
                format = ?format,
                "presented frame not dumped (host texture size mismatch)"
            );
        }
        Prepared::SignalFailed(error) => {
            tracing::warn!(
                present = frame,
                %error,
                "presented frame not dumped (failed to queue GPU signal)"
            );
        }
    }
}

/// A picture read back: the PPM, whether the GPU had finished it, how long that took and what
/// became of the interface.
struct Read {
    ppm: Vec<u8>,
    finished: bool,
    waited_ms: u64,
    interface: String,
}

/// Waits for the GPU to finish the picture and reads it; `None` once the title's state is gone.
fn read((frame, w, h, format, tex, over): Pending) -> Option<Read> {
    let start = std::time::Instant::now();
    let finished = loop {
        // The lock is let go between polls: other threads keep the held queues moving.
        let reached = with_title(|t| t.poll_internal());
        match reached {
            Some(v) if v >= frame => break true,
            None => break false,
            Some(_) if start.elapsed() >= GPU_WAIT => break false,
            Some(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    };
    let waited_ms = start.elapsed().as_millis() as u64;
    let (raw, top) = with_title(|t| {
        let read = |tex: &Texture| {
            let (w, h) = tex.dimensions();
            let mut raw = vec![0u8; w * h * 4];
            t.host.backend.read_texture(tex, 0, 0, &mut raw, w * 4, w * h * 4);
            raw
        };
        let top = over.as_ref().map(|o| o.as_ref().map(|o| (read(o), o.dimensions(), o.format())).map_err(|why| *why));
        let all = (read(&tex), top);
        // Drop `Rc<Texture>` under `TITLE`, matching every other clone/drop of host `Rc`s.
        drop((tex, over));
        all
    })?;
    let mut px = ppm(w, h, format, &raw);
    let interface = match top {
        None => "in the picture".to_owned(),
        Some(Err(why)) => format!("left out: {why}"),
        Some(Ok((top, size, format))) => {
            let head = px.len() - w * h * 3;
            lay_over(&mut px[head..], (w, h), &top, size, format);
            let drawn = top.as_chunks::<4>().0.iter().filter(|t| **t != [0; 4]).count();
            format!("{format:?} {}x{}, {drawn} texels drawn", size.0, size.1)
        }
    };
    Some(Read { ppm: px, finished, waited_ms, interface })
}

fn save(dir: &str, pending: Pending) {
    let (frame, w, h, format, ..) = pending;
    let Some(Read { ppm, finished, waited_ms, interface }) = read(pending) else {
        return;
    };
    let name = format!("present_{frame}.ppm");
    if write(dir, &name, &ppm) {
        tracing::info!(
            present = frame,
            file = name,
            w,
            h,
            format = ?format,
            finished,
            waited_ms,
            interface,
            "presented frame dumped"
        );
    }
}

/// `raw` (`w` by `h` texels of four bytes in `format`) as a P6 PPM, alpha dropped. The 10-bit
/// channels keep their top 8 bits: the picture as it is encoded, not tone-mapped.
fn ppm(w: usize, h: usize, format: Format, raw: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.reserve(w * h * 3);
    for p in raw.as_chunks::<4>().0.iter().take(w * h) {
        out.extend(match format {
            Format::Rgb10a2Unorm => {
                let v = u32::from_le_bytes(*p);
                [(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8]
            }
            Format::Bgra8Unorm | Format::Bgra8UnormSrgb => [p[2], p[1], p[0]],
            _ => [p[0], p[1], p[2]],
        });
    }
    out
}

/// `top` (`tw` by `th` texels of four bytes in `format`, their colours multiplied by their alpha)
/// over the `w` by `h` pixels `px`: each pixel is under the mean of the texels on it.
fn lay_over(px: &mut [u8], (w, h): (usize, usize), top: &[u8], (tw, th): (usize, usize), format: Format) {
    let bgra = matches!(format, Format::Bgra8Unorm | Format::Bgra8UnormSrgb);
    let on = |i: usize, texels: usize, pixels: usize| {
        let first = i * texels / pixels;
        first..((i + 1) * texels / pixels).max(first + 1)
    };
    for (y, row) in px.chunks_exact_mut(w * 3).enumerate() {
        for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let columns = on(x, tw, w);
            let (mut sum, mut full) = ([0u32; 4], 0);
            for line in on(y, th, h) {
                for t in top[(line * tw + columns.start) * 4..(line * tw + columns.end) * 4].as_chunks::<4>().0 {
                    sum.iter_mut().zip(t).for_each(|(s, c)| *s += u32::from(*c));
                    full += 255;
                }
            }
            if sum == [0; 4] {
                continue;
            }
            if bgra {
                sum.swap(0, 2);
            }
            for (p, s) in pixel.iter_mut().zip(sum) {
                *p = ((s * 255 + u32::from(*p) * (full - sum[3])) / full).min(255) as u8;
            }
        }
    }
}

/// Writes `bytes` to `dir/name`, making the folder first. The first failure is logged, later
/// ones are not.
fn write(dir: &str, name: &str, bytes: &[u8]) -> bool {
    static WARNED: AtomicBool = AtomicBool::new(false);
    let dir = std::path::Path::new(dir);
    let result = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(dir.join(name), bytes));
    if let Err(e) = &result
        && !WARNED.swap(true, Ordering::Relaxed)
    {
        tracing::warn!(
            error = %e,
            "presented frame {} not written (later failures are not logged)",
            dir.join(name).display()
        );
    }
    result.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_names_a_folder_and_frames() {
        let a = parse("/tmp/x, 300,120,,120").unwrap();
        assert_eq!((a.dir.as_str(), a.real), ("/tmp/x", false));
        assert_eq!(a.frames.into_iter().collect::<Vec<_>>(), [120, 300]);
    }

    #[test]
    fn real_after_the_folder_asks_for_no_generated_pictures() {
        let a = parse("/tmp/x, real,6000,6001").unwrap();
        assert_eq!(a, Asked { dir: "/tmp/x".into(), real: true, frames: [6000, 6001].into() });
        assert!(parse("/tmp/x,real").is_err(), "no frame");
        assert!(parse("/tmp/x,6000,real").is_err(), "not after the folder");
    }

    #[test]
    fn neighbours_ask_for_the_picture_generated_between_them() {
        let frames = [1, 5, 10, 99, 100, 101].into();
        assert_eq!(second_neighbours(&frames), [100, 101].into());
    }

    #[test]
    fn a_value_without_a_folder_or_frame_or_with_a_typo_is_refused() {
        assert!(parse("").is_err());
        assert!(parse(",5").is_err());
        assert!(parse("/tmp/x").is_err());
        assert!(parse("/tmp/x,").is_err());
        assert!(parse("/tmp/x,0").is_err());
        assert!(parse("/tmp/x,12;13").is_err());
        assert!(parse("/tmp/x,12s").is_err());
    }

    #[test]
    fn an_interface_left_out_of_the_file_says_why() {
        assert_eq!(left_out(true, Some(Format::Rgba8Unorm)), None);
        assert_eq!(left_out(true, None), Some("texture not found"));
        for (on, format) in [(false, Format::Rgba8Unorm), (true, Format::Rgb10a2Unorm), (true, Format::R32Float)] {
            assert!(left_out(on, Some(format)).is_some(), "{on} {format:?}");
        }
    }

    #[test]
    fn the_interface_lies_over_the_picture_by_the_mean_of_its_texels() {
        let half_red = [128, 0, 0, 128];
        let mut px = [100, 50, 0, 7, 8, 9];
        // Two pixels with 2 by 2 texels each: half covered by half transparent red, and nothing.
        let row = [half_red, [0; 4], [0; 4], [0; 4]].concat();
        lay_over(&mut px, (2, 1), &row.repeat(2), (4, 2), Format::Rgba8Unorm);
        assert_eq!(px, [138, 37, 0, 7, 8, 9]);
        // Three texels on two pixels, in the other order of colours.
        lay_over(&mut px, (2, 1), &[0, 0, 0, 0, 1, 2, 3, 255, 1, 2, 3, 255], (3, 1), Format::Bgra8Unorm);
        assert_eq!(px, [138, 37, 0, 3, 2, 1]);
    }

    #[test]
    fn texels_become_rgb_in_each_read_back_format() {
        let head = b"P6\n1 1\n255\n".len();
        assert_eq!(
            &ppm(1, 1, Format::Rgba8Unorm, &[1, 2, 3, 4])[head..],
            [1, 2, 3]
        );
        assert_eq!(
            &ppm(1, 1, Format::Bgra8Unorm, &[1, 2, 3, 4])[head..],
            [3, 2, 1]
        );
        // R10G10B10A2: r = 0x3ff, g = 0x200, b = 0x004.
        let v: u32 = 0x3ff | (0x200 << 10) | (0x004 << 20);
        assert_eq!(
            &ppm(1, 1, Format::Rgb10a2Unorm, &v.to_le_bytes())[head..],
            [0xff, 0x80, 0x01]
        );
    }
}

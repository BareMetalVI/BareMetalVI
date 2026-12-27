//! `XAppCaptureTakeScreenshot`, which the title's photo mode calls: the next presented picture,
//! saved as a PNG in the data directory's `screenshots` folder.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use baremetal_core::config::Config;
use baremetal_gpu::native::photo::{Picture, next_picture};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, Object, put};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

/// How long the title's call waits for a present.
const WAIT: Duration = Duration::from_secs(2);

type Error = Box<dyn std::error::Error>;

/// `XAppCaptureTakeScreenshotResult`: the picture's id, ended by a NUL, and the formats it can be
/// opened in.
#[repr(C)]
pub struct Taken {
    local_id: [u8; 250],
    formats: u16,
}

const _: () = assert!(size_of::<Taken>() == 252);

impl Taken {
    /// The picture `id` in standard dynamic range; `None` for an id without room for its NUL.
    fn sdr(id: &str) -> Option<Taken> {
        let mut local_id = [0; 250];
        local_id[..249]
            .get_mut(..id.len())?
            .copy_from_slice(id.as_bytes());
        Some(Taken {
            local_id,
            formats: 1,
        })
    }
}

pub extern "system" fn take(_: *const Object, _user: *const c_void, out: *mut Taken) -> HRESULT {
    take_with(out, || {
        let picture = next_picture(WAIT)?;
        save(&Config::load()?.data_subdir("screenshots")?, &picture)
    })
}

fn take_with(out: *mut Taken, picture: impl FnOnce() -> Result<Taken, Error>) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    match picture() {
        Ok(taken) => put(out, taken),
        Err(error) => {
            tracing::warn!(%error, "screenshot not taken");
            E_FAIL
        }
    }
}

/// Writes `picture` to a new file in `folder`, named by its id.
fn save(folder: &Path, picture: &Picture) -> Result<Taken, Error> {
    let ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let id = format!("photo-{ms}-{}", std::process::id());
    let taken = Taken::sdr(&id).ok_or("the id is too long")?;
    let bytes = png(picture)?;
    let path = folder.join(format!("{id}.png"));
    let mut file = std::fs::File::create_new(&path)?;
    if let Err(error) = file.write_all(&bytes) {
        let _ = std::fs::remove_file(&path);
        return Err(error.into());
    }
    tracing::info!(
        id,
        width = picture.width,
        height = picture.height,
        "screenshot saved"
    );
    Ok(taken)
}

fn png(picture: &Picture) -> Result<Vec<u8>, Error> {
    let (w, h) = (picture.width, picture.height);
    if w == 0 || h == 0 || picture.rgb.len() != w * h * 3 {
        return Err("the picture's size is wrong".into());
    }
    // Each row starts with its filter: 0, none.
    let mut rows = Vec::with_capacity((w * 3 + 1) * h);
    for row in picture.rgb.chunks_exact(w * 3) {
        rows.push(0);
        rows.extend_from_slice(row);
    }
    let mut header = Vec::with_capacity(13);
    header.extend(u32::try_from(w)?.to_be_bytes());
    header.extend(u32::try_from(h)?.to_be_bytes());
    // Eight bits a colour, red green blue, and the only compression, filter set and no interlace.
    header.extend([8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    chunk(
        &mut out,
        b"IDAT",
        &miniz_oxide::deflate::compress_to_vec_zlib(&rows, 6),
    );
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend(kind);
    out.extend(data);
    let mut crc = !0u32;
    for &byte in &out[start..] {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    out.extend((!crc).to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> Picture {
        Picture {
            width: 2,
            height: 2,
            rgb: (1..=12).collect(),
        }
    }

    #[test]
    fn the_png_holds_the_picture() {
        let png = png(&picture()).unwrap();
        assert_eq!(png[..16], *b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR");
        assert_eq!(png[16..29], [0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0]);
        let len = u32::from_be_bytes(png[33..37].try_into().unwrap()) as usize;
        assert_eq!(png[37..41], *b"IDAT");
        let rows = miniz_oxide::inflate::decompress_to_vec_zlib(&png[41..41 + len]).unwrap();
        assert_eq!(rows, [0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12]);
        // The well-known checksum of an empty last chunk.
        assert_eq!(png[png.len() - 8..], *b"IEND\xae\x42\x60\x82");
        let short = Picture {
            height: 3,
            ..picture()
        };
        assert!(super::png(&short).is_err());
    }

    #[test]
    fn a_picture_is_a_file_named_by_the_id_the_title_gets() {
        let dir = tempfile::tempdir().unwrap();
        let mut out = Taken {
            local_id: [9; 250],
            formats: 0,
        };
        assert_eq!(take_with(&mut out, || save(dir.path(), &picture())), 0);
        let id = std::ffi::CStr::from_bytes_until_nul(&out.local_id)
            .unwrap()
            .to_str()
            .unwrap();
        assert_eq!(out.formats, 1);
        let file = std::fs::read(dir.path().join(format!("{id}.png"))).unwrap();
        assert_eq!(file, png(&picture()).unwrap());
    }

    #[test]
    fn a_failure_reaches_the_title_and_leaves_its_result_alone() {
        let mut out = Taken {
            local_id: [9; 250],
            formats: 7,
        };
        assert_eq!(take_with(&mut out, || Err("no".into())), E_FAIL);
        assert_eq!((out.local_id, out.formats), ([9; 250], 7));
        assert_eq!(
            take_with(std::ptr::null_mut(), || unreachable!()),
            E_INVALIDARG
        );
        assert!(Taken::sdr(&"x".repeat(249)).is_some());
        assert!(Taken::sdr(&"x".repeat(250)).is_none());
    }
}

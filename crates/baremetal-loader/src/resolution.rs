//! The title's output size and render scale (`BAREMETAL_OUTPUT`,
//! `BAREMETAL_RENDER_SCALE`, `BAREMETAL_UPSCALER`; each off without it): places
//! in the title's code changed at load, each compared first and left alone,
//! said so, if it differs (another build of the title).
//!
//! What the title does (its executable, version 1.0.2.1, image offsets):
//!
//! - **Output size.** Its settings (`settings.xml` in its storage,
//!   `video/resolutionFullscreen`, 3840x2160 as a Series X wrote it; read
//!   into the live settings at +0x204/+0x208, the defaults' 1920x1080 at
//!   +0x5b37a20 overwritten) are applied by +0x22434a0: from +0x224352b it
//!   hands them to +0x2478130, the one writer of the screen size
//!   (+0xa9438cc/+0xa9438d0), and when the height changes calls +0xd8c3a0.
//!   The back buffers (+0x247ad10, by +0x501f4a0 and +0xcc2780) take that
//!   size through the copy +0x5eb24f0 makes (+0x75e6fe0). The display mode
//!   list it matches against is its own (+0x5a38910: 1280x720, 1664x936,
//!   1920x1080, 2560x1440, 3840x2160 at 60 Hz, table +0x615c0c0), not the
//!   DXGI output's, which is why `BAREMETAL_DISPLAY_MODE` changes nothing.
//!   Here that block becomes: write the size asked for into the settings
//!   (+0x204/+0x208), then the title's own else-path (screen size set,
//!   +0xd8c3a0 if the height changed). Everything that reads the settings
//!   after it (the device parameters +0x1e0fb30, the render size +0x7b4e10)
//!   sees the same size. The back buffers' pool (64 MB on Series X) is
//!   checked to be used up but for 2 MB (+0x247af25, an `int3`); for another
//!   size that check is jumped over.
//! - **Render scale.** The upscaler the title picks (+0x7e93f0: 6, its own,
//!   except on Series S with a flag, 7, AMD FidelityFX) gives the render
//!   size from the output size (+0x7e92f0 → the upscaler's +0x50 method):
//!   its own (+0x7e9440) multiplies by a scale at +0x90 of it, set to 2/3 at
//!   +0x28f1e78 (so 2560x1440 for 4K, 1280x720 for 1080p);
//!   `BAREMETAL_RENDER_SCALE` replaces that constant (Series X; run res-4 at
//!   1.0). FidelityFX's (+0x28ef680, Series S) multiplies by 1.0 on Series X,
//!   2/3 on Series S. The fork also changes that one (`BAREMETAL_FFX_SCALE`),
//!   but it is left out here: at 0.5 on Series S FidelityFX's jitter phase
//!   count came back 0 and the title divided by it (+0x28f03e8).
//! - **Upscaler.** `BAREMETAL_UPSCALER=<kind>` makes the picker return
//!   `kind` (pull request #53): 6 the title's own, 7 FidelityFX. `9-check`
//!   is 7 with MetalFX run beside it and compared (#745, the native host).
//! - **Interface plane.** Most of the title's 2D parts have fixed sizes in
//!   pixels, made for 3840x2160: at 1920x1080 they come out twice as large and
//!   run off the screen. A Series S puts out 1920x1080 too (#15); its settings hold a
//!   switch (+0x1e8) and a size (+0x1ec/+0x1f0, 3840x2160) that give the
//!   interface a present plane of its own. +0x7b4e10 answers that size instead
//!   of the output's, +0x5eb2590 makes its buffers in the back buffers' pool,
//!   and the pass that lays the interface over the picture is left out.
//!   `BAREMETAL_INTERFACE_PLANE=1` writes the same three values with the output
//!   size and makes the pool large enough ([`POOL_SIZE`]).
// Ported from avatarmanz/baremetal-7900XTX (crates/baremetal-loader/src/resolution.rs,
// commit e151e71 and its follow-up for the back buffer pool check), GPL-3.0-or-later.

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Sizes the title has a display mode for (its own list, +0x615c0c0), and one it is given
/// ([`MODE_4K`]): a 16:10 MacBook screen below the notch.
pub const MODES: [(u32, u32); 6] = [
    (1280, 720),
    (1664, 936),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
    (3456, 2160),
];

/// `BAREMETAL_OUTPUT=<w>x<h>`: one of [`MODES`]. `None` if unset or not one
/// (said why).
pub fn asked_output() -> Option<(u32, u32)> {
    let spec = baremetal_core::switches::OUTPUT.var().ok()?;
    let size = parse_output(&spec);
    if size.is_none() {
        eprintln!(
            "baremetal: BAREMETAL_OUTPUT={spec}: expected 1920x1080, 2560x1440, 1280x720, 1664x936, 3840x2160 or 3456x2160"
        );
    }
    size
}

pub fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

/// `BAREMETAL_RENDER_SCALE=<s>`, 0.5 to 1.0 (0.5: half the output's width and
/// height): the title's own upscaler's scale (Series X; 2/3 without it).
/// Tested at 1.0 (run res-4); below 2/3 the title's largest render size
/// (+0x94, max(2/3, scale)) stays at 2/3. `None` if unset or out of range
/// (said why).
pub fn asked_render_scale() -> Option<f32> {
    let spec = baremetal_core::switches::RENDER_SCALE.var().ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("baremetal: BAREMETAL_RENDER_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

pub fn parse_render_scale(spec: &str) -> Option<f32> {
    spec.trim()
        .parse::<f32>()
        .ok()
        .filter(|s| (0.5..=1.0).contains(s))
}

/// `BAREMETAL_UPSCALER=<kind>`: 6 (the title's own) or 7 (FidelityFX); `9` and `9-check` are 7.
pub fn asked_upscaler() -> Option<u32> {
    let spec = baremetal_core::switches::UPSCALER.var().ok()?;
    let kind = upscaler_kind(&spec);
    if kind.is_none() {
        eprintln!(
            "baremetal: BAREMETAL_UPSCALER={spec}: expected 6 (the title's own), 7 (FidelityFX), 9 or 9-check"
        );
    }
    kind
}

/// The kind the title's picker returns for `BAREMETAL_UPSCALER=spec`: FidelityFX for MetalFX's
/// upscale and check, which run after it (#745).
fn upscaler_kind(spec: &str) -> Option<u32> {
    let spec = spec.trim();
    let kind = if matches!(spec, "9" | "9-check") { Some(7) } else { spec.parse().ok() };
    kind.filter(|k| matches!(k, 6 | 7))
}

/// A place to change: its offset in the image and the bytes there
/// (compared first; the replacement is at most as long).
pub struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// A place as it is compared: the number of its bytes and their [`sum`].
/// The longer places are written down like this: the offset finds them, so
/// the title's code is not repeated here (docs/asset-policy.md).
#[derive(Clone, Copy)]
pub struct Place {
    pub at: usize,
    pub what: &'static str,
    pub len: usize,
    pub sum: u64,
}

impl From<&Site> for Place {
    fn from(site: &Site) -> Self {
        Self {
            at: site.at,
            what: site.what,
            len: site.bytes.len(),
            sum: sum(site.bytes),
        }
    }
}

/// The first 8 bytes of the BLAKE3 of `bytes`.
pub(crate) fn sum(bytes: &[u8]) -> u64 {
    u64::from_be_bytes(*blake3::hash(bytes).as_bytes().first_chunk().expect("32 bytes"))
}

/// The screen size setter, its screen height, and what +0x22434a0 calls when
/// the height changed.
pub const SET_SCREEN_SIZE: usize = 0x2478130;
pub const SCREEN_HEIGHT: usize = 0xa9438d0;
pub const HEIGHT_CHANGED: usize = 0xd8c3a0;

/// +0x22434a0 from +0x224352b to +0x2243568: the settings' size handed to
/// the screen size.
pub const OUTPUT: Place = Place {
    at: 0x224352b,
    what: "settings' output size applied",
    len: 61,
    sum: 0xf25c_4444_265c_7e41,
};

/// +0x247ad10, after the back buffers are made in their pool (64 MB on
/// Series X, 82 MB on Series S, from +0x247ad45): `int3` unless less than
/// 2 MB of the pool is left over. Sized for 3840x2160; at 1920x1080 49 MB
/// are left (run res-1 stopped here). With another output size the check
/// becomes a jump over the `int3`; the pool stays as large.
pub const POOL_CHECK: Site = Site {
    at: 0x247af25,
    what: "back buffer pool's left-over check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
};

/// Width and height of the list's 3840x2160 row. A size the list lacks takes this place: the title
/// (+0x5c46eb0) would else go back to the nearest size it has, whose buffers do not fit the pool.
pub const MODE_4K: Site = Site {
    at: 0x615c100,
    what: "display mode list's last row",
    bytes: &[0x00, 0x0f, 0x00, 0x00, 0x70, 0x08, 0x00, 0x00],
};

/// What goes at [`MODE_4K`] for `width` x `height`; `None` for a size in the title's own list.
pub fn mode_code(width: u32, height: u32) -> Option<Vec<u8>> {
    (!MODES[..5].contains(&(width, height))).then(|| [width.to_le_bytes(), height.to_le_bytes()].concat())
}

/// What goes at [`POOL_CHECK`]: `jmp +1` in place of `jbe +1`.
pub fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes[..8].to_vec();
    c[6] = 0xeb;
    c
}

/// The size of that pool, +0x247ad43: 82 MB if the console is a Series S, else 64 MB.
pub const POOL_SIZE: Site = Site {
    at: 0x247ad45,
    what: "back buffer pool's size",
    bytes: &[0xb8, 0x00, 0x00, 0x20, 0x05, 0xb9, 0x00, 0x00, 0x00, 0x04], // mov eax, 5200000h ; mov ecx, 4000000h
};

/// The interface's own plane, on both consoles.
const INTERFACE: (u32, u32) = (3840, 2160);

/// What goes at [`POOL_SIZE`] for `width` x `height`: room for two pictures and two interface
/// planes, in tiles of 64 KB (128 by 128 pixels). For 1920x1080 that is the title's own 82 MB.
pub fn pool_size_code(width: u32, height: u32) -> Vec<u8> {
    let bytes = |w: u32, h: u32| w.div_ceil(128) * h.div_ceil(128) * 0x10000;
    let pool = 2 * (bytes(width, height) + bytes(INTERFACE.0, INTERFACE.1));
    let pool = pool.next_multiple_of(0x20_0000).to_le_bytes();
    let mut c = vec![0xb8];
    c.extend(pool);
    c.push(0xb9);
    c.extend(pool);
    c
}

/// The title's own upscaler, its method +0x28f1e70: `mov dword [rcx+90h],
/// 2/3` (the scale +0x7e9440 renders at).
pub const OWN_SCALE: Site = Site {
    at: 0x28f1e78,
    what: "the title's own upscaler's render scale",
    bytes: &[0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f],
};

/// The upscaler picker, +0x7e93f0, to its first `ret`.
pub const PICKER: Place = Place {
    at: 0x7e93f0,
    what: "upscaler picker",
    len: 62,
    sum: 0xd83f_dff0_02c3_21de,
};

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`OUTPUT`] for `width` x `height` (the same length).
pub fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.len);
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    let end = OUTPUT.len;
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// What goes at [`OUTPUT`] for `width` x `height` with the interface in a plane of its own (the
/// same length): the plane's switch and size too. Its size is written as words, there is no room
/// for more: what is above them is 0, no size of the title's is that large.
pub fn output_and_plane_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.len);
    c.extend([0x48, 0x8d, 0xbe, 0xe8, 0x01, 0x00, 0x00]); // lea rdi, [rsi+1e8h]
    c.extend([0xc6, 0x07, 0x01]); // mov byte [rdi], 1
    for (field, size) in [(0x04, INTERFACE.0), (0x08, INTERFACE.1)] {
        c.extend([0x66, 0xc7, 0x47, field]); // mov word [rdi+field], size
        c.extend((size as u16).to_le_bytes());
    }
    c.push(0xb9); // mov ecx, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x4f, 0x1c]); // mov [rdi+1ch], ecx
    c.push(0xba); // mov edx, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0x57, 0x20]); // mov [rdi+20h], edx
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    c.extend([0x3b, 0x6f, 0x20, 0x74, 0x07]); // cmp ebp, [rdi+20h] ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c
}

/// What goes at [`OWN_SCALE`] for `scale`.
pub fn own_scale_code(scale: f32) -> Vec<u8> {
    let mut c = OWN_SCALE.bytes[..6].to_vec();
    c.extend(scale.to_le_bytes());
    c
}

/// `mov eax, kind ; ret`.
pub fn picker_code(kind: u32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(kind.to_le_bytes());
    c.push(0xc3);
    c
}

/// Compares `site`'s bytes in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: impl Into<Place>) -> Patched {
    let site = site.into();
    if site.at.checked_add(site.len).is_none_or(|end| end > size) {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.len) };
    if sum(there) == site.sum {
        Patched::Done
    } else {
        Patched::Differs
    }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet. On macOS it
/// must still be writable, before `NativeImage::finalize`.
#[cfg(target_os = "macos")]
pub unsafe fn write(base: usize, size: usize, site: impl Into<Place>, code: &[u8]) -> Patched {
    // SAFETY: the caller's promise.
    unsafe { write_together(base, size, &[(site.into(), code)]) }
}

/// Native images are already writable before finalization. Validate the entire
/// group first; `NativeImage::finalize` supplies protections and flushes the cache.
///
/// # Safety
/// The whole image is mapped and writable, and no thread runs its code yet.
#[cfg(target_os = "macos")]
pub unsafe fn write_together(base: usize, size: usize, parts: &[(Place, &[u8])]) -> Patched {
    for (site, code) in parts {
        if code.len() > site.len {
            return Patched::Failed("replacement longer than the bytes compared");
        }
        // SAFETY: the caller's mapped image; matches checks the bounds.
        let found = unsafe { matches(base, size, *site) };
        if found != Patched::Done {
            return found;
        }
    }
    for (site, code) in parts {
        // SAFETY: validated above, still writable, with no title threads running.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), (base + site.at) as *mut u8, code.len());
        }
    }
    Patched::Done
}

/// Resolution switches read once, before the native launch opens the image.
pub struct Requested {
    output: Option<(u32, u32)>,
    interface_plane: bool,
    render_scale: Option<f32>,
    upscaler: Option<u32>,
    max_frame_delta: Option<&'static crate::frame_delta::Delta>,
}

impl Requested {
    pub fn from_switches() -> Self {
        Self {
            output: asked_output(),
            interface_plane: baremetal_core::switches::INTERFACE_PLANE.on(),
            render_scale: asked_render_scale(),
            upscaler: asked_upscaler(),
            max_frame_delta: crate::frame_delta::asked_max_frame_delta(),
        }
    }

    /// The output's size on a Series X, and the scale the title's own upscaler renders it at.
    pub fn picture(&self) -> ([u32; 2], f32) {
        let (w, h) = self.output.unwrap_or((3840, 2160));
        ([w, h], self.render_scale.unwrap_or(2.0 / 3.0))
    }

    #[cfg(target_os = "macos")]
    fn groups(self) -> Vec<(Group, String)> {
        let mut asked = Vec::new();
        // The pool check and resized output must agree.
        if let Some((w, h)) = self.output {
            let mut group = vec![(OUTPUT, output_code(w, h))];
            if (w, h) != (3840, 2160) {
                group.push(((&POOL_CHECK).into(), pool_check_code()));
            }
            if let Some(code) = mode_code(w, h) {
                group.push(((&MODE_4K).into(), code));
            }
            let mut value = format!("{w}x{h}");
            if self.interface_plane {
                group[0].1 = output_and_plane_code(w, h);
                group.push(((&POOL_SIZE).into(), pool_size_code(w, h)));
                value += ", interface plane";
            }
            asked.push((group, value));
        }
        if let Some(s) = self.render_scale {
            asked.push((vec![((&OWN_SCALE).into(), own_scale_code(s))], format!("{s}")));
        }
        if let Some(kind) = self.upscaler {
            asked.push((
                vec![(PICKER, picker_code(kind))],
                format!("returns {kind}"),
            ));
        }
        if let Some(d) = self.max_frame_delta {
            let [a, b, c] = &crate::frame_delta::SITES;
            asked.push((
                crate::frame_delta::group(&[a, b, c], d.at),
                format!("{} s", d.name),
            ));
        }
        asked
    }
}

/// Sites written together, each with its replacement.
#[cfg(target_os = "macos")]
type Group = Vec<(Place, Vec<u8>)>;

/// Applies the switches for the offline patcher.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and writable. No thread runs its code yet.
#[cfg(target_os = "macos")]
pub unsafe fn apply_asked(base: usize, size: usize) {
    // SAFETY: the caller's promise.
    unsafe { apply_requested(base, size, Requested::from_switches()) };
}

/// Applies the native launch's validated request and logs each patch result.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet. On macOS it must still be writable, before `NativeImage::finalize`.
#[cfg(target_os = "macos")]
pub unsafe fn apply_requested(base: usize, size: usize, asked: Requested) {
    for (group, value) in asked.groups() {
        let parts: Vec<(Place, &[u8])> = group.iter().map(|(s, c)| (*s, c.as_slice())).collect();
        // SAFETY: the caller's promise.
        let done = unsafe { write_together(base, size, &parts) };
        for (site, _) in &parts {
            let offset = format!("{:#x}", site.at);
            match done {
                Patched::Done => {
                    tracing::info!(site = %offset, what = site.what, value, "resolution: patched")
                }
                Patched::Differs => {
                    tracing::warn!(site = %offset, what = site.what, "resolution: not patched, the title's bytes at one of the sites written together are not the ones expected (another build?)")
                }
                Patched::Failed(why) => {
                    tracing::warn!(site = %offset, what = site.what, why, "resolution: not patched")
                }
            }
            println!(
                "resolution: {} ({value}) at title+{offset}: {done:?}",
                site.what
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The MetalFX check (#745) runs the title's FidelityFX; other values are refused.
    #[test]
    fn the_metalfx_check_picks_fidelityfx() {
        assert_eq!(upscaler_kind("6"), Some(6));
        assert_eq!(upscaler_kind(" 7 "), Some(7));
        assert_eq!(upscaler_kind("9-check"), Some(7));
        assert_eq!(upscaler_kind("9"), Some(7));
        for other in ["8", "99", "9check", "check", ""] {
            assert_eq!(upscaler_kind(other), None, "{other}");
        }
    }

    #[test]
    fn only_a_size_the_title_lacks_takes_a_row_of_its_list() {
        assert_eq!(mode_code(3840, 2160), None);
        assert_eq!(mode_code(1920, 1080), None);
        let code = mode_code(3456, 2160).expect("not in the title's list");
        assert_eq!(code, [0x80, 0x0d, 0, 0, 0x70, 0x08, 0, 0]);
        assert_eq!(code.len(), MODE_4K.bytes.len());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_patch_groups_validate_every_site_before_writing() {
        let first = Site {
            at: 4,
            what: "first",
            bytes: &[1, 2],
        };
        let second = Site {
            at: 10,
            what: "second",
            bytes: &[3, 4],
        };
        let mut image = [0u8; 16];
        image[4..6].copy_from_slice(first.bytes);
        let base = image.as_mut_ptr() as usize;
        let parts: &[(Place, &[u8])] = &[((&first).into(), &[9, 8]), ((&second).into(), &[7])];
        // SAFETY: a writable byte array, with no executing code.
        unsafe {
            assert_eq!(write_together(base, image.len(), parts), Patched::Differs);
            assert_eq!(&image[4..6], first.bytes);
            image[10..12].copy_from_slice(second.bytes);
            let far = Site { at: 15, ..second };
            assert_eq!(
                write_together(base, image.len(), &[((&first).into(), &[9]), ((&far).into(), &[7])]),
                Patched::Failed("outside the image")
            );
            assert_eq!(&image[4..6], first.bytes);
            assert_eq!(
                write(base, image.len(), &first, &[9, 8, 7]),
                Patched::Failed("replacement longer than the bytes compared")
            );
            assert_eq!(write_together(base, image.len(), parts), Patched::Done);
            assert_eq!(&image[4..6], &[9, 8]);
            assert_eq!(&image[10..12], &[7, 4]);
            assert_eq!(write_together(base, image.len(), parts), Patched::Differs);
        }
    }

    /// A place written down by its length and sum alone, as [`OUTPUT`] and [`PICKER`] are (here of made-up bytes).
    #[cfg(target_os = "macos")]
    #[test]
    fn a_longer_place_is_known_by_its_length_and_sum() {
        let original: Vec<u8> = (0..96).map(|i| (i * 37 + 11) as u8).collect();
        let place = Place {
            at: 16,
            what: "made up",
            len: 61,
            sum: sum(&original[16..77]),
        };
        let mut image = original.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        // SAFETY: a writable byte array, with no executing code.
        unsafe {
            // Each of its bytes counts, the ones around it do not.
            for i in 0..size {
                image[i] ^= 1;
                let expected = if (16..77).contains(&i) { Patched::Differs } else { Patched::Done };
                assert_eq!(matches(base, size, place), expected, "byte {i}");
                image[i] ^= 1;
            }
            // Another length or offset is another place.
            for (at, len) in [(16, 60), (16, 62), (15, 61), (17, 61)] {
                assert_eq!(matches(base, size, Place { at, len, ..place }), Patched::Differs, "{at} {len}");
            }
            assert_eq!(matches(base, 76, place), Patched::Failed("outside the image"));
            let too_long = Patched::Failed("replacement longer than the bytes compared");
            assert_eq!(write(base, size, place, &[0; 62]), too_long);
            image[76] ^= 1;
            assert_eq!(write(base, size, place, &[0; 61]), Patched::Differs);
            image[76] ^= 1;
            assert_eq!(image, original);
            assert_eq!(write(base, size, place, &[0; 61]), Patched::Done);
        }
        assert_eq!(image, [&original[..16], &[0; 61], &original[77..]].concat());
    }

    #[test]
    fn switches_parse() {
        assert_eq!(parse_output("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1440 "), Some((2560, 1440)));
        assert_eq!(parse_output("3456x2160"), Some((3456, 2160)));
        assert_eq!(parse_output("1600x900"), None);
        assert_eq!(parse_output("1080p"), None);
        assert_eq!(parse_render_scale("0.67"), Some(0.67));
        assert_eq!(parse_render_scale("0.5"), Some(0.5));
        assert_eq!(parse_render_scale("1"), Some(1.0));
        assert_eq!(parse_render_scale("0.4"), None);
        assert_eq!(parse_render_scale("1.5"), None);
    }

    #[test]
    fn the_output_code_keeps_the_titles_else_path() {
        let c = output_code(1920, 1080);
        assert_eq!(c.len(), OUTPUT.len);
        assert_eq!(c[0], 0xb8);
        assert_eq!(c[1..5], 1920u32.to_le_bytes());
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[12..16], 1080u32.to_le_bytes());
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        let target = |op_end: usize| {
            (OUTPUT.at + op_end) as i64
                + i64::from(i32::from_le_bytes(
                    c[op_end - 4..op_end].try_into().unwrap(),
                ))
        };
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(28), SCREEN_HEIGHT as i64);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(37), SET_SCREEN_SIZE as i64);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[43], 0xe8);
        assert_eq!(target(48), HEIGHT_CHANGED as i64);
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
        // The three addresses were checked against the calls and loads of the block itself.
        assert_eq!(sum(&c), 0x7836_d443_12b0_5cc1);
    }

    /// The settings' offsets are the title's own (+0x1e8 to +0x208), the calls and the screen
    /// height those of the block it replaces, and `je` lands at its end.
    #[test]
    fn the_output_code_gives_the_interface_a_plane() {
        let c = output_and_plane_code(1920, 1080);
        assert_eq!(c.len(), OUTPUT.len);
        assert_eq!(c[..7], [0x48, 0x8d, 0xbe, 0xe8, 0x01, 0x00, 0x00]);
        assert_eq!(c[7..10], [0xc6, 0x07, 0x01]);
        assert_eq!(c[10..22], [0x66, 0xc7, 0x47, 0x04, 0x00, 0x0f, 0x66, 0xc7, 0x47, 0x08, 0x70, 0x08]);
        assert_eq!(c[23..27], 1920u32.to_le_bytes());
        assert_eq!(c[31..35], 1080u32.to_le_bytes());
        assert_eq!((0x1e8 + c[29] as usize, 0x1e8 + c[37] as usize), (0x204, 0x208));
        let target = |op_end: usize| {
            (OUTPUT.at + op_end) as i64
                + i64::from(i32::from_le_bytes(
                    c[op_end - 4..op_end].try_into().unwrap(),
                ))
        };
        assert_eq!(target(44), SCREEN_HEIGHT as i64);
        assert_eq!(target(49), SET_SCREEN_SIZE as i64);
        assert_eq!((c[52], 54 + c[53] as usize), (0x74, c.len()));
        assert_eq!(target(61), HEIGHT_CHANGED as i64);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_1080p_lift_maps_two_interface_pixels_to_one_on_each_axis() {
        let request = Requested {
            output: Some((1920, 1080)),
            interface_plane: true,
            render_scale: Some(2.0 / 3.0),
            upscaler: None,
            max_frame_delta: None,
        };
        let groups = request.groups();
        let (sites, _) = &groups[0];
        let (_, code) = &sites[0];
        // Read the plane and output dimensions from the instructions selected for the lift.
        for (plane, output) in [(14, 23), (20, 31)] {
            let pixels = u16::from_le_bytes(code[plane..plane + 2].try_into().unwrap());
            let displayed = u32::from_le_bytes(code[output..output + 4].try_into().unwrap());
            assert_eq!(u32::from(pixels), 2 * displayed);
        }
    }

    /// For 1920x1080, a Series S's output, the pool is the 82 MB the title itself gives it.
    #[test]
    fn the_pool_has_room_for_the_interface_planes() {
        let c = pool_size_code(1920, 1080);
        assert_eq!(c[..6], POOL_SIZE.bytes[..6]);
        assert_eq!(c[6..], POOL_SIZE.bytes[1..5]);
        assert_eq!(pool_size_code(3840, 2160)[1..5], 0x800_0000u32.to_le_bytes());
    }

    #[test]
    fn the_scale_codes() {
        let own = own_scale_code(0.5);
        assert_eq!(own[..6], OWN_SCALE.bytes[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());
        assert_eq!(OWN_SCALE.bytes[6..], (2.0f32 / 3.0).to_le_bytes());
        assert_eq!(picker_code(7), [0xb8, 7, 0, 0, 0, 0xc3]);
        assert_eq!(
            pool_check_code(),
            [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]
        );
    }

}

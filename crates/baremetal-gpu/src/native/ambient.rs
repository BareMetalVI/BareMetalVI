//! `BAREMETAL_AMBIENT=1`: a constant ambient light, a stand-in for the indirect light the title's
//! ray-traced lighting does not give yet (#54). Off by default: it is not the title's lighting.
//! Ported from bulbulogludemir's VIctory-Metal fork (its `VICTORY_AMBIENT`), with his permission.
//!
//! Without rays the pass that resolves the indirect diffuse light gets no work (or works on
//! nothing), and whatever the sun does not reach directly stays black: interiors are dark. Right
//! after each dispatch of that pass, the texture it writes the light to is overwritten on the GPU,
//! in queue order, with one colour: `BAREMETAL_AMBIENT_LEVEL` (0.6) times a warm white, as
//! R9G9B9E5. The title's own lighting then applies it with the surfaces' colours. Replaced, not
//! added: what the pass leaves without rays is whatever its memory held.
//!
//! Which pass and texture: `BAREMETAL_AMBIENT_PASS=<shader hash>:<user SGPR>.<entry>`, the table
//! the pass finds in that user SGPR and the entry in it (as `BAREMETAL_TRACE_IC` names views).
//! The fork finds the pass by its program's name; nothing in a console program's code or binding
//! tells this pass apart, so the hash and place come from the switch and none is written here.
//! The hash is the dispatched pipeline's (as `first bind` logs it): `BAREMETAL_CONSOLE_COMPUTE=1`
//! makes compute pipelines from console descriptions, in host-built containers with other hashes.
//! shortcut: the same light everywhere, from every side; remove once #54 gives real indirect light.

use super::glue::{MetalList, MetalTitle};
use super::host::NativeHost;
use super::list::{ComputePso, NativeList};
use crate::object::This;
use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc};
use baremetal_metal::metal::Metal;
use std::rc::Rc;
use std::sync::{Mutex, OnceLock};

type Texture = <Metal as ResourceBackend>::Texture;

/// The fork's default colour, a warm white.
const TINT: [f32; 3] = [1.0, 0.98, 0.94];
/// The level when `BAREMETAL_AMBIENT_LEVEL` is unset or unreadable (balanced in the fork's runs).
const LEVEL: f32 = 0.6;

/// What the switches ask for: the pass's shader hash (lower case, a prefix of the 16 digits),
/// the user SGPR of the table and the entry in it, and the R9G9B9E5 texel written.
#[derive(Debug, PartialEq)]
pub(crate) struct Spec {
    hash: String,
    sgpr: u32,
    entry: usize,
    pub(crate) texel: u32,
}

/// The stand-in for `BAREMETAL_AMBIENT`, `BAREMETAL_AMBIENT_PASS` and `BAREMETAL_AMBIENT_LEVEL`
/// set to these values: `None` (off) unless the first is `1` and the second names a pass.
pub(crate) fn spec_of(on: Option<&str>, pass: Option<&str>, level: Option<&str>) -> Option<Spec> {
    if on.map(str::trim) != Some("1") {
        return None;
    }
    let level = level.and_then(|v| v.trim().parse().ok()).filter(|l: &f32| l.is_finite() && *l >= 0.0).unwrap_or(LEVEL);
    let place = pass.and_then(|v| {
        let (hash, at) = v.trim().split_once(':')?;
        let (sgpr, entry) = at.split_once('.')?;
        let hash = hash.to_ascii_lowercase();
        (!hash.is_empty() && hash.len() <= 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some(())?;
        Some((hash, sgpr.parse().ok()?, entry.parse().ok()?))
    });
    let Some((hash, sgpr, entry)) = place else {
        tracing::warn!("BAREMETAL_AMBIENT=1 needs BAREMETAL_AMBIENT_PASS=<shader hash>:<user SGPR>.<entry>; the ambient stand-in stays off");
        return None;
    };
    Some(Spec { hash, sgpr, entry, texel: pack(TINT.map(|c| c * level)) })
}

fn spec() -> Option<&'static Spec> {
    static SPEC: OnceLock<Option<Spec>> = OnceLock::new();
    SPEC.get_or_init(|| {
        let var = |name| std::env::var(name).ok();
        let spec = spec_of(var("BAREMETAL_AMBIENT").as_deref(), var("BAREMETAL_AMBIENT_PASS").as_deref(), var("BAREMETAL_AMBIENT_LEVEL").as_deref());
        if let Some(s) = &spec {
            tracing::info!(pass = s.hash, sgpr = s.sgpr, entry = s.entry, texel = format_args!("{:#010x}", s.texel), "BAREMETAL_AMBIENT: a constant ambient light replaces the pass's indirect light (a stand-in, #54)");
        }
        spec
    })
    .as_ref()
}

/// Whether the stand-in is on (read once).
pub(crate) fn on() -> bool {
    spec().is_some()
}

/// R9G9B9E5 of a colour (DXGI `R9G9B9E5_SHAREDEXP`: 9-bit mantissas, exponent bias 15).
pub(crate) fn pack(c: [f32; 3]) -> u32 {
    let c = c.map(|v| v.clamp(0.0, 65408.0));
    let most = c[0].max(c[1]).max(c[2]);
    let mut e = (most.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
    let mut scale = 2f32.powi(24 - e);
    if most * scale >= 511.5 {
        e = (e + 1).min(31);
        scale = 2f32.powi(24 - e);
    }
    let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
    m[0] | (m[1] << 9) | (m[2] << 18) | ((e as u32) << 27)
}

#[cfg(test)]
pub(crate) fn unpack(v: u32) -> [f32; 3] {
    let scale = 2f32.powi((v >> 27) as i32 - 24);
    [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * scale)
}

fn warn_once(what: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::warn!(what, "BAREMETAL_AMBIENT: the pass's light texture is not filled"));
}

/// Right after a compute dispatch on `l` (its pipeline `pso`): if it is the pass the stand-in
/// follows, the light texture it names is overwritten.
pub(super) fn after(t: &mut MetalTitle, l: &mut MetalList, pso: &ComputePso<Metal>) {
    let Some(spec) = spec() else { return };
    let Some((stages, _)) = crate::pipeline::native_stages(l.pipeline as This) else { return };
    if !stages.iter().any(|(_, s)| s.hash.starts_with(&spec.hash)) {
        return;
    }
    let Some(slot) = super::ic_trace::table_slot(pso, spec.sgpr) else { return warn_once("no table in that user SGPR") };
    let Some(key) = t.host.table_texture(l.list.compute_args(), slot, spec.entry) else { return warn_once("no texture at that entry") };
    let Some(info) = crate::resource::is_resource(key as This).then(|| crate::resource::texture_info(key as This)).flatten() else { return };
    // R9G9B9E5 (DXGI 67), or the R32_UINT (42) the light is written through.
    if !matches!(info.format, 42 | 67) {
        return warn_once("the texture is neither R9G9B9E5 nor R32_UINT");
    }
    let Some(dst) = t.texture_of(key) else { return };
    static APPLIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = APPLIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(n, width = info.width, height = info.height, format = info.format, "BAREMETAL_AMBIENT: light texture filled");
    }
    fill(&t.host, &mut l.list, &dst, [info.width as usize, info.height as usize], spec.texel);
}

/// Host textures of one texel repeated, by size and texel: copied over the light each time.
struct Sources(Vec<([usize; 2], u32, Rc<Texture>)>);
// SAFETY: only touched while the title is held (`with_title`), like the title's own `Rc`s.
unsafe impl Send for Sources {}
static SOURCES: Mutex<Sources> = Mutex::new(Sources(Vec::new()));

/// Records on `list` a GPU copy of `texel` over level 0 of `dst` (`size` texels, 4 bytes each).
pub(crate) fn fill(host: &NativeHost<Metal>, list: &mut NativeList<Metal>, dst: &Rc<Texture>, [w, h]: [usize; 2], texel: u32) {
    let mut held = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let src = if let Some((_, _, src)) = held.0.iter().find(|(size, v, _)| *size == [w, h] && *v == texel) {
        src.clone()
    } else {
        let Ok(src) = host.texture(&TextureDesc::d2(Format::R32Uint, w, h)) else { return warn_once("no host texture for the light") };
        let bytes: Vec<u8> = std::iter::repeat_n(texel.to_le_bytes(), w * h).flatten().collect();
        host.backend.upload_texture(&src, 0, 0, &bytes, w * 4, bytes.len());
        held.0.push(([w, h], texel, src.clone()));
        src
    };
    list.copy_texture_region(&src, 0, 0, [0; 3], [w, h, 1], dst, 0, 0, [0; 3]);
}

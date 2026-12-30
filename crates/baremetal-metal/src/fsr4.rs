//! `BAREMETAL_FSR4`: FSR 4 from a runtime that the player installed. It is a library that
//! answers MetalFX's temporal scaler inside this process; [`crate::gfx::title_upscale`] calls that in
//! place of the title's own upscaler. Nothing of it is in this repository, and nothing is fetched.
//!
//! A library loaded here can do all that this program can. So only one from the chosen folder is
//! loaded, only if every file of that folder is as in a version that was looked at ([`KNOWN`]), and
//! once, at the start. A runtime that declines a picture leaves it to MetalFX without a word, so
//! before the title starts one picture is made by both ([`prove`]); that also has its programs
//! compiled, and the scaler made that the title's first picture takes. Whenever a step fails a line
//! says so, and the title keeps its own upscaler.

use crate::metalfx_temporal::{TemporalDesc, TemporalFrame, TemporalScaler};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::{Error, Result as IoResult};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The versions that may be loaded: the [`fingerprint`] of the whole folder, and its name.
/// The log of a refused folder says its fingerprint.
const KNOWN: &[(&str, &str)] = &[(
    "a6064e49f1a6dd5d8264418dd85f2d9993a20966b44ab8524e2ecb48d8d15de1",
    "FSR4Mac 5.3",
)];

/// Where the library lies in the folder: in the installed app, or in its folder of libraries alone.
const PLACES: [&str; 2] = [
    "Contents/Resources/MFXSwitch/lib/libMFXSwitch.dylib",
    "lib/libMFXSwitch.dylib",
];

/// The models by the names of `BAREMETAL_FSR4_MODEL`, and as the runtime names them.
const MODELS: [(&str, &CStr); 4] = [
    ("lite", c"mfx.amd.fsr.4.1.2"),
    ("lite-rg", c"int8-lite-lossy"),
    ("full", c"mfx.amd.fsr.4.1.1"),
    ("full-rg", c"lossy2"),
];
/// MetalFX itself.
const SYSTEM: &CStr = c"system";

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
type Device = ProtocolObject<dyn MTLDevice>;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether the runtime answers in MetalFX's place.
pub fn active() -> bool {
    ACTIVE.load(Relaxed)
}

/// The scaler made at the start, for the title's first picture.
static READY: Mutex<Option<Ready>> = Mutex::new(None);
struct Ready(TemporalScaler);
// SAFETY: Metal's objects may be used and released on any thread, and only one has it: it is moved.
unsafe impl Send for Ready {}

/// The scaler made at the start, once: another would hold a picture up for a second.
pub(crate) fn scaler() -> Option<TemporalScaler> {
    READY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .map(|ready| ready.0)
}

/// Where the app is looked for when `BAREMETAL_FSR4` names no folder.
fn installed(home: Option<PathBuf>) -> Option<PathBuf> {
    let places = [
        Some(PathBuf::from("/Applications")),
        home.map(|home| home.join("Applications")),
    ];
    places
        .into_iter()
        .flatten()
        .map(|place| place.join("FSR4Mac.app"))
        .find(|app| app.exists())
}

/// Whether a Mac with this much memory takes an installed runtime by itself.
fn roomy(memory: u64) -> bool {
    memory >= 16 << 30
}

/// The model for a Mac with this much memory if the player names none. Pre-Apple10 GPUs lack NAX
/// tensor units and use `lite` at any memory size; Apple10+ uses `full` from 24 GiB on.
fn model_for(memory: u64, apple10: bool) -> &'static str {
    if apple10 && memory >= 24 << 30 { "full" } else { "lite" }
}

/// A runtime that is known and may be loaded.
pub struct Found {
    folder: PathBuf,
    library: CString,
    version: String,
    begun: std::time::Instant,
    /// The note, if the player did not name the folder.
    by_itself: Option<Tries>,
}

/// Looks for the runtime to load for pictures drawn at `scale`; nothing of it runs yet.
/// `BAREMETAL_FSR4` names its folder, or is 0 for none. Unset, an installed one is taken if the title
/// runs its `own` upscaler. `notes` is a folder for the note of [`Tries`].
pub fn find(scale: f32, own: bool, notes: Option<&Path>) -> Option<Found> {
    let begun = std::time::Instant::now();
    let asked = baremetal_core::switches::FSR4
        .var()
        .ok()
        .filter(|f| !f.is_empty());
    let (folder, by_itself) = match asked {
        Some(off) if off == "0" => return None,
        Some(folder) => (PathBuf::from(folder), None),
        None => {
            if !own || !(0.5..1.0).contains(&scale) {
                return None;
            }
            let memory = crate::metal::physical_memory();
            if !roomy(memory) {
                tracing::info!(
                    memory,
                    "FSR 4 takes about 320 MB more: below 16 GB only if BAREMETAL_FSR4 names its folder"
                );
                return None;
            }
            let Some(folder) = installed(std::env::home_dir()) else {
                tracing::info!("FSR 4: no runtime is installed, the title keeps its own upscaler");
                return None;
            };
            (
                folder,
                Some(Tries(notes.map(|folder| folder.join("unfinished")))),
            )
        }
    };
    let checked = check(&folder, KNOWN).and_then(|found| {
        by_itself
            .as_ref()
            .map_or(Ok(()), Tries::begin)
            .map(|()| found)
    });
    match checked {
        Ok((library, version)) => Some(Found {
            folder,
            library,
            version,
            begun,
            by_itself,
        }),
        Err(why) => {
            said(&folder, begun, Err(why));
            None
        }
    }
}

/// Loads what [`find`] found, if the program is `locked`: before the title starts, and once. With a
/// folder that the player named the title waits for it; else it upscales itself until it is ready.
pub fn start(found: Found, output: [u32; 2], scale: f32, locked: Result<(), String>) {
    let Found {
        folder,
        library,
        version,
        begun,
        by_itself,
    } = found;
    // Its hooks go in before anything else uses Metal.
    let loaded = locked.and_then(|()| {
        tracing::info!("FSR 4: the lock is on: no other programs and no network from here on");
        load(&library).map(|runtime| (runtime, version))
    });
    let Some(tries) = by_itself else {
        return said(
            &folder,
            begun,
            loaded.and_then(|loaded| ready(loaded, output, scale)),
        );
    };
    let loaded = match loaded {
        Ok(loaded) => loaded,
        Err(why) => {
            tries.end();
            return said(&folder, begun, Err(why));
        }
    };
    let proving = std::thread::Builder::new()
        .name("fsr4".into())
        .spawn(move || {
            let done = objc2::rc::autoreleasepool(|_| ready(loaded, output, scale));
            tries.end();
            said(&folder, begun, done);
        });
    if let Err(error) = proving {
        tracing::warn!(%error, "FSR 4 is off, the title keeps its own upscaler");
    }
}

/// Says how a start went.
fn said(folder: &Path, begun: std::time::Instant, done: Result<(String, [f64; 2]), String>) {
    let took = begun.elapsed();
    match done {
        Ok((version, cost)) => {
            tracing::info!(
                version,
                ?cost,
                ?took,
                "FSR 4: the runtime answers; each picture it makes counts in `fsr4`"
            );
        }
        Err(why) => {
            tracing::warn!(
                ?folder,
                ?took,
                "FSR 4 is off, the title keeps its own upscaler: {why}"
            );
        }
    }
}

/// A note of the starts that ended while the runtime was made ready, one byte each: it may have taken
/// the program down. After two in a row it is left alone, until the note is deleted or the folder is asked for.
struct Tries(Option<PathBuf>);

impl Tries {
    fn begin(&self) -> Result<(), String> {
        let Some(note) = &self.0 else { return Ok(()) };
        let before = std::fs::read(note).unwrap_or_default();
        if before.len() >= 2 {
            return Err(format!(
                "the last starts ended while it was made ready; delete {} to try again",
                note.display()
            ));
        }
        std::fs::write(note, [&before[..], b"."].concat())
            .map_err(|e| format!("no note can be kept: {e}"))
    }

    fn end(&self) {
        if let Some(note) = &self.0 {
            let _ = std::fs::remove_file(note);
        }
    }
}

/// The model that `BAREMETAL_FSR4_MODEL` names, or the one for this Mac.
fn model(apple10: bool) -> Result<&'static CStr, String> {
    let mut asked = baremetal_core::switches::FSR4_MODEL.value();
    if asked == "auto" {
        asked = model_for(crate::metal::physical_memory(), apple10).into();
        tracing::info!(model = %asked, apple10, "FSR 4: the model for this Mac");
    }
    let found = MODELS.iter().find(|(name, _)| *name == asked);
    found
        .map(|(_, id)| *id)
        .ok_or_else(|| format!("no model {asked:?}: auto, lite, lite-rg, full or full-rg"))
}

/// Has the loaded runtime prove itself ([`prove`]), and from then on pictures are its. Its version and
/// what a picture costs.
fn ready(
    (runtime, version): (Runtime, String),
    output: [u32; 2],
    scale: f32,
) -> Result<(String, [f64; 2]), String> {
    let output = output.map(|side| side as usize);
    let input = output.map(|side| (side as f32 * scale) as usize);
    let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    let apple10 = dev.supportsFamily(MTLGPUFamily::Apple10);
    crate::gfx::title_upscale::compile(&dev)?;
    let cost = prove(&runtime, model(apple10)?, &dev, input, output)?;
    ACTIVE.store(true, Relaxed);
    Ok((version, cost))
}

/// The library's table of functions, of version 1.
#[repr(C)]
struct Api {
    size: u32,
    version: u32,
    _model_count: *const c_void,
    _model_at: *const c_void,
    select_model: Option<unsafe extern "C" fn(*const c_void, *const c_char) -> c_int>,
}

/// The loaded library. It hooks MetalFX, so it stays loaded for good.
struct Runtime(unsafe extern "C" fn(*const c_void, *const c_char) -> c_int);

impl Runtime {
    /// The next picture is made by `model`.
    fn select(&self, model: &CStr) -> Result<(), String> {
        // SAFETY: the library's own function; null stands for this process's choice.
        match unsafe { self.0(std::ptr::null(), model.as_ptr()) } {
            1 => Ok(()),
            code => Err(format!(
                "the runtime does not take the model {model:?} ({code})"
            )),
        }
    }
}

/// Checks `folder` against `known`: its library, and the version's name.
// shortcut: a file changed between the check and the load is not seen; whoever can do that already runs as this player.
fn check(folder: &Path, known: &[(&str, &str)]) -> Result<(CString, String), String> {
    let folder = folder
        .canonicalize()
        .map_err(|e| format!("no such folder: {e}"))?;
    let library = PLACES
        .iter()
        .map(|place| folder.join(place))
        .find(|path| path.exists());
    let library = library.ok_or("the folder holds no libMFXSwitch.dylib")?;
    let library = library.canonicalize().map_err(|e| e.to_string())?;
    let found = fingerprint(&folder).map_err(|e| format!("the folder cannot be checked: {e}"))?;
    let version = known.iter().find(|(hash, _)| *hash == found);
    let (_, version) = version
        .ok_or_else(|| format!("a version that is not known, so it was not loaded: {found}"))?;
    let path = CString::new(library.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    Ok((path, (*version).to_owned()))
}

/// Loads a library that [`check`] found.
fn load(library: &CStr) -> Result<Runtime, String> {
    let said = || {
        // SAFETY: the loader's own message, or null.
        let text = unsafe { libc::dlerror() };
        if text.is_null() {
            return "no reason given".into();
        }
        // SAFETY: a string that stays until the next call here.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    };
    // SAFETY: a library of a version that was looked at (checked above), loaded for good.
    let handle = unsafe {
        libc::dlopen(
            library.as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_FIRST,
        )
    };
    if handle.is_null() {
        return Err(format!("macOS does not load the library: {}", said()));
    }
    // SAFETY: a loaded library.
    let get = unsafe { libc::dlsym(handle, c"mfxswitch_get_api".as_ptr()) };
    if get.is_null() {
        return Err("the library has no mfxswitch_get_api".into());
    }
    // SAFETY: the library's documented function: a table of the asked version that stays, or null.
    let api = unsafe {
        let get: unsafe extern "C" fn(u32) -> *const Api = std::mem::transmute(get);
        get(1).as_ref()
    };
    let select = api
        .filter(|api| api.size as usize >= size_of::<Api>() && api.version == 1)
        .and_then(|api| api.select_model)
        .ok_or("the library has another interface")?;
    Ok(Runtime(select))
}

/// BLAKE3 of all that lies in `folder`: each file's path and bytes, and each link's path and target.
/// A link that leads out of the folder is an error: what it leads to is not covered.
fn fingerprint(folder: &Path) -> IoResult<String> {
    let mut paths = Vec::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(next) = folders.pop() {
        for entry in std::fs::read_dir(next)? {
            let entry = entry?;
            // Finder's own notes come and go.
            if entry.file_name() == ".DS_Store" {
                continue;
            }
            if entry.file_type()?.is_dir() {
                &mut folders
            } else {
                &mut paths
            }
            .push(entry.path());
        }
    }
    paths.sort();
    let mut all = blake3::Hasher::new();
    for path in paths {
        let name: PathBuf = path.strip_prefix(folder).map_err(Error::other)?.into();
        let kind = std::fs::symlink_metadata(&path)?.file_type();
        let mut one = blake3::Hasher::new();
        if kind.is_symlink() {
            if !path.canonicalize()?.starts_with(folder) {
                return Err(Error::other(format!(
                    "{} leads out of the folder",
                    name.display()
                )));
            }
            one.update(std::fs::read_link(&path)?.as_os_str().as_encoded_bytes());
        } else if kind.is_file() {
            std::io::copy(&mut std::fs::File::open(&path)?, &mut one)?;
        } else {
            return Err(Error::other(format!("{} is no file", name.display())));
        }
        let name = name.as_os_str().as_encoded_bytes();
        all.update(&[u8::from(kind.is_symlink())])
            .update(&(name.len() as u64).to_le_bytes())
            .update(name);
        all.update(one.finalize().as_bytes());
    }
    Ok(all.finalize().to_hex().to_string())
}

/// Has the same made-up picture upscaled by MetalFX twice and then by the runtime, whose picture must
/// be another one, and keeps the scaler. The runtime's times on the GPU in ms, the first and the best.
fn prove(
    runtime: &Runtime,
    model: &CStr,
    dev: &Device,
    input: [usize; 2],
    output: [usize; 2],
) -> Result<[f64; 2], String> {
    let desc = TemporalDesc {
        input,
        output,
        color: MTLPixelFormat::RGBA16Float,
        // As the host makes the title's.
        depth: MTLPixelFormat::Depth32Float_Stencil8,
        motion: MTLPixelFormat::RG16Float,
        output_format: MTLPixelFormat::RGBA16Float,
        auto_exposure: false,
    };
    runtime.select(SYSTEM)?;
    let proved = (|| {
        let scaler = TemporalScaler::new(dev, desc)?;
        let queue = dev.newCommandQueue().ok_or("no queue")?;
        let picture = Picture::new(dev, &queue, &scaler)?;
        let (metalfx, _) = picture.upscale(&queue, &scaler, true)?;
        if picture.upscale(&queue, &scaler, true)?.0 != metalfx {
            return Err(
                "MetalFX makes two pictures of one, so the runtime's cannot be told from them"
                    .into(),
            );
        }
        runtime.select(model)?;
        let (first, took) = picture.upscale(&queue, &scaler, true)?;
        if first == metalfx {
            return Err("the runtime left the picture to MetalFX".to_owned());
        }
        let mut best = took;
        for _ in 0..8 {
            best = best.min(picture.upscale(&queue, &scaler, false)?.1);
        }
        *READY.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ready(scaler));
        Ok([took, best])
    })();
    if proved.is_err() {
        // The library stays loaded; whatever else uses MetalFX gets MetalFX.
        runtime.select(SYSTEM)?;
    }
    proved
}

/// What [`prove`] has upscaled: edges and a slope, at the far plane, without motion.
struct Picture {
    color: Tex,
    depth: Tex,
    motion: Tex,
    exposure: Tex,
    output: Tex,
    shared: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Picture {
    fn new(
        dev: &Device,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        scaler: &TemporalScaler,
    ) -> Result<Self, String> {
        let desc = *scaler.desc();
        let texture = |format, [w, h]: [usize; 2], storage, usage| {
            // SAFETY: a plain 2D descriptor; Metal validates it at creation.
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format, w, h, false,
                )
            };
            td.setStorageMode(storage);
            td.setUsage(usage);
            dev.newTextureWithDescriptor(&td).ok_or("no texture")
        };
        let fill = |t: &Tex, bytes: &[u8]| {
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: t.width(),
                    height: t.height(),
                    depth: 1,
                },
            };
            // SAFETY: `bytes` holds the rows of the whole shared texture, packed.
            unsafe {
                t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    region,
                    0,
                    NonNull::from(bytes).cast(),
                    bytes.len() / t.height(),
                );
            }
        };
        let (shared, private) = (MTLStorageMode::Shared, MTLStorageMode::Private);
        let read = MTLTextureUsage::ShaderRead;
        let [of_color, of_depth, of_motion, of_output] = scaler.usage();
        let [w, h] = desc.input;
        let color = texture(desc.color, desc.input, shared, of_color | read)?;
        let texels = (0..w * h).flat_map(|n| {
            // Halves of 1 and 0.25 in blocks of 7, and a slope.
            let edge = if (n % w / 7 + n / w / 7) % 2 == 0 {
                0x3c00
            } else {
                0x3400
            };
            [edge, 0x3000 + (n % w * 0x0c00 / w) as u16, 0x3800, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
        });
        fill(&color, &texels.collect::<Vec<_>>());
        let motion = texture(desc.motion, desc.input, shared, of_motion | read)?;
        fill(&motion, &vec![0; w * h * 4]);
        let exposure = texture(MTLPixelFormat::R16Float, [1, 1], shared, read)?;
        fill(&exposure, &0x3c00u16.to_le_bytes());
        let depth = texture(
            desc.depth,
            desc.input,
            private,
            of_depth | read | MTLTextureUsage::RenderTarget,
        )?;
        let output = texture(desc.output_format, desc.output, private, of_output | read)?;
        let shared = dev
            .newBufferWithLength_options(
                desc.output[0] * desc.output[1] * 8,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or("no buffer")?;
        let clear = MTLRenderPassDescriptor::new();
        let plane = clear.depthAttachment();
        plane.setTexture(Some(&depth));
        plane.setLoadAction(MTLLoadAction::Clear);
        plane.setClearDepth(0.0);
        plane.setStoreAction(MTLStoreAction::Store);
        let cb = queue.commandBuffer().ok_or("no command buffer")?;
        cb.renderCommandEncoderWithDescriptor(&clear)
            .ok_or("no render encoder")?
            .endEncoding();
        cb.commit();
        Ok(Self {
            color,
            depth,
            motion,
            exposure,
            output,
            shared,
        })
    }

    /// The upscaled picture, and its time on the GPU in ms.
    fn upscale(
        &self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        scaler: &TemporalScaler,
        reset: bool,
    ) -> Result<(blake3::Hash, f64), String> {
        let cb = queue.commandBuffer().ok_or("no command buffer")?;
        scaler.encode(
            &cb,
            &TemporalFrame {
                color: &self.color,
                depth: &self.depth,
                motion: &self.motion,
                output: &self.output,
                exposure: Some(&self.exposure),
                jitter: [0.0, 0.0],
                motion_scale: [1.0, 1.0],
                depth_reversed: true,
                reset,
                fence: None,
            },
        )?;
        let [w, h] = scaler.desc().output;
        let blit = cb.blitCommandEncoder().ok_or("no blit encoder")?;
        // SAFETY: the buffer holds the whole texture.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &self.output, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: w, height: h, depth: 1 },
                &self.shared, 0, w * 8, w * h * 8,
            );
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return Err(format!(
                "the GPU could not make the picture: {:?}",
                cb.error()
            ));
        }
        // SAFETY: a shared buffer of that length, which the GPU is done with.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.shared.contents().as_ptr().cast::<u8>(), w * h * 8)
        };
        Ok((
            blake3::hash(bytes),
            (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3,
        ))
    }
}

#[cfg(test)]
#[path = "fsr4_tests.rs"]
pub(crate) mod tests;

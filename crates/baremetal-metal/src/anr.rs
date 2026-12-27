//! ANR in MetalFX's place for the generated pictures (`BAREMETAL_PRESENT_ANR`, an experiment).
//!
//! `tools/macos/anr-setup.sh` builds a folder with a library, `libanr.dylib`, and the neural model it
//! runs. Neither is part of this repository. When the library loads, it replaces the encode of
//! MetalFX's frame interpolator in this process, so [`crate::metalfx_interpolate`] keeps its calls and
//! its checks. A frame ANR refuses goes to MetalFX. It has to load before the first interpolator is made.

use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Whether ANR makes the generated pictures; the first call loads it.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(dir) = baremetal_core::switches::PRESENT_ANR
            .var()
            .ok()
            .filter(|d| !d.is_empty())
        else {
            return false;
        };
        match load(&PathBuf::from(dir)) {
            Ok(()) => tracing::info!("present: ANR makes the generated pictures"),
            Err(e) => {
                tracing::warn!(
                    "BAREMETAL_PRESENT_ANR ignored, MetalFX makes the generated pictures: {e}"
                );
                return false;
            }
        }
        true
    })
}

fn load(dir: &Path) -> Result<(), String> {
    let [library, model, shaders] = [
        "libanr.dylib",
        "runtime/manifest.json",
        "build/anr_helpers_ui_v2.metallib",
    ]
    .map(|f| dir.join(f));
    if let Some(missing) = [&library, &model, &shaders]
        .into_iter()
        .find(|f| !f.is_file())
    {
        return Err(format!("{} is missing", missing.display()));
    }
    let c = |p: &Path| CString::new(p.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string());
    let settings = [
        (c"FSR4_FG", c"anr".to_owned()),
        (c"FSR4_FG_SETTINGS", c"none".to_owned()),
        (c"FSR4_ROOT", c(dir)?),
        (c"FSR4_ANR_RUNTIME", c(&dir.join("runtime"))?),
    ];
    for (name, value) in &settings {
        // SAFETY: two NUL-terminated strings, which setenv copies; macOS locks the environment.
        unsafe { libc::setenv(name.as_ptr(), value.as_ptr(), 1) };
    }
    let library = c(&library)?;
    // SAFETY: a library the user built for this. Its start-up code replaces two methods of MetalFX's
    // interpolator descriptor, and no interpolator exists yet.
    if unsafe { libc::dlopen(library.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) }.is_null() {
        // SAFETY: after a failed dlopen, dlerror returns a NUL-terminated string.
        return Err(unsafe { CStr::from_ptr(libc::dlerror()) }
            .to_string_lossy()
            .into_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_folder_without_the_library_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let e = super::load(dir.path()).unwrap_err();
        assert!(e.ends_with("libanr.dylib is missing"), "{e}");
    }
}

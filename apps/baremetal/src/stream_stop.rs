//! `BAREMETAL_STREAM_POOL_GO_ON`: runs `stream_pool::go_on` of baremetal-hle before a pass of the title's streaming regulator
//! that may end the program. The title calls what runs a pass by pointer, so a host function stands in for it.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use baremetal_core::switches::STREAM_POOL_GO_ON;
use baremetal_hle::modules::xmem_physical::stream_pool::{about_to_stop, go_on};
use baremetal_loader::native::NativeImage;
use baremetal_loader::stream_pool::{REGULATOR_PASSES, Stop, stop};
use baremetal_rt::{Binding, Cpu, Lifted, call_aside, import_thunk, is_lifted, replace};

struct Pass {
    stop: Stop,
    own: [Lifted; REGULATOR_PASSES.len()],
    go_on: u64,
}

static PASS: OnceLock<Pass> = OnceLock::new();

/// For the title's main image, before its `unit` is attached.
pub fn install(unit: &Path, image: &NativeImage) -> Result<()> {
    // SAFETY: the image is mapped.
    let Some(stop) = (unsafe { stop(image.base(), image.len()) }) else {
        return Ok(());
    };
    // Without them the title runs as it is.
    if let Some(at) = REGULATOR_PASSES.iter().find(|&&at| !is_lifted(unit, at)) {
        eprintln!(
            "baremetal: {}: the lift has no function at title+{at:#x}; the title may stop itself",
            STREAM_POOL_GO_ON.name
        );
        return Ok(());
    }
    let go_on = import_thunk("streaming goes on", Binding::Raw(aside))?;
    let own = [
        replace(unit, REGULATOR_PASSES[0], stand_in::<0>)?,
        replace(unit, REGULATOR_PASSES[1], stand_in::<1>)?,
    ];
    let _ = PASS.set(Pass { stop, own, go_on });
    Ok(())
}

unsafe extern "C" fn stand_in<const I: usize>(c: *mut Cpu) {
    let pass = PASS.get().expect("set before the image is attached");
    // SAFETY: the title's call, which the lifted function goes on with.
    unsafe {
        if about_to_stop(&pass.stop) {
            call_aside(c, pass.go_on);
        }
        pass.own[I](c);
    }
}

unsafe extern "C" fn aside(_c: *mut Cpu) {
    go_on(&PASS.get().expect("set before the image is attached").stop);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the lifted title: BAREMETAL_LIFT_DIR, with the file it was lifted from in input/"]
    fn the_lift_and_the_file_have_what_is_stood_in_for() {
        let dir = baremetal_core::switches::LIFT_DIR.var_os().unwrap();
        let exe = std::fs::read_dir(Path::new(&dir).join("input"))
            .unwrap()
            .map(|file| file.unwrap().path())
            .find(|file| file.extension().is_some_and(|e| e == "exe"))
            .unwrap();
        crate::native_arch::start().unwrap();
        let image = NativeImage::map(&std::fs::read(&exe).unwrap(), None).unwrap();
        crate::native_arch::attach(&exe.file_name().unwrap().to_string_lossy(), &image).unwrap();
        assert!(PASS.get().is_some());
    }
}

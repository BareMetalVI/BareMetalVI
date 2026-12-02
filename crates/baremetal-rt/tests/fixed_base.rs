//! Fixed image base (`-DRT_FIXED_BASE`, L7): eliminates `IMG` pointer loads in lifted code and refuses to attach
//! when the image was mapped at a different address than its preferred `ImageBase`.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::Path;
use std::process::Command;

use baremetal_loader::native::NativeImage;

#[test]
fn fixed_base_eliminates_img_loads_and_checks_attach_address() {
    baremetal_rt::open(&common::runtime_dylib()).expect("open runtime");
    // Use an address in the free region below the dyld shared cache so NativeImage::map gets the preferred base.
    let (pe, _plain_dylib) = common::build_unit(
        "fixed_base",
        "multi_pb.c",
        &[],
        &["-Wl,--image-base=0x142000000"],
    );
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fixed_base");
    let plain_obj = dir.join("unit_plain.o");
    let fixed_obj = dir.join("unit_fixed.o");
    let rt_unit_obj = dir.join("rt_unit.o");
    let fixed_dylib = dir.join("libfixed.dylib");

    common::run(
        Command::new("clang")
            .args([
                "-arch",
                "arm64",
                "-O2",
                "-ffp-contract=off",
                "-DRT_TSO",
                "-Wno-unused",
                "-I",
            ])
            .arg(&dir)
            .args(["-c"])
            .arg(dir.join("unit.c"))
            .args(["-o"])
            .arg(&plain_obj),
    );
    common::run(
        Command::new("clang")
            .args([
                "-arch",
                "arm64",
                "-O2",
                "-ffp-contract=off",
                "-DRT_TSO",
                "-DRT_FIXED_BASE",
                "-Wno-unused",
                "-I",
            ])
            .arg(&dir)
            .args(["-c"])
            .arg(dir.join("unit.c"))
            .args(["-o"])
            .arg(&fixed_obj),
    );
    common::run(
        Command::new("clang")
            .args(["-arch", "arm64", "-O2", "-Wno-unused", "-I"])
            .arg(&dir)
            .args(["-c"])
            .arg(dir.join("rt_unit.c"))
            .args(["-o"])
            .arg(&rt_unit_obj),
    );
    common::run(
        Command::new("clang")
            .args([
                "-arch",
                "arm64",
                "-dynamiclib",
                "-Wl,-undefined,dynamic_lookup",
            ])
            .arg(&fixed_obj)
            .arg(&rt_unit_obj)
            .args(["-o"])
            .arg(&fixed_dylib),
    );

    // Plain compilation references undefined `_IMG`; fixed-base compilation folds it to a constant.
    let plain_undef = String::from_utf8(
        Command::new("nm")
            .args(["-u"])
            .arg(&plain_obj)
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let fixed_undef = String::from_utf8(
        Command::new("nm")
            .args(["-u"])
            .arg(&fixed_obj)
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert!(
        plain_undef.lines().any(|l| l.trim() == "_IMG"),
        "expected _IMG in plain unit:\n{plain_undef}"
    );
    assert!(
        !fixed_undef.lines().any(|l| l.trim() == "_IMG"),
        "fixed-base unit still references _IMG:\n{fixed_undef}"
    );

    // Relocated mapping must be refused by attach_unit.
    let relocated = Box::leak(Box::new(
        NativeImage::map(&pe, Some(0x1_4600_0000)).expect("map relocated"),
    ));
    // SAFETY: relocated stays mapped; attach_unit must reject it before using anything.
    let err = unsafe {
        baremetal_rt::attach_unit(&fixed_dylib, relocated.base() as *mut u8, relocated.len())
    }
    .expect_err("fixed-base unit attached at a relocated address");
    assert!(
        format!("{err:#}").contains("lifted for fixed base"),
        "{err:#}"
    );

    // Mapping at the preferred ImageBase succeeds and runs accurately.
    let preferred = Box::leak(Box::new(
        NativeImage::map(&pe, None).expect("map preferred"),
    ));
    assert_eq!(preferred.base(), 0x1_4200_0000);
    // SAFETY: preferred stays mapped at its preferred ImageBase.
    unsafe {
        baremetal_rt::attach_unit(&fixed_dylib, preferred.base() as *mut u8, preferred.len())
    }
    .expect("attach at preferred base");

    let scale = preferred.export("pb_scale").expect("pb_scale") as u64;
    let apply = preferred.export("pb_apply").expect("pb_apply") as u64;
    assert_eq!(baremetal_rt::call_guest(scale, &[14], 0).0, 42);
    assert_eq!(baremetal_rt::call_guest(apply, &[scale, 14], 0).0, 43);
}

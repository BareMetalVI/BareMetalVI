//! The way to the player's runtime, with a stand-in of our own ([`stand_in`]): nothing of AMD's.

use super::*;

/// A folder laid out like the installed app, with our stand-in as its library.
fn stand_in(flags: &[&str]) -> tempfile::TempDir {
    let folder = tempfile::tempdir().expect("a folder");
    let library = folder.path().join(PLACES[0]);
    std::fs::create_dir_all(library.parent().unwrap()).unwrap();
    let built = std::process::Command::new("/usr/bin/xcrun")
        .args(["clang", "-dynamiclib", "-fobjc-arc", "-O1"])
        .args([
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "MetalFX",
        ])
        .args(flags)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/src/fsr4_standin.m"))
        .arg("-o")
        .arg(&library)
        .status();
    assert!(built.expect("clang").success());
    folder
}

fn open(folder: &Path, known: &[(&str, &str)]) -> Result<(Runtime, String), String> {
    let (library, version) = check(folder, known)?;
    Ok((load(&library)?, version))
}

fn open_known(folder: &Path) -> Result<(Runtime, String), String> {
    let hash = fingerprint(&folder.canonicalize().unwrap()).unwrap();
    open(folder, &[("0", "another"), (&hash, "stand-in")])
}

/// What `BAREMETAL_FSR4` names, as a run loads it.
pub(crate) fn load_asked(output: [u32; 2], scale: f32) -> Result<(String, [f64; 2]), String> {
    let folder = baremetal_core::switches::FSR4
        .var()
        .map_err(|_| "BAREMETAL_FSR4 is not set")?;
    ready(open(Path::new(&folder), KNOWN)?, output, scale)
}

/// Every byte, name and link of the folder counts; Finder's notes do not, and no link leads out.
#[test]
fn a_folder_is_known_by_all_that_lies_in_it() {
    let folder = tempfile::tempdir().unwrap();
    let root = folder.path().canonicalize().unwrap();
    let print = || fingerprint(&root).unwrap();
    std::fs::create_dir(root.join("lib")).unwrap();
    std::fs::write(root.join("lib/a"), "one").unwrap();
    let first = print();
    std::fs::write(root.join(".DS_Store"), "seen").unwrap();
    assert_eq!(print(), first);
    std::fs::write(root.join("lib/a"), "two").unwrap();
    let second = print();
    std::fs::rename(root.join("lib/a"), root.join("lib/b")).unwrap();
    let third = print();
    std::os::unix::fs::symlink("lib/b", root.join("c")).unwrap();
    let fourth = print();
    let all = [&first, &second, &third, &fourth];
    assert!((0..4).all(|i| (0..i).all(|j| all[i] != all[j])), "{all:?}");
    std::os::unix::fs::symlink("/usr/lib", root.join("d")).unwrap();
    assert!(
        fingerprint(&root)
            .unwrap_err()
            .to_string()
            .contains("leads out")
    );
}

/// Without a runtime, or with one that is not known, nothing is loaded and the reason is said.
#[test]
fn a_missing_or_unknown_runtime_is_not_loaded() {
    let why = |folder: &Path| open(folder, KNOWN).err().expect("not loaded");
    assert!(why(Path::new("/no/such/folder")).contains("no such folder"));
    let folder = tempfile::tempdir().unwrap();
    assert!(why(folder.path()).contains("holds no libMFXSwitch"));
    // Not even a library: macOS never sees it.
    std::fs::create_dir(folder.path().join("lib")).unwrap();
    std::fs::write(folder.path().join(PLACES[1]), "no library").unwrap();
    let unknown = why(folder.path());
    let hash = fingerprint(&folder.path().canonicalize().unwrap()).unwrap();
    assert!(
        unknown.contains("not known") && unknown.contains(&hash),
        "{unknown}"
    );
    // Known, but no library.
    assert!(
        open_known(folder.path())
            .err()
            .unwrap()
            .contains("macOS does not load")
    );
}

/// Two starts in a row that did not end leave the runtime alone; one that did clears the note.
#[test]
fn a_runtime_that_takes_the_program_down_is_left_alone() {
    let folder = tempfile::tempdir().unwrap();
    let tries = Tries(Some(folder.path().join("unfinished")));
    tries.begin().unwrap();
    tries.end();
    tries.begin().unwrap();
    tries.begin().unwrap();
    assert!(tries.begin().unwrap_err().contains("delete"));
    assert!(tries.begin().is_err(), "and stays so");
    tries.end();
    tries.begin().unwrap();
    assert!(roomy(16 << 30) && !roomy(8 << 30));
    assert_eq!(
        [16, 24, 64].map(|gb| model_for(gb << 30, false)),
        ["lite", "lite", "lite"]
    );
    assert_eq!(
        [16, 18, (24 << 30) - 1].map(|bytes| model_for(bytes, true)),
        ["lite", "lite", "lite"]
    );
    assert_eq!(
        [24, 48].map(|gb| model_for(gb << 30, true)),
        ["full", "full"]
    );
    assert!(installed(None).is_none_or(|app| app.starts_with("/Applications")));
    std::fs::create_dir_all(folder.path().join("Applications/FSR4Mac.app")).unwrap();
    assert!(installed(Some(folder.path().into())).is_some());
}

/// With the lock on, the runtime cannot start a program or reach the network, and still makes its
/// picture; inside a sandbox that allows both, the lock is an error, and [`start`] loads nothing.
/// In processes of their own, as the lock cannot be taken off.
#[test]
fn a_locked_program_still_upscales() {
    const INSIDE: &str = "BAREMETAL_TEST_FSR4_LOCKED";
    let Some(folder) = std::env::var_os(INSIDE) else {
        let folder = stand_in(&[]);
        let this = std::env::current_exe().unwrap();
        let mut boxed = std::process::Command::new("/usr/bin/sandbox-exec");
        boxed.args(["-p", "(version 1)(allow default)"]).arg(&this);
        for mut run in [std::process::Command::new(&this), boxed] {
            let run = run.args([
                "--exact",
                "fsr4::tests::a_locked_program_still_upscales",
                "--nocapture",
            ]);
            let out = run.env(INSIDE, folder.path()).output().unwrap();
            let said = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success(),
                "{said}{}",
                String::from_utf8_lossy(&out.stderr)
            );
            println!("{said}");
        }
        return;
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let spawns = || std::process::Command::new("/usr/bin/true").status().is_ok();
    let reaches = || std::net::TcpStream::connect(listener.local_addr().unwrap()).is_ok();
    assert!(spawns() && reaches());
    if let Err(why) = baremetal_platform::lock::take(None, true) {
        return println!("no lock: {why}");
    }
    let (runtime, _) = open_known(Path::new(&folder)).unwrap();
    assert!(!spawns() && !reaches());
    let Some(dev) = crate::msc::test_resource(
        MTLCreateSystemDefaultDevice().ok_or_else(|| "no Metal device".to_owned()),
    ) else {
        return;
    };
    crate::gfx::title_upscale::compile(&dev).unwrap();
    println!(
        "locked: {:?} ms",
        prove(&runtime, MODELS[0].1, &dev, [1280, 720], [1920, 1080]).unwrap()
    );
}

/// The whole way with the stand-in: loaded, told from MetalFX, and its picture in the title's output,
/// by the scaler made at the start. One that leaves every picture to MetalFX is found out.
/// One test: a library that was loaded stays, and hooks MetalFX for every test after it.
#[test]
fn the_stand_in_upscales_the_titles_picture() {
    let Some(dev) = crate::msc::test_resource(
        MTLCreateSystemDefaultDevice().ok_or_else(|| "no Metal device".to_owned()),
    ) else {
        return;
    };
    let (input, output) = ([1280, 720], [1920, 1080]);
    let declines = stand_in(&["-DDECLINES"]);
    let (runtime, _) = open_known(declines.path()).unwrap();
    let why = prove(&runtime, MODELS[0].1, &dev, input, output).unwrap_err();
    assert!(why.contains("left the picture to MetalFX"), "{why}");
    assert!(READY.lock().unwrap().is_none());

    let folder = stand_in(&[]);
    let (runtime, version) = open_known(folder.path()).unwrap();
    assert_eq!(version, "stand-in");
    let cost = prove(&runtime, MODELS[0].1, &dev, input, output).unwrap();
    println!("the stand-in's first picture and its best: {cost:.3?} ms");
    assert!(READY.lock().unwrap().is_some());
    // An edge between 0 and 1: the plain filter makes just one step of it at each output texel.
    // The way to it is the title's, with the scaler made above.
    let m = crate::metal::Metal::new().expect("Metal");
    let edge = crate::gfx::title_upscale::tests::an_edge(&m, input, output);
    runtime.select(SYSTEM).unwrap();
    let metalfx = crate::gfx::title_upscale::tests::an_edge(&m, input, output);
    let bilinear: Vec<f32> = (0..8)
        .map(|x| (((956 + x) as f32 + 0.5) / 1.5 - 0.5 - 639.0).clamp(0.0, 1.0))
        .collect();
    let off = |row: &[f32]| {
        row.iter()
            .zip(&bilinear)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    };
    assert!(off(&edge) < 0.01, "{edge:?} against {bilinear:?}");
    assert!(off(&metalfx) > 0.01, "{metalfx:?}");
    assert!(
        READY.lock().unwrap().is_none(),
        "the title's first picture took it"
    );
}

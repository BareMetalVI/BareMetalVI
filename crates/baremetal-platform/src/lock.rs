//! What the whole program gives up, for good, before the title is opened: writes into the title's folder,
//! and other programs and the network. One call takes both, as macOS allows one lock for each program.

use std::ffi::{CString, c_char, c_int};
use std::io::ErrorKind::PermissionDenied;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static ALONE: AtomicBool = AtomicBool::new(false);

/// Whether this program can no longer start others or use the network.
pub fn alone() -> bool {
    ALONE.load(Relaxed)
}

/// Refuses this program and its children every write into the folder `protect`; and with `alone` also
/// other programs and the network. An error means that not all of it is refused.
pub fn take(protect: Option<&Path>, alone: bool) -> Result<(), String> {
    unsafe extern "C" {
        fn sandbox_init(profile: *const c_char, flags: u64, error: *mut *mut c_char) -> c_int;
    }
    if protect.is_none() && !alone {
        return Ok(());
    }
    let mut rules = String::from("(version 1)(allow default)");
    if let Some(folder) = protect {
        // macOS compares the path without links, as it is written on the disk.
        let real = folder
            .canonicalize()
            .map_err(|e| format!("no folder {}: {e}", folder.display()))?;
        if !real.is_dir() {
            return Err(format!("{} is no folder", folder.display()));
        }
        let real = real.to_str().ok_or("the folder's path is not UTF-8")?;
        let quoted = real.replace('\\', "\\\\").replace('"', "\\\"");
        rules += &format!("(deny file-write* (subpath \"{quoted}\"))");
    }
    if alone {
        rules += "(deny network*)(deny process-fork)(deny process-exec*)(deny job-creation)(deny lsopen)(deny appleevent-send)";
    }
    let rules = CString::new(rules).map_err(|e| e.to_string())?;
    let mut error = std::ptr::null_mut();
    // SAFETY: a string, and room for the message, which stays allocated.
    let code = unsafe { sandbox_init(rules.as_ptr(), 0, &mut error) };
    if code != 0 && protect.is_some() {
        return Err(format!(
            "macOS refused the lock ({code}); is the program already inside a sandbox?"
        ));
    }
    if alone {
        // Inside another sandbox macOS refuses this one, which is as good if that one refuses the same.
        let refused = |done: std::io::Result<()>| done.is_err_and(|e| e.kind() == PermissionDenied);
        let programs = refused(
            std::process::Command::new("/usr/bin/true")
                .status()
                .map(drop),
        );
        let network = refused(std::net::TcpStream::connect(("127.0.0.1", 9)).map(drop));
        if !programs || !network {
            return Err(format!(
                "the lock is not on ({code}): programs refused {programs}, network refused {network}"
            ));
        }
        ALONE.store(true, Relaxed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const INSIDE: &str = "BAREMETAL_TEST_LOCK";

    /// In a program of its own, as a lock cannot be taken off.
    fn inside(folder: &Path, alone: bool, wrapped: bool) -> String {
        let this = std::env::current_exe().unwrap();
        let mut run = Command::new("/usr/bin/sandbox-exec");
        run.args(["-p", "(version 1)(allow default)"]).arg(&this);
        let mut run = if wrapped { run } else { Command::new(&this) };
        run.args([
            "--exact",
            "lock::tests::the_folder_is_only_read",
            "--nocapture",
        ]);
        let out = run
            .env(INSIDE, folder)
            .env("BAREMETAL_TEST_ALONE", if alone { "1" } else { "0" })
            .output()
            .unwrap();
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "{folder:?} {alone}: {said}");
        said
    }

    /// Neither the program nor a child writes into the folder, whatever its name and however it is
    /// reached; outside it both still can. With a sandbox around it the lock is an error.
    #[test]
    fn the_folder_is_only_read() {
        if let Some(folder) = std::env::var_os(INSIDE) {
            let (folder, alone) = (
                PathBuf::from(folder),
                std::env::var("BAREMETAL_TEST_ALONE").unwrap() == "1",
            );
            if let Err(why) = super::take(Some(&folder), alone) {
                return println!("no lock: {why}");
            }
            let real = folder.canonicalize().unwrap();
            for folder in [&folder, &real] {
                assert_eq!(
                    std::fs::read(folder.join("sub/file")).unwrap(),
                    b"as it was"
                );
                assert!(std::fs::write(folder.join("new"), "x").is_err());
                assert!(std::fs::write(folder.join("sub/file"), "x").is_err());
                assert!(std::fs::remove_file(folder.join("sub/file")).is_err());
                assert!(std::fs::rename(folder.join("sub"), folder.join("other")).is_err());
            }
            let beside = real.parent().unwrap().join("beside");
            std::fs::write(&beside, "x").unwrap();
            let child = |file: &Path| {
                Command::new("/usr/bin/touch")
                    .arg(file)
                    .output()
                    .map(|out| out.status.success())
            };
            match alone {
                false => assert!(!child(&real.join("new")).unwrap() && child(&beside).unwrap()),
                true => assert!(child(&beside).is_err() && super::alone()),
            }
            return println!("locked");
        }
        let base = std::env::temp_dir().join(format!("baremetal-lock-{}", std::process::id()));
        for name in ["a b", "it's \"quoted\" \\ (here)", "Größe ü"] {
            let folder = base.join(name);
            std::fs::create_dir_all(folder.join("sub")).unwrap();
            std::fs::write(folder.join("sub/file"), "as it was").unwrap();
            let link = base.join("link");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&folder, &link).unwrap();
            for (path, alone) in [(&folder, false), (&folder, true), (&link, false)] {
                assert!(inside(path, alone, false).contains("locked"));
            }
            assert!(inside(&folder, false, true).contains("no lock: macOS refused"));
        }
        // The disk takes another case for the same folder, so the lock must too.
        let other = base.join("A B");
        if other.exists() {
            assert!(inside(&other, false, false).contains("locked"));
        }
        assert!(
            super::take(Some(&base.join("missing")), false).is_err()
                && super::take(Some(Path::new("")), false).is_err()
        );
        std::fs::remove_dir_all(base).unwrap();
    }
}

//! The steps the program does by itself, after the person pressed their button.

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

use crate::check::{Action, Lift, Mac, State, channel};
use crate::job::{Failure, Job, line};

const PROJECT: &str = "https://github.com/BareMetalVI/BareMetalVI.git";
const RUSTUP: &str = "https://static.rust-lang.org/rustup/dist/aarch64-apple-darwin/rustup-init";
const CONVERTER: &str = "https://developer.apple.com/metal/shader-converter/";

/// Does `action` and prints how it ended. True when it is done.
pub fn run(action: Action, mac: &Mac) -> bool {
    let mut step = String::new();
    let result = Job::start(mac, action).and_then(|mut job| {
        let result = match action {
            Action::OpenSettings => open_settings(mac, &mut job),
            Action::FreeSpace => open(
                mac,
                &mut job,
                "x-apple.systempreferences:com.apple.settings.Storage",
                "The storage settings are open. Delete or move what you do not need, then come back.",
            ),
            Action::InstallTools => install_tools(mac, &mut job),
            Action::GetConverter => get_converter(mac, &mut job),
            Action::InstallVersion => install_version(mac, &mut job),
            Action::Prepare => prepare(mac, &mut job),
            // The launcher's own folder panel does this; clap does not accept the names.
            Action::None | Action::ChooseGame => Ok(String::new()),
        };
        step.clone_from(&job.step);
        result
    });
    // The launcher may be gone: then nobody reads this.
    use std::io::Write;
    let _ = match &result {
        Ok(detail) => writeln!(
            std::io::stdout(),
            "{}",
            line(&step, Some(1.0), Some(0), "done", detail, Action::None)
        ),
        Err(failure) => writeln!(
            std::io::stdout(),
            "{}",
            line(&step, None, None, "failed", &failure.detail, failure.action)
        ),
    };
    result.is_ok()
}

/// What has to be there before a step begins; the failure names the first that is not.
fn need(mac: &Mac, ids: &[&str]) -> Result<(), Failure> {
    match mac
        .items()
        .into_iter()
        .find(|item| item.state != State::Ok && ids.contains(&item.id))
    {
        Some(item) => Err(Failure::new(item.detail, item.action)),
        None => Ok(()),
    }
}

/// The Mac does not fall asleep while this program works (it may still be closed or put to sleep).
fn stay_awake(mac: &Mac) {
    let pid = std::process::id().to_string();
    let _ = mac
        .command("caffeinate")
        .args(["-i", "-w", &pid])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

fn open(mac: &Mac, job: &mut Job, address: &str, then: &str) -> Result<String, Failure> {
    job.show("Opening a window", then);
    job.run(mac.command("open").arg(address), |_, _| {}, |_| {})?;
    Ok(then.into())
}

fn open_settings(mac: &Mac, job: &mut Job) -> Result<String, Failure> {
    let update = mac
        .items()
        .iter()
        .any(|item| item.id == "macos" && item.state != State::Ok);
    if update {
        let then = "The software update settings are open. Install the update, then open the launcher again.";
        return open(
            mac,
            job,
            "x-apple.systempreferences:com.apple.Software-Update-Settings.extension",
            then,
        );
    }
    let then =
        "The privacy settings are open. Turn on the launcher's switches there, then come back.";
    open(
        mac,
        job,
        "x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders",
        then,
    )
}

fn item(mac: &Mac, id: &str) -> Option<crate::check::Item> {
    mac.items()
        .into_iter()
        .find(|item| item.id == id && item.state != State::Ok)
}

fn install_tools(mac: &Mac, job: &mut Job) -> Result<String, Failure> {
    if let Some(tools) = item(mac, "tools") {
        if tools.value == "xcode" {
            job.show("Waiting for Xcode", "Xcode is open. Read Apple's agreement there and decide. The launcher goes on by itself when Xcode is ready.");
            job.run(mac.command("open").args(["-a", "Xcode"]), |_, _| {}, |_| {})?;
        } else {
            job.show(
                "Installing Apple's tools",
                "macOS has opened a window: click Install there and wait until it is done. If you do not see it, look behind the other windows.",
            );
            let mut there_already = false;
            // Its exit code says only whether the window could be opened; the wait below says whether it worked.
            let asked = job.run(
                mac.command("xcode-select").arg("--install"),
                |_, line| there_already |= line.contains("already installed"),
                |_| {},
            );
            if there_already {
                return Err(Failure::new(
                    "Apple's tools are installed, but macOS looks for them in a wrong place. Open Terminal, type sudo xcode-select --reset, press Return and type your Mac's password. Then try again.",
                    Action::InstallTools,
                ));
            }
            asked?;
        }
        job.wait_until(|| item(mac, "tools").is_none())?;
    }
    if item(mac, "rust").is_some() {
        need(mac, &["disk"])?;
        install_rust(mac, job)?;
    }
    Ok("The tools are installed.".into())
}

fn install_rust(mac: &Mac, job: &mut Job) -> Result<(), Failure> {
    job.show("Installing Rust", "This takes a minute or two.");
    if mac.ask("rustup", &["--version"]).is_none() {
        let part = mac.support().join("rustup-init.part");
        let sum = mac.support().join("rustup-init.sha256");
        for (address, file) in [
            (RUSTUP.to_owned(), &part),
            (format!("{RUSTUP}.sha256"), &sum),
        ] {
            let mut curl = mac.command("curl");
            curl.args([
                "--proto",
                "=https",
                "--tlsv1.2",
                "-fsSL",
                "--retry",
                "3",
                "-o",
            ])
            .arg(file)
            .arg(address);
            job.run(&mut curl, |_, _| {}, |_| {})?;
        }
        let expected = std::fs::read_to_string(&sum)?;
        let file = part.to_string_lossy();
        let actual = mac.ask("shasum", &["-a", "256", &file]).unwrap_or_default();
        let first = |text: &str| text.split_whitespace().next().map(str::to_owned);
        if first(&expected).is_none() || first(&expected) != first(&actual) {
            let _ = std::fs::remove_file(&part);
            return Err(Failure::new(
                "The download of Rust arrived damaged. Try again.",
                Action::None,
            ));
        }
        job.run(mac.command("chmod").arg("+x").arg(&part), |_, _| {}, |_| {})?;
        // Into the home folder, without a change to the person's shell files. A Rust of another kind may stay beside it.
        let mut install = mac.command(&part);
        install.args([
            "-y",
            "--no-modify-path",
            "--profile",
            "minimal",
            "--default-toolchain",
            "none",
        ]);
        job.run(
            install.env("RUSTUP_INIT_SKIP_PATH_CHECK", "yes"),
            |_, _| {},
            |_| {},
        )?;
        let _ = (std::fs::remove_file(&part), std::fs::remove_file(&sum));
    }
    // As native-setup.sh does it.
    let mut toolchain = mac.command("rustup");
    toolchain.args([
        "toolchain",
        "install",
        channel(),
        "--profile",
        "minimal",
        "--component",
        "rustfmt,clippy",
    ]);
    job.run(&mut toolchain, |_, _| {}, |_| {})?;
    match item(mac, "rust") {
        None => Ok(()),
        Some(_) => Err(Failure::new(
            "Rust was installed but does not start. Try again.",
            Action::InstallTools,
        )),
    }
}

fn get_converter(mac: &Mac, job: &mut Job) -> Result<String, Failure> {
    if mac.converter().state != State::Ok {
        job.show(
            "Waiting for Apple's graphics converter",
            "Apple's page is open. Sign in there, download “Metal shader converter” for macOS, then open the file from your Downloads and follow it. The launcher goes on by itself.",
        );
        job.run(mac.command("open").arg(CONVERTER), |_, _| {}, |_| {})?;
        job.wait_until(|| mac.converter().state == State::Ok)?;
    }
    Ok("Apple's graphics converter is installed.".into())
}

/// "Building [===>   ] 12/80: name" of cargo, as a part of 1.
fn cargo_progress(line: &str) -> Option<f64> {
    let (done, all) = line
        .trim_start()
        .strip_prefix("Building [")?
        .split_once("] ")?
        .1
        .split(':')
        .next()?
        .split_once('/')?;
    let (done, all) = (
        done.trim().parse::<f64>().ok()?,
        all.trim().parse::<f64>().ok()?,
    );
    (all > 0.0).then(|| done / all)
}

/// cargo draws its bar only on a terminal unless told so.
fn with_bar(command: &mut Command) -> &mut Command {
    command
        .env("CARGO_TERM_PROGRESS_WHEN", "always")
        .env("CARGO_TERM_PROGRESS_WIDTH", "100")
        .env("CARGO_TERM_COLOR", "never")
}

/// The seconds left of a stretch of work that is `done` (0 to 1) since `started`; none while that is a guess.
fn left(started: Instant, done: f64) -> Option<u64> {
    let elapsed = started.elapsed().as_secs_f64();
    (done >= 0.05 && elapsed >= 10.0).then(|| (elapsed * (1.0 - done) / done) as u64)
}

/// The newest `main` in the launcher's own folder, built: the same folders and git steps as BuildStore in the Swift code.
fn install_version(mac: &Mac, job: &mut Job) -> Result<String, Failure> {
    need(
        mac,
        &[
            "macos",
            "chip",
            "memory",
            "disk",
            "tools",
            "rust",
            "converter",
        ],
    )?;
    stay_awake(mac);
    let (repository, worktree, unfinished) = (
        mac.support().join("repository"),
        mac.worktree(),
        mac.unfinished(),
    );
    let git = |folder: &Path, arguments: &[&str]| {
        let mut command = mac.command("git");
        // Never a question in a terminal that is not there; words that explain.rs knows.
        command
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("LC_ALL", "C")
            .arg("-C")
            .arg(folder)
            .args(arguments);
        command
    };
    job.done = Some(0.0);
    if !repository.join(".git").exists() {
        job.show(
            "Downloading",
            "The program that runs your game is downloaded. This takes a few minutes.",
        );
        // Beside its place and moved when whole: a stopped download is never taken for a finished one.
        let part = mac.support().join("repository.part");
        if part.exists() {
            std::fs::remove_dir_all(&part)?;
        }
        let mut clone = git(
            &mac.support(),
            &["clone", "--progress", "--no-checkout", PROJECT],
        );
        let started = Instant::now();
        job.run(
            clone.arg(&part),
            |job, line| {
                let percent = |head: &str| {
                    line.strip_prefix(head)?
                        .split('%')
                        .next()?
                        .trim()
                        .parse::<f64>()
                        .ok()
                };
                if let Some(percent) = percent("Receiving objects:") {
                    job.at(percent / 100.0 * 0.18);
                    job.left_s = left(started, percent / 100.0);
                } else if let Some(percent) = percent("Resolving deltas:") {
                    job.at(0.18 + percent / 100.0 * 0.02);
                    job.left_s = None;
                }
            },
            |_| {},
        )?;
        std::fs::rename(&part, &repository)?;
    }
    job.left_s = None;
    job.at(0.2);
    job.show("Looking for the newest version", "This takes a moment.");
    let fetch = [
        "-c",
        "core.filesRefLockTimeout=5000",
        "fetch",
        "origin",
        "+refs/heads/main:refs/remotes/origin/main",
    ];
    job.run(&mut git(&repository, &fetch), |_, _| {}, |_| {})?;

    let again = unfinished.exists();
    if worktree.exists() && !again {
        let mut changed = false;
        job.run(
            &mut git(
                &worktree,
                &["status", "--porcelain", "--untracked-files=no"],
            ),
            |_, _| changed = true,
            |_| {},
        )?;
        if changed {
            return Err(Failure::new(
                "Somebody changed files in the launcher's copy of the program, so it was left as it is. Use the Builds page for your own changes.",
                Action::None,
            ));
        }
    }
    std::fs::create_dir_all(mac.support().join("worktrees"))?;
    std::fs::write(&unfinished, "")?;
    // --force only over what an earlier, stopped step left.
    let checkout: &[&str] = if again {
        &["checkout", "--force", "--detach", "origin/main"]
    } else {
        &["checkout", "--detach", "origin/main"]
    };
    let moved = worktree.join(".git").exists() && {
        match job.run(&mut git(&worktree, checkout), |_, _| {}, |_| {}) {
            Err(failure) if !again || job.stopping() => return Err(failure),
            result => result.is_ok(),
        }
    };
    if !moved {
        if worktree.exists() {
            std::fs::remove_dir_all(&worktree)?;
        }
        job.run(
            &mut git(&repository, &["worktree", "prune"]),
            |_, _| {},
            |_| {},
        )?;
        // Twice --force: git keeps a worktree that it could not finish locked.
        let mut add = git(
            &repository,
            &["worktree", "add", "--force", "--force", "--detach"],
        );
        job.run(add.arg(&worktree).arg("origin/main"), |_, _| {}, |_| {})?;
    }

    job.at(0.25);
    job.show("Building", "The program is built for your Mac. This takes about 5 minutes. You can go on using the Mac.");
    let mut setup = mac.command("nice");
    setup
        .args(["-n", "15", "/bin/bash", "tools/macos/native-setup.sh"])
        .current_dir(&worktree);
    let mut started = None;
    job.run(
        with_bar(&mut setup),
        |job, line| {
            if let Some(done) = cargo_progress(line) {
                // The last part, the program itself, takes as long as many others.
                job.at(0.25 + done * 0.6);
                if done >= 0.98 {
                    job.left_s = None;
                    job.detail = "The last part is built. It takes a few minutes.".into();
                } else {
                    let since = *started.get_or_insert_with(Instant::now);
                    job.left_s = left(since, done * 0.8);
                }
            }
        },
        |_| {},
    )?;
    if !worktree.join("target/release/baremetal").is_file() {
        return Err(Failure::new(
            "The program was built, but not into the launcher's folder. Send us a report.",
            Action::None,
        ));
    }
    std::fs::remove_file(&unfinished)?;
    Ok("The program that runs your game is installed.".into())
}

/// The title's code for this Mac, made by run-native.sh --lift-only in the folder where Play looks for it.
fn prepare(mac: &Mac, job: &mut Job) -> Result<String, Failure> {
    need(
        mac,
        &[
            "macos",
            "chip",
            "memory",
            "disk",
            "game",
            "tools",
            "rust",
            "converter",
            "version",
        ],
    )?;
    let game = mac
        .items()
        .into_iter()
        .find(|item| item.id == "game")
        .map(|item| item.value)
        .unwrap_or_default();
    let Some(version) = mac.version() else {
        return Err(Failure::new(
            "The program that runs your game is not installed yet.",
            Action::InstallVersion,
        ));
    };
    let lift = mac.lift(&version, Path::new(&game));
    match lift {
        Lift::Ready => return Ok("The game is prepared.".into()),
        Lift::AtStart => return Ok("The first start prepares the game.".into()),
        Lift::Size | Lift::Whole => {}
    }
    stay_awake(mac);
    // The estimate of the start in Progress.swift, until the work itself tells.
    let whole = "About an hour, once. You can go on using the Mac.";
    job.done = Some(0.0);
    job.left_s = Some(if lift == Lift::Size { 60 } else { 3600 });
    job.show(
        "Preparing the game",
        if lift == Lift::Size {
            "About a minute."
        } else {
            whole
        },
    );

    let folder = std::cell::RefCell::new(None);
    // How many parts it compiles, and since when, as soon as lift-all.sh says so.
    let parts = std::cell::Cell::new(None);
    let mut looked = Instant::now();
    let mut images = 0.0;
    let mut command = mac.run_native(&version, "--lift-only");
    // The launcher's word for "protect the game folder"; a script that does not know the variable gets nothing.
    command.env_remove("BAREMETAL_PROTECT_GAME_DIR");
    if std::env::var_os("BAREMETAL_PROTECT_GAME_DIR_WANTED").is_some_and(|value| value == "1")
        && crate::check::script(&version)
            .is_some_and(|text| text.contains("BAREMETAL_PROTECT_GAME_DIR"))
    {
        command.env("BAREMETAL_PROTECT_GAME_DIR", &game);
    }
    job.run(
        with_bar(command.arg(&game)),
        |job, line| {
            let after = |head: &str| line.strip_prefix(head).map(std::path::PathBuf::from);
            if let Some(path) = after("Lifting the title for the arm64 host into ")
                .or_else(|| after("Updating the lifted title in "))
            {
                folder.replace(Some(path));
            } else if let Some(done) = cargo_progress(line) {
                job.at(done * 0.08);
            } else if let Some(words) = line.get(9..) {
                // "12:34:56 compile 3 of 332 units with 6 jobs"
                let words: Vec<&str> = words.split(' ').collect();
                match words.as_slice() {
                    ["lift", _] => {
                        images += 1.0;
                        job.at(0.08 + 0.01 * f64::min(images, 10.0));
                    }
                    ["compile", new, "of", all, ..] => {
                        if let (Ok(new), Ok(all)) = (new.parse::<usize>(), all.parse::<usize>()) {
                            job.at(0.2);
                            parts.set(Some((new, SystemTime::now(), Instant::now())));
                            // Another compiler, or a preparation that was stopped, leaves more than a new size.
                            job.left_s = Some(if new * 10 > all { 2400 } else { 60 });
                            job.detail = format!("0 of {new} parts done.");
                        }
                    }
                    ["link", _] => {
                        parts.set(None);
                        job.at(0.97);
                        (job.left_s, job.detail) = (None, "The parts are put together.".into());
                    }
                    _ => {}
                }
            }
        },
        |job| {
            // Every 2 s: hundreds of files, looked at beside the compilers.
            let (Some((new, since, started)), Some(folder)) = (parts.get(), &*folder.borrow())
            else {
                return;
            };
            if new == 0 || looked.elapsed().as_secs() < 2 {
                return;
            }
            looked = Instant::now();
            let made = finished_parts(folder, since).min(new);
            let done = made as f64 / new as f64;
            job.at(0.2 + done * 0.77);
            job.left_s = left(started, done).or(job.left_s);
            job.detail = format!("{made} of {new} parts done. You can go on using the Mac.");
        },
    )?;
    match mac.lift(&version, Path::new(&game)) {
        Lift::Ready => Ok("The game is prepared.".into()),
        _ => Err(Failure::new(
            "The game was prepared, but the result was not found. Try again.",
            Action::Prepare,
        )),
    }
}

/// Compiled parts since `since`: lift-all.sh gives an object its name only when it is whole.
fn finished_parts(folder: &Path, since: SystemTime) -> usize {
    let entries = |folder: &Path| {
        std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
    };
    entries(folder)
        .filter(|path| path.is_dir())
        .flat_map(|image| entries(&image).collect::<Vec<_>>())
        .filter(|path| path.extension().is_some_and(|end| end == "o"))
        .filter(|path| {
            path.metadata()
                .and_then(|file| file.modified())
                .is_ok_and(|made| made >= since)
        })
        .count()
}

//! The program from outside, in a made-up home with stand-ins for every program that would change a Mac, open a
//! window or use the network. The start script and git are the real ones; nothing here is a real game file.
#![cfg(target_os = "macos")]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Fixture {
    _root: tempfile::TempDir,
    root: PathBuf,
}

const LIFT_ALL: &str = r#"
echo "$BAREMETAL_OUTPUT" >> "$FAKES/lifts"
mkdir -p "$2/part"
source "$(dirname "$0")/native-binary.sh"
echo '   Building [====>      ] 5/10: recomp'
echo '10:00:00 lift part'
touch "$2/part/old.o"; sleep 0.1
echo '10:00:01 compile 2 of 4 units with 6 jobs'
touch "$2/part/a.o"
if [[ -e "$FAKES/slow" ]]; then echo $$ > "$FAKES/pid"; sleep 60 & wait; fi
if [[ -e "$FAKES/fail" ]]; then cat "$FAKES/fail" >&2; exit 1; fi
touch "$2/part/b.o"; sleep 3
echo '10:00:05 link part'
lift_settings > "$2/.settings"; : > "$2/.inputs"
"#;

const NATIVE_SETUP: &str = r#"
printf '   Compiling a\r    Building [====>     ] 50/100: b\r    Building [=====>    ] 100/100: c\n' >&2
[[ ! -e "$FAKES/slow" ]] || { echo $$ > "$FAKES/pid"; sleep 60 & wait; }
if [[ -e "$FAKES/fail" ]]; then cat "$FAKES/fail" >&2; exit 1; fi
mkdir -p target/release; echo built > target/release/baremetal; chmod +x target/release/baremetal
"#;

impl Fixture {
    /// A Mac on which everything is there except the version and the preparation.
    fn new() -> Self {
        let temp = tempfile::Builder::new()
            .prefix("Größe und Süßes ")
            .tempdir()
            .unwrap();
        let root = temp.path().canonicalize().unwrap();
        let mac = Fixture { _root: temp, root };
        for folder in ["home", "bin", "clt/usr/bin"] {
            fs::create_dir_all(mac.path(folder)).unwrap();
        }
        mac.write("clt/usr/bin/clang", "");
        mac.write(
            "converter.dylib",
            "\0_IRCompilerSetFunctionConstantResourceSpace\0",
        );
        mac.fake("sw_vers", "echo 15.4");
        mac.sysctl("Apple M4", 24);
        mac.free(100);
        mac.fake("xcode-select", r#"[[ $1 == -p ]] && echo "$FAKES/clt""#);
        mac.fake("clang", "echo clang 17");
        mac.fake(
            "rustup",
            r#"[[ $1 != run || $2 == 1.98.1 ]] || exit 1; echo ok"#,
        );
        mac.fake("cargo", r#"echo "{\"target_directory\":\"$PWD/target\"}""#);
        for name in ["open", "caffeinate", "curl"] {
            mac.fake(name, &format!(r#"echo "$@" >> "$FAKES/{name}.log""#));
        }
        mac.game("Disk/Spiele/Mein Spiel é");
        mac
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }
    fn support(&self) -> PathBuf {
        self.path("home/Library/Application Support/BareMetalVI Launcher")
    }
    fn write(&self, name: &str, text: &str) {
        let path = self.path(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
    fn fake(&self, name: &str, body: &str) {
        let name = format!("bin/{name}");
        self.write(&name, &format!("#!/bin/bash\n{body}\n"));
        fs::set_permissions(self.path(&name), fs::Permissions::from_mode(0o755)).unwrap();
    }
    fn unfake(&self, name: &str) {
        fs::remove_file(self.path("bin").join(name)).unwrap();
    }
    fn sysctl(&self, chip: &str, gb: u64) {
        let bytes = gb << 30;
        self.fake(
            "sysctl",
            &format!(
                "case \"$*\" in *brand_string) echo '{chip}' ;; *hw.memsize) echo {bytes} ;; esac"
            ),
        );
    }
    fn free(&self, gb: u64) {
        self.fake(
            "df",
            &format!("echo Filesystem; echo /dev/disk1 1 1 {} 1% /", gb << 20),
        );
    }
    fn game(&self, folder: &str) -> PathBuf {
        self.write(&format!("{folder}/Game_x_Master.exe"), "not a game");
        self.write(&format!("{folder}/helper.dll"), "not a library");
        self.path(folder)
    }
    fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_baremetal-setup"));
        command
            .env_clear()
            .env("HOME", self.path("home"))
            .env(
                "PATH",
                format!(
                    "{}:/usr/bin:/bin:/usr/sbin:/sbin",
                    self.path("bin").display()
                ),
            )
            .env("HOMEBREW_PREFIX", self.path("no brew"))
            .env("BAREMETAL_MSC_DYLIB", self.path("converter.dylib"))
            .env("FAKES", &self.root)
            // The project's address leads to a repository made here.
            .env("GIT_CONFIG_COUNT", "1")
            .env(
                "GIT_CONFIG_KEY_0",
                format!("url.{}.insteadOf", self.path("origin").display()),
            )
            .env(
                "GIT_CONFIG_VALUE_0",
                "https://github.com/BareMetalVI/BareMetalVI.git",
            )
            .args(arguments);
        command
    }
    fn check(&self, game: Option<&Path>) -> String {
        let mut command = self.command(&["check", "--json"]);
        if let Some(game) = game {
            command.arg("--game").arg(game);
        }
        text(&command.output().unwrap())
    }
    /// The item `id` of a check, as its piece of the JSON.
    fn item(&self, game: Option<&Path>, id: &str) -> String {
        let report = self.check(game);
        assert_eq!(report.lines().count(), 1, "{report}");
        let start = report
            .find(&format!(r#"{{"id":"{id}""#))
            .unwrap_or_else(|| panic!("no {id} in {report}"));
        report[start..].split_once('}').unwrap().0.to_owned()
    }
    fn expect(&self, id: &str, state: &str, action: &str) -> String {
        let item = self.item(Some(&self.path("Disk/Spiele/Mein Spiel é")), id);
        assert!(
            item.contains(&format!(r#""state":"{state}""#))
                && item.contains(&format!(r#""action":"{action}""#)),
            "{item}"
        );
        item
    }
    fn action(&self, action: &str) -> Command {
        let mut command = self.command(&["run", action, "--json", "--game"]);
        command.arg(self.path("Disk/Spiele/Mein Spiel é"));
        command
    }
    fn run(&self, action: &str) -> (bool, String) {
        let output = self.action(action).output().unwrap();
        (output.status.success(), text(&output))
    }
    fn fails(&self, action: &str, words: &str, next: &str) {
        let (ok, lines) = self.run(action);
        let last = lines.lines().last().unwrap_or_default();
        assert!(
            !ok && last.contains(r#""state":"failed""#) && last.contains(words),
            "{lines}"
        );
        assert!(last.contains(&format!(r#""action":"{next}""#)), "{last}");
    }
    fn succeeds(&self, action: &str) -> String {
        let (ok, lines) = self.run(action);
        assert!(
            ok && lines
                .lines()
                .last()
                .unwrap()
                .contains(r#""percent":100,"left_s":0,"state":"done""#),
            "{lines}"
        );
        let percents: Vec<u32> = lines
            .lines()
            .filter_map(|line| {
                line.split_once(r#""percent":"#)?
                    .1
                    .split(',')
                    .next()?
                    .parse()
                    .ok()
            })
            .collect();
        assert!(percents.is_sorted(), "{percents:?}");
        lines
    }

    fn git(&self, arguments: &[&str]) {
        let output = Command::new("/usr/bin/git")
            .arg("-C")
            .arg(self.path("origin"))
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.com",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(arguments)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", text(&output));
    }
    /// The project as the launcher downloads it: the real start script, with stand-ins for the long work.
    fn origin(&self) {
        let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/macos");
        for name in ["run-native.sh", "native-binary.sh"] {
            self.write(
                &format!("origin/tools/macos/{name}"),
                &fs::read_to_string(scripts.join(name)).unwrap(),
            );
        }
        self.write("origin/tools/macos/lift-all.sh", LIFT_ALL);
        self.write("origin/tools/macos/native-setup.sh", NATIVE_SETUP);
        self.write("origin/.gitignore", "target\n");
        self.git(&["init", "-q", "-b", "main"]);
        self.git(&["add", "."]);
        self.git(&["commit", "-qm", "first"]);
    }
    fn installed() -> Self {
        let mac = Self::new();
        mac.origin();
        mac.succeeds("install_version");
        mac
    }
    fn until(&self, name: &str) -> String {
        let started = Instant::now();
        loop {
            match fs::read_to_string(self.path(name)) {
                Ok(text) if text.ends_with('\n') => return text.trim().to_owned(),
                _ => assert!(
                    started.elapsed() < Duration::from_secs(60),
                    "{name} never came"
                ),
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned() + &String::from_utf8_lossy(&output.stderr)
}

fn terminate(child: Child) -> String {
    assert!(
        Command::new("/bin/kill")
            .arg(child.id().to_string())
            .status()
            .unwrap()
            .success()
    );
    text(&child.wait_with_output().unwrap())
}

fn alive(pid: &str) -> bool {
    Command::new("/bin/kill")
        .args(["-0", pid])
        .stderr(Stdio::null())
        .status()
        .unwrap()
        .success()
}

#[test]
fn a_mac_with_everything_but_the_game_program() {
    let mac = Fixture::new();
    for id in [
        "macos",
        "chip",
        "memory",
        "disk",
        "game",
        "tools",
        "rust",
        "converter",
        "saves",
    ] {
        mac.expect(id, "ok", "none");
    }
    mac.expect("version", "fix", "install_version");
    mac.expect("prepare", "fix", "prepare");
    // A look changes nothing: not even the launcher's folder appears.
    assert!(!mac.path("home/Library").exists());
    // Valid JSON, by the system's own reader.
    mac.write("report.json", &mac.check(None));
    let read = Command::new("/usr/bin/plutil")
        .args(["-convert", "xml1", "-o", "/dev/null"])
        .arg(mac.path("report.json"))
        .status();
    assert!(read.unwrap().success());
}

#[test]
fn the_mac_itself() {
    let mac = Fixture::new();
    mac.fake("sw_vers", "echo 14.7.1");
    assert!(
        mac.expect("macos", "fix", "open_settings")
            .contains("14.7.1")
    );
    mac.sysctl("Intel(R) Core(TM) i7", 8);
    mac.expect("chip", "stop", "none");
    assert!(mac.expect("memory", "stop", "none").contains("8 GB"));
    mac.sysctl("Apple M3", 16);
    assert!(
        mac.expect("memory", "ok", "none")
            .contains("Close other programs")
    );
    mac.free(12);
    assert!(
        mac.expect("disk", "fix", "free_space")
            .contains("at least 7 GB")
    );
    let saves = mac.path("home/.cache/baremetal/data");
    fs::create_dir_all(&saves).unwrap();
    mac.expect("saves", "ok", "none");
    fs::set_permissions(&saves, fs::Permissions::from_mode(0o500)).unwrap();
    assert!(
        mac.expect("saves", "fix", "none")
            .contains(".cache/baremetal/data")
    );
}

#[test]
fn the_tools() {
    let mac = Fixture::new();
    mac.fake(
        "clang",
        "echo 'You have not agreed to the Xcode license agreements' >&2; exit 69",
    );
    assert!(
        mac.expect("tools", "fix", "install_tools")
            .contains("Xcode")
    );
    fs::remove_file(mac.path("clt/usr/bin/clang")).unwrap();
    mac.expect("tools", "fix", "install_tools");
    mac.fake("xcode-select", "exit 2");
    mac.expect("tools", "fix", "install_tools");
    mac.unfake("rustup");
    mac.expect("rust", "fix", "install_tools");
    mac.fake("rustup", "exit 1");
    mac.expect("rust", "fix", "install_tools");
    mac.write("converter.dylib", "an older one");
    assert!(
        mac.expect("converter", "fix", "get_converter")
            .contains("too old")
    );
    fs::remove_file(mac.path("converter.dylib")).unwrap();
    mac.expect("converter", "fix", "get_converter");
}

#[test]
fn the_game_folder() {
    let mac = Fixture::new();
    let right = mac.path("Disk/Spiele/Mein Spiel é");
    let value = format!(r#""value":"{}""#, right.display());
    fs::create_dir_all(right.join("bin/x64")).unwrap();
    // The folder, its program, one and two levels too low, one and two too high.
    for chosen in ["", "Game_x_Master.exe", "bin", "bin/x64", "..", "../.."] {
        let chosen = right.join(chosen).canonicalize().unwrap();
        let item = mac.item(Some(&chosen), "game");
        assert!(
            item.contains(r#""state":"ok""#) && item.contains(&value),
            "{chosen:?}: {item}"
        );
    }
    let refused = |path: &Path, words: &str| {
        let item = mac.item(Some(path), "game");
        assert!(
            item.contains(r#""state":"fix""#)
                && item.contains(r#""action":"choose_game""#)
                && item.contains(words),
            "{item}"
        );
    };
    assert!(mac.item(None, "game").contains(r#""action":"choose_game""#));
    fs::create_dir_all(mac.path("other/deep/er/still")).unwrap();
    refused(&mac.path("home"), "not found");
    refused(&mac.path("gone"), "not where it was");
    refused(
        Path::new("/Volumes/No Such Disk é/game"),
        "“No Such Disk é” with your game is not connected",
    );
    mac.game("Disk/Spiele/Kopie");
    refused(&mac.path("Disk/Spiele"), "more than one copy");
    fs::remove_file(mac.path("Disk/Spiele/Kopie/helper.dll")).unwrap();
    refused(&mac.path("Disk/Spiele/Kopie"), "missing");
    mac.write("Disk/Spiele/Kopie/Game_x_Master.exe", "");
    refused(&mac.path("Disk/Spiele/Kopie"), "only their names");
    // The folder that the last start remembered.
    mac.write(
        "home/Library/Application Support/BareMetalVI/GamePath",
        right.to_str().unwrap(),
    );
    assert!(mac.item(None, "game").contains(&value));
    // The folder can be listed, its program is refused.
    let program = right.join("Game_x_Master.exe");
    fs::set_permissions(&program, fs::Permissions::from_mode(0o000)).unwrap();
    let item = mac.item(Some(&right), "game");
    fs::set_permissions(&program, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(item.contains(r#""action":"open_settings""#), "{item}");
    fs::set_permissions(&right, fs::Permissions::from_mode(0o000)).unwrap();
    let item = mac.item(Some(&right), "game");
    fs::set_permissions(&right, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(item.contains(r#""action":"open_settings""#), "{item}");
}

#[test]
fn windows_that_the_person_uses() {
    let mac = Fixture::new();
    mac.succeeds("free_space");
    mac.succeeds("open_settings");
    mac.fake("sw_vers", "echo 14.7");
    mac.succeeds("open_settings");
    let opened = fs::read_to_string(mac.path("open.log")).unwrap();
    let pages = [
        "settings.Storage",
        "Privacy_FilesAndFolders",
        "Software-Update",
    ];
    assert!(
        opened
            .lines()
            .zip(pages)
            .all(|(line, page)| line.contains(page))
            && opened.lines().count() == 3,
        "{opened}"
    );
    assert!(
        !mac.command(&["run", "choose_game", "--json"])
            .output()
            .unwrap()
            .status
            .success()
    );
}

#[test]
fn the_converter_is_recognised_when_it_comes() {
    let mac = Fixture::new();
    let bytes = fs::read(mac.path("converter.dylib")).unwrap();
    fs::remove_file(mac.path("converter.dylib")).unwrap();
    let child = mac
        .action("get_converter")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    assert_eq!(
        mac.until("open.log"),
        "https://developer.apple.com/metal/shader-converter/"
    );
    fs::write(mac.path("converter.dylib"), &bytes).unwrap();
    let lines = text(&child.wait_with_output().unwrap());
    assert!(
        lines.contains(r#""percent":null"#)
            && lines.lines().last().unwrap().contains(r#""state":"done""#),
        "{lines}"
    );
    // Stopped while it waits.
    fs::remove_file(mac.path("converter.dylib")).unwrap();
    fs::remove_file(mac.path("open.log")).unwrap();
    let child = mac
        .action("get_converter")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    mac.until("open.log");
    let lines = terminate(child);
    assert!(lines.lines().last().unwrap().contains("Stopped"), "{lines}");
}

#[test]
fn the_tools_are_installed() {
    let mac = Fixture::new();
    // Apple's window comes and the person clicks; Rust arrives as a download with its sum.
    mac.fake(
        "xcode-select",
        r#"if [[ $1 == -p ]]; then [[ -e "$FAKES/clicked" ]] && echo "$FAKES/clt"; else touch "$FAKES/clicked"; echo 'note: install requested' >&2; fi"#,
    );
    mac.unfake("rustup");
    mac.fake(
        "curl",
        r#"
while [[ $1 != -o ]]; do shift; done
if [[ $3 == *.sha256 ]]; then
  if [[ -e "$FAKES/damaged" ]]; then echo 00 x > "$2"; else shasum -a 256 "${2%.sha256}.part" > "$2"; fi
else
  cat > "$2" <<'INIT'
#!/bin/bash
echo "$@" > "$FAKES/rustup-init.log"
mkdir -p "$HOME/.cargo/bin"
printf '%s\n' '#!/bin/bash' 'echo "$@" >> "$FAKES/rustup.log"' > "$HOME/.cargo/bin/rustup"
chmod +x "$HOME/.cargo/bin/rustup"
INIT
fi"#,
    );
    mac.write("damaged", "");
    mac.fails("install_tools", "damaged", "none");
    assert!(
        !mac.path("rustup-init.log").exists(),
        "a damaged download was started"
    );
    fs::remove_file(mac.path("damaged")).unwrap();
    mac.succeeds("install_tools");
    assert!(mac.until("rustup-init.log").contains("-y --no-modify-path"));
    assert!(
        mac.until("rustup.log")
            .contains("toolchain install 1.98.1 --profile minimal")
    );
    mac.expect("tools", "ok", "none");
    mac.expect("rust", "ok", "none");

    // Installed, but macOS looks elsewhere: only the person can mend that.
    mac.fake("xcode-select", "[[ $1 == -p ]] && exit 2; echo 'xcode-select: error: command line tools are already installed' >&2; exit 1");
    mac.fails(
        "install_tools",
        "sudo xcode-select --reset",
        "install_tools",
    );
    // No connection.
    let mac = Fixture::new();
    mac.unfake("rustup");
    mac.fake(
        "curl",
        "echo 'curl: (6) Could not resolve host: static.rust-lang.org' >&2; exit 6",
    );
    mac.fails("install_tools", "internet connection", "none");
}

#[test]
fn a_version_is_installed_updated_and_mended() {
    let mac = Fixture::new();
    mac.free(3);
    mac.fails("install_version", "Delete or move", "free_space");
    mac.free(100);
    mac.fails("install_version", "This step did not finish", "none");
    mac.origin();
    mac.write("fail", "error: No space left on device\n");
    mac.fails("install_version", "disk is full", "free_space");
    assert!(
        mac.expect("version", "fix", "install_version")
            .contains("half installed")
    );
    fs::remove_file(mac.path("fail")).unwrap();
    // A checkout that was cut off: files are missing and git keeps a lock.
    let worktree = mac.support().join("worktrees/branch-main");
    fs::remove_file(worktree.join("tools/macos/run-native.sh")).unwrap();
    fs::write(
        mac.support()
            .join("repository/.git/worktrees/branch-main/index.lock"),
        "",
    )
    .unwrap();
    let lines = mac.succeeds("install_version");
    assert!(lines.contains(r#""percent":55"#), "{lines}");
    mac.expect("version", "ok", "none");
    // The raw text stays in the log.
    assert!(
        fs::read_to_string(mac.support().join("logs/setup-install_version.log"))
            .unwrap()
            .contains("50/100: b")
    );

    mac.write("origin/new file", "x");
    mac.git(&["add", "."]);
    mac.git(&["commit", "-qm", "second"]);
    mac.succeeds("install_version");
    assert!(worktree.join("new file").exists());
    // Somebody's own changes are never overwritten, and the version stays usable.
    fs::write(worktree.join("new file"), "mine").unwrap();
    mac.fails("install_version", "changed files", "none");
    assert_eq!(
        fs::read_to_string(worktree.join("new file")).unwrap(),
        "mine"
    );
    mac.expect("version", "ok", "none");
}

#[test]
fn a_stopped_download_starts_again() {
    let mac = Fixture::new();
    mac.origin();
    // What a killed launcher leaves.
    fs::create_dir_all(mac.support().join("repository.part/.git")).unwrap();
    mac.expect("version", "fix", "install_version");
    mac.write("slow", "");
    let child = mac
        .action("install_version")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = mac.until("pid");
    mac.fails("install_version", "still busy", "none");
    assert!(terminate(child).lines().last().unwrap().contains("Stopped"));
    assert!(!alive(&pid), "the script went on");
    mac.expect("version", "fix", "install_version");
    fs::remove_file(mac.path("slow")).unwrap();
    mac.succeeds("install_version");
}

#[test]
fn the_game_is_prepared() {
    let mac = Fixture::installed();
    assert!(
        mac.expect("prepare", "fix", "prepare")
            .contains(r#""value":"whole""#)
    );
    mac.write("fail", "COMPILE FAILED a.c\n");
    mac.fails("prepare", "could not be prepared", "none");
    mac.expect("prepare", "fix", "prepare");
    fs::remove_file(mac.path("fail")).unwrap();

    // Stopped halfway: the compilers end too, and it is not taken for finished.
    mac.write("slow", "");
    let child = mac
        .action("prepare")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = mac.until("pid");
    assert!(terminate(child).lines().last().unwrap().contains("Stopped"));
    assert!(!alive(&pid), "the script went on");
    mac.expect("prepare", "fix", "prepare");
    fs::remove_file(mac.path("slow")).unwrap();

    let lines = mac.succeeds("prepare");
    assert!(
        lines.contains("0 of 2 parts done.") && lines.contains("2 of 2 parts done"),
        "{lines}"
    );
    assert!(
        lines.contains(r#""left_s":3600"#) && lines.contains(r#""left_s":2400"#),
        "{lines}"
    );
    assert!(mac.expect("prepare", "ok", "none").contains("ready"));
    assert!(
        !mac.path("home/Library/Application Support/BareMetalVI/GamePath")
            .exists(),
        "it changed the saved settings"
    );

    // Another picture size has a preparation of its own, and ray tracing brings its size with it.
    let state = |name: &str, value: &str| {
        let output = mac
            .command(&["check", "--json", "--game"])
            .arg(mac.path("Disk/Spiele/Mein Spiel é"))
            .env(name, value)
            .output();
        text(&output.unwrap())
            .split_once(r#""id":"prepare""#)
            .unwrap()
            .1
            .to_owned()
    };
    assert!(state("BAREMETAL_OUTPUT", "3840x2160").contains(r#""value":"size""#));
    assert!(state("BAREMETAL_HARDWARE_RAYS_WANTED", "1").contains(r#""value":"size""#));
    let output = mac
        .action("prepare")
        .env("BAREMETAL_HARDWARE_RAYS_WANTED", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success() && text(&output).contains(r#""left_s":60"#),
        "{}",
        text(&output)
    );
    assert_eq!(
        fs::read_to_string(mac.path("lifts"))
            .unwrap()
            .lines()
            .last(),
        Some("1920x1080")
    );
    assert!(state("BAREMETAL_HARDWARE_RAYS_WANTED", "1").contains(r#""value":"ready""#));
}

#[test]
fn the_script_guards_the_game_folder_if_it_can() {
    let mac = Fixture::installed();
    let script = mac
        .support()
        .join("worktrees/branch-main/tools/macos/run-native.sh");
    let game = mac.path("Disk/Spiele/Mein Spiel é");
    let old = r#"# default_lift_dir
case "$*" in
  *--lift-state*) if [[ -e "$FAKES/protected" ]]; then echo ready; else echo whole; fi ;;
  *--lift-only*) /usr/bin/printenv | /usr/bin/grep '^BAREMETAL_PROTECT_GAME_[D]IR=' > "$FAKES/protected"; exit 0 ;;
esac
"#;
    let new = format!("# BAREMETAL_PROTECT_GAME_DIR\n{old}");
    let guarded = format!("BAREMETAL_PROTECT_GAME_DIR={}\n", game.display());
    for (text, wanted, expected) in [
        (new.as_str(), "1", guarded.as_str()),
        (new.as_str(), "0", ""),
        (old, "1", ""),
    ] {
        fs::write(&script, text).unwrap();
        let output = mac
            .action("prepare")
            .env("BAREMETAL_PROTECT_GAME_DIR_WANTED", wanted)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", self::text(&output));
        assert_eq!(fs::read_to_string(mac.path("protected")).unwrap(), expected);
        fs::remove_file(mac.path("protected")).unwrap();
    }
}

#[test]
fn an_older_version_prepares_at_its_first_start() {
    let mac = Fixture::installed();
    let script = mac
        .support()
        .join("worktrees/branch-main/tools/macos/run-native.sh");
    fs::write(script, "default_lift_dir\n").unwrap();
    assert!(mac.expect("prepare", "ok", "none").contains("at_start"));
}

#[test]
fn the_work_ends_when_the_launcher_is_gone() {
    let mac = Fixture::installed();
    mac.write("slow", "");
    // A launcher that starts the step and is then killed: the shell stands for it.
    let mut shell = Command::new("/bin/bash");
    let step = mac.action("prepare");
    shell
        .args(["-c", r#""$@" & wait"#, "launcher"])
        .arg(step.get_program())
        .args(step.get_args())
        .env_clear();
    shell
        .envs(
            step.get_envs()
                .filter_map(|(name, value)| Some((name, value?))),
        )
        .stdout(Stdio::null());
    let mut launcher = shell.spawn().unwrap();
    let pid = mac.until("pid");
    launcher.kill().unwrap();
    launcher.wait().unwrap();
    let started = Instant::now();
    while alive(&pid) {
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "the script went on"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

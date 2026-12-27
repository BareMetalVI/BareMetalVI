//! What this Mac has and what it lacks. Looks only: no network, no window, nothing is written.

use std::ffi::OsStr;
use std::io::{ErrorKind, Read};
use std::os::macos::fs::MetadataExt;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::ValueEnum;

use crate::quoted;

/// The step that mends an item. The names are the contract with the launcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum Action {
    #[value(skip)]
    None,
    #[value(skip)]
    ChooseGame,
    OpenSettings,
    FreeSpace,
    InstallTools,
    GetConverter,
    InstallVersion,
    Prepare,
}

impl Action {
    pub fn name(self) -> &'static str {
        match self {
            Action::None => "none",
            Action::ChooseGame => "choose_game",
            Action::OpenSettings => "open_settings",
            Action::FreeSpace => "free_space",
            Action::InstallTools => "install_tools",
            Action::GetConverter => "get_converter",
            Action::InstallVersion => "install_version",
            Action::Prepare => "prepare",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ok,
    Fix,
    Stop,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub id: &'static str,
    pub state: State,
    pub title: &'static str,
    pub detail: String,
    pub action: Action,
    pub value: String,
}

impl Item {
    fn ok(
        id: &'static str,
        title: &'static str,
        detail: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        Item {
            id,
            state: State::Ok,
            title,
            detail: detail.into(),
            action: Action::None,
            value: value.into(),
        }
    }
    fn fix(mut self, action: Action, detail: impl Into<String>) -> Self {
        (self.state, self.action, self.detail) = (State::Fix, action, detail.into());
        self
    }
    fn stop(mut self, detail: impl Into<String>) -> Self {
        (self.state, self.detail) = (State::Stop, detail.into());
        self
    }
    fn json(&self) -> String {
        let state = match self.state {
            State::Ok => "ok",
            State::Fix => "fix",
            State::Stop => "stop",
        };
        format!(
            r#"{{"id":"{}","state":"{state}","title":{},"detail":{},"action":"{}","value":{}}}"#,
            self.id,
            quoted(self.title),
            quoted(&self.detail),
            self.action.name(),
            quoted(&self.value)
        )
    }
}

/// How a missing translation of the title can be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lift {
    Ready,
    /// Only what another picture size changes: about a minute.
    Size,
    Whole,
    /// A version whose script cannot say; it prepares the title at the first start.
    AtStart,
}

/// The Rust version the project pins.
pub fn channel() -> &'static str {
    include_str!("../../../rust-toolchain.toml")
        .split('"')
        .nth(1)
        .unwrap_or("stable")
}

const GB: u64 = 1 << 30;

pub struct Mac {
    pub home: PathBuf,
    /// Searched for every program. A Mac app starts with a short PATH, and rustup's installer changes no running one.
    pub path: String,
    game: Option<PathBuf>,
}

impl Mac {
    pub fn new(game: Option<PathBuf>) -> Self {
        let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("/"), PathBuf::from);
        let brew = std::env::var("HOMEBREW_PREFIX").unwrap_or_else(|_| "/opt/homebrew".into());
        let mut path = std::env::var("PATH").unwrap_or_default();
        let cargo = home.join(".cargo/bin").display().to_string();
        for folder in [
            cargo.as_str(),
            &format!("{brew}/opt/rustup/bin"),
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ] {
            if !path.split(':').any(|part| part == folder) {
                path = format!("{path}:{folder}");
            }
        }
        // run-native.sh remembers the last path: a folder or the program in it.
        let game = game.or_else(|| {
            let saved = std::fs::read_to_string(
                home.join("Library/Application Support/BareMetalVI/GamePath"),
            )
            .ok()?;
            Some(PathBuf::from(saved.trim())).filter(|path| path.is_absolute())
        });
        Mac { home, path, game }
    }

    pub fn command(&self, program: impl AsRef<OsStr>) -> Command {
        let mut command = Command::new(program);
        // No automatic download by a command that only looks.
        command
            .env("PATH", &self.path)
            .env("RUSTUP_AUTO_INSTALL", "0")
            .stdin(Stdio::null());
        command
    }

    /// The trimmed output of a command that ended well.
    pub fn ask(&self, program: &str, arguments: &[&str]) -> Option<String> {
        let output = self
            .command(program)
            .args(arguments)
            .stderr(Stdio::null())
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    }

    /// The launcher's own folder: the same places as BuildStore and Shell in the Swift code.
    pub fn support(&self) -> PathBuf {
        self.home
            .join("Library/Application Support/BareMetalVI Launcher")
    }
    pub fn worktree(&self) -> PathBuf {
        self.support().join("worktrees/branch-main")
    }
    /// There while branch-main is fetched and built: a stopped step is never taken for a finished one.
    pub fn unfinished(&self) -> PathBuf {
        self.support().join("worktrees/branch-main.unfinished")
    }

    /// The version that is installed whole.
    pub fn version(&self) -> Option<PathBuf> {
        let beta = self.support().join("worktrees/branch-beta");
        let whole = |folder: &PathBuf| {
            folder.join("target/release/baremetal").is_file()
                && script(folder).is_some_and(|text| text.contains("default_lift_dir"))
        };
        Some(self.worktree())
            .filter(|main| !self.unfinished().exists() && whole(main))
            .or(Some(beta).filter(whole))
    }

    pub fn report(&self) -> String {
        let items: Vec<String> = self.items().iter().map(Item::json).collect();
        format!(r#"{{"version":1,"items":[{}]}}"#, items.join(","))
    }

    /// In the order in which a person meets them: the first that is not ok is the next step.
    pub fn items(&self) -> Vec<Item> {
        let game = self.game();
        let rust = self.rust();
        let version = self.version();
        let folder = (game.state == State::Ok).then(|| PathBuf::from(&game.value));
        let lift = version
            .as_ref()
            .zip(folder.as_ref())
            .map(|(version, game)| self.lift(version, game));
        // [M] 3 GB for a version with its download, 4 for a prepared title, 1 for Rust; 11 for the graphics
        // that the first start prepares (README), and some room.
        let need = if matches!(lift, Some(Lift::Ready)) {
            5
        } else {
            12 + 4 + if version.is_none() { 3 } else { 0 } + u64::from(rust.state != State::Ok)
        };
        vec![
            self.macos(),
            self.chip(),
            self.memory(),
            self.disk(need),
            game,
            self.tools(),
            rust,
            self.converter(),
            self.version_item(version.as_deref()),
            prepare_item(lift),
            self.saves(),
        ]
    }

    fn macos(&self) -> Item {
        let version = self
            .ask("sw_vers", &["-productVersion"])
            .unwrap_or_default();
        let item = Item::ok(
            "macos",
            "macOS",
            format!("macOS {version} is new enough."),
            version.clone(),
        );
        match version.split('.').next().and_then(|major| major.parse::<u32>().ok()) {
            Some(major) if major < 15 => item.fix(
                Action::OpenSettings,
                format!("This Mac has macOS {version}. The game needs macOS 15 or newer: install the update in System Settings, then open the launcher again."),
            ),
            _ => item,
        }
    }

    fn chip(&self) -> Item {
        let chip = self
            .ask("sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_default();
        let item = Item::ok(
            "chip",
            "Chip",
            format!("{chip} can run the game."),
            chip.clone(),
        );
        if chip.is_empty() || chip.starts_with("Apple") {
            return item;
        }
        item.stop("This Mac has an Intel processor. The game needs a Mac with an Apple chip (M1 or newer).")
    }

    fn memory(&self) -> Item {
        let bytes = self
            .ask("sysctl", &["-n", "hw.memsize"])
            .and_then(|text| text.parse::<u64>().ok())
            .unwrap_or(0);
        let gb = bytes / GB;
        let item = Item::ok(
            "memory",
            "Memory",
            format!("{gb} GB of memory is enough."),
            gb.to_string(),
        );
        match gb {
            0 => item,
            1..16 => item.stop(format!("This Mac has {gb} GB of memory. The game needs at least 16 GB, and memory cannot be added to a Mac with an Apple chip.")),
            16..24 => Item {
                detail: format!("{gb} GB of memory is just enough. Close other programs before you play."),
                ..item
            },
            _ => item,
        }
    }

    pub fn free_gb(&self) -> Option<u64> {
        let table = self.ask("df", &["-Pk", self.home.to_str()?])?;
        Some(
            table
                .lines()
                .nth(1)?
                .split_whitespace()
                .nth(3)?
                .parse::<u64>()
                .ok()?
                >> 20,
        )
    }

    fn disk(&self, need: u64) -> Item {
        let Some(free) = self.free_gb() else {
            return Item::ok(
                "disk",
                "Free space",
                "The free space could not be read.",
                "",
            );
        };
        let item = Item::ok(
            "disk",
            "Free space",
            format!("{free} GB are free. That is enough."),
            free.to_string(),
        );
        if free >= need {
            return item;
        }
        item.fix(
            Action::FreeSpace,
            format!("{free} GB are free, and the next steps need {need} GB. Delete or move at least {} GB that you do not need.", need - free),
        )
    }

    fn game(&self) -> Item {
        let title = "Your game";
        let Some(chosen) = &self.game else {
            return Item::ok("game", title, "", "").fix(
                Action::ChooseGame,
                "Choose the folder that holds your copy of the game.",
            );
        };
        let item = Item::ok(
            "game",
            title,
            "Your copy of the game was found.",
            chosen.to_string_lossy(),
        );
        let missing = || match disk_name(chosen) {
            Some(disk) => format!(
                "The disk “{disk}” with your game is not connected. Connect it, or choose the folder again."
            ),
            None => "The game folder is not where it was. Choose it again.".to_owned(),
        };
        // The program itself was chosen, not its folder.
        let folder = if chosen.is_file() {
            chosen.parent().unwrap_or(chosen)
        } else {
            chosen
        };
        let found = match find_game(folder, &self.home) {
            Ok(found) => found,
            Err(error) if error.kind() == ErrorKind::PermissionDenied => {
                return item.fix(
                    Action::OpenSettings,
                    "macOS does not let the launcher look into the game folder. In System Settings, under Files & Folders, turn on the launcher's switch for that folder.",
                );
            }
            Err(_) => return item.fix(Action::ChooseGame, missing()),
        };
        let program = match found.as_slice() {
            [] => return item.fix(Action::ChooseGame, "The game was not found in this folder. Choose the folder that holds the game's program (its name ends in .exe)."),
            [one] => one,
            _ => return item.fix(Action::ChooseGame, "This folder holds more than one copy of the game. Choose the folder of the one you want to play."),
        };
        let folder = program.parent().unwrap_or(folder);
        let item = Item {
            value: folder.to_string_lossy().into_owned(),
            ..item
        };
        // SF_DATALESS: iCloud keeps the file and the Mac has only its name.
        let whole = program
            .metadata()
            .is_ok_and(|file| file.len() > 0 && file.st_flags() & 0x4000_0000 == 0);
        if !whole {
            return item.fix(
                Action::ChooseGame,
                "The game's files are not on this Mac, only their names. If the folder is in iCloud, right-click it in Finder, choose Download Now and wait until it is done. Then choose it again.",
            );
        }
        // A folder can be listed and its files still be refused.
        if let Err(error) =
            std::fs::File::open(program).and_then(|mut file| file.read(&mut [0; 4096]))
        {
            return if error.kind() == ErrorKind::PermissionDenied {
                item.fix(Action::OpenSettings, "macOS does not let the launcher read the game's files. In System Settings, Privacy & Security, Files & Folders, turn on every switch of the launcher, also Removable Volumes. If they are on, turn them off and on again.")
            } else {
                item.fix(Action::ChooseGame, "The game's program could not be read from its drive. Connect the drive again, or copy the game to your Mac and choose that folder.")
            };
        }
        let libraries = names(folder)
            .unwrap_or_default()
            .iter()
            .any(|name| extension(name) == "dll");
        if !libraries {
            return item.fix(
                Action::ChooseGame,
                "Only the game's program is in this folder; the files that belong beside it are missing. Copy the whole game again, or choose the folder that holds all of it.",
            );
        }
        item
    }

    fn tools(&self) -> Item {
        let item = Item::ok(
            "tools",
            "Apple's tools",
            "Apple's free tools are installed.",
            "",
        );
        let mend = "Apple's free command line tools are missing. The launcher asks macOS to install them: click Install in the window that opens. No Apple Account is needed.";
        let Some(folder) = self.ask("xcode-select", &["-p"]).map(PathBuf::from) else {
            return item.fix(Action::InstallTools, mend);
        };
        // Never through /usr/bin first: without the tools those names open Apple's window by themselves.
        let xcode = folder.join("Toolchains/XcodeDefault.xctoolchain/usr/bin/clang");
        if !folder.join("usr/bin/clang").is_file() && !xcode.is_file() {
            return item.fix(Action::InstallTools, mend);
        }
        let unread = |text: &[u8]| memchr::memmem::find(text, b"license").is_some();
        match self.command("clang").arg("--version").output() {
            Ok(output) if output.status.success() => Item { value: folder.to_string_lossy().into_owned(), ..item },
            Ok(output) if unread(&output.stderr) || unread(&output.stdout) => Item { value: "xcode".into(), ..item }.fix(
                Action::InstallTools,
                "Xcode was never opened on this Mac. The launcher opens it: read Apple's agreement there and decide whether you accept it.",
            ),
            _ => item.fix(Action::InstallTools, mend),
        }
    }

    fn rust(&self) -> Item {
        let item = Item::ok(
            "rust",
            "Rust",
            "The free tool Rust is installed.",
            channel(),
        );
        if self
            .ask("rustup", &["run", channel(), "rustc", "--version"])
            .is_some()
        {
            return item;
        }
        item.fix(Action::InstallTools, "The free tool Rust is missing. The launcher downloads it from rust-lang.org into your home folder (about 1 GB). No password is needed.")
    }

    pub fn converter(&self) -> Item {
        let file = std::env::var_os("BAREMETAL_MSC_DYLIB").map_or_else(
            || PathBuf::from("/usr/local/lib/libmetalirconverter.dylib"),
            PathBuf::from,
        );
        let item = Item::ok(
            "converter",
            "Apple's graphics converter",
            "Apple's graphics converter is installed.",
            file.to_string_lossy(),
        );
        let page = "The launcher opens Apple's page: download “Metal shader converter” for macOS there (Apple asks you to sign in), then open the file from your Downloads and follow it. The launcher goes on by itself.";
        match std::fs::read(&file) {
            // The symbol prereqs.sh looks for with nm, which a Mac without Apple's tools lacks.
            Ok(bytes) if memchr::memmem::find(&bytes, b"IRCompilerSetFunctionConstantResourceSpace").is_some() => item,
            Ok(_) => item.fix(Action::GetConverter, format!("Apple's graphics converter on this Mac is too old: version 3.0 or newer is needed. {page}")),
            Err(_) => item.fix(Action::GetConverter, format!("Apple's free graphics converter is missing. {page}")),
        }
    }

    fn version_item(&self, version: Option<&Path>) -> Item {
        let item = Item::ok(
            "version",
            "The game's Mac program",
            "The program that runs your game is installed.",
            "",
        );
        match version {
            Some(folder) => Item { value: folder.to_string_lossy().into_owned(), ..item },
            None if self.unfinished().exists() => {
                item.fix(Action::InstallVersion, "The program that runs your game is only half installed. The launcher goes on where it stopped.")
            }
            None => item.fix(Action::InstallVersion, "The program that runs your game is not installed yet. The launcher downloads and builds it, in about 10 minutes."),
        }
    }

    /// Asks the version's own script, which knows its folders and the settings that need one of their own.
    pub fn lift(&self, version: &Path, game: &Path) -> Lift {
        if !script(version).is_some_and(|text| text.contains("--lift-state")) {
            return Lift::AtStart;
        }
        let output = self.run_native(version, "--lift-state").arg(game).output();
        match output
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
            .as_deref()
        {
            Ok("ready") => Lift::Ready,
            Ok("size") => Lift::Size,
            _ => Lift::Whole,
        }
    }

    pub fn run_native(&self, version: &Path, option: &str) -> Command {
        let mut command = self.command("/bin/bash");
        command
            .current_dir(version)
            .arg("tools/macos/run-native.sh");
        // The launcher's word for "this start gets the option": its picture sizes have a preparation of their own.
        if std::env::var_os("BAREMETAL_HARDWARE_RAYS_WANTED").is_some_and(|value| value == "1") {
            command.arg("--hardware-rays");
        }
        command.arg(option);
        command
    }

    fn saves(&self) -> Item {
        let folder = std::env::var_os("BAREMETAL_DATA_DIR")
            .map_or_else(|| self.home.join(".cache/baremetal/data"), PathBuf::from);
        let item = Item::ok(
            "saves",
            "Your saved games",
            "Your saved games stay on this Mac. A new version does not touch them.",
            folder.to_string_lossy(),
        );
        if !folder.exists() || writable(&folder) {
            return item;
        }
        item.fix(
            Action::None,
            "The game may not write into the folder of your saved games. In Finder choose Go, Go to Folder and paste the path; then press Command-I and allow yourself Read & Write under Sharing & Permissions.",
        )
    }
}

fn prepare_item(lift: Option<Lift>) -> Item {
    let item = Item::ok(
        "prepare",
        "Preparing the game",
        "The game is prepared.",
        "ready",
    );
    match lift {
        Some(Lift::Ready) => item,
        Some(Lift::AtStart) => Item { detail: "The first start prepares the game. It takes about an hour, once.".into(), value: "at_start".into(), ..item },
        Some(Lift::Size) => Item { value: "size".into(), ..item }
            .fix(Action::Prepare, "This picture size is new. Preparing the game for it takes about a minute, once."),
        Some(Lift::Whole) | None => Item { value: "whole".into(), ..item }.fix(
            Action::Prepare,
            "The game is prepared for your Mac once. This takes about an hour. You can go on using the Mac, and you can stop: the next time it goes on where it was.",
        ),
    }
}

pub fn script(version: &Path) -> Option<String> {
    std::fs::read_to_string(version.join("tools/macos/run-native.sh")).ok()
}

fn extension(name: &str) -> String {
    name.rsplit_once('.')
        .map(|(_, end)| end.to_ascii_lowercase())
        .unwrap_or_default()
}

fn names(folder: &Path) -> std::io::Result<Vec<String>> {
    Ok(std::fs::read_dir(folder)?
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect())
}

/// The disk of a path on an external one that is not connected.
fn disk_name(path: &Path) -> Option<String> {
    let name = path.strip_prefix("/Volumes").ok()?.iter().next()?;
    (!Path::new("/Volumes").join(name).exists()).then(|| name.to_string_lossy().into_owned())
}

fn writable(folder: &Path) -> bool {
    let Ok(path) = std::ffi::CString::new(folder.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a C string that lives through the call.
    unsafe { libc::access(path.as_ptr(), libc::W_OK) == 0 }
}

/// The game's program in `folder`, else in the folders above (chosen one level too low), else up to two levels
/// below. Never looks through the home folder or a whole disk: macOS would ask about each private folder in it.
fn find_game(folder: &Path, home: &Path) -> std::io::Result<Vec<PathBuf>> {
    // The same pattern as run-native.sh.
    fn programs(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
        Ok(names(folder)?
            .into_iter()
            .filter(|name| {
                let name = name.to_ascii_lowercase();
                name.starts_with("game_") && name.ends_with("master.exe")
            })
            .map(|name| folder.join(name))
            .collect())
    }
    let mut found = programs(folder)?;
    let broad = |folder: &Path| {
        home.starts_with(folder)
            || folder
                .parent()
                .is_none_or(|parent| parent == Path::new("/Volumes"))
    };
    for above in folder
        .ancestors()
        .skip(1)
        .take(2)
        .take_while(|above| !broad(above))
    {
        if found.is_empty() {
            found = programs(above).unwrap_or_default();
        }
    }
    let mut level = if found.is_empty() && !home.starts_with(folder) {
        vec![folder.to_owned()]
    } else {
        vec![]
    };
    for _ in 0..2 {
        // shortcut: the first 500 folders of a level, more would be a whole disk and not a game.
        level = level
            .iter()
            .flat_map(|parent| std::fs::read_dir(parent).into_iter().flatten().flatten())
            .filter(|entry| {
                entry.file_type().is_ok_and(|kind| kind.is_dir())
                    && !entry.file_name().as_bytes().starts_with(b".")
            })
            .map(|entry| entry.path())
            .take(500)
            .collect();
        if found.is_empty() {
            found = level
                .iter()
                .flat_map(|folder| programs(folder).unwrap_or_default())
                .collect();
        }
    }
    // One folder counts once, whatever else lies in it: run-native.sh takes the first.
    found.dedup_by(|a, b| a.parent() == b.parent());
    Ok(found)
}

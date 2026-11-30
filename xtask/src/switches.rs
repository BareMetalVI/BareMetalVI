//! The switch registry's tools: `docs/switches.md` from the table in
//! `crates/baremetal-core/src/switches/list.rs`, and a check that code and docs agree with it.
//!
//! The check fails on code that reads a switch outside the registry (#513), so a new switch is
//! added to the table in the same pull request that reads it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use baremetal_core::switches::{self, Kind, Scope, Status, Switch, profile};

/// The generated page.
const DOC: &str = "docs/switches.md";
/// Longer notes, one file per switch (`<NAME>.md`, with or without the `BAREMETAL_` prefix).
const NOTES: &str = "docs/switches/";
/// The table itself; its own names are not reads.
const TABLE: &str = "crates/baremetal-core/src/switches/";

/// `BAREMETAL_*` names in code that are not switches, with the reason. (The registry's own tests
/// invent names too; the check does not read the registry's files.)
const NOT_SWITCHES: &[(&str, &str)] = &[
    (
        "BAREMETAL_GIT_COMMIT",
        "build.rs passes it to env! at compile time",
    ),
    (
        "BAREMETAL_SHADER_SOURCE_HASH",
        "build.rs passes it to env! at compile time",
    ),
    (
        "BAREMETAL_X",
        "a name the switch-parsing unit test passes, never read from the environment",
    ),
    (
        "BAREMETAL_Y",
        "a name the switch-parsing unit test passes, never read from the environment",
    ),
    (
        "BAREMETAL_TEST_ENV_ON_SWITCH",
        "a variable the env_on unit test sets and reads",
    ),
    (
        "BAREMETAL_DEBUG_ELSEWHERE",
        "a made-up name the translation-key unit test expects to be left out",
    ),
    (
        "BAREMETAL_UCRT_T",
        "a variable the C runtime environment test sets and reads",
    ),
    (
        "BAREMETAL_UCRT_MISSING",
        "a name the C runtime environment test expects to be unset",
    ),
    (
        "BAREMETAL_CASE_TEST",
        "a variable the C runtime environment test sets and reads",
    ),
    (
        "BAREMETAL_TEST_ENV_5E2B",
        "a variable the Win32 environment test sets and reads",
    ),
];

/// Retired switches that docs still name as history, with where they went. Code must not read
/// them (`--check` warns on any read of a name that is not a switch).
const RETIRED: &[(&str, &str)] = &[
    (
        "BAREMETAL_COPY_FULL",
        "kill switch retired: its new path is the only one (#513)",
    ),
    (
        "BAREMETAL_NO_LOCKSTEP",
        "kill switch retired: its new path is the only one (#513)",
    ),
    (
        "BAREMETAL_SYNC_PROBES_OFFLOCK",
        "kill switch retired: its new path is the only one (#513)",
    ),
    (
        "BAREMETAL_TABLE_CLEAN",
        "kill switch retired: its new path is the only one (#513)",
    ),
    (
        "BAREMETAL_PIPELINE_TIMEOUT_S",
        "retired with the per-run archive writer",
    ),
    (
        "BAREMETAL_PLACED_OVERLAP",
        "retired with the placed texture reclamation (b998bb65)",
    ),
    (
        "BAREMETAL_PLACED_IDLE",
        "retired with the placed texture reclamation (b998bb65)",
    ),
    (
        "BAREMETAL_PLACED_AT_ONCE",
        "a fork's experiment, never on dev",
    ),
    (
        "BAREMETAL_LOCKSTEP_WAVES",
        "the spinning barrier of #438, replaced",
    ),
    (
        "BAREMETAL_TYPED_VIEW_CACHE",
        "a fork's switch; dev's cache is main's, with no switch",
    ),
    (
        "BAREMETAL_TRACE_DISPATCH_INPUTS",
        "a local diagnostic, never on dev",
    ),
    ("BAREMETAL_DEBUG_PS_INPUTS", "not wired after the merge"),
    (
        "BAREMETAL_CAPTURE",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_CAPTURE_FRAMES",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_CAPTURE_WORLD",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_COPY_MODE",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_DUMP_WRITERS",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_FAULT_TRACKING",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_PAIRS",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_PIPELINE_LOG",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_PREBUILD_KEYS",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_TRACE_SHADERS",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_COPIES_IN_VIDEO_MEMORY",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_D3D12_DEBUG",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_D3D12_DRED",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_D3D12_GBV",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_D3D12_WARP",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_GPU_TIMING",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
    (
        "BAREMETAL_PRESENT_COMPOSITE",
        "read only by the Windows D3D12 host, removed (#516)",
    ),
];

/// `cargo xtask switches`: writes `docs/switches.md`.
pub fn write(root: &Path) -> Result<()> {
    let text = page(root)?;
    std::fs::write(root.join(DOC), &text).with_context(|| format!("writing {DOC}"))?;
    println!("wrote {DOC}: {} switches", switches::ALL.len());
    Ok(())
}

/// `cargo xtask switches --check`: prints each disagreement. Code that reads a switch outside the
/// registry, a registry entry nothing reads, a stale `docs/switches.md` and a profile that does
/// not load are errors; a `BAREMETAL_*` name in docs that is not a switch is a warning. Returns
/// the number of errors.
pub fn check(root: &Path, verbose: bool) -> Result<usize> {
    let mut errors = 0;
    let mut warnings = 0;
    let mut error = |text: String| {
        println!("error: {text}");
        errors += 1;
    };

    let expected = page(root)?;
    match std::fs::read_to_string(root.join(DOC)) {
        Ok(text) if text == expected => {}
        Ok(_) => error(format!("{DOC} is out of date: run `cargo xtask switches`")),
        Err(_) => error(format!("{DOC} is missing: run `cargo xtask switches`")),
    }

    let known: BTreeSet<&str> = switches::ALL.iter().map(|s| s.name).collect();
    let not_switches: BTreeSet<&str> = NOT_SWITCHES.iter().map(|(n, _)| *n).collect();
    let code = scan_code(root)?;

    // Names code reads that the table lacks.
    for (name, sites) in code.literals.iter().chain(&code.native) {
        if !known.contains(name.as_str()) && !not_switches.contains(name.as_str()) {
            error(format!(
                "{name} is read but not in the registry ({}): add it to \
                 crates/baremetal-core/src/switches/list.rs",
                sites.join(", ")
            ));
        }
    }
    // Rust code that names a switch as a string instead of reading it through the registry.
    let direct: Vec<&String> = code
        .literals
        .iter()
        .filter(|(name, _)| known.contains(name.as_str()))
        .flat_map(|(_, sites)| sites)
        .collect();
    for site in &direct {
        error(format!(
            "{site} names a switch as a string: use `baremetal_core::switches::<NAME>` \
             (`.on()`, `.var()`, `.var_os()`, `.name`)"
        ));
    }
    // Entries nothing reads.
    for s in switches::ALL {
        let short = &s.name["BAREMETAL_".len()..];
        if !code.literals.contains_key(s.name)
            && !code.native.contains_key(s.name)
            && !code.registry_uses.contains(short)
        {
            error(format!(
                "{} is in the registry but no code reads it: remove the entry",
                s.name
            ));
        }
    }
    // Every profile file loads (names only switches, gives on/off switches on/off values).
    for file in tracked(root, &["profiles/*.toml"])? {
        let shipped = profile::SHIPPED
            .iter()
            .any(|(n, _)| format!("profiles/{n}.toml") == file);
        if let Err(e) = profile::load(&root.join(&file).to_string_lossy()) {
            error(format!("{file}: {e:#}"));
        } else if !shipped {
            error(format!(
                "{file} is not built in: add it to profile::SHIPPED"
            ));
        }
    }

    // Names in docs and scripts that are neither switches, nor known non-switches, nor retired:
    // a warning, since a doc may name a switch an open pull request adds.
    let retired: BTreeSet<&str> = RETIRED.iter().map(|(n, _)| *n).collect();
    for (name, sites) in scan_text(root)? {
        if !known.contains(name.as_str())
            && !not_switches.contains(name.as_str())
            && !retired.contains(name.as_str())
        {
            println!(
                "warning: {name} is named in {} but is not a switch",
                sites.join(", ")
            );
            warnings += 1;
        }
    }

    if verbose {
        println!(
            "{} lines read switches through the registry's names",
            code.registry_uses.len()
        );
    }
    println!(
        "switch check: {errors} error(s), {warnings} warning(s), {} switches in the registry",
        switches::ALL.len()
    );
    Ok(errors)
}

/// What the `.rs` files say about switches.
struct Code {
    /// Each exact `"BAREMETAL_X"` string, with the `file:line`s that hold it.
    literals: BTreeMap<String, Vec<String>>,
    /// Each `NAME` that code reaches as `switches::NAME`.
    registry_uses: BTreeSet<String>,
    /// Each name C and Objective-C code reads with `getenv("BAREMETAL_X")`: it cannot use the
    /// registry, but the name must be in it.
    native: BTreeMap<String, Vec<String>>,
}

fn scan_code(root: &Path) -> Result<Code> {
    let mut code = Code {
        literals: BTreeMap::new(),
        registry_uses: BTreeSet::new(),
        native: BTreeMap::new(),
    };
    for file in tracked(root, &["*.c", "*.h", "*.m"])? {
        let Ok(text) = std::fs::read_to_string(root.join(&file)) else {
            continue;
        };
        for (n, line) in text.lines().enumerate() {
            for name in exact_literals(strip_comment(line)) {
                code.native
                    .entry(name)
                    .or_default()
                    .push(format!("{file}:{}", n + 1));
            }
        }
    }
    for file in tracked(root, &["*.rs"])? {
        // The registry's files and this one: their names are not reads (the tests make some up),
        // but the registry's own code may use a switch.
        let own = file.starts_with(TABLE) || file == "xtask/src/switches.rs";
        let Ok(text) = std::fs::read_to_string(root.join(&file)) else {
            continue;
        };
        for (n, line) in text.lines().enumerate() {
            let line = strip_comment(line);
            for name in exact_literals(line).into_iter().filter(|_| !own) {
                code.literals
                    .entry(name)
                    .or_default()
                    .push(format!("{file}:{}", n + 1));
            }
            for name in registry_uses(line) {
                code.registry_uses.insert(name);
            }
        }
    }
    Ok(code)
}

/// `BAREMETAL_*` names in Markdown files and scripts, with the files that name them.
fn scan_text(root: &Path) -> Result<BTreeMap<String, Vec<String>>> {
    let mut names: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for file in tracked(root, &["*.md", "*.sh", "*.toml", "*.yml"])? {
        if file == DOC {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(root.join(&file)) else {
            continue;
        };
        let mut here = BTreeSet::new();
        for name in names_in(&text) {
            here.insert(name);
        }
        for name in here {
            let sites = names.entry(name).or_default();
            if !sites.contains(&file) {
                sites.push(file.clone());
            }
        }
    }
    // A file name under docs/switches/ names its switch too.
    for file in tracked(root, &["docs/switches/*.md"])? {
        if let Some(name) = note_switch(&file) {
            let sites = names.entry(name).or_default();
            if !sites.contains(&file) {
                sites.push(file);
            }
        }
    }
    Ok(names)
}

/// Every `BAREMETAL_[A-Z0-9_]+` word in `text`, trailing underscores dropped (`BAREMETAL_TRACE_*`
/// names a family, not a switch, and is skipped).
fn names_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut at = 0;
    while let Some(found) = text[at..].find("BAREMETAL_") {
        let start = at + found;
        let mut end = start + "BAREMETAL_".len();
        while end < bytes.len()
            && (bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit()
                || bytes[end] == b'_')
        {
            end += 1;
        }
        let before_ok =
            start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        let family = end < bytes.len() && bytes[end] == b'*';
        let name = text[start..end].trim_end_matches('_');
        if before_ok && !family && name.len() > "BAREMETAL".len() {
            out.push(name.to_owned());
        }
        at = end.max(start + 1);
    }
    out
}

/// The exact string literals `"BAREMETAL_X"` (also `c"BAREMETAL_X"`) on one line of code.
fn exact_literals(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(at) = rest.find("\"BAREMETAL_") {
        let body = &rest[at + 1..];
        let len = body
            .bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
            .count();
        if body.as_bytes().get(len) == Some(&b'"') && len > "BAREMETAL_".len() {
            out.push(body[..len].to_owned());
        }
        rest = &body[len..];
    }
    out
}

/// Each `NAME` in `switches::NAME` on one line of code.
fn registry_uses(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(at) = rest.find("switches::") {
        let body = &rest[at + "switches::".len()..];
        let len = body
            .bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
            .count();
        let next = body.as_bytes().get(len);
        if len > 0 && !matches!(next, Some(b) if b.is_ascii_lowercase()) {
            out.push(body[..len].to_owned());
        }
        rest = &body[len..];
    }
    out
}

/// The line without a trailing `//` comment (a `//` inside a string literal is kept).
fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'\\' if in_string => {
                escaped = !escaped;
                continue;
            }
            b'"' if !escaped => in_string = !in_string,
            b'/' if !in_string && bytes.get(i + 1) == Some(&b'/') => return &line[..i],
            _ => {}
        }
        escaped = false;
    }
    line
}

/// The switch a note file under `docs/switches/` is about, if its name is one.
fn note_switch(file: &str) -> Option<String> {
    let stem = file.strip_prefix(NOTES)?.strip_suffix(".md")?;
    if stem == "README"
        || stem.contains('/')
        || stem.is_empty()
        || !stem
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return None;
    }
    Some(if stem.starts_with("BAREMETAL_") {
        stem.to_owned()
    } else {
        format!("BAREMETAL_{stem}")
    })
}

/// Tracked files that match the pathspecs.
fn tracked(root: &Path, specs: &[&str]) -> Result<Vec<String>> {
    let out = Command::new("git")
        .arg("ls-files")
        .arg("--")
        .args(specs)
        .current_dir(root)
        .output()
        .context("running git ls-files")?;
    anyhow::ensure!(out.status.success(), "git ls-files failed");
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect())
}

/// The text of `docs/switches.md`.
fn page(root: &Path) -> Result<String> {
    let notes: BTreeMap<String, String> = tracked(root, &["docs/switches/*.md"])?
        .into_iter()
        .filter_map(|file| {
            let name = note_switch(&file)?;
            let text = std::fs::read_to_string(root.join(&file)).ok()?;
            Some((name, text))
        })
        .collect();
    let all = switches::ALL;
    let mut s = String::new();
    let _ = writeln!(s, "# `BAREMETAL_*` switches\n");
    let _ = writeln!(
        s,
        "Generated by `cargo xtask switches` from `crates/baremetal-core/src/switches/list.rs`: edit that \
         table, not this page, then run the command again. A longer note on one switch goes in \
         `docs/switches/<NAME>.md`; this page links to it and copies it under [Notes](#notes).\n"
    );
    let count = |st: Status| all.iter().filter(|s| s.status == st).count();
    let _ = writeln!(
        s,
        "{} switches: {} stable, {} experimental, {} kill switches, {} diagnostic, {} deprecated.\n",
        all.len(),
        count(Status::Stable),
        count(Status::Experimental),
        count(Status::KillSwitch),
        count(Status::Diagnostic),
        count(Status::Deprecated),
    );
    let _ = writeln!(s, "## How a switch is read\n");
    let _ = writeln!(
        s,
        "An on/off switch (kind `bool`) is on for `1`, `true` or `on` and off for `0`, `false` or \
         `off`; case and spaces do not matter. Unset or empty leaves its default, and any other value \
         warns once and leaves the default. A switch of another kind takes a value, which \"What it \
         does\" describes. A `BAREMETAL_*` variable that is not on this page warns once at startup. \
         Switches marked *translation* change what the shader translator makes, so the translation \
         cache keys on them.\n"
    );
    let _ = writeln!(
        s,
        "Status: **stable** is a supported setting; **experimental** an opt-in feature or tuning knob; \
         **kill switch** is on by default, and turning it off brings back the path a landed change replaced; \
         **diagnostic** a trace, dump or test input; **deprecated** is read only by the retired Windows host.\n"
    );
    let _ = writeln!(s, "## Profiles\n");
    let _ = writeln!(
        s,
        "A run takes one switch profile from `profiles/`: `--profile <name>` (also in \
         `tools/macos/run-native.sh`), else `BAREMETAL_PROFILE`, else `default`. A variable set in the \
         environment wins over the profile.\n"
    );
    let _ = writeln!(
        s,
        "| Profile | What it is for | Sets |\n| --- | --- | --- |"
    );
    for (name, _) in profile::SHIPPED {
        let p = profile::load(name).with_context(|| format!("profile {name}"))?;
        let sets: Vec<String> = p
            .switches
            .iter()
            .map(|(sw, v)| format!("`{}={v}`", sw.name))
            .collect();
        let _ = writeln!(
            s,
            "| `{name}` | {} | {} |",
            cell(&p.description),
            sets.join(" ")
        );
    }
    s.push('\n');
    for scope in SCOPES {
        let here: Vec<&Switch> = all.iter().filter(|s| s.scope == scope).collect();
        if here.is_empty() {
            continue;
        }
        let _ = writeln!(s, "## {} ({})\n", scope_title(scope), here.len());
        let _ = writeln!(
            s,
            "| Switch | Kind | Default | Status | What it does |\n| --- | --- | --- | --- | --- |"
        );
        for sw in here {
            let name = if notes.contains_key(sw.name) {
                format!("[`{}`](#{})", sw.name, sw.name.to_lowercase())
            } else {
                format!("`{}`", sw.name)
            };
            let mut what = cell(sw.purpose);
            if let Some(req) = sw.requires {
                let _ = write!(what, " (needs `{req}`)");
            }
            if sw.translation {
                what.push_str(" *(translation)*");
            }
            let _ = writeln!(
                s,
                "| {name} | {} | {} | {} | {what} |",
                kind_name(sw.kind),
                cell(sw.default),
                status_name(sw.status),
            );
        }
        s.push('\n');
    }
    if !notes.is_empty() {
        let _ = writeln!(s, "## Notes\n");
        for (name, text) in &notes {
            let _ = writeln!(s, "### {name}\n");
            // The note's own title would repeat the heading above.
            let body = match text.split_once('\n') {
                Some((first, rest)) if first.starts_with("# ") => rest,
                _ => text.as_str(),
            };
            let _ = writeln!(s, "{}\n", body.trim());
        }
    }
    Ok(format!("{}\n", s.trim_end()))
}

/// A table cell: `|` escaped everywhere, `<` and `>` escaped outside code spans.
fn cell(text: &str) -> String {
    let mut out = String::new();
    for (i, part) in text.split('`').enumerate() {
        if i > 0 {
            out.push('`');
        }
        let part = part.replace('|', "\\|");
        if i % 2 == 0 {
            out.push_str(&part.replace('<', "&lt;").replace('>', "&gt;"));
        } else {
            out.push_str(&part);
        }
    }
    out
}

const SCOPES: [Scope; 8] = [
    Scope::Host,
    Scope::App,
    Scope::Loader,
    Scope::Hle,
    Scope::Gpu,
    Scope::Metal,
    Scope::Shader,
    Scope::Diag,
];

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Bool => "bool",
        Kind::Int => "int",
        Kind::Float => "float",
        Kind::Enum => "enum",
        Kind::String => "string",
        Kind::List => "list",
    }
}

fn status_name(status: Status) -> &'static str {
    match status {
        Status::Stable => "stable",
        Status::Experimental => "experimental",
        Status::Diagnostic => "diagnostic",
        Status::Deprecated => "deprecated",
        Status::KillSwitch => "kill switch",
    }
}

fn scope_title(scope: Scope) -> &'static str {
    match scope {
        Scope::Host => "Process and paths",
        Scope::App => "Command-line front end (`apps/baremetal`)",
        Scope::Loader => "Loader (`baremetal-loader`)",
        Scope::Hle => "System calls (`baremetal-hle`)",
        Scope::Gpu => "GPU host (`baremetal-gpu`)",
        Scope::Metal => "Metal backend (`baremetal-metal`)",
        Scope::Shader => "Shader translator (`baremetal-shader`)",
        Scope::Diag => "Test and tool inputs",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_are_exact() {
        assert_eq!(
            exact_literals(r#"std::env::var("BAREMETAL_A_B")"#),
            ["BAREMETAL_A_B"]
        );
        assert_eq!(
            exact_literals(r#"getenv(c"BAREMETAL_C".as_ptr())"#),
            ["BAREMETAL_C"]
        );
        assert!(exact_literals(r#"warn!("BAREMETAL_A wants a number")"#).is_empty());
        assert!(exact_literals(r#"name.starts_with("BAREMETAL_")"#).is_empty());
        assert_eq!(
            exact_literals(r#"("BAREMETAL_A", 1), ("BAREMETAL_B", 2)"#),
            ["BAREMETAL_A", "BAREMETAL_B"]
        );
    }

    #[test]
    fn registry_uses_are_constants() {
        assert_eq!(
            registry_uses("switches::BUFFER_FAST.on() && switches::ALL.len()"),
            ["BUFFER_FAST", "ALL"]
        );
        assert!(registry_uses("baremetal_core::switches::find(name)").is_empty());
    }

    #[test]
    fn comments_are_dropped_but_strings_kept() {
        assert_eq!(strip_comment(r#"f("a//b") // c"#), r#"f("a//b") "#);
        assert_eq!(strip_comment(r#"f("\"") // c"#), r#"f("\"") "#);
        assert_eq!(strip_comment("// all"), "");
    }

    #[test]
    fn names_in_text_skip_families() {
        assert_eq!(
            names_in("`BAREMETAL_A=1` and BAREMETAL_B_, not BAREMETAL_TRACE_* or XBAREMETAL_C"),
            ["BAREMETAL_A", "BAREMETAL_B"]
        );
    }

    #[test]
    fn note_files_name_their_switch() {
        assert_eq!(
            note_switch("docs/switches/BUFFER_FAST.md").as_deref(),
            Some("BAREMETAL_BUFFER_FAST")
        );
        assert_eq!(
            note_switch("docs/switches/BAREMETAL_BUFFER_FAST.md").as_deref(),
            Some("BAREMETAL_BUFFER_FAST")
        );
        assert_eq!(note_switch("docs/switches/README.md"), None);
    }

    #[test]
    fn cells_escape_markup() {
        assert_eq!(cell("<dir>,a|b `<x>|y`"), "&lt;dir&gt;,a\\|b `<x>\\|y`");
    }

    #[test]
    fn the_names_that_are_not_switches_are_not_in_the_registry() {
        for (name, _) in NOT_SWITCHES.iter().chain(RETIRED) {
            assert!(
                switches::find(name).is_none(),
                "{name} is both a switch and not one"
            );
        }
    }
}

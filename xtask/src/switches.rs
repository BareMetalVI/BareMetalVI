//! The switch registry (crates/baremetal-core/src/switch/table.rs) against the repository (#513).
//!
//! `cargo xtask policy` fails when a `BAREMETAL_*` literal in the sources, scripts or the main docs has no
//! registry row, when a row has no reader, when the hot files read more variables directly than the count in
//! `xtask/hot-env-reads.txt`, or when docs/switches.md is stale. `cargo xtask switches` writes that page.

use std::path::Path;

use anyhow::{Context, Result};

#[path = "../../crates/baremetal-core/src/switch/table.rs"]
mod table;
use table::{Kind, SWITCHES};

const TABLE: &str = "crates/baremetal-core/src/switch/table.rs";
const DOCS: &str = "docs/switches.md";
const HOT_COUNT: &str = "xtask/hot-env-reads.txt";
/// The files whose direct `env::var` reads of `BAREMETAL_*` names may only become fewer.
const HOT_FILES: [&str; 4] = [
    "crates/baremetal-gpu/src/native/glue.rs",
    "crates/baremetal-gpu/src/native/textures.rs",
    "crates/baremetal-gpu/src/native/host.rs",
    "crates/baremetal-metal/src/gfx.rs",
];
/// Names that may appear in the scanned files without a row, each with the reason.
const EXEMPT: &[(&str, &str)] = &[
    // Docs that PR #553 rewrites: nothing reads these any more. Delete these entries once it is merged.
    (
        "BAREMETAL_PIPELINE_TIMEOUT_S",
        "removed switch, still in README.md until #553",
    ),
    (
        "BAREMETAL_PRESENT_PREMULTIPLIED",
        "removed switch, still in a skill until #553",
    ),
    (
        "BAREMETAL_PRESENT_TOP",
        "removed switch, still in a skill until #553",
    ),
];

/// `BAREMETAL_` names in `text`, as (name, line). A name ending in `_` is a prefix or a glob and is skipped.
fn names_in(text: &str) -> Vec<(&str, &str)> {
    let mut found = Vec::new();
    for line in text.lines() {
        let mut from = 0;
        while let Some(at) = line[from..].find("BAREMETAL_") {
            let start = from + at;
            let end = start
                + line[start..]
                    .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                    .unwrap_or(line.len() - start);
            from = end;
            let word_start =
                !line[..start].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
            if word_start && !line[start..end].ends_with('_') {
                found.push((&line[start..end], line));
            }
        }
    }
    found
}

fn is_comment(path: &str, line: &str) -> bool {
    let line = line.trim_start();
    if path.ends_with(".sh") {
        line.starts_with('#')
    } else {
        ["//", "/*", "* "].iter().any(|c| line.starts_with(c))
    }
}

/// Code that can read a variable: Rust, C and the scripts under tools/ (the table and this module excepted).
fn is_code(path: &str) -> bool {
    path != TABLE
        && path != "xtask/src/switches.rs"
        && (path.ends_with(".rs")
            || path.ends_with(".c")
            || (path.starts_with("tools/") && path.ends_with(".sh")))
}

/// Files whose `BAREMETAL_` literals must be registered: the code and the docs people and agents follow.
/// The diary docs under docs/ are frozen history and are not scanned.
fn is_scanned(path: &str) -> bool {
    is_code(path)
        || matches!(path, "README.md" | "AGENTS.md" | "CONTRIBUTING.md")
        || (path.starts_with(".claude/skills/") && path.ends_with(".md"))
}

/// (a) and (b): problems between the names in the registry and the `files` (path, text).
fn check_names(files: &[(String, String)], names: &[&str]) -> Vec<String> {
    let mut problems = Vec::new();
    let mut read = std::collections::HashSet::new();
    for (path, text) in files.iter().filter(|(p, _)| is_scanned(p)) {
        for (name, line) in names_in(text) {
            if is_code(path) && !is_comment(path, line) {
                read.insert(name);
            }
            if !names.contains(&name) && !EXEMPT.iter().any(|(e, _)| *e == name) {
                problems.push(format!(
                    "{path}: {name} is not in the switch registry ({TABLE})"
                ));
            }
        }
    }
    for name in names.iter().filter(|n| !read.contains(**n)) {
        problems.push(format!(
            "{TABLE}: {name} is registered but no code or script reads it"
        ));
    }
    problems
}

/// (c): direct `env::var("BAREMETAL_...")` and `env::var_os(...)` reads in one file.
fn hot_reads(text: &str) -> usize {
    ["env::var(", "env::var_os("]
        .iter()
        .map(|call| {
            text.match_indices(call)
                .filter(|(at, _)| {
                    text[at + call.len()..]
                        .trim_start()
                        .starts_with("\"BAREMETAL_")
                })
                .count()
        })
        .sum()
}

fn check_hot(count: usize, limit: usize) -> Option<String> {
    (count > limit).then(|| format!("{HOT_COUNT}: the hot files read {count} BAREMETAL_ variables directly, above {limit}: the count may only fall"))
}

/// docs/switches.md, from the table.
fn render() -> String {
    let mut out = String::from(
        "# Switches\n\n\
         Generated from `crates/baremetal-core/src/switch/table.rs` by `cargo xtask switches`: edit the table, not this page. \
         `cargo xtask policy` fails when the page is stale.\n\n\
         The idea of listing switches in one place for testers comes from #517 by @bulbulogludemir.\n\n\
         An on/off switch is on for a non-zero number (`1`), off when unset, empty or `0`. Any other value (`true`, `yes`) \
         logs one warning and keeps the default. A switch with a different value (a folder, a list, a size) says so in its description. \
         Default-on switches turn off with `0`. Kill switches go 7 days after the change they guard is merged, experiments after 14; \
         rows from before the rule have no date.\n",
    );
    for kind in Kind::ALL {
        out.push_str(&format!("\n## {}\n\n| Name | Default | Description | Owner | Expires |\n|---|---|---|---|---|\n", kind.title()));
        for row in SWITCHES.iter().filter(|r| r.kind == kind) {
            let owner = row.owner.map_or("-".to_owned(), |n| format!("#{n}"));
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} |\n",
                row.name,
                row.default,
                row.about,
                owner,
                row.expires.unwrap_or("-")
            ));
        }
    }
    out
}

pub fn write_docs(root: &Path) -> Result<()> {
    std::fs::write(root.join(DOCS), render()).with_context(|| format!("writing {DOCS}"))?;
    println!("wrote {DOCS}: {} switches", SWITCHES.len());
    Ok(())
}

/// All the registry problems in the repository at `root`, for `cargo xtask policy` (`files` is its file list).
pub fn check_repo(root: &Path, files: &[String]) -> Result<Vec<String>> {
    let texts: Vec<(String, String)> = files
        .iter()
        .filter_map(|p| Some((p.clone(), std::fs::read_to_string(root.join(p)).ok()?)))
        .collect();
    let names: Vec<&str> = SWITCHES.iter().map(|r| r.name).collect();
    let mut problems = check_names(&texts, &names);
    let hot: usize = HOT_FILES
        .iter()
        .map(|f| {
            std::fs::read_to_string(root.join(f))
                .map(|t| hot_reads(&t))
                .with_context(|| format!("reading {f}"))
        })
        .sum::<Result<_>>()?;
    let limit = std::fs::read_to_string(root.join(HOT_COUNT))
        .with_context(|| format!("reading {HOT_COUNT}"))?
        .trim()
        .parse()
        .with_context(|| format!("{HOT_COUNT} holds one number"))?;
    problems.extend(check_hot(hot, limit));
    if std::fs::read_to_string(root.join(DOCS)).ok().as_deref() != Some(render().as_str()) {
        problems.push(format!("{DOCS} is stale: run `cargo xtask switches`"));
    }
    println!(
        "switches: {} registered, {hot} direct reads in the hot files (limit {limit})",
        SWITCHES.len()
    );
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, text: &str) -> (String, String) {
        (path.to_owned(), text.to_owned())
    }

    #[test]
    fn an_unregistered_literal_fails_and_a_registered_one_passes() {
        let files = [file(
            "crates/a/src/lib.rs",
            "let x = env::var(\"BAREMETAL_ONE\"); let y = \"BAREMETAL_TWO\";",
        )];
        let problems = check_names(&files, &["BAREMETAL_ONE"]);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("BAREMETAL_TWO is not in the switch registry"));
    }

    #[test]
    fn scripts_and_main_docs_are_scanned_and_diary_docs_are_not() {
        let files = [
            file("tools/macos/run.sh", "BAREMETAL_ONE=1 BAREMETAL_BAD=1 run"),
            file(
                "README.md",
                "set BAREMETAL_WORSE=1 or BAREMETAL_* or BAREMETAL_PREFIX_",
            ),
            file("docs/native-host.md", "BAREMETAL_OLD=1 was once a switch"),
        ];
        let problems = check_names(&files, &["BAREMETAL_ONE"]);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(
            problems
                .iter()
                .any(|p| p.contains("run.sh") && p.contains("BAREMETAL_BAD"))
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("README.md") && p.contains("BAREMETAL_WORSE"))
        );
    }

    #[test]
    fn a_registered_name_nothing_reads_fails() {
        let files = [
            file(
                "crates/a/src/lib.rs",
                "// BAREMETAL_ONE is described here\nlet x = env::var(\"BAREMETAL_TWO\");",
            ),
            file("README.md", "BAREMETAL_THREE"),
        ];
        let problems = check_names(
            &files,
            &["BAREMETAL_ONE", "BAREMETAL_TWO", "BAREMETAL_THREE"],
        );
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(
            problems
                .iter()
                .any(|p| p.contains("BAREMETAL_ONE is registered but")),
            "a comment is not a read"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("BAREMETAL_THREE is registered but")),
            "a doc is not a read"
        );
    }

    #[test]
    fn the_hot_count_counts_direct_reads_and_may_only_fall() {
        let text = "std::env::var(\"BAREMETAL_A\")\n std::env::var_os(\n   \"BAREMETAL_B\")\n env_set!(\"BAREMETAL_C\") env::var(\"HOME\")";
        assert_eq!(hot_reads(text), 2);
        assert!(check_hot(2, 2).is_none() && check_hot(1, 2).is_none());
        let message = check_hot(3, 2).expect("above the stored number fails");
        assert!(message.contains("the count may only fall"), "{message}");
    }

    #[test]
    fn the_page_lists_every_row_once() {
        let page = render();
        assert!(page.starts_with("# Switches\n"));
        for row in SWITCHES {
            assert_eq!(
                page.matches(&format!("| `{}` |", row.name)).count(),
                1,
                "{}",
                row.name
            );
        }
    }
}

//! Repository maintenance. Run with `cargo xtask <command>`.

mod policy;
mod switches;
mod terms;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Enforce the asset policy: the repository holds only small text files
    /// we wrote. Checks tracked and untracked-but-not-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
        /// Print the list entry of a new banned term and exit (docs/asset-policy.md, "Banned
        /// terms"). The term stays on your machine.
        #[arg(long, value_name = "TERM")]
        hash_term: Option<String>,
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
    /// Write docs/switches.md from the switch registry (crates/baremetal-core/src/switches).
    Switches {
        /// Instead, check that the page, the code and the docs agree with the registry. Only
        /// warns for now (#513).
        #[arg(long)]
        check: bool,
        /// With --check, also list every line that names a switch as a string.
        #[arg(long)]
        verbose: bool,
    },
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { hash_term: Some(term), .. } => {
            println!("    \"{}\",", terms::hash_term(&term)?);
            Ok(())
        }
        Cmd::Policy { staged, .. } => policy::run(&root, staged),
        Cmd::Switches { check: false, .. } => switches::write(&root),
        Cmd::Switches { check: true, verbose } => switches::check(&root, verbose).map(|_| ()),
        Cmd::InstallHooks => {
            let status = Command::new("git")
                .args(["config", "core.hooksPath", ".githooks"])
                .current_dir(&root)
                .status()
                .context("running git")?;
            anyhow::ensure!(
                status.success(),
                "git config failed (is this a git repository?)"
            );
            println!("hooks installed: commits now run `cargo xtask policy --staged`");
            Ok(())
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace")
        .into()
}

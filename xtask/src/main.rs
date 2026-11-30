//! Repository maintenance. Run with `cargo xtask <command>`.

mod policy;
mod switches;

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
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
    /// Write docs/switches.md from the switch registry (crates/baremetal-core/src/switches).
    Switches {
        /// Instead, check that the page, the code and the docs agree with the registry; fails
        /// on code that reads a switch outside it (#513).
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
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::Switches { check: false, .. } => switches::write(&root),
        Cmd::Switches { check: true, verbose } => {
            let errors = switches::check(&root, verbose)?;
            anyhow::ensure!(errors == 0, "switch check failed: {errors} error(s)");
            Ok(())
        }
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

//! `baremetal-setup`, bundled in the macOS launcher: says in plain words what a Mac still needs before the
//! title can be played (`check`), and does the steps a program may do by itself (`run <action>`).
//! It drives the scripts in tools/macos; it does not do their work again. Its output is read by the
//! launcher's Setup.swift, one JSON object per line, and its texts are shown to the player as they are.

#[cfg(target_os = "macos")]
mod actions;
#[cfg(target_os = "macos")]
mod check;
#[cfg(target_os = "macos")]
mod explain;
#[cfg(target_os = "macos")]
mod job;

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("baremetal-setup is for macOS");
    std::process::exit(2);
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    use clap::{Parser, Subcommand};
    use std::path::PathBuf;

    #[derive(Parser)]
    #[command(name = "baremetal-setup", version)]
    struct Cli {
        #[command(subcommand)]
        command: Cmd,
    }
    #[derive(Subcommand)]
    enum Cmd {
        /// Print what is there and what is missing, as one JSON object.
        Check {
            /// The output is always JSON; the launcher says so anyway.
            #[arg(long)]
            json: bool,
            /// The game folder; without it the one the last start remembered.
            #[arg(long)]
            game: Option<PathBuf>,
        },
        /// Do one step, with a JSON object per line of progress. SIGTERM stops it; the next call goes on.
        Run {
            action: check::Action,
            #[arg(long)]
            json: bool,
            #[arg(long)]
            game: Option<PathBuf>,
        },
    }

    let ok = match Cli::parse().command {
        Cmd::Check { game, .. } => {
            println!("{}", check::Mac::new(game).report());
            true
        }
        Cmd::Run { action, game, .. } => actions::run(action, &check::Mac::new(game)),
    };
    if ok {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::FAILURE
    }
}

/// A string as JSON.
#[cfg(target_os = "macos")]
fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

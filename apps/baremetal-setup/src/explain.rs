//! What went wrong in the words of the scripts, and what the player is told about it.

use crate::check::Action;

/// One plain sentence with the next thing to do, and the step that does it (none: the same step again).
pub fn explain(output: &str) -> (&'static str, Action) {
    // The first that fits: a full disk also makes compilers fail.
    const KNOWN: &[(&[&str], &str, Action)] = &[
        (
            &[
                "No space left on device",
                "disk full",
                "Disk quota exceeded",
            ],
            "The disk is full. Free some space, then go on: what is done stays.",
            Action::FreeSpace,
        ),
        (
            &[
                "Could not resolve host",
                "Failed to connect",
                "Couldn't connect",
                "Could not connect",
                "unable to access 'http",
                "network failure",
                "Connection reset",
                "Operation timed out",
                "Connection timed out",
                "early EOF",
                "unexpected disconnect",
                "error sending request",
                "failed to download",
                "could not download",
            ],
            "The internet connection was lost or is not there. Check it, then try again.",
            Action::None,
        ),
        (
            &["license agreements", "Xcode license"],
            "Xcode was never opened on this Mac. Open it once and read Apple's agreement, then try again.",
            Action::InstallTools,
        ),
        (
            &[
                "invalid active developer path",
                "no developer tools were found",
                "command line tools are missing",
            ],
            "Apple's free command line tools are missing. Install them, then go on.",
            Action::InstallTools,
        ),
        (
            &["rustup is missing", "is not installed for the toolchain"],
            "The free tool Rust is missing. Install it, then go on.",
            Action::InstallTools,
        ),
        (
            &["--hardware-rays needs"],
            "This Mac cannot use ray tracing. Turn ray tracing off, then try again.",
            Action::None,
        ),
        (
            &[
                "No compatible game executable",
                "No input images",
                "Not a file:",
            ],
            "The game was not found in its folder any more. Choose the folder again.",
            Action::ChooseGame,
        ),
        (
            &["lift FAILED"],
            "A file of the game could not be prepared. Look at why it stopped. If your copy is another version, damaged or not complete, copy the game again, then choose its folder.",
            Action::ChooseGame,
        ),
        (
            &[
                "Killed: 9",
                "signal: 9",
                "cannot allocate memory",
                "Cannot allocate memory",
            ],
            "The Mac ran out of memory. Close other programs, then try again: it goes on where it stopped.",
            Action::None,
        ),
        (
            &["Operation not permitted", "Permission denied"],
            "macOS did not let the launcher read or write a file. In System Settings, under Files & Folders, turn on the launcher's switches, then try again.",
            Action::OpenSettings,
        ),
        (
            &["cannot lock ref", "index.lock"],
            "Another program is using the launcher's download. Wait a minute, then try again.",
            Action::None,
        ),
        (
            &["COMPILE FAILED"],
            "A part of the game could not be prepared. Try again: it goes on where it stopped. If it stops here again, send us a report.",
            Action::None,
        ),
    ];
    KNOWN
        .iter()
        .find(|(signs, ..)| signs.iter().any(|sign| output.contains(sign)))
        .map_or(("This step did not finish. Try again: it goes on where it stopped. If it stops here again, send us a report.", Action::None), |known| {
            (known.1, known.2)
        })
}

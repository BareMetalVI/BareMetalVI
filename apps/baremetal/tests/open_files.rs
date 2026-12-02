//! `baremetal` raises a low open-file soft limit as it starts (#709): started with a soft limit of
//! 256, it logs that it raised it before it parses its command line.
#![cfg(target_os = "macos")]

use std::process::{Command, Output};

/// `baremetal --version` started by `/bin/sh` after the shell command `limit` set its soft
/// open-file limit: the shell sets the limit, then `exec`s the binary, which inherits it.
fn version_after(limit: &str) -> Output {
    Command::new("/bin/sh")
        .arg("-c")
        .arg(format!("{limit} && exec \"$0\" --version"))
        .arg(env!("CARGO_BIN_EXE_baremetal"))
        .env_remove("BAREMETAL_LOG")
        .env_remove("RUST_LOG")
        .output()
        .unwrap()
}

#[test]
fn a_soft_limit_of_256_is_raised_as_the_binary_starts() {
    let output = version_after("ulimit -Sn 256");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{output:?}");
    assert!(
        stderr.contains("open files: soft limit raised from 256 to "),
        "{stderr}"
    );
}

#[test]
fn a_soft_limit_already_high_is_left_alone() {
    // The binary's target is min(OPEN_MAX, hard limit), and OPEN_MAX is 10240.
    let output = version_after(
        "hard=$(ulimit -Hn); \
         if [ \"$hard\" = unlimited ] || [ \"$hard\" -gt 10240 ]; then hard=10240; fi; \
         ulimit -Sn \"$hard\"",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{output:?}");
    assert!(
        !stderr.contains("open files: soft limit raised"),
        "{stderr}"
    );
}

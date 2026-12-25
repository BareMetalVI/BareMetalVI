//! How the program ends with `BAREMETAL_TRACE_FRAME_TIME` set, when its last act is to log the run's totals.
#![cfg(target_os = "macos")]
use std::process::Command;

/// The warm-up logs on the main thread. `exit` ends that thread's thread-locals before it calls the handler that logs
/// the totals, which then aborted. With an empty cache there is nothing to translate: an error, but an orderly one.
#[test]
fn a_warm_up_with_the_run_totals_on_does_not_abort() {
    let cache = std::env::temp_dir().join(format!("baremetal-exit-test-{}", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_baremetal"))
        .args(["translate", "--cache"])
        .env("BAREMETAL_CACHE_DIR", &cache)
        .env("BAREMETAL_TRACE_FRAME_TIME", "1")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&cache);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("run totals: "), "{stderr}");
}

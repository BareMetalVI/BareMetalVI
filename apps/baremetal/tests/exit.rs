//! Process exit and shutdown handling on macOS.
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

/// Signalling the CLI must use the normal GPU drain even while the optional
/// memory worker sleeps. An empty FIFO keeps inspect in read without a title.
#[test]
fn sigterm_with_malloc_flush_runs_the_shutdown_handler() {
    use std::fs::{OpenOptions, remove_file};
    use std::os::unix::fs::OpenOptionsExt;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let path = std::env::temp_dir().join(format!("baremetal-stop-{}.fifo", std::process::id()));
    assert!(
        Command::new("/usr/bin/mkfifo")
            .arg(&path)
            .status()
            .unwrap()
            .success()
    );
    let mut child = Command::new(env!("CARGO_BIN_EXE_baremetal"))
        .args(["inspect"])
        .arg(&path)
        .env("BAREMETAL_MALLOC_FLUSH_S", "2")
        .env("BAREMETAL_LOG", "warn")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // A nonblocking writer can only connect once inspect has entered open,
    // after main has installed its signal handling and started the worker.
    const O_NONBLOCK: i32 = 4; // Darwin
    let deadline = Instant::now() + Duration::from_secs(10);
    let writer = loop {
        match OpenOptions::new()
            .write(true)
            .custom_flags(O_NONBLOCK)
            .open(&path)
        {
            Ok(file) => break file,
            Err(error) => {
                if Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
                    let _ = remove_file(&path);
                    panic!("inspect did not open its input: {error}");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    };
    remove_file(&path).unwrap();
    assert!(
        Command::new("/bin/kill")
            .args(["-TERM", &child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(writer);
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(143), "{stderr}");
    assert!(stderr.contains("stopped the GPU's work"), "{stderr}");
}

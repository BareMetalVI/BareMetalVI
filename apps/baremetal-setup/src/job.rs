//! One step under way: its progress lines, its log file, and the programs it starts.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use crate::check::{Action, Mac};
use crate::explain::explain;
use crate::quoted;

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

/// Why a step ended early: what the player reads, and the step that helps.
#[derive(Debug)]
pub struct Failure {
    pub detail: String,
    pub action: Action,
}

impl Failure {
    pub fn new(detail: impl Into<String>, action: Action) -> Self {
        Failure {
            detail: detail.into(),
            action,
        }
    }
    fn stopped() -> Self {
        Failure::new(
            "Stopped. The next time it goes on where it was.",
            Action::None,
        )
    }
}

impl From<std::io::Error> for Failure {
    fn from(error: std::io::Error) -> Self {
        // Rust's own words for the errors of the system are those of the scripts' programs.
        let (detail, action) = explain(&error.to_string());
        Failure::new(detail, action)
    }
}

pub struct Job {
    log: File,
    _lock: File,
    parent: libc::pid_t,
    /// What the window shows now; printed again when it changes.
    shown: String,
    pub step: String,
    pub detail: String,
    /// 0 to 1 of the whole action; never goes back.
    pub done: Option<f64>,
    pub left_s: Option<u64>,
    /// The last lines, for the reason of a failure.
    tail: VecDeque<String>,
}

impl Job {
    pub fn start(mac: &Mac, action: Action) -> Result<Self, Failure> {
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler only stores to an atomic.
        unsafe {
            libc::signal(libc::SIGTERM, handler);
            libc::signal(libc::SIGINT, handler);
        }
        let logs = mac.support().join("logs");
        std::fs::create_dir_all(&logs)?;
        let lock = File::create(mac.support().join("setup.lock"))?;
        // SAFETY: the descriptor belongs to `lock`, which is open.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(Failure::new(
                "The launcher is still busy with another step. Wait until it is done, then try again.",
                Action::None,
            ));
        }
        Ok(Job {
            log: File::create(logs.join(format!("setup-{}.log", action.name())))?,
            _lock: lock,
            // SAFETY: getppid has no preconditions.
            parent: unsafe { libc::getppid() },
            shown: String::new(),
            step: String::new(),
            detail: String::new(),
            done: None,
            left_s: None,
            tail: VecDeque::new(),
        })
    }

    pub fn show(&mut self, step: &str, detail: &str) {
        (self.step, self.detail) = (step.into(), detail.into());
        self.print();
    }

    pub fn at(&mut self, done: f64) {
        self.done = Some(done.clamp(self.done.unwrap_or(0.0), 0.99));
    }

    fn print(&mut self) {
        let line = line(
            &self.step,
            self.done,
            self.left_s,
            "working",
            &self.detail,
            Action::None,
        );
        if line != self.shown {
            // Nobody reads any more: the launcher is gone, so the work stops too.
            if writeln!(std::io::stdout(), "{line}").is_err() {
                STOP.store(true, Ordering::Relaxed);
            }
            self.shown = line;
        }
    }

    /// Whether to stop: asked by a signal, or the launcher that started this has ended.
    pub fn stopping(&self) -> bool {
        // SAFETY: getppid has no preconditions.
        STOP.load(Ordering::Relaxed) || unsafe { libc::getppid() } != self.parent
    }

    /// Waits for something the person does in another window.
    pub fn wait_until(&mut self, mut there: impl FnMut() -> bool) -> Result<(), Failure> {
        while !there() {
            self.print();
            for _ in 0..10 {
                if self.stopping() {
                    return Err(Failure::stopped());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
        Ok(())
    }

    /// Runs a program to its end, with every line of its output in the log and in `on_line`, and `on_tick` twice
    /// a second. A stop ends it with everything it started.
    pub fn run(
        &mut self,
        command: &mut Command,
        mut on_line: impl FnMut(&mut Job, &str),
        mut on_tick: impl FnMut(&mut Job),
    ) -> Result<(), Failure> {
        let _ = writeln!(self.log, "$ {command:?}");
        self.tail.clear();
        // A group of its own: the scripts' compilers get the stop as well.
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()?;
        let lines = read_lines(child.stdout.take(), child.stderr.take());
        let mut ended = None;
        loop {
            match lines.recv_timeout(Duration::from_millis(500)) {
                Ok(line) => {
                    let _ = writeln!(self.log, "{line}");
                    on_line(self, &line);
                    if self.tail.len() == 200 {
                        self.tail.pop_front();
                    }
                    self.tail.push_back(line);
                }
                // The program is gone and nothing more came: something it left behind only holds the pipe.
                Err(_) if ended.is_some() => break,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    std::thread::sleep(Duration::from_millis(50))
                }
            }
            if ended.is_none() {
                ended = child.try_wait()?;
            }
            if self.stopping() {
                end_group(&mut child);
                return Err(Failure::stopped());
            }
            on_tick(self);
            self.print();
        }
        let status = ended.expect("the loop ends only after the program");
        let _ = writeln!(self.log, "({status})");
        if status.success() {
            return Ok(());
        }
        let mut output: Vec<String> = self.tail.iter().cloned().collect();
        output.push(status.to_string());
        let (detail, action) = explain(&output.join("\n"));
        Err(Failure::new(detail, action))
    }
}

/// SIGTERM to the group, so that compilers remove what they have half written; after 10 s it is ended.
fn end_group(child: &mut std::process::Child) {
    let group = -(child.id() as libc::pid_t);
    // SAFETY: the group was made for this child, which is not waited for yet or whose group still has members.
    let send = |signal| unsafe { libc::kill(group, signal) } == 0;
    let started = Instant::now();
    send(libc::SIGTERM);
    // Signal 0 only asks whether anyone is left.
    while send(0) && started.elapsed() < Duration::from_secs(10) {
        let _ = child.try_wait();
        std::thread::sleep(Duration::from_millis(50));
    }
    send(libc::SIGKILL);
    let _ = child.wait();
}

/// Lines end at a carriage return too: git and cargo draw their progress over itself.
fn read_lines(
    out: Option<impl Read + Send + 'static>,
    err: Option<impl Read + Send + 'static>,
) -> Receiver<String> {
    fn pump(mut from: impl Read, to: &std::sync::mpsc::Sender<String>) {
        let (mut block, mut line) = ([0; 8192], Vec::new());
        while let Ok(count @ 1..) = from.read(&mut block) {
            for &byte in &block[..count] {
                if byte != b'\n' && byte != b'\r' {
                    line.push(byte);
                } else if !line.is_empty() {
                    let _ = to.send(String::from_utf8_lossy(&line).into_owned());
                    line.clear();
                }
            }
        }
        if !line.is_empty() {
            let _ = to.send(String::from_utf8_lossy(&line).into_owned());
        }
    }
    let (send, lines) = channel();
    let other = send.clone();
    std::thread::spawn(move || out.map(|out| pump(out, &send)));
    std::thread::spawn(move || err.map(|err| pump(err, &other)));
    lines
}

pub fn line(
    step: &str,
    done: Option<f64>,
    left_s: Option<u64>,
    state: &str,
    detail: &str,
    action: Action,
) -> String {
    let number =
        |value: Option<u64>| value.map_or_else(|| "null".to_owned(), |value| value.to_string());
    format!(
        r#"{{"step":{},"percent":{},"left_s":{},"state":"{state}","detail":{},"action":"{}"}}"#,
        quoted(step),
        number(done.map(|done| (done * 100.0) as u64)),
        number(left_s),
        quoted(detail),
        action.name()
    )
}

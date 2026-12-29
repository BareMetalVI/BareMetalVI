//! Which pipeline crashed Metal's compiler.
//!
//! The compiler is a service, `MTLCompilerService`, and one process of it compiles everything the title asks for. A
//! program that crashes it ends the compiles beside it too. Metal starts them all again in a new process, which the same
//! program crashes again, and after four crashes each of them gets the same error. On an M4 Pro (macOS 27.3) one pixel
//! program with two mesh programs did that: of 20 pipelines made together 6 to 9 failed, by themselves only its 2 (#1152).
//!
//! So a crash counts against a pipeline only if nothing else ran meanwhile. One that had company is made once more, and
//! compiled alone, and that decides. It is made from loading its programs on: Metal remembers a failure with the
//! functions it loaded, and gives the same error for them again in 0 to 4 ms, without compiling anything.
//!
//! Only what the service works on waits for one that is alone, and only for a limited time: a pipeline from the archive
//! never does.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Whether `error`, the text of a pipeline that would not compile, is Metal's compiler dying on
/// the pipeline (its service crashed and the compile was retried, or it reported an internal
/// error) rather than a shader or a pipeline state the host cannot run. The first kind is the
/// fault of the pipeline or of one compiled beside it; the second is the translation's.
pub fn is_compiler_crash(error: &str) -> bool {
    error.contains("XPC_ERROR_CONNECTION_INTERRUPTED")
        || error.contains("Compiler encountered an internal error")
}

fn crashed<T>(made: &Result<T, String>) -> bool {
    made.as_ref().is_err_and(|e| is_compiler_crash(e))
}

/// What the compiler service does for this process.
pub(crate) struct Service {
    now: Mutex<Now>,
    changed: Condvar,
}

struct Now {
    running: usize,
    /// All that began so far.
    begun: u64,
    /// Those that wait to be alone: nothing else begins meanwhile.
    waiting: usize,
    /// When the turn of the one that is alone is over, if it has not ended by then. Nothing else begins until it is.
    alone: Option<Instant>,
}

impl Now {
    /// What is left of the turn of the one that is alone.
    fn turn(&self) -> Option<Duration> {
        self.alone?.checked_duration_since(Instant::now())
    }

    /// For how long nothing else begins, as far as is known.
    fn held(&self) -> Option<Duration> {
        if self.waiting > 0 {
            Some(Duration::MAX)
        } else {
            self.turn()
        }
    }
}

/// Something that the service works on, until the drop.
pub(crate) struct Running {
    service: &'static Service,
    /// Whether others ran when it began.
    joined: bool,
    /// [`Now::begun`] with it.
    number: u64,
}

/// Holds everything else back, for a limited time: Metal may never answer the compile.
pub(crate) struct Turn {
    service: &'static Service,
    /// [`Now::alone`] with it: past that, another may have its turn.
    until: Instant,
}

/// The compile of a pipeline.
pub(crate) struct Compile {
    running: Running,
    /// [`Making::beside`].
    beside: Arc<AtomicBool>,
}

/// The pipeline that a thread makes.
struct Making {
    /// Whether it is to be compiled alone.
    alone: bool,
    /// Whether its compile ended with others beside it.
    beside: Arc<AtomicBool>,
}

thread_local! {
    static MAKING: RefCell<Option<Making>> = const { RefCell::new(None) };
}

/// The pipeline that `make` makes, from loading its programs on. If a crash ended its compile beside others, it is made
/// once more, and compiled alone. If it had company then too, nothing is known, and a later run tries again.
pub(crate) fn settle<T>(make: impl Fn() -> Result<T, String>) -> Result<T, String> {
    let (made, beside) = making(false, &make);
    if !crashed(&made) || !beside {
        return made;
    }
    drop(made);
    let (made, beside) = making(true, &make);
    let end = match &made {
        Ok(_) => "made alone",
        Err(_) if crashed(&made) && !beside => "it crashes it alone too: refused from now on",
        Err(_) => "not made: refused for this run",
    };
    eprintln!("metal: a crash of Metal's compiler ended a pipeline beside others; {end}");
    made
}

/// What `make` makes, and whether its compile ended with others beside it.
fn making<T>(alone: bool, make: impl Fn() -> Result<T, String>) -> (Result<T, String>, bool) {
    struct Reset(Option<Making>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MAKING.set(self.0.take());
        }
    }
    let beside = Arc::new(AtomicBool::new(false));
    let _reset = Reset(MAKING.replace(Some(Making {
        alone,
        beside: beside.clone(),
    })));
    let made = make();
    (made, beside.load(Ordering::Relaxed))
}

impl Service {
    pub(crate) const fn new() -> Self {
        let now = Now {
            running: 0,
            begun: 0,
            waiting: 0,
            alone: None,
        };
        Self {
            now: Mutex::new(now),
            changed: Condvar::new(),
        }
    }

    fn now(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, now: MutexGuard<'a, Now>, limit: Duration) -> MutexGuard<'a, Now> {
        self.changed
            .wait_timeout(now, limit)
            .unwrap_or_else(|e| e.into_inner())
            .0
    }

    /// Whether something waits to be alone, or is.
    pub(crate) fn held(&self) -> bool {
        self.now().held().is_some()
    }

    /// Begins once nothing has to be alone, or after `limit`.
    pub(crate) fn begin(&'static self, limit: Duration) -> Running {
        let since = Instant::now();
        let mut now = self.now();
        while let (Some(held), Some(left)) = (now.held(), limit.checked_sub(since.elapsed())) {
            now = self.wait(now, held.min(left));
        }
        self.count(now)
    }

    /// Begins with nothing beside it, for a turn of at most `limit`; or, if that does not come within `limit`, beside what
    /// still runs. The turns of others do not count towards that.
    pub(crate) fn begin_alone(&'static self, limit: Duration) -> (Running, Option<Turn>) {
        let mut now = self.now();
        now.waiting += 1;
        let mut since = Instant::now();
        let alone = loop {
            if let Some(turn) = now.turn() {
                now = self.wait(now, turn);
                since = Instant::now();
            } else if now.running == 0 {
                break true;
            } else if let Some(left) = limit.checked_sub(since.elapsed()) {
                now = self.wait(now, left);
            } else {
                break false;
            }
        };
        now.waiting -= 1;
        let turn = alone.then(|| Turn {
            service: self,
            until: Instant::now() + limit,
        });
        if let Some(turn) = &turn {
            now.alone = Some(turn.until);
        }
        // Those that waited see that they need not, or for how long.
        self.changed.notify_all();
        (self.count(now), turn)
    }

    fn count(&'static self, mut now: MutexGuard<'_, Now>) -> Running {
        now.running += 1;
        now.begun += 1;
        Running {
            service: self,
            joined: now.running > 1,
            number: now.begun,
        }
    }

    /// Begins the compile of the pipeline that the calling thread makes ([`settle`]). It waits, and holds others back, for
    /// at most `limit`. The turn is for whoever waits for the compile, which may go on after it was given up.
    pub(crate) fn compile(&'static self, limit: Duration) -> (Compile, Option<Turn>) {
        let (alone, beside) = MAKING.with_borrow(|making| match making {
            Some(making) => (making.alone, making.beside.clone()),
            None => Default::default(),
        });
        let (running, turn) = if alone {
            self.begin_alone(limit)
        } else {
            (self.begin(limit), None)
        };
        (Compile { running, beside }, turn)
    }
}

impl Compile {
    /// It ended with `made`. Whether that says that this pipeline, and no other, crashes the compiler.
    pub(crate) fn ended<T>(self, made: &Result<T, String>) -> bool {
        // Whether anything else ran at any time since it began.
        let beside = self.running.joined || self.running.service.now().begun != self.running.number;
        self.beside.store(beside, Ordering::Relaxed);
        crashed(made) && !beside
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.service.now().running -= 1;
        self.service.changed.notify_all();
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut now = self.service.now();
        if now.alone == Some(self.until) {
            now.alone = None;
        }
        drop(now);
        self.service.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::Ordering::SeqCst;
    use std::sync::mpsc;

    const LONG: Duration = Duration::from_secs(5);
    const SHORT: Duration = Duration::from_millis(50);

    fn service() -> &'static Service {
        Box::leak(Box::new(Service::new()))
    }

    fn crash() -> Result<u8, String> {
        Err(
            "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED"
                .into(),
        )
    }

    /// Makes a pipeline: its compiles end with `ends`, one each time it is made, and `beside` runs during the first. What
    /// came of it, how often it was made and whether it was found guilty.
    fn made(
        service: &'static Service,
        limit: Duration,
        ends: &[Result<u8, String>],
        beside: impl Fn(),
    ) -> (Result<u8, String>, usize, bool) {
        let (times, guilty) = (Cell::new(0), Cell::new(false));
        let made = settle(|| {
            let (compile, _turn) = service.compile(limit);
            times.set(times.get() + 1);
            if times.get() == 1 {
                beside();
            }
            let made = ends[times.get() - 1].clone();
            guilty.set(compile.ended(&made) || guilty.get());
            made
        });
        (made, times.get(), guilty.get())
    }

    #[test]
    fn a_crash_with_nothing_beside_it_is_the_pipelines_own_at_once() {
        let service = service();
        let alone = |ends: &[_]| made(service, LONG, ends, || ());
        assert_eq!(alone(&[crash()]), (crash(), 1, true));
        // What ran before or after it is no company.
        assert_eq!(alone(&[Ok(1)]), (Ok(1), 1, false));
        assert_eq!(alone(&[crash()]), (crash(), 1, true));
    }

    #[test]
    fn a_crash_beside_others_is_decided_by_making_it_alone() {
        let service = service();
        let meanwhile = || drop(service.begin(LONG));
        assert_eq!(
            made(service, LONG, &[crash(), Ok(1)], meanwhile),
            (Ok(1), 2, false),
            "another's crash"
        );
        assert_eq!(
            made(service, LONG, &[crash(), crash()], meanwhile),
            (crash(), 2, true),
            "its own"
        );
        // One that was there before it, and ended while it ran.
        let before = Cell::new(Some(service.begin(LONG)));
        assert_eq!(
            made(service, LONG, &[crash(), Ok(1)], || drop(before.take())),
            (Ok(1), 2, false)
        );
        // An error that is no crash is the pipeline's, whoever ran beside it.
        let error = Err("no such function".to_string());
        assert_eq!(
            made(service, LONG, std::slice::from_ref(&error), meanwhile),
            (error, 1, false)
        );
    }

    #[test]
    fn it_waits_for_those_that_run_and_holds_new_ones_back() {
        let service = service();
        let other = service.begin(LONG);
        let (other_runs, new_runs) = (AtomicBool::new(true), AtomicBool::new(false));
        std::thread::scope(|s| {
            let (new_runs, other_runs) = (&new_runs, &other_runs);
            s.spawn(move || {
                let since = Instant::now();
                while !service.held() {
                    assert!(since.elapsed() < LONG, "it never asked to be alone");
                    std::thread::yield_now();
                }
                s.spawn(move || {
                    let _new = service.begin(LONG);
                    new_runs.store(true, SeqCst);
                });
                std::thread::sleep(SHORT);
                assert!(!new_runs.load(SeqCst), "it has asked to be alone");
                other_runs.store(false, SeqCst);
                drop(other);
            });
            let made = made(service, LONG, &[crash(), Ok(1)], || ());
            assert_eq!(made, (Ok(1), 2, false));
            assert!(!other_runs.load(SeqCst), "it was alone");
        });
        assert!(new_runs.load(SeqCst), "the new one goes on afterwards");

        let (compile, turn) = service.begin_alone(LONG);
        std::thread::scope(|s| {
            let new = s.spawn(|| drop(service.begin(LONG)));
            std::thread::sleep(SHORT);
            assert!(!new.is_finished(), "and it stays alone");
            drop((turn, compile));
        });
    }

    #[test]
    fn several_take_turns() {
        let service = service();
        let all_run = std::sync::Barrier::new(8);
        let turn = Mutex::new(());
        std::thread::scope(|s| {
            for n in 0..8 {
                let (all_run, turn) = (&all_run, &turn);
                s.spawn(move || {
                    let ends = if n == 3 {
                        [crash(), crash()]
                    } else {
                        [crash(), Ok(1)]
                    };
                    let times = Cell::new(0);
                    let made = settle(|| {
                        let (compile, _turn) = service.compile(LONG);
                        times.set(times.get() + 1);
                        if times.get() == 1 {
                            all_run.wait();
                            assert!(!compile.ended(&ends[0]));
                            return ends[0].clone();
                        }
                        let _alone = turn.try_lock().expect("one at a time");
                        std::thread::sleep(Duration::from_millis(5));
                        assert_eq!(compile.ended(&ends[1]), n == 3);
                        ends[1].clone()
                    });
                    assert_eq!(made, ends[1]);
                });
            }
        });
    }

    #[test]
    fn nobody_waits_longer_than_the_limit_and_then_nothing_is_decided() {
        let service = service();
        let endless = service.begin(LONG);
        assert_eq!(
            made(service, SHORT, &[crash(), crash()], || ()),
            (crash(), 2, false),
            "it was not alone"
        );
        assert_eq!(
            made(service, SHORT, &[crash(), Ok(1)], || ()),
            (Ok(1), 2, false),
            "but may be made"
        );
        drop(endless);

        let _alone = service.begin_alone(LONG);
        let asked = Instant::now();
        let (new, _) = service.compile(SHORT);
        assert!(
            (SHORT..LONG / 2).contains(&asked.elapsed()),
            "a new one waits, and not for ever"
        );
        assert!(!new.ended(&crash()), "it ran beside that one");
    }

    /// A first start lets a compile take ten minutes, or as long as it needs, and Metal may never answer.
    #[test]
    fn a_turn_ends_at_its_limit_too() {
        let service = service();
        let times = Cell::new(0);
        let made = settle(|| {
            times.set(times.get() + 1);
            let (compile, _turn) = service.compile(SHORT);
            let asked = Instant::now();
            drop(service.begin(LONG));
            if times.get() == 2 {
                assert!(
                    (SHORT / 2..LONG / 2).contains(&asked.elapsed()),
                    "it waits for the turn's end"
                );
                let asked = Instant::now();
                drop(service.begin_alone(SHORT));
                assert!(
                    asked.elapsed() < LONG / 2,
                    "the next that has to be alone waits no longer either"
                );
                let asked = Instant::now();
                drop(service.begin(LONG));
                assert!(
                    asked.elapsed() < LONG / 2,
                    "and nothing is held back any more"
                );
            }
            assert!(!compile.ended(&crash()), "others ran beside it");
            crash()
        });
        assert_eq!((made, times.get()), (crash(), 2));
    }

    #[test]
    fn a_turn_past_its_limit_does_not_end_the_next_one() {
        let service = service();
        let (compile, turn) = service.begin_alone(Duration::ZERO);
        drop(compile);
        let (_next, next_turn) = service.begin_alone(LONG);
        drop(turn);
        assert!(service.held(), "the next one is alone");
        drop(next_turn);
        assert!(!service.held());
    }

    /// A compile goes on after the pipeline was given up ([`crate::archive`]'s limit), and is company until it ends.
    /// Given up in its turn, it holds nothing back.
    #[test]
    fn a_compile_that_is_given_up_still_runs() {
        let service = service();
        let (compile, left) = mpsc::channel();
        let times = Cell::new(0);
        let given_up = settle(|| {
            let (this, _turn) = service.compile(LONG);
            times.set(times.get() + 1);
            if times.get() == 1 {
                drop(service.begin(LONG));
                this.ended(&crash());
                return crash();
            }
            compile.send(this).unwrap();
            Err("took too long".into())
        });
        assert_eq!((given_up, times.get()), (Err("took too long".into()), 2));
        let still_runs = left.recv().unwrap();
        let asked = Instant::now();
        drop(service.begin(LONG));
        assert_eq!(
            made(service, SHORT, &[crash(), crash()], || ()),
            (crash(), 2, false)
        );
        assert!(asked.elapsed() < LONG / 2, "nobody waits for it");
        drop(still_runs);
        assert_eq!(
            made(service, SHORT, &[crash()], || ()),
            (crash(), 1, true),
            "nothing is left behind"
        );
    }

    /// Most pipelines come from the archive in milliseconds.
    #[test]
    fn one_that_needs_no_compile_waits_for_nobody() {
        let service = service();
        let _alone = service.begin_alone(LONG);
        let asked = Instant::now();
        assert_eq!(settle(|| Ok(1)), Ok(1));
        assert!(asked.elapsed() < LONG / 2);
    }
}

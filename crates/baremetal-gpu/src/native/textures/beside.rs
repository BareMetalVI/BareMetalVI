//! `BAREMETAL_SYNC_BESIDE`: the textures of a submission are read and uploaded while its work is put together.
//!
//! The submit thread waited for the last texture before it began with the work. No CPU step of the work needs what a texture
//! holds, only the GPU does. So a thread of its own reads, detiles and uploads them ([`Title::start_beside`]), the submit thread
//! waits before the work goes to the GPU ([`wait`]), and what was read is booked after it ([`Title::finish_beside`]).
//!
//! All of it happens under one hold of the title lock: no other thread sends work or changes a texture meanwhile. The submit
//! thread does itself, so only textures go along that none of its steps looks at or loads ([`Title::beside`]). One that changed
//! all the same is read whole at the next sync.
//!
//! `verify` syncs all before the work, as without the switch, and counts the textures that would have gone along and changed
//! before the work went (`sync_beside_changed`, must stay 0).

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use baremetal_backend::resources::ResourceBackend;
use baremetal_core::fast_hash::{HashMap, HashSet};
use baremetal_metal::frame_time::{Metric, Timer, count};
use baremetal_metal::gfx::{UPLOADS_BESIDE, UploadTarget, upload_target};
use baremetal_metal::metal::Metal;

use super::super::content_hash::Hash;
use super::{
    Job, PendingSyncApply, PendingUpload, Prepared, Ready, SyncCost, Title, Tracked, at_use, watch,
};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    On,
    Verify,
}

fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = tests::FORCED.get() {
        return mode;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    match *MODE.get_or_init(|| match &*baremetal_core::switches::SYNC_BESIDE.value() {
        "1" => Mode::On,
        "verify" => Mode::Verify,
        _ => Mode::Off,
    }) {
        Mode::On if !super::super::ab::Switch::SyncBeside.enabled(true) => Mode::Off,
        mode => mode,
    }
}

pub(in crate::native) fn on() -> bool {
    mode() != Mode::Off
}

/// What the thread made of the jobs.
#[derive(Default)]
struct Done {
    uploads: Vec<PendingUpload>,
    unchanged: Vec<Ready>,
    took: std::time::Duration,
}

/// Where it goes, with whether the thread is through: `None` then if it panicked.
#[derive(Default)]
struct Slot {
    done: Mutex<(bool, Option<Done>)>,
    ready: Condvar,
}

type Work = (Arc<Slot>, Vec<Job>, HashMap<usize, UploadTarget>);

/// A texture as it was when the thread got it.
struct Known {
    key: usize,
    serial: u64,
    last: Option<Hash>,
    texture: usize,
}

impl Known {
    fn of<B: ResourceBackend>(key: usize, t: &Tracked<B>) -> Self {
        Self {
            key,
            serial: t.serial,
            last: t.last,
            texture: Rc::as_ptr(&t.texture) as usize,
        }
    }

    fn is<B: ResourceBackend>(&self, t: &Tracked<B>) -> bool {
        let now = Self::of(self.key, t);
        (now.serial, now.last, now.texture) == (self.serial, self.last, self.texture)
            && !t.kept_from_memory()
    }
}

thread_local! {
    /// The submit thread's: what is under way, and its textures. With `verify` only those.
    static UNDER_WAY: RefCell<(Option<Arc<Slot>>, Vec<Known>)> = const { RefCell::new((None, Vec::new())) };
}

/// The thread, started on first use; `None` if it could not start.
fn thread() -> Option<&'static Sender<Work>> {
    static THREAD: OnceLock<Option<Sender<Work>>> = OnceLock::new();
    THREAD
        .get_or_init(|| {
            let (send, take) = channel::<Work>();
            let run = move || {
                super::helpers::take_own();
                for (slot, jobs, targets) in take {
                    let done = catch_unwind(AssertUnwindSafe(|| read(jobs, &targets))).ok();
                    UPLOADS_BESIDE.fetch_sub(1, Ordering::AcqRel);
                    *slot.done.lock().unwrap_or_else(|e| e.into_inner()) = (true, done);
                    slot.ready.notify_all();
                }
            };
            std::thread::Builder::new()
                .name("baremetal texture sync".into())
                .spawn(run)
                .ok()
                .map(|_| send)
        })
        .as_ref()
}

fn read(jobs: Vec<Job>, targets: &HashMap<usize, UploadTarget>) -> Done {
    #[cfg(test)]
    std::thread::sleep(std::time::Duration::from_millis(
        tests::DELAY.load(Ordering::Relaxed),
    ));
    let mut out = Done::default();
    for batch in super::batches(jobs) {
        let prepared = super::prepare(&batch);
        out.took += prepared.took;
        let mut uploads = Vec::new();
        for mut r in prepared.ready {
            let Some((levels, detiled_mips, detiled)) = r.levels.take() else {
                out.unchanged.push(r);
                continue;
            };
            uploads.push(PendingUpload {
                target: targets[&r.key].clone(),
                levels,
                key: r.key,
                serial: r.serial,
                hash: r.hash,
                r_probe: r.probe,
                unreadable: r.unreadable,
                blank: r.blank,
                detiled_mips,
                detiled,
                comparison: r.comparison,
            });
        }
        super::upload_all(&uploads);
        uploads.iter_mut().for_each(|u| u.levels = Vec::new());
        out.uploads.append(&mut uploads);
    }
    out
}

/// Waits until the textures of this thread's submission are uploaded: before its work goes to the GPU.
pub(in crate::native) fn wait() {
    UNDER_WAY.with_borrow(|(slot, _)| {
        let Some(slot) = slot else { return };
        let mut done = slot.done.lock().unwrap_or_else(|e| e.into_inner());
        if done.0 {
            return;
        }
        let _wait = Timer::new(Metric::SyncBesideWait);
        while !done.0 {
            done = slot.ready.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    });
}

/// `keys` without those under way, which the submission's work gets anyway: read again here, the older content could come last.
pub(super) fn leave_out(keys: &mut Vec<usize>) {
    UNDER_WAY.with_borrow(|(slot, known)| {
        if slot.is_none() {
            return;
        }
        keys.retain(|key| {
            let ours = known.iter().any(|k| k.key == *key);
            if ours {
                count(Metric::SyncBesideChanged, 1);
                watch(|w| w.dirty.insert(*key));
            }
            !ours
        });
    });
}

/// To verify, right before the work goes: counts the textures that changed since the sync.
pub(in crate::native) fn check<B: ResourceBackend>(textures: &super::Textures<B>) {
    UNDER_WAY.with_borrow_mut(|(slot, known)| {
        if slot.is_none() {
            let changed = known
                .drain(..)
                .filter(|k| textures.get(&k.key).is_none_or(|t| !k.is(t)))
                .count();
            count(Metric::SyncBesideChanged, changed as u64);
        }
    });
}

impl Title<Metal> {
    /// `jobs` in those to do before the work and those that can go beside it: not first uploads, nor what is empty, waits to
    /// be shown or is compared again before the work, nor what the GPU writes (`written`: by this submission), nor two of one
    /// host texture. None goes beside while lists are held, which go to the GPU in their own time.
    pub(in crate::native) fn beside(
        &self,
        jobs: Vec<Job>,
        written: &HashSet<usize>,
    ) -> (Vec<Job>, Vec<Job>) {
        if !on() || jobs.is_empty() || self.holds() {
            return (jobs, Vec::new());
        }
        let written: HashSet<usize> = (written.iter())
            .map(|&key| self.owner_of(key))
            .map(|key| self.sharing_object(key).unwrap_or(key))
            .collect();
        let mut named: HashMap<usize, usize> = HashMap::default();
        for t in jobs.iter().filter_map(|j| self.textures.get(&j.key)) {
            *named.entry(upload_target(&t.texture).ptr_id()).or_default() += 1;
        }
        jobs.into_iter().partition(|j| {
            !self.textures.get(&j.key).is_some_and(|t| {
                t.serial == j.serial
                    && t.last.is_some()
                    && t.last == j.last
                    && !t.kept_from_memory()
                    && super::loaded::from_memory_alone(t)
                    && !t.blank
                    && t.uploaded_mips != 0
                    && !self.blank_share.shares(j.key)
                    && !self.empty.contains_key(&j.key)
                    && !self.grown.contains(&j.key)
                    && !self.unloaded.contains(&j.key)
                    && !(at_use::rests() && at_use::small_linear(t))
                    && !written.contains(&j.key)
                    && named[&upload_target(&t.texture).ptr_id()] == 1
            })
        })
    }

    /// Hands `jobs` of [`Self::beside`] to the thread. Under the hold of the title lock that the work is sent under.
    pub(in crate::native) fn start_beside(&mut self, jobs: Vec<Job>, written: &HashSet<usize>) {
        self.finish_beside();
        if jobs.is_empty() {
            return;
        }
        if mode() == Mode::Verify {
            let keys: Vec<usize> = jobs.iter().map(|j| j.key).collect();
            count(Metric::SyncBeside, keys.len() as u64);
            self.sync(jobs);
            let known = keys
                .iter()
                .filter_map(|&key| Some(Known::of(key, self.textures.get(&key)?)))
                .collect();
            UNDER_WAY.set((None, known));
            return;
        }
        // Again: the lock was let go since.
        let (mut before, mut jobs) = self.beside(jobs, written);
        let thread = thread();
        if thread.is_none() {
            before.append(&mut jobs);
        }
        if !before.is_empty() {
            self.sync(before);
        }
        let Some(thread) = thread.filter(|_| !jobs.is_empty()) else {
            return;
        };
        count(Metric::SyncBeside, jobs.len() as u64);
        let of = |j: &Job| (j.key, &self.textures[&j.key]);
        let known = jobs
            .iter()
            .map(of)
            .map(|(key, t)| Known::of(key, t))
            .collect();
        let targets = jobs
            .iter()
            .map(of)
            .map(|(key, t)| (key, upload_target(&t.texture)))
            .collect();
        let slot = Arc::new(Slot::default());
        UPLOADS_BESIDE.fetch_add(1, Ordering::AcqRel);
        UNDER_WAY.set((Some(slot.clone()), known));
        thread
            .send((slot, jobs, targets))
            .expect("the thread ends with the process");
    }

    /// Books what the thread read, once the work has gone.
    pub(in crate::native) fn finish_beside(&mut self) {
        wait();
        let (Some(slot), known) = UNDER_WAY.take() else {
            return;
        };
        let started = Instant::now();
        let done = slot.done.lock().unwrap_or_else(|e| e.into_inner()).1.take();
        if done.is_none() {
            tracing::error!(
                textures = known.len(),
                "the texture sync beside the work panicked; its textures are read again"
            );
        }
        let failed = done.is_none();
        let mut done = done.unwrap_or_default();
        let mut again = HashSet::default();
        for k in &known {
            let t = self.textures.get_mut(&k.key);
            if !failed && t.as_ref().is_some_and(|t| k.is(t)) {
                continue;
            }
            count(Metric::SyncBesideChanged, 1);
            again.insert(k.key);
            // What the copy holds now is not known.
            if let Some(t) = t.filter(|t| t.serial == k.serial && !t.kept_from_memory()) {
                t.last = None;
                self.unloaded.insert(k.key);
            }
        }
        done.uploads.retain(|u| !again.contains(&u.key));
        done.unchanged.retain(|r| !again.contains(&r.key));
        let none = self.begin_sync_apply(Prepared {
            ready: done.unchanged,
            took: done.took,
        });
        debug_assert!(!none.has_uploads());
        self.finish_sync_apply(PendingSyncApply {
            uploads: done.uploads,
            read: Vec::new(),
            cost: SyncCost::default(),
            started,
        });
    }
}

/// For the tests of `texture_tests.rs`, which have a title with a device.
#[cfg(test)]
pub(in crate::native) mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    thread_local! {
        pub(super) static FORCED: Cell<Option<super::Mode>> = const { Cell::new(None) };
    }
    /// Milliseconds the thread sleeps before it reads.
    pub(super) static DELAY: AtomicU64 = AtomicU64::new(0);

    /// On for this thread, with a slow reader, until it is dropped.
    pub(in crate::native) struct Slow;

    pub(in crate::native) fn slow() -> Slow {
        FORCED.set(Some(super::Mode::On));
        DELAY.store(100, Ordering::Relaxed);
        Slow
    }

    pub(in crate::native) fn load_again(t: &mut super::Title<super::Metal>, key: usize) {
        t.load_now(vec![key]);
    }

    pub(in crate::native) fn change(t: &mut super::Title<super::Metal>, key: usize) {
        t.textures.get_mut(&key).unwrap().last = None;
    }

    impl Drop for Slow {
        fn drop(&mut self) {
            FORCED.set(None);
            DELAY.store(0, Ordering::Relaxed);
        }
    }
}

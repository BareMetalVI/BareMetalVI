//! Memory-value waits made on the GPU (`BAREMETAL_GPU_VALUE_WAITS`, #1068).
//!
//! The title's queues wait for each other through words in title memory: a list writes a value at
//! the bottom of the pipe ([`super::list::NativeList::write_value`]) and a list of another queue
//! waits until the word is at least that value (`Wait32/64BitValueX`, greater-or-equal, whole
//! word). Held on the CPU, each such wait is a round trip: the producer's command buffer
//! completes, the pump reads memory, and only then is the consumer committed. With many of them a
//! frame, neither the host thread nor the GPU is busy for much of the frame (#1068).
//!
//! Here a word that a greater-or-equal wait reads becomes a slot: a backend fence, at the value
//! memory holds when the word is first seen. Each list that writes the word signals the fence with
//! the value after its own command buffer (`title.rs` ends a piece after such a list), so a wait
//! for a value that a submitted list writes is made on the GPU and its consumer is committed at
//! once ([`ValueWaits::can_wait_on_gpu`]). Every other wait holds on the CPU as before.
//!
//! The CPU side runs once a pump ([`ValueWaits::check`]): a GPU wait whose value shows in memory
//! without a signal (a CPU write, or a write made before the word became a slot) signals its fence
//! from the CPU; one that sees no value for [`LIMIT`] is released from the CPU and logged as an
//! error. shortcut (#1068): host policy, not console behaviour (a console wait never gives up),
//! since a GPU wait that never ends stops its queue for good where a held one only holds.

use crate::hold::ValueWait;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// D3D12 `GREATER_EQUAL`, the only comparison a fence wait can make.
const GREATER_EQUAL: u32 = 7;
/// At most this many words become slots.
const SLOTS_MAX: usize = 4096;
/// At most this many GPU waits open at once: past it a wait holds on the CPU, which also stops its
/// queue from committing more. Each waiting command buffer keeps its resources until it runs; on a
/// 24 GB Mac 76 were in flight at once without a cap, and the footprint grew by about 1.5 GB.
const OPEN_MAX: usize = 24;
/// A GPU wait that sees neither its fence nor memory reach the value for this long is released.
const LIMIT: Duration = Duration::from_secs(20);

/// `BAREMETAL_GPU_VALUE_WAITS`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::GPU_VALUE_WAITS.on())
}

/// Whether a wait compares the whole word (`bytes` 4 or 8) with greater-or-equal.
fn fence_like(w: &ValueWait) -> bool {
    let whole = match w.bytes {
        8 => w.mask == u64::MAX,
        4 => w.mask & 0xFFFF_FFFF == 0xFFFF_FFFF,
        _ => false,
    };
    whole && w.comparison == GREATER_EQUAL
}

/// A memory word waited on, as a fence.
struct Slot<F> {
    fence: Rc<F>,
    bytes: u8,
    /// The last value a submitted list wrote, or what memory held when the word became a slot.
    last: u64,
    /// Every list write so far went up; one that did not turns the GPU waits off for the word.
    rising: bool,
    /// A list write has signalled the fence: only then is a wait made on the GPU.
    signalled: bool,
}

/// Where a greater-or-equal wait on a slot is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Serve {
    /// On the GPU: the producer is GPU work already submitted.
    Gpu,
    /// On the CPU against memory: the word's writes went back or none signalled the fence yet,
    /// or the fence already reached the value.
    Cpu,
    /// On the CPU, tried again at each pump: no submitted list writes the value yet.
    Unsubmitted,
}

/// [`Serve`] for a wait for `reference` on a slot whose writes so far rose (`rising`), one of which
/// signalled its fence (`signalled`), the last submitted one writing `last`; `completed` reads the
/// fence. A wait for a value that only a later list or a CPU write gives would wait on the GPU for
/// CPU work, and a long CPU stall (a pipeline compile in a new area) outlives the GPU watchdog. A
/// fence at or past the reference while memory may have gone back (the title restarting a counter
/// from the CPU) would let the wait through before the work it orders: memory decides then.
fn serve(
    rising: bool,
    signalled: bool,
    last: u64,
    reference: u64,
    completed: impl FnOnce() -> u64,
) -> Serve {
    if !(rising && signalled) {
        return Serve::Cpu;
    }
    if completed() >= reference {
        Serve::Cpu
    } else if reference > last {
        Serve::Unsubmitted
    } else {
        Serve::Gpu
    }
}

/// A wait given to the GPU, until its fence or memory shows the value.
struct Open<F> {
    address: u64,
    bytes: u8,
    mask: u64,
    reference: u64,
    fence: Rc<F>,
    since: Instant,
}

/// The slots and the open GPU waits of a title, generic over the backend's fence.
pub(super) struct ValueWaits<F> {
    slots: HashMap<u64, Slot<F>>,
    open: Vec<Open<F>>,
    /// Waits made on the GPU, paid from the CPU, released after [`LIMIT`], and kept on the CPU
    /// because no submitted list writes their value yet: counts for the log.
    made: u64,
    paid: u64,
    released: u64,
    unsubmitted: std::cell::Cell<u64>,
}

impl<F> Default for ValueWaits<F> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
            open: Vec::new(),
            made: 0,
            paid: 0,
            released: 0,
            unsubmitted: std::cell::Cell::new(0),
        }
    }
}

impl<F> ValueWaits<F> {
    /// The word `w` reads becomes a slot, at the value memory holds now (`now`); `make` makes a
    /// fence at a value. A word that is a slot already, a wait that is not greater-or-equal on a
    /// whole word, or a full table: nothing.
    pub(super) fn note(
        &mut self,
        w: &ValueWait,
        now: Option<u64>,
        make: impl FnOnce(u64) -> Option<F>,
    ) {
        if !fence_like(w) || self.slots.contains_key(&w.address) || self.slots.len() >= SLOTS_MAX {
            return;
        }
        let now = now.map_or(0, |v| v & w.mask);
        match make(now) {
            Some(fence) => {
                let slot = Slot {
                    fence: Rc::new(fence),
                    bytes: w.bytes,
                    last: now,
                    rising: true,
                    signalled: false,
                };
                self.slots.insert(w.address, slot);
            }
            None => {
                tracing::warn!("a value wait's fence could not be made; its waits hold on the CPU")
            }
        }
    }

    /// Whether `w`, which does not hold yet, can wait on the GPU now; `completed` reads a fence.
    pub(super) fn can_wait_on_gpu(&self, w: &ValueWait, completed: impl FnOnce(&F) -> u64) -> bool {
        if !fence_like(w) || self.open.len() >= OPEN_MAX {
            return false;
        }
        let Some(s) = self.slots.get(&w.address).filter(|s| s.bytes == w.bytes) else {
            return false;
        };
        match serve(s.rising, s.signalled, s.last, w.reference, || {
            completed(&s.fence)
        }) {
            Serve::Gpu => true,
            Serve::Cpu => false,
            Serve::Unsubmitted => {
                let n = self.unsubmitted.get() + 1;
                self.unsubmitted.set(n);
                if n == 1 || n % 20_000 == 0 {
                    tracing::info!(
                        held = n,
                        "memory-value waits kept on the CPU until a submitted list writes their value"
                    );
                }
                false
            }
        }
    }

    /// The fence signals of a list's value writes (`(address, bytes, value)` in order) at slot
    /// words, for the end of the list's command buffer. A write that does not go up turns the
    /// GPU waits of its word off once the word has been signalled: memory decides from then on.
    pub(super) fn writes(&mut self, value_writes: &[(u64, u8, u64)]) -> Vec<(Rc<F>, u64)> {
        let mut out = Vec::new();
        for &(address, bytes, value) in value_writes {
            let Some(s) = self.slots.get_mut(&address) else {
                continue;
            };
            if !s.rising || s.bytes != bytes {
                continue;
            }
            if value <= s.last {
                if s.signalled {
                    s.rising = false;
                }
                continue;
            }
            s.last = value;
            s.signalled = true;
            out.push((s.fence.clone(), value));
        }
        out
    }

    /// The fence waits for `waits`, which the hold queue gave to the GPU; each is open until
    /// [`Self::check`] sees it done.
    pub(super) fn gpu_waits(&mut self, waits: &[ValueWait]) -> Vec<(Rc<F>, u64)> {
        let now = Instant::now();
        let mut out = Vec::new();
        for w in waits {
            let Some(s) = self.slots.get(&w.address) else {
                continue;
            };
            out.push((s.fence.clone(), w.reference));
            self.open.push(Open {
                address: w.address,
                bytes: w.bytes,
                mask: w.mask,
                reference: w.reference,
                fence: s.fence.clone(),
                since: now,
            });
            self.made += 1;
            if self.made == 1 || self.made % 20_000 == 0 {
                tracing::info!(
                    made = self.made,
                    slots = self.slots.len(),
                    open = self.open.len(),
                    "memory-value waits made on the GPU so far"
                );
            }
        }
        out
    }

    /// The CPU side, once a pump: a GPU wait whose fence reached its value is done; one whose value
    /// is in memory without a signal is signalled from here; one that sees neither for [`LIMIT`] is
    /// released from here and logged as an error. `read` reads title memory, `completed` and
    /// `signal` read and set a fence from the CPU.
    pub(super) fn check(
        &mut self,
        read: impl Fn(u64, u8) -> Option<u64>,
        completed: impl Fn(&F) -> u64,
        signal: impl Fn(&F, u64),
    ) {
        if self.open.is_empty() {
            return;
        }
        let (mut paid, mut released) = (0, 0);
        self.open.retain(|w| {
            if completed(&w.fence) >= w.reference {
                return false;
            }
            match read(w.address, w.bytes).map(|v| v & w.mask) {
                Some(v) if v >= w.reference => {
                    signal(&w.fence, v);
                    paid += 1;
                    false
                }
                _ if w.since.elapsed() >= LIMIT => {
                    signal(&w.fence, w.reference);
                    released += 1;
                    tracing::error!(
                        address = format!("{:#x}", w.address),
                        reference = w.reference,
                        "GPU value wait: no value after {LIMIT:?}; released from the CPU"
                    );
                    false
                }
                _ => true,
            }
        });
        if paid > 0 {
            let before = self.paid;
            self.paid += paid;
            if before == 0
                || before.count_ones() != self.paid.count_ones() && self.paid.is_power_of_two()
            {
                tracing::info!(
                    paid = self.paid,
                    "GPU value waits: value in memory without a signal, signalled from the CPU"
                );
            }
        }
        self.released += released;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn ge(address: u64, reference: u64) -> ValueWait {
        ValueWait {
            address,
            bytes: 8,
            comparison: GREATER_EQUAL,
            reference,
            mask: u64::MAX,
        }
    }

    #[test]
    fn a_wait_goes_to_the_gpu_only_when_submitted_work_writes_its_value() {
        // Not signalled yet, or a word that went back: the CPU.
        assert_eq!(serve(true, false, 5, 3, || 0), Serve::Cpu);
        assert_eq!(serve(false, true, 5, 3, || 0), Serve::Cpu);
        // The fence already reached the value: memory decides on the CPU.
        assert_eq!(serve(true, true, 5, 3, || 3), Serve::Cpu);
        // No submitted list writes the value yet.
        assert_eq!(serve(true, true, 5, 9, || 0), Serve::Unsubmitted);
        // A submitted list writes it and the fence is below it: the GPU.
        assert_eq!(serve(true, true, 5, 5, || 4), Serve::Gpu);
    }

    #[test]
    fn only_greater_or_equal_waits_on_a_whole_word_are_fence_like() {
        assert!(fence_like(&ge(0x100, 1)));
        assert!(fence_like(&ValueWait {
            bytes: 4,
            mask: 0xFFFF_FFFF,
            ..ge(0x100, 1)
        }));
        assert!(!fence_like(&ValueWait {
            mask: 0xFF,
            ..ge(0x100, 1)
        }));
        assert!(!fence_like(&ValueWait {
            comparison: 3,
            ..ge(0x100, 1)
        }));
        assert!(!fence_like(&ValueWait {
            bytes: 2,
            mask: 0xFFFF,
            ..ge(0x100, 1)
        }));
    }

    #[test]
    fn a_slot_signals_rising_writes_and_its_waits_open_until_the_value_shows() {
        let mut v: ValueWaits<Cell<u64>> = ValueWaits::default();
        v.note(&ge(0x100, 3), Some(1), |now| Some(Cell::new(now)));
        // Before any list write signalled the slot, the wait holds on the CPU.
        assert!(!v.can_wait_on_gpu(&ge(0x100, 3), |f| f.get()));
        // A list writes 3, then 2 (went back: ignored, and the word's GPU waits stop).
        let signals = v.writes(&[(0x100, 8, 3), (0x200, 8, 7)]);
        assert_eq!(
            signals.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
            [3]
        );
        assert!(v.can_wait_on_gpu(&ge(0x100, 3), |f| f.get()));
        assert!(
            !v.can_wait_on_gpu(&ge(0x100, 4), |f| f.get()),
            "no submitted list writes 4 yet"
        );
        let waits = v.gpu_waits(&[ge(0x100, 3)]);
        assert_eq!((waits.len(), v.open.len()), (1, 1));
        // The GPU has not run it and memory does not show it: still open.
        v.check(|_, _| Some(1), |f| f.get(), |f, value| f.set(value));
        assert_eq!(v.open.len(), 1);
        // The value shows in memory without a signal: signalled from the CPU, done.
        v.check(|_, _| Some(3), |f| f.get(), |f, value| f.set(value));
        assert_eq!((v.open.len(), waits[0].0.get(), v.paid), (0, 3, 1));
        assert!(v.writes(&[(0x100, 8, 2)]).is_empty());
        assert!(
            !v.can_wait_on_gpu(&ge(0x100, 5), |f| f.get()),
            "a word that went back waits on the CPU"
        );
    }

    #[test]
    fn at_most_open_max_gpu_waits_are_open_at_once() {
        let mut v: ValueWaits<Cell<u64>> = ValueWaits::default();
        v.note(&ge(0x100, 1), Some(0), |now| Some(Cell::new(now)));
        v.writes(&[(0x100, 8, 1)]);
        for _ in 0..OPEN_MAX {
            assert!(v.can_wait_on_gpu(&ge(0x100, 1), |f| f.get()));
            v.gpu_waits(&[ge(0x100, 1)]);
        }
        assert!(!v.can_wait_on_gpu(&ge(0x100, 1), |f| f.get()));
    }
}

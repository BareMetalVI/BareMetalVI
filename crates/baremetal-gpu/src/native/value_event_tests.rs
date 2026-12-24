//! `BAREMETAL_VALUE_EVENTS` on the GPU itself.

use super::super::title::{Title, Wait};
use super::Pool;
use crate::native::list::NativeList;
use baremetal_backend::backend::ComputeBackend;
use baremetal_backend::resources::*;
use baremetal_metal::metal::Metal;
use std::time::{Duration, Instant};

const SLOW: usize = 0;
const FAST: usize = 8;
const WORD: usize = 64;
const OUT: usize = 128;

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(4), "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A list waits for a value of a queue that is held up (here behind an event the test raises), and
/// another queue, submitted later, writes its value meanwhile. The list copies what the first queue
/// writes before its value: with one event for all queues it is too early, with one a queue not.
#[test]
fn a_list_runs_after_the_queue_whose_value_it_waits_for() {
    for setting in [|| 0, || 1, || 2] as [fn() -> u8; 3] {
        let mut t = Title::new(Metal::new().unwrap(), Default::default());
        t.value_events = setting;
        t.set_texture_back(false);
        let pool = Pool::new(&t.host, 1);
        pool.write(0, &[0u8; 192]);
        // SAFETY: inside the pool; the GPU may write it meanwhile.
        let read = |at: usize| unsafe { std::ptr::read_volatile(pool.va(at) as *const u8) };

        // The host orders a queue from the first work on it that uses title memory.
        let mut first = NativeList::default();
        first.fill(pool.va(OUT), 4, 9);
        t.submit_synced(1, vec![(first, vec![])]);
        until("the first list is stuck", || read(OUT) == 9);
        let slow_queue = t.queue(1).unwrap();
        if t.host.backend.queue_commit_progress(&slow_queue).is_none() {
            eprintln!("skipped: without residency sets the host does not order its queues");
            return;
        }
        let gate = t.host.backend.create_fence(0).unwrap();
        let passed = t.host.backend.create_fence(0).unwrap();
        let held_up = PassSubmission {
            waits: &[(&gate, 1)],
            passes: &[],
            signals: &[(&passed, 1)],
        };
        t.host.backend.submit_passes(&slow_queue, &held_up).unwrap();

        let mut slow = NativeList::default();
        slow.fill(pool.va(WORD), 4, 7);
        slow.write_value(pool.va(SLOW), 1, 8);
        t.submit_synced(1, vec![(slow, vec![])]);
        let mut copy = NativeList::default();
        copy.copy_buffer_region(pool.va(OUT), pool.va(WORD), 4);
        let wait = Wait {
            address: pool.va(SLOW),
            bytes: 8,
            comparison: 7,
            reference: 1,
            mask: u64::MAX,
        };
        t.submit_synced(3, vec![(copy, vec![wait])]);
        t.signal_queue(3, 11, 0, 1); // behind the list: with it held, this would be too
        let mut fast = NativeList::default();
        fast.write_value(pool.va(FAST), 1, 8);
        t.submit_synced(2, vec![(fast, vec![])]);

        until("the fast queue is stuck", || read(FAST) == 1);
        std::thread::sleep(Duration::from_millis(50));
        let early = read(OUT) != 9;
        assert_eq!(read(SLOW), 0, "the slow queue is held up");
        assert_eq!(
            early,
            setting() == 0,
            "{}: the list ran before the queue it waits for",
            setting()
        );

        t.host.backend.signal(&gate, 1);
        until("the slow queue is stuck", || read(SLOW) == 1);
        until("the list is stuck", || t.try_wait(11, 0, 1));
        assert_eq!(read(OUT), if early { 0 } else { 7 }, "{}", setting());
    }
}

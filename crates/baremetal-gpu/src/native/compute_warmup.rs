//! Startup compute compilation. Keep Metal's queue bounded even when the
//! list of shaders is large. Each submitted compiler job copies its DXIL.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

// Keep the existing memory bound (#8). Refill vacancies without having
// to wait for the slowest pipeline in each group of 64.
const LIMIT: usize = 64;
const POLL: Duration = Duration::from_millis(10);

/// A round returns the jobs still compiling, successes and failures. It
/// drops completed, duplicate and unsupported inputs. All three count
/// towards progress, but only actual builds count towards successes.
pub(super) fn prepare<T>(
    shaders: Vec<T>,
    done: &AtomicUsize,
    mut round: impl FnMut(Vec<T>) -> Option<(Vec<T>, usize, usize)>,
    mut sleep: impl FnMut(Duration),
) -> (usize, usize) {
    let total = shaders.len();
    let mut queue = shaders.into_iter();
    let mut pending = Vec::with_capacity(LIMIT.min(total));
    let (mut made, mut failed) = (0, 0);

    loop {
        pending.extend(queue.by_ref().take(LIMIT - pending.len()));
        let submitted = pending.len();
        if submitted == 0 {
            break;
        }
        let Some((left, successes, errors)) = round(pending) else {
            break;
        };
        pending = left;
        made += successes;
        failed += errors;
        done.store(total - queue.len() - pending.len(), Ordering::Relaxed);

        // Don't keep rechecking almost the entire queue to fill just
        // one or two slots. Never sleep with the title lock held.
        if !pending.is_empty()
            && (queue.as_slice().is_empty()
                || pending.len() == submitted
                || LIMIT - pending.len() <= 4)
        {
            sleep(POLL);
        }
    }
    (made, failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_first_compile_does_not_hold_the_next_group_back() {
        let done = AtomicUsize::new(0);
        let mut round = 0;
        let mut sleeps = 0;
        let result = prepare(
            (0..2 * LIMIT).collect(),
            &done,
            |jobs| {
                round += 1;
                assert!(jobs.len() <= LIMIT);
                match round {
                    1 => {
                        assert_eq!(jobs, (0..LIMIT).collect::<Vec<_>>());
                        assert_eq!(done.load(Ordering::Relaxed), 0);
                        Some((vec![0], LIMIT - 1, 0))
                    }
                    2 => {
                        assert_eq!(jobs[0], 0);
                        assert_eq!(jobs[1..], (LIMIT..2 * LIMIT - 1).collect::<Vec<_>>());
                        assert_eq!(done.load(Ordering::Relaxed), LIMIT - 1);
                        Some((vec![0], LIMIT - 1, 0))
                    }
                    3 => {
                        assert_eq!(jobs, [0, 2 * LIMIT - 1]);
                        assert_eq!(done.load(Ordering::Relaxed), 2 * LIMIT - 2);
                        Some((vec![0], 1, 0))
                    }
                    4 => {
                        assert_eq!(jobs, [0]);
                        assert_eq!(done.load(Ordering::Relaxed), 2 * LIMIT - 1);
                        Some((vec![], 1, 0))
                    }
                    _ => panic!("unexpected retry"),
                }
            },
            |_| sleeps += 1,
        );
        assert_eq!((result, round, sleeps), ((2 * LIMIT, 0), 4, 1));
        assert_eq!(done.load(Ordering::Relaxed), 2 * LIMIT);
    }

    #[test]
    fn pending_and_skipped_jobs_are_not_counted_as_builds() {
        let done = AtomicUsize::new(0);
        let mut rounds = 0;
        let mut sleeps = 0;
        let result = prepare(
            vec![0, 1, 2, 3, 4],
            &done,
            |jobs| {
                rounds += 1;
                if rounds == 1 {
                    assert_eq!(jobs, [0, 1, 2, 3, 4]);
                    // One ready, one failed, one duplicate, one unsupported.
                    Some((vec![3], 1, 1))
                } else {
                    assert_eq!(jobs, [3]);
                    assert_eq!(done.load(Ordering::Relaxed), 4);
                    assert_eq!(rounds, 2);
                    Some((vec![], 0, 1))
                }
            },
            |_| sleeps += 1,
        );
        assert_eq!(result, (1, 2));
        assert_eq!(sleeps, 1);
        assert_eq!(done.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn no_progress_yields_and_a_missing_title_stops_the_loop() {
        use std::cell::Cell;
        let done = AtomicUsize::new(0);
        let slept = Cell::new(false);
        let result = prepare(
            (0..LIMIT + 7).collect(),
            &done,
            |jobs| {
                assert_eq!(jobs, (0..LIMIT).collect::<Vec<_>>());
                if slept.get() {
                    None
                } else {
                    Some((jobs, 0, 0))
                }
            },
            |interval| {
                assert!(!interval.is_zero());
                assert!(!slept.replace(true));
            },
        );
        assert!(slept.get());
        assert_eq!(result, (0, 0));
        assert_eq!(done.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn empty_input_skips_the_title_lock() {
        let done = AtomicUsize::new(0);
        assert_eq!(
            prepare(
                Vec::<usize>::new(),
                &done,
                |_| unreachable!(),
                |_| unreachable!()
            ),
            (0, 0)
        );
    }
}

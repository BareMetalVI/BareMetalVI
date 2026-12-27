use super::*;
use crate::metalfx_interpolate::tests::gpu;
use std::time::{Duration, Instant};

fn done(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
    let until = Instant::now() + Duration::from_secs(2);
    while cb.status() != MTLCommandBufferStatus::Completed && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    cb.status() == MTLCommandBufferStatus::Completed
}

/// Ours starts only after the title's copies, the title's next copies only after ours, and what a lost
/// command buffer owed is paid without taking an event back.
#[test]
fn the_two_queues_wait_for_each_other_and_a_lost_buffer_is_paid() {
    let Some((m, q)) = gpu() else { return };
    let mut side = Side::new(&m.dev).unwrap();
    let ours = side.buffer().unwrap();
    side.commit(&ours);
    let next = q.commandBuffer().unwrap();
    side.after_made(&next);
    next.commit();
    std::thread::sleep(Duration::from_millis(50));
    assert_ne!(
        ours.status(),
        MTLCommandBufferStatus::Completed,
        "the copies are not made yet"
    );
    assert_ne!(
        next.status(),
        MTLCommandBufferStatus::Completed,
        "the made picture is not done"
    );
    // The copies' command buffer is lost: its handler pays, and both go on.
    pay(&side.title, side.told + 1);
    side.told += 1;
    assert!(done(&ours) && done(&next));
    let copies = q.commandBuffer().unwrap();
    side.tell(&copies);
    copies.commit();
    assert!(done(&copies));
    pay(&side.title, 1);
    assert_eq!(
        (side.title.signaledValue(), side.made.signaledValue()),
        (2, 1)
    );
}

#[test]
fn time_beside_a_made_picture_counts_once_in_either_order() {
    let mut l = Lately {
        made: [0.0; 2],
        left: 0.0,
        title: [[0.0; 2]; 32],
        next: 0,
    };
    // One that ended before the made picture did, one that ran on past it, and one that shares its time.
    assert_eq!(l.title([8.0, 11.0]), 0.0);
    assert_eq!(l.made([10.0, 14.0]), 1.0);
    assert_eq!(l.title([13.0, 20.0]), 1.0);
    assert_eq!(l.title([10.0, 14.0]), 2.0);
    assert_eq!(l.title([10.0, 14.0]), 0.0);
    assert_eq!(l.made([30.0, 31.0]), 0.0);
}

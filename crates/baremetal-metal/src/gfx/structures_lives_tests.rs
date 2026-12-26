//! What is counted of bottom levels that a top level stops naming and names again.

use super::super::tests::{Bench, bottom, geometry, instance, top, triangle};
use super::*;

const TOP: u64 = 0xA000;
const LEVELS: [u64; 3] = [0xB000, 0xB100, 0xB200];

#[test]
fn levels_named_again_are_counted_by_what_became_of_their_inputs() {
    // Its sizes are those of levels that are built anew, so without the environment's `BAREMETAL_METAL_RT_REFIT`.
    refit::TEST_ON.set(Some(false));
    let Some(b) = Bench::new() else {
        return crate::msc::skip_or_fail("no GPU builds structures here");
    };
    b.metal.structures().unwrap().borrow_mut().lives = Some(Lives::default());
    refit::TEST_ON.set(None);
    let level = |k: usize, flags| {
        let vb = b.put(256 * k, &triangle(k as f32));
        bottom(LEVELS[k], flags, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)])
    };
    let name = |levels: &[u64]| {
        let named = levels.iter().map(|&at| instance([0.0; 3], 1, 0xFF, 0, at));
        b.submit(&[top(TOP, named.collect())]);
    };
    b.submit(&[level(0, 0), level(1, 0), level(2, ALLOW_UPDATE)]);
    // A copy is named in the place of the first, as the title compacts.
    let copy = LEVELS[0] + 1;
    b.submit(&[StructureOp::Copy {
        dest: copy,
        source: LEVELS[0],
    }]);
    for _ in 0..8 {
        name(&[copy, LEVELS[1], LEVELS[2]]);
    }
    for _ in 0..350 {
        name(&[0]);
    }
    let counted = || {
        let s = b.metal.structures().unwrap().borrow();
        let lives = s.lives.as_ref().unwrap();
        (lives.again, lives.ages(&s.map, s.frame))
    };
    let bytes = b.metal.structures().unwrap().borrow().map[&copy]
        .object
        .bytes;
    assert_eq!(
        counted(),
        ([[0; 5]; 3], [0, 0, 3 * bytes, 0, 0]),
        "held, and not named for 350 frames"
    );
    // The second one's corners make way for others.
    b.put(256, &triangle(7.0));
    name(&[copy, LEVELS[1], LEVELS[2]]);
    let (again, ages) = counted();
    assert_eq!(
        again,
        [[0; 5], [1, 0, 1, 0, 1], [0; 5]],
        "same, changed, updated, after over 300 frames"
    );
    assert_eq!(ages, [3 * bytes, 0, 0, 0, 0]);
    let [from, to] = SIZED[0].each_ref().map(|n| n.load(Relaxed));
    assert!(
        from >= 2 * bytes && to > 0 && to <= from,
        "{to} of {from} bytes compacted"
    );
}

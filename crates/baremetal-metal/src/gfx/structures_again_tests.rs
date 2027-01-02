//! Levels let go that a top level names again.

use super::super::tests::{
    Bench, Hit, MISS, bottom, geometry, in_the_console_s_formats, instance, strewn, top, triangle,
};
use super::*;
use baremetal_backend::structures::ALLOW_COMPACTION;

const TOP: u64 = 0xA000;
const LEVELS: u64 = 0xB000;

/// With `BAREMETAL_METAL_RT_LET_GO=1`, and with `BAREMETAL_METAL_RT_REFIT` only where it `refits`.
fn bench(refits: bool) -> Option<Bench> {
    refit::OFF_UNTIL.store(0, Relaxed);
    TEST_ON.set(true);
    refit::TEST_ON.set(Some(refits));
    let b = Bench::with(8 << 20);
    let on = |b: &Bench| b.metal.structures().unwrap().borrow().again.is_some();
    assert!(b.as_ref().is_none_or(on));
    refit::TEST_ON.set(None);
    TEST_ON.set(false);
    if b.is_none() {
        crate::msc::skip_or_fail("no GPU builds structures here");
    }
    b
}

/// Level `k` of `flags`: a triangle at depth `z`, its corners at a place of their own.
fn level(b: &Bench, k: u64, z: f32, flags: u32) -> StructureOp {
    let vb = b.put(256 * k as usize, &triangle(z));
    bottom(
        LEVELS + k,
        flags,
        vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)],
    )
}

/// A top level of `levels`, each four to the right of the one before by its number.
fn row(levels: impl IntoIterator<Item = u64>) -> StructureOp {
    let at = |k| {
        instance(
            [4.0 * k as f32, 0.0, 0.0],
            100 + k as u32,
            0xFF,
            0,
            LEVELS + k,
        )
    };
    top(TOP, levels.into_iter().map(at).collect())
}

/// What a ray at each of `levels` in [`row`] meets.
fn met(b: &Bench, levels: impl IntoIterator<Item = u64>) -> Vec<Hit> {
    let rays: Vec<_> = levels.into_iter().map(|k| [4.0 * k as f32, 0.0]).collect();
    b.trace(Some(TOP), &rays)
}

/// Lets go of what is unused but the level `keep`, as far as it can be built again.
fn rest(b: &Bench, keep: u64) {
    b.metal.structures().unwrap().borrow_mut().most = 1;
    // A round looks at what is old by then, so a level may have to wait for the one after.
    for _ in 0..2 * KEEP + 40 {
        b.submit(&[row([keep])]);
    }
}

/// The same, where that is all of it.
fn let_all_go_but(b: &Bench, keep: u64) {
    rest(b, keep);
    let s = b.metal.structures().unwrap().borrow();
    assert!(s.map.contains_key(&(LEVELS + keep)), "it is named");
    assert_eq!(s.map.len(), 2, "that level and the one naming it");
}

/// The title has a structure of its own once a level is built, and may write over what that was
/// built from: here the second level's corners before ours is let go, the third one's after.
#[test]
fn a_level_whose_corners_make_way_for_others_is_met_all_the_same() {
    let Some(b) = bench(false) else { return };
    b.submit(&[0, 1, 2, 3].map(|k| level(&b, k, k as f32, 0)));
    b.submit(&[row(0..4)]);
    let first = met(&b, 0..4);
    assert!(first.iter().all(|h| *h != MISS));
    b.put(256, &triangle(50.0));
    rest(&b, 3);
    b.put(512, &triangle(50.0));
    b.submit(&[row(0..4)]);
    assert_eq!(met(&b, 0..4), first);
    let c = b.counts();
    assert_eq!((c.changed, c.missed, c.unbuilt), (0, 0, 0));
    assert_eq!((c.evicted, c.again), (2, 2), "the second one stayed");
    // Past what the GPU can hold it goes all the same, and is told to be missing.
    let limit = |bytes| {
        let mut s = b.metal.structures().unwrap().borrow_mut();
        s.again.as_mut().unwrap().limit = bytes;
    };
    limit(1);
    rest(&b, 3);
    limit(u64::MAX);
    b.submit(&[row(0..4)]);
    assert_eq!(met(&b, 0..4), [first[0], MISS, first[2], first[3]]);
    let c = b.counts();
    assert_eq!((c.forced, c.changed, c.out_gone, c.unbuilt), (1, 1, 1, 1));
}

/// Where the title's own structure of level `k` stands: mapped, unlike [`LEVELS`].
fn home(b: &Bench, k: u64) -> u64 {
    b.memory.base as u64 + (4 << 20) + 4096 * k
}

/// Half of the levels make way for something else in title memory: those named last.
#[test]
fn what_the_title_has_given_up_goes_ahead_of_what_it_still_has() {
    for on in [false, true] {
        let Some(b) = (if on {
            bench(false)
        } else {
            Bench::with(8 << 20)
        }) else {
            return;
        };
        let header = |k: u64, word: u32| b.put((4 << 20) + 4096 * k as usize, &[word, 7, 7, 7]);
        let builds = (0..40).map(|k| {
            let vb = b.put(256 * k as usize, &triangle(k as f32));
            bottom(home(&b, k), 0, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)])
        });
        b.submit(&builds.collect::<Vec<_>>());
        (0..40).for_each(|k| _ = header(k, 1));
        let name = |levels: std::ops::Range<u64>| {
            let at = |k| {
                instance(
                    [4.0 * k as f32, 0.0, 0.0],
                    100 + k as u32,
                    0xFF,
                    0,
                    home(&b, k),
                )
            };
            top(TOP, levels.map(at).collect())
        };
        b.submit(&[name(0..40)]);
        let first = met(&b, 0..20);
        b.submit(&[name(20..40)]);
        let s = || b.metal.structures().unwrap().borrow_mut();
        let left = || {
            (0..40)
                .filter(|k| s().map.contains_key(&home(&b, *k)))
                .collect::<Vec<_>>()
        };
        let on_with = |calls: u64| (0..calls).for_each(|_| b.submit(&[name(39..40)]));
        on_with(KEEP);
        (20..39).for_each(|k| _ = header(k, 2));
        on_with(4);
        assert_eq!(left().len(), 40, "there is room");
        let stale: u64 = (20..39).map(|k| s().map[&home(&b, k)].object.bytes).sum();
        assert_eq!(s().marks.stale, stale, "and the log tells what they hold");
        for _ in 0..4 {
            // They go while more than three quarters of this is held, and nothing else does.
            let held = s().held();
            s().most = held;
            on_with(4);
        }
        assert_eq!(
            left(),
            (0..20).chain([39]).collect::<Vec<_>>(),
            "switch on: {on}"
        );
        s().most = u64::MAX;
        b.submit(&[name(0..20)]);
        assert_eq!(met(&b, 0..20), first);
        let c = b.counts();
        assert_eq!(
            (c.given_up, c.evicted, c.unbuilt, c.words_changed),
            (19, 0, 0, 0)
        );
        assert_eq!(s().marks.stale, 0);
        // Other words on a level in use are no proof that they are not its own.
        header(39, 3);
        on_with(4);
        assert_eq!((left().len(), b.counts().words_changed), (21, 1));
        // The title never asks for one that it has given up: if it did, that would be told.
        b.submit(&[name(38..40)]);
        let c = b.counts();
        assert_eq!((c.misread, c.out_gone, c.unbuilt), (1, 1, 1));
    }
}

/// While there is room, the log tells what is held of levels given up: each structure once, though
/// a copy stands beside it, and none that a copy in use still needs.
#[test]
fn what_is_held_of_levels_given_up_is_told() {
    for on in [false, true] {
        let Some(b) = (if on {
            bench(false)
        } else {
            Bench::with(8 << 20)
        }) else {
            return;
        };
        let header = |k: u64, word: u32| _ = b.put((4 << 20) + 4096 * k as usize, &[word, 7, 7, 7]);
        let build = |k: u64| {
            let vb = b.put(256 * k as usize, &triangle(k as f32));
            bottom(home(&b, k), 0, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)])
        };
        let copy = |to: u64, from: u64| StructureOp::Copy {
            dest: home(&b, to),
            source: home(&b, from),
        };
        let builds: Vec<_> = (0..60)
            .map(build)
            .chain([copy(60, 0), copy(61, 1)])
            .collect();
        b.submit(&builds);
        (0..62).for_each(|k| header(k, 1));
        let s = || b.metal.structures().unwrap().borrow();
        let may_hold = |most: u64| b.metal.structures().unwrap().borrow_mut().most = most;
        may_hold(u64::MAX);
        // Two of these calls look at all 62 levels.
        let on_with = |calls: u64| {
            let name = |k| instance([4.0 * k as f32, 0.0, 0.0], 100, 0xFF, 0, home(&b, k));
            let named = top(TOP, vec![name(59), name(60)]);
            (0..calls).for_each(|_| b.submit(std::slice::from_ref(&named)));
        };
        on_with(KEEP + 4);
        let one = s().map[&home(&b, 0)].object.bytes;
        assert_eq!(s().marks.stale, 0, "all still stand");
        header(0, 2);
        on_with(4);
        assert_eq!(s().marks.stale, 0, "its copy is in use");
        header(1, 2);
        on_with(4);
        assert_eq!(s().marks.stale, 0, "its copy may be asked for");
        header(61, 2);
        (2..50).for_each(|k| header(k, 2));
        let held = s().held.get();
        on_with(4);
        assert_eq!((s().marks.stale, s().held.get()), (49 * one, held));
        // The title builds there again: what stood there is of use, or gone.
        b.submit(&[build(2)]);
        assert_eq!(s().marks.stale, 48 * one);
        // The call looks at a few and lets go of those. Without the switch it then lets go of all
        // that it does not name, though the title may ask for them.
        may_hold(1);
        on_with(1);
        assert!(on || s().map.len() <= 4, "{} left", s().map.len());
        on_with(4);
        assert_eq!(s().marks.stale, 0, "switch on: {on}");
        let left = (2..50)
            .filter(|k| s().map.contains_key(&home(&b, *k)))
            .count();
        assert_eq!(left, usize::from(on), "the one built again is young");
    }
}

/// What the title has given up goes on a Mac of 24 GB from where it does on one of 16 GB, and on one
/// of 48 GB only from its own limit on, as before. What the title still has stays.
#[test]
fn a_mac_of_24_gb_keeps_no_more_of_what_was_given_up_than_one_of_16_gb() {
    for (gb, recommended, stays, goes) in [(24, 18_186, 500, 510), (48, 38_338, 1530, 1540)] {
        let Some(b) = bench(false) else { return };
        let builds = [0, 1, 2].map(|k| {
            let vb = b.put(256 * k as usize, &triangle(k as f32));
            bottom(home(&b, k), 0, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)])
        });
        b.submit(&builds);
        let header = |k: usize, word: u32| _ = b.put((4 << 20) + 4096 * k, &[word, 7, 7, 7]);
        (0..3).for_each(|k| header(k, 1));
        let named = top(TOP, vec![instance([0.0; 3], 100, 0xFF, 0, home(&b, 2))]);
        let on_with = |calls| (0..calls).for_each(|_| b.submit(std::slice::from_ref(&named)));
        let s = || b.metal.structures().unwrap().borrow_mut();
        let own = s().held.get();
        s().most = held_most(recommended << 20) / 2;
        s().marks.sooner = marks::sooner(gb << 30);
        on_with(KEEP);
        header(0, 2);
        let left_with = |mb: u64| {
            // As if others took as much.
            s().held.set(own + (mb << 20));
            on_with(4);
            [0, 1, 2].map(|k| s().map.contains_key(&home(&b, k)))
        };
        assert_eq!(left_with(stays), [true; 3], "{gb} GB: there is room");
        assert_ne!(s().marks.stale, 0, "and the log tells what it holds");
        assert_eq!(left_with(goes), [false, true, true], "{gb} GB");
        assert_eq!(left_with(goes + 400), [false, true, true], "{gb} GB");
    }
}

/// Up to a Mac's own limit a level goes only when a second round finds it given up, and nothing has
/// named it in between; past that limit it goes when the first does.
#[test]
fn a_level_named_between_two_looks_stays() {
    let Some(b) = bench(false) else { return };
    let header = |k: u64, word: u32| _ = b.put((4 << 20) + 4096 * k as usize, &[word, 7, 7, 7]);
    let builds = (0..5).map(|k: u64| {
        let vb = b.put(256 * k as usize, &triangle(k as f32));
        bottom(home(&b, k), 0, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)])
    });
    // One that was copied may go however lately it was named.
    let copy = StructureOp::Copy {
        dest: home(&b, 5),
        source: home(&b, 1),
    };
    b.submit(&builds.chain([copy]).collect::<Vec<_>>());
    (0..6).for_each(|k| header(k, 1));
    // Each call looks at all six levels: a round of its own.
    let call_with = |levels: &[u64]| {
        let of = |&k: &u64| instance([4.0 * k as f32, 0.0, 0.0], 100, 0xFF, 0, home(&b, k));
        b.submit(&[top(TOP, levels.iter().map(of).collect())]);
    };
    let s = || b.metal.structures().unwrap().borrow_mut();
    let own = s().held.get();
    // As if others took as much, on a Mac of 24 GB.
    let hold = |mb: u64| s().held.set(own + (mb << 20));
    s().most = held_most(18_186 << 20) / 2;
    s().marks.sooner = true;
    hold(510);
    let left = || {
        let s = s();
        let stands = |k: &u64| s.map.contains_key(&home(&b, *k));
        (0..6).filter(stands).collect::<Vec<_>>()
    };
    (0..KEEP).for_each(|_| call_with(&[4]));
    [0, 1, 2].iter().for_each(|&k| header(k, 2));
    call_with(&[4]);
    assert_eq!(left(), [0, 1, 2, 3, 4, 5], "found once");
    call_with(&[1, 2, 4]);
    assert_eq!(left(), [1, 2, 3, 4, 5], "found twice, and not named");
    let hits = met(&b, [1, 2]);
    assert!(hits.iter().all(|h| *h != MISS), "{hits:?}");
    call_with(&[4]);
    assert_eq!(left(), [2, 3, 4, 5], "twice since it was named");
    call_with(&[4]);
    assert_eq!(left(), [2, 3, 4, 5], "in use, whatever its words are");
    hold(800);
    header(3, 2);
    call_with(&[4]);
    assert_eq!(left(), [2, 4, 5], "past its own limit");
    let c = b.counts();
    assert_eq!((c.misread, c.out_gone, c.unbuilt), (0, 0, 0));
}

/// What would have been missing had it gone when it was found given up: levels that a top level
/// names all the same.
#[test]
fn levels_found_given_up_and_named_again_are_told() {
    let Some(b) = bench(false) else { return };
    let header = |k: u64, word: u32| _ = b.put((4 << 20) + 4096 * k as usize, &[word, 7, 7, 7]);
    let build = |k: u64| {
        let vb = b.put(256 * k as usize, &triangle(k as f32));
        bottom(home(&b, k), 0, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)])
    };
    let copy = StructureOp::Copy {
        dest: home(&b, 6),
        source: home(&b, 0),
    };
    b.submit(&(0..6).map(build).chain([copy]).collect::<Vec<_>>());
    (0..7).for_each(|k| header(k, 1));
    let name = |levels: &[(u64, u32)]| {
        let of = |&(k, mask): &(u64, u32)| instance([0.0; 3], 100, mask, 0, home(&b, k));
        top(TOP, levels.iter().map(of).collect())
    };
    // Each call looks at all seven levels: a round of its own.
    let on_with = |calls: u64| (0..calls).for_each(|_| b.submit(&[name(&[(5, 0xFF), (6, 0xFF)])]));
    let s = || b.metal.structures().unwrap().borrow();
    let one = s().map[&home(&b, 0)].object.bytes;
    let told = || {
        let (c, marks) = (b.counts(), &s().marks);
        let asked = (c.asked_again, c.asked_late, c.asked_met);
        (asked, marks.asked / one, marks.stale / one)
    };
    on_with(KEEP);
    (0..5).for_each(|k| header(k, 2));
    on_with(1);
    assert_eq!(
        told(),
        ((0, 0, 0), 0, 4),
        "found once; a copy of 0 is in use"
    );
    b.submit(&[name(&[(1, 0xFF)])]);
    assert_eq!(told(), ((1, 0, 0), 1, 3), "named after the first round");
    on_with(1);
    b.submit(&[name(&[(2, 0)]), name(&[(2, 0xFF)])]);
    assert_eq!(told(), ((2, 1, 0), 2, 2), "once, and no ray meets it there");
    // Its copy was named all the time, itself not until now.
    b.submit(&[name(&[(0, 0), (0, 0xFF)])]);
    assert_eq!(told(), ((3, 2, 1), 3, 2), "a ray meets one of the two");
    b.submit(&[build(3), name(&[(3, 0xFF)])]);
    assert_eq!(told(), ((3, 2, 1), 3, 1), "another level by now");
    let c = b.counts();
    assert_eq!((c.given_up, c.misread, c.out_gone), (0, 0, 0), "none went");
}

/// The title compacts a level by copying it, and gives up the memory it was built in.
#[test]
fn the_memory_a_level_was_copied_from_is_given_up_while_the_copy_is_used() {
    let Some(b) = bench(false) else { return };
    let vb = b.put(0, &triangle(1.0));
    let (first, copy) = (home(&b, 0), home(&b, 1));
    let header =
        |word: u32| [0, 1].map(|k| b.put((4 << 20) + 4096 * k, &[word + k as u32, 7, 7, 7]));
    b.submit(&[
        bottom(first, 0, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)]),
        StructureOp::Copy {
            dest: copy,
            source: first,
        },
    ]);
    header(1);
    let name = || top(TOP, vec![instance([0.0; 3], 100, 0xFF, 0, copy)]);
    (0..4).for_each(|_| b.submit(&[name()]));
    b.metal.structures().unwrap().borrow_mut().most = 1;
    b.put(4 << 20, &[9u32]);
    (0..4).for_each(|_| b.submit(&[name()]));
    let s = b.metal.structures().unwrap().borrow();
    assert!(!s.map.contains_key(&first) && s.map.contains_key(&copy));
    assert_eq!(
        (s.counts.given_up, s.counts.words_changed, s.going),
        (1, 0, 0)
    );
}

/// The title's builder writes no words with `BAREMETAL_BVH_SKIP=2`: what is laid over a level tells
/// that the title has given it up, one held as well as one let go.
#[test]
fn a_level_that_another_is_laid_over_is_given_up_without_any_words() {
    let Some(b) = bench(false) else { return };
    let s = || b.metal.structures().unwrap().borrow_mut();
    let vb = b.put(0, &triangle(1.0));
    // Of one triangle: 1 KiB until it is compacted, 256 bytes then.
    let at = |k: u64| home(&b, 0) + 256 * k;
    let build = |k, flags| bottom(at(k), flags, vec![geometry([0, 6], 0, 3, 0, vb, 16, 0)]);
    let copy = |k, source| StructureOp::Copy {
        dest: at(k),
        source: at(source),
    };
    let name = |levels: &[u64]| {
        let of = |&k: &u64| instance([4.0 * k as f32, 0.0, 0.0], k as u32, 0xFF, 0, at(k));
        top(TOP, levels.iter().map(of).collect())
    };
    let left = || {
        let s = s();
        (0..32)
            .filter(|&k| s.map.contains_key(&at(k)))
            .collect::<Vec<_>>()
    };
    let [first, update, loaded] = [ALLOW_COMPACTION, ALLOW_COMPACTION | PERFORM_UPDATE, 0x14];
    let two = [build(0, first), build(4, first), build(8, first)];
    b.submit(&two);
    b.submit(&[build(2, first)]);
    assert_eq!(left(), [0, 2, 4, 8], "only with the switch");
    s().marks.by_room = true;
    b.submit(&two);
    b.submit(&[copy(12, 4), copy(13, 8), build(12, update)]);
    assert_eq!(left(), [0, 4, 8, 12, 13], "each has its own room");
    b.submit(&[build(6, first)]);
    assert_eq!(
        left(),
        [0, 6, 12, 13],
        "one that ends in it, one that begins in it"
    );
    b.submit(&[copy(3, 12), build(16, loaded), copy(17, 13)]);
    assert_eq!(
        left(),
        [3, 6, 12, 13, 16, 17],
        "how far a loaded one goes is not known"
    );
    assert_eq!(b.counts().given_up, 4);

    rest(&b, 0);
    assert_eq!(left(), [0; 0], "all let go");
    b.submit(&[build(9, first)]);
    b.submit(&[name(&[3, 9, 12])]);
    assert_eq!(left(), [3, 9], "12 has made way: its copy builds nothing");
    let c = b.counts();
    assert_eq!(
        (c.again, c.misread, c.out_gone, c.words_changed),
        (1, 1, 1, 0)
    );
}

#[test]
fn a_level_let_go_is_built_again_in_the_call_that_names_it() {
    let Some(b) = bench(false) else { return };
    let builds: Vec<_> = (0..40).map(|k| level(&b, k, 0.1 * k as f32, 0)).collect();
    b.submit(&builds);
    b.submit(&[row(0..40)]);
    let first = met(&b, 0..40);
    assert!(first.iter().all(|h| *h != MISS));
    let held = || b.metal.structures().unwrap().borrow().held.get();
    let full = held();
    let_all_go_but(&b, 39);
    assert!(held() < full / 2, "{} of {full} bytes held", held());
    // Only the names: nothing builds the levels but us.
    b.submit(&[row(0..40)]);
    assert_eq!(met(&b, 0..40), first);
    let c = b.counts();
    assert_eq!((c.again, c.changed, c.missed, c.unbuilt), (39, 0, 0, 0));
    // The top level of one leaves.
    b.submit(&[]);
    b.submit(&[]);
    assert_eq!(held(), full, "each once");
}

#[test]
fn a_call_lets_go_of_a_few_and_of_nothing_named_lately() {
    let Some(b) = bench(false) else { return };
    let builds: Vec<_> = (0..40).map(|k| level(&b, k, 0.0, 0)).collect();
    b.submit(&builds);
    b.metal.structures().unwrap().borrow_mut().most = 1;
    let mut left = Vec::new();
    for _ in 0..KEEP + 4 {
        b.submit(&[row(0..4)]);
        left.push(b.metal.structures().unwrap().borrow().map.len());
    }
    let young = KEEP as usize - 1;
    assert!(
        left[..young].iter().all(|&n| n == 41),
        "built lately: {left:?}"
    );
    let few = left.windows(2).all(|n| n[0] - n[1] <= STEP);
    assert!(few && *left.last().unwrap() == 5, "{left:?}");
}

#[test]
fn a_level_let_go_does_not_need_its_corners_any_more() {
    let Some(b) = bench(false) else { return };
    b.submit(&[0, 1, 2, 3].map(|k| level(&b, k, 0.0, 0)));
    let_all_go_but(&b, 3);
    // Other corners stand where the second one's were, and nothing where the third one's were.
    b.put(256, &triangle(5.0));
    let (base, lost) = (b.memory.base as u64, b.memory.base as u64 + 512);
    let name = |k: std::ops::Range<u64>| {
        let mut resolve = |at: u64, _| {
            let there = at >= base && !(lost..lost + 256).contains(&at);
            there.then(|| (b.memory.clone(), at as *const u8))
        };
        let made = b.metal.prepare_structures(&[row(k)], &mut resolve);
        b.send(made.unwrap(), &[]);
        b.submit(&[]);
    };
    name(0..4);
    let distances = |b: &Bench| [0, 1, 2, 3].map(|k| met(b, [k])[0].distance);
    assert_eq!(distances(&b), [10.0; 4]);
    let counted = || {
        let c = b.counts();
        (c.again, c.changed, c.missed, c.unbuilt)
    };
    assert_eq!(counted(), (3, 0, 0, 0));
    // The same once more: the copies are still there.
    let_all_go_but(&b, 3);
    name(0..4);
    assert_eq!((distances(&b), counted()), ([10.0; 4], (6, 0, 0, 0)));
    // The title builds one itself in the call that names it.
    let_all_go_but(&b, 3);
    b.submit(&[level(&b, 1, 5.0, 0), row(0..4)]);
    assert_eq!(
        (distances(&b), b.counts().again),
        ([10.0, 15.0, 10.0, 10.0], 8)
    );
    // Copies last as long as the title may name a level: these three were built from others.
    b.submit(&[0, 1, 2].map(|k| level(&b, k, 6.0, 0)));
    (0..3).for_each(|_| b.submit(&[]));
    let s = b.metal.structures().unwrap().borrow();
    assert_eq!(s.again.as_ref().unwrap().copied.get(), 0);
}

#[test]
fn addresses_that_share_a_level_each_get_it_back() {
    let Some(b) = bench(false) else { return };
    let copy = |to: u64, from: u64| StructureOp::Copy {
        dest: LEVELS + to,
        source: LEVELS + from,
    };
    b.submit(&[level(&b, 0, 1.0, 0), copy(1, 0), level(&b, 9, 0.0, 0)]);
    let_all_go_but(&b, 9);
    b.submit(&[row([1])]);
    assert_eq!(met(&b, [1])[0].distance, 11.0, "by the copy's address");
    // Something else is built there; the first address still has its corners.
    b.submit(&[level(&b, 2, 3.0, 0), copy(1, 2), row([0, 1])]);
    let distances = [0, 1].map(|k| met(&b, [k])[0].distance);
    assert_eq!(distances, [11.0, 13.0]);
    // A copy of what was let go brings that back too.
    let_all_go_but(&b, 9);
    b.submit(&[copy(4, 0), row([4])]);
    assert_eq!(met(&b, [4])[0].distance, 11.0);
    let c = b.counts();
    assert_eq!(
        (c.again, c.back, c.missed, c.unbuilt, c.copies_of_none),
        (3, 0, 0, 0, 0)
    );
}

#[test]
fn what_the_gpu_still_has_stands_again_and_nothing_is_built_into_it() {
    let Some(b) = bench(false) else { return };
    let copy = StructureOp::Copy {
        dest: LEVELS + 1,
        source: LEVELS,
    };
    b.submit(&[level(&b, 0, 1.0, 0), copy]);
    let s = || b.metal.structures().unwrap().borrow_mut();
    let id = |k| s().map[&(LEVELS + k)].object.id();
    let (first, held) = (id(0), s().held.get());
    for _ in 0..KEEP {
        b.submit(&[]);
    }
    s().most = 1;
    // Let go in a call that is not submitted yet, and named in the next.
    let gone = b.prepare(&[]);
    assert!(s().map.is_empty());
    let back = b.prepare(&[row([1])]);
    assert_eq!((id(1), b.counts().back), (first, 1));
    b.send(gone, &[]);
    b.send(back, &[]);
    for _ in 0..4 {
        b.submit(&[]);
    }
    // The title builds from other corners there, and only the first address may still ask for the
    // level that stood: so it is not built over.
    let asked = |s: std::cell::RefMut<Structures>| {
        let stands = &s.map[&(LEVELS + 1)];
        (Rc::strong_count(stands), Rc::weak_count(stands))
    };
    assert_eq!(asked(s()), (1, 1));
    let built = b.prepare(&[level(&b, 1, 3.0, 0)]);
    let both = b.prepare(&[row([0, 1])]);
    assert_eq!((id(0), b.counts().back), (first, 2));
    b.send(built, &[]);
    b.send(both, &[]);
    b.submit(&[]);
    let distances = [0, 1].map(|k| met(&b, [k])[0].distance);
    assert_eq!(distances, [11.0, 13.0]);
    let c = b.counts();
    assert_eq!((c.again, c.back, c.missed, c.unbuilt), (0, 2, 0, 0));
    assert!(
        s().held.get() < 3 * held,
        "one more level and the one naming both"
    );
}

#[test]
fn a_level_the_title_updates_comes_back_as_it_was_updated_last() {
    for refits in [false, true] {
        let Some(b) = bench(refits) else { return };
        for z in 0..9 {
            // The title's own passes write the corners ahead of the build, after we prepared it.
            let update = |k| level(&b, k, 7.0, ALLOW_UPDATE | PERFORM_UPDATE);
            let made = b.prepare(&[update(0), update(1), level(&b, 9, 0.0, 0)]);
            b.put(0, &triangle(z as f32));
            b.put(256, &triangle(z as f32));
            b.send(made, &[]);
            b.submit(&[]);
            b.hear();
        }
        let refitted = {
            let s = b.metal.structures().unwrap().borrow();
            s.reports.as_ref().is_some_and(|(_, c)| c.refits > 0)
        };
        assert_eq!(refitted, refits, "the last ones are refits");
        let_all_go_but(&b, 9);
        // The second one's corners make way for others after it was let go.
        b.put(256, &triangle(3.0));
        b.submit(&[row([0, 1])]);
        assert_eq!([0, 1].map(|k| met(&b, [k])[0].distance), [18.0; 2]);
        let c = b.counts();
        assert_eq!((c.again, c.changed, c.missed), (2, 0, 0));
    }
}

/// The chip's proof that a level built again is the first one: made from the very same words, as
/// large, and rays from all over meet the same, down to the triangle.
#[test]
fn a_level_built_again_is_the_first_one() {
    let Some(b) = bench(false) else { return };
    let kinds = [0, ALLOW_UPDATE].map(|flags| [1, 60, 4000, 50_000].map(|n| (flags, n)));
    let mut at = 4096;
    let builds: Vec<_> = (0..)
        .zip(kinds.as_flattened())
        .map(|(k, &(flags, n))| {
            let vb = b.put(at, &strewn(n, k));
            at += 48 * n;
            let soup = geometry([0, 6], 0, 3 * n as u32, 0, vb, 16, 0);
            bottom(LEVELS + k, flags, vec![soup])
        })
        .collect();
    b.submit(&[&builds[..], &[level(&b, 9, 0.0, 0)]].concat());
    let sizes = || {
        let s = b.metal.structures().unwrap().borrow();
        [0, 1, 2, 3, 4, 5, 6, 7].map(|k| s.map[&(LEVELS + k)].object.bytes)
    };
    let rays: Vec<[f32; 2]> = (0..64 * 64)
        .map(|i| [(i % 64) as f32 * 2.0 + 0.1, (i / 64) as f32 * 1.57 + 0.1])
        .collect();
    let hits = |k| {
        b.submit(&[row([k])]);
        b.trace(Some(TOP), &rays)
    };
    let (first, met) = (sizes(), [2, 3, 6, 7].map(hits));
    let some = |hits: &Vec<Hit>| hits.iter().filter(|h| **h != MISS).count() > 100;
    assert!(met.iter().all(some));
    let_all_go_but(&b, 9);
    b.submit(&[row(0..8)]);
    b.submit(&[]);
    b.submit(&[]);
    assert_eq!((sizes(), [2, 3, 6, 7].map(hits)), (first, met));
    let c = b.counts();
    assert_eq!((c.again, c.differs, c.missed), (8, 0, 0));
    let unproven = || {
        let s = b.metal.structures().unwrap().borrow();
        s.again.as_ref().unwrap().unproven.len()
    };
    assert_eq!(unproven(), 0, "all were made from the same words");
    // Were it made from other words, that would be told.
    let_all_go_but(&b, 9);
    let made = b.prepare(&[row([0])]);
    {
        let mut s = b.metal.structures().unwrap().borrow_mut();
        s.again.as_mut().unwrap().unproven[0].0 = Some(1);
    }
    b.send(made, &[]);
    b.submit(&[]);
    b.submit(&[]);
    assert_eq!(
        (b.counts().again, b.counts().differs, unproven()),
        (9, 1, 0)
    );
    // The GPU never built it, which says nothing about its corners.
    let_all_go_but(&b, 9);
    let made = b.prepare(&[row([1])]);
    let failed = made.downcast_ref::<Prepared>().unwrap();
    failed.report.set(Box::default()).unwrap();
    b.submit(&[]);
    assert_eq!(
        (b.counts().again, b.counts().differs, unproven()),
        (10, 1, 0)
    );
}

#[test]
fn levels_in_the_console_s_formats_come_back() {
    let Some(b) = bench(false) else { return };
    let mut levels = in_the_console_s_formats(&b).to_vec();
    // 16-bit indices from the middle of a word on.
    let ib = b.put(0x5002, &[0u16, 1, 2]);
    levels.push(vec![geometry(
        [57, 6],
        3,
        3,
        ib,
        b.put(0x5100, &triangle(0.0)),
        16,
        6,
    )]);
    let builds = (0..).zip(levels).map(|(k, g)| bottom(LEVELS + k, 0, g));
    b.submit(&builds.collect::<Vec<_>>());
    b.submit(&[row(0..4)]);
    let first = met(&b, [0, 1, 3]);
    assert!(first.iter().all(|h| *h != MISS));
    b.submit(&[level(&b, 9, 0.0, 0)]);
    let_all_go_but(&b, 9);
    b.submit(&[row(0..4)]);
    assert_eq!(met(&b, [0, 1, 3]), first);
    b.submit(&[]);
    let c = b.counts();
    assert_eq!((c.again, c.differs, c.changed, c.missed), (4, 0, 0, 0));
}

#[test]
fn a_level_without_triangles_comes_back_too() {
    let Some(b) = bench(false) else { return };
    let none = geometry([0, 6], 0, 1, 0, b.put(0, &triangle(0.0)), 16, 0);
    b.submit(&[bottom(LEVELS, 0, vec![none]), level(&b, 9, 0.0, 0)]);
    let_all_go_but(&b, 9);
    b.submit(&[row([0])]);
    let c = b.counts();
    assert_eq!((c.again, c.changed, c.unbuilt), (1, 0, 0));
}

#[test]
fn a_level_s_sources_are_all_that_its_build_reads() {
    let quantised = geometry([57, 16], 9, 4, 0x1002, 0x2020, 8, 18);
    let plain = geometry([0, 10], 0, 6, 0, 0x3000, 16, 0);
    let len = |g: &Geometry| g.vertex_len as u32 / 4;
    assert_eq!(
        sources(&[
            plain,
            quantised,
            quantised,
            geometry([57, 6], 0, 9, 0, 0x4000, 12, 0)
        ]),
        [
            (0x1000, 5), // 18 bytes from the middle of a word on
            (0x2000, 8 + len(&quantised)),
            (0x3000, len(&plain)),
        ]
    );
}

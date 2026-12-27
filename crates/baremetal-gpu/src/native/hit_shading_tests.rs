//! `BAREMETAL_HIT_SKIP`: hit-shading dispatches are left out only while no ray can hit anything and
//! their record asks for nothing, and `verify` sees what the record holds when the GPU reaches the
//! dispatch.

use super::texture_tests::{pool, run_title_list};
use crate::native::command_verify::PrepMode;
use crate::native::glue::{self, with_list, with_title};
use crate::native::{hit_shading, rec_trace};
use crate::object::This;
use crate::pipeline::{hit_shading as program, test_compute, test_compute_container};
use crate::signature::Command;
use baremetal_shader::{Container, FourCC, dxbc};

/// A compute program of its own for each `n`, whose container also has a `PSV0` part with `names`.
fn container(n: u32, names: &[u8]) -> Vec<u8> {
    // `v_mov_b32 v1, <n>; s_endpgm`
    let plain = test_compute_container(&[0x7E02_02FF, 0x417_0000 | n, 0xBF81_0000], &[], 5);
    let c = Container::parse(&plain).unwrap();
    let mut parts: Vec<(FourCC, &[u8])> = c.parts.iter().map(|p| (p.fourcc, p.data)).collect();
    parts.push((FourCC::PSV0, names));
    dxbc::build(&parts)
}

/// The `PSV0` part of a program that shades hits, with the hash of the entry point's name for the name.
fn hit() -> Vec<u8> {
    [b"\x30\0\0\0..", hit_shading::ENTRY.1.as_bytes(), b"\0"].concat()
}

/// Whether the title's `ExecuteIndirect` of one record at `record` puts a dispatch in `list`.
fn recorded(list: This, record: u64) -> bool {
    let len = || with_list(list, |_, l| l.list.cmds.len()).unwrap();
    let before = len();
    assert!(glue::execute_indirect(list, Command::Dispatch, 12, 1, record, None));
    len() > before
}

/// [`recorded`] of a dispatch that must run: its pipeline may still be compiling.
#[track_caller]
fn runs(list: This, record: u64) {
    let start = std::time::Instant::now();
    while !recorded(list, record) {
        assert!(start.elapsed() < std::time::Duration::from_secs(60), "the dispatch was never recorded");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn with_mode<R>(mode: PrepMode, f: impl FnOnce() -> R) -> R {
    let old = hit_shading::TEST_MODE.replace(Some(mode));
    let r = f();
    hit_shading::TEST_MODE.set(old);
    r
}

/// Run this in separate processes with `BAREMETAL_BVH_BUILDER` absent (rays off) and set to 1 (on).
#[test]
fn hit_shading_is_left_out_only_while_no_ray_can_hit() {
    let Some(pool) = pool(9531, 1) else { return };
    let (a, b, c) = (container(1, &hit()), container(2, &hit()), container(3, b"AnotherEntry"));
    assert!(!hit_shading::shades_hits(b"malformed") && !hit_shading::shades_hits(&test_compute_container(&[0xBF81_0000], &[], 5)));
    let (hit, asks, other) = (test_compute(&a), test_compute(&b), test_compute(&c));
    assert!(program(hit).is_some() && program(asks).is_some() && program(other).is_none());
    let [on_hit, on_asks, on_other] = [hit, asks, other].map(|p| crate::list::test_list(false, p));
    let (record, groups) = (pool.va(0), pool.va(256));

    // Off: today's behaviour.
    with_mode(PrepMode::Off, || runs(on_hit, record));
    // `all`, for measuring: left out with rays on or off, also a record with groups; the rest runs.
    pool.write(256, &[2u32, 1, 1]);
    hit_shading::TEST_ALL.set(true);
    assert!(!recorded(on_hit, record) && !recorded(on_asks, groups));
    runs(on_other, record);
    hit_shading::TEST_ALL.set(false);
    with_mode(PrepMode::Off, || runs(on_asks, groups));
    with_mode(PrepMode::On, || {
        if crate::native::shaders::builder_runs() {
            return runs(on_hit, record);
        }
        // Rays off: only the hit shading goes.
        assert!(!recorded(on_hit, record));
        runs(on_other, record);
        // One whose record asks for groups runs, and does so from then on.
        assert!(!recorded(on_asks, record));
        runs(on_asks, groups);
        runs(on_asks, record);
        assert!(!recorded(on_hit, record));
        // A structure appears: the skip ends at once.
        hit_shading::structure_built();
        runs(on_hit, record);
        hit_shading::test_no_structure();
    });
}

/// The record is empty when the title records the list and again once the GPU is done: only what
/// the GPU finds when it reaches the dispatch says that it ran.
#[test]
fn verify_sees_groups_the_gpu_wrote_just_before_the_dispatch() {
    let Some(pool) = pool(9532, 1) else { return };
    let (a, b) = (container(4, &hit()), container(5, &hit()));
    let (asks, idle) = (test_compute(&a), test_compute(&b));
    let (three, record, none) = (pool.va(0), pool.va(4096), pool.va(8192));
    pool.write(0, &[3u32, 1, 1]);
    let [list, on_asks, on_idle] = [asks, asks, idle].map(|p| crate::list::test_list(false, p));
    let copy = |src| {
        glue::barrier(list);
        glue::copy_memory(list, record, src, 12);
        glue::barrier(list);
    };
    with_mode(PrepMode::Verify, || {
        copy(three);
        runs(list, record);
        copy(none);
        glue::set_pipeline(list, idle);
        runs(list, record);
        run_title_list(list);
        with_title(rec_trace::present);
        // The next frame's first copy hands this frame's over to be read.
        runs(on_idle, record);
        with_title(|t| (0..2).for_each(|_| rec_trace::present(t)));
    });
    assert_eq!(pool.read::<u32>(4096, 3), [0; 3]);
    // The one that asked for groups is never left out; the other is.
    with_mode(PrepMode::On, || {
        runs(on_asks, record);
        assert!(crate::native::shaders::builder_runs() || !recorded(on_idle, record));
    });
}

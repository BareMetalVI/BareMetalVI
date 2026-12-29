use super::*;
use crate::native::{
    command_verify::PrepMode,
    glue::pools,
    memory::{PoolInfo, PoolObserver},
    textures::{FastSet, films, probe_hash},
};
use baremetal_core::switches;
use baremetal_platform::{mem::Protect, watch};

const LEN: usize = FILM_BYTES;

// Each test owns the process-wide pool table and write watch. Set the real
// switch before the first reservation, without changing the runner's environment.
fn isolated(mode: &str, run: impl FnOnce()) {
    if changes::film_look() == mode && switches::PLAIN_READS.on() {
        run();
        return;
    }
    let thread = std::thread::current();
    let name = thread.name().unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1"])
        .env(switches::FILMS_FAST_LOOK.name, mode)
        .env(switches::PLAIN_READS.name, "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("1 passed"),
        "{text}{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn samples(at: usize) -> SampleAddresses {
    std::array::from_fn(|i| at + i * (LEN / PROBE_PAGES))
}

fn read(at: usize) -> content_hash::Hash {
    probe_hash(Some(pools()), at, LEN, None, false, false, &mut Vec::new())
}

fn invalidates(at: usize, change: impl FnOnce()) {
    let before = changes::stamp(at, PROBE_SAMPLE).unwrap();
    change();
    assert_ne!(changes::stamp(at, PROBE_SAMPLE).unwrap(), before);
}

#[test]
fn reservations_replacement_and_protection() {
    isolated("on", || {
        assert_eq!(films::mode(), PrepMode::On);
        let page = mem::page_size();
        let pool = mem::PagePool::new(LEN).unwrap();
        let base = pool.base().unwrap();
        assert!(!changes::reserved(base as usize, 1));
        // SAFETY: only this test uses the reservation and the pool. Replacements
        // are inside it and access through the pool base ends before drop.
        unsafe {
            let p = mem::reserve(None, LEN).unwrap();
            let at = p as usize;
            let points = samples(at);
            let mut cache = None;
            let zero = read(at);
            for _ in 0..2 {
                let hash = probe(&mut cache, pools(), at, LEN, false, || panic!("read"));
                assert_eq!(hash, zero);
            }
            assert_eq!(LEARNED.load(Relaxed), 1);
            assert_eq!(REUSED.load(Relaxed), 1);
            let last = points[PROBE_PAGES - 1];
            let q = last as *mut u8;
            invalidates(last, || mem::commit(q, page, Protect::READ_WRITE).unwrap());
            q.write(1);
            let changed = probe(&mut cache, pools(), at, LEN, false, || read(at));
            assert_ne!(changed, zero);
            assert!(cache.is_none());
            invalidates(last, || {
                mem::protect(q, page, Protect::NO_ACCESS).unwrap();
            });
            assert!(Miss::learn(pools(), &points).is_some());
            invalidates(last, || mem::decommit(q, page).unwrap());

            base.write(2);
            let stale = Miss::learn(pools(), &points).unwrap();
            invalidates(at, || {
                pool.map_over(0, LEN, at, Protect::READ_WRITE).unwrap();
            });
            assert!(!stale.valid(pools(), &points));
            assert_ne!(read(at), zero);
            invalidates(at, || mem::unmap_over(p, LEN).unwrap());
            let closed = Miss::learn(pools(), &points).unwrap();
            invalidates(at, || {
                pool.map(0, LEN, Some(at), Protect::READ).unwrap();
            });
            assert!(!closed.valid(pools(), &points));
            invalidates(at, || mem::unmap(p, LEN).unwrap());
            assert!(!changes::reserved(at, 1));
            assert!(Miss::learn(pools(), &points).is_none());
        }
    });
}

#[test]
fn partial_release_and_same_address_reservation() {
    isolated("on", || {
        let page = mem::page_size();
        // SAFETY: split a private reservation, then ask for the gap without overwrite.
        unsafe {
            let p = mem::reserve(None, LEN).unwrap();
            let at = p as usize;
            let middle = p.add(LEN / 2);
            let points = samples(at);
            let old = Miss::learn(pools(), &points).unwrap();
            invalidates(middle as usize, || mem::release(middle, page).unwrap());
            assert!(!changes::reserved(middle as usize, 1));
            assert!(changes::reserved(at, LEN / 2));
            assert!(changes::reserved(at + LEN - page, page));
            assert!(Miss::learn(pools(), &points).is_none());
            invalidates(middle as usize, || {
                mem::reserve(Some(middle as usize), page).unwrap();
            });
            assert!(!old.valid(pools(), &points));
            assert!(Miss::learn(pools(), &points).is_some());
            mem::release(p, LEN).unwrap();
            assert!(!changes::reserved(at + LEN - page, page));
        }
    });
}

#[test]
fn watch_and_fault_reopen_pages() {
    isolated("on", || {
        // SAFETY: our own writable range, removed from the watch before release.
        unsafe {
            let p = mem::alloc(None, LEN, Protect::READ_WRITE).unwrap();
            let at = p as usize;
            invalidates(at, || watch::watch(&[(at, at + LEN)]));
            invalidates(at, || assert!(watch::on_write_fault(at, 0)));
            invalidates(at, || watch::watch(&[]));
            mem::release(p, LEN).unwrap();
        }
    });
}

#[test]
fn pool_alias_and_id_reuse_change_the_answer() {
    isolated("on", || {
        let bytes = vec![3u8; LEN];
        let mut pool = PoolInfo {
            id: 1,
            base: bytes.as_ptr() as usize,
            len: LEN,
            memory_entry: None,
        };
        let table = pools();
        // SAFETY: the virtual reservation stays closed. Both backing vectors
        // outlive their entries in the pool table.
        unsafe {
            let p = mem::reserve(None, LEN).unwrap();
            let at = p as usize;
            let points = samples(at);
            let alias = points[1];
            let closed = Miss::learn(table, &points).unwrap();
            table.pool_created(&pool);
            assert!(!closed.valid(table, &points));
            let closed = Miss::learn(table, &points).unwrap();
            table.mapped(alias, PROBE_SAMPLE, &pool, 0);
            assert!(!closed.valid(table, &points));
            assert!(Miss::learn(table, &points).is_none());
            let first = read(at);
            let other = vec![4u8; LEN];
            pool.base = other.as_ptr() as usize;
            table.pool_created(&pool);
            assert_ne!(read(at), first);
            assert!(Miss::learn(table, &points).is_none());
            table.unmapped(alias, PROBE_SAMPLE);
            let closed = Miss::learn(table, &points).unwrap();
            table.mapped(alias, PROBE_SAMPLE, &pool, 0);
            table.pool_released(&pool);
            assert!(!closed.valid(table, &points));
            assert!(Miss::learn(table, &points).is_some());
            mem::release(p, LEN).unwrap();
        }
    });
}

#[test]
fn verify_uses_the_probe_and_finds_stale_zero_pages() {
    isolated("verify-on", || {
        assert_eq!(films::mode(), PrepMode::Verify);
        let mut cache = None;
        // SAFETY: only this test accesses these pages, and only after commit.
        unsafe {
            let p = mem::reserve(None, LEN).unwrap();
            let at = p as usize;
            let zero = read(at);
            let wrong = content_hash::hash(&[1; BYTES]);
            for _ in 0..2 {
                assert_eq!(probe(&mut cache, pools(), at, LEN, true, || wrong), wrong);
            }
            assert_eq!(MISMATCH.load(Relaxed), 2);
            assert_eq!(WARM.load(Relaxed), 1);
            let result = probe(&mut cache, pools(), at, LEN, true, || {
                mem::commit(p, LEN, Protect::READ_WRITE).unwrap();
                read(at)
            });
            assert_eq!(result, zero);
            assert_eq!(RACED.load(Relaxed), 1);
            // Plant a stale miss with current stamps, as if a hook had been lost.
            cache.as_mut().unwrap().words = stamps(&samples(at)).unwrap();
            assert_eq!(probe(&mut cache, pools(), at, LEN, true, || read(at)), zero);
            assert_eq!(MISMATCH.load(Relaxed), 3);
            p.write(1);
            let actual = read(at);
            assert_ne!(actual, zero);
            assert_eq!(
                probe(&mut cache, pools(), at, LEN, true, || read(at)),
                actual
            );
            assert_eq!(MISMATCH.load(Relaxed), 4);
            mem::release(p, LEN).unwrap();
        }
    });
}

#[test]
fn the_next_look_sees_a_new_write() {
    isolated("on", || {
        let bytes = vec![0; LEN];
        let mut title = films::tests::setup(&bytes);
        title.host.memory = pools().clone();
        // SAFETY: lifetime covers every look and the plane is dropped before release.
        unsafe {
            let p = mem::reserve(None, LEN).unwrap();
            title.textures.get_mut(&0).unwrap().info.memory = p;
            let mut dirty = FastSet::default();
            for _ in 0..2 {
                films::look(&mut title, &mut dirty, films::mode());
            }
            assert!(dirty.is_empty());
            assert_eq!(REUSED.load(Relaxed), 1);
            mem::commit(p, LEN, Protect::READ_WRITE).unwrap();
            p.write(1);
            films::look(&mut title, &mut dirty, films::mode());
            assert!(dirty.contains(&0));
            drop(title);
            mem::release(p, LEN).unwrap();
        }
    });
}

#[test]
fn legacy_modes_keep_their_meaning() {
    for value in ["", "off", "0", "1", "verify", "unknown"] {
        assert_eq!(films::launch(value), PrepMode::from_value(value));
    }
    isolated("1", || {
        // SAFETY: a private reservation, released here.
        unsafe {
            let p = mem::reserve(None, LEN).unwrap();
            assert!(!changes::reserved(p as usize, LEN));
            mem::release(p, LEN).unwrap();
        }
    });
}

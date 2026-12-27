//! `BAREMETAL_OWN_RANGE`: the pool table shows a title range of several pool runs as a pool of its
//! own, so each page of it has one buffer, and one GPU address, whichever view asks.
//!
//! The GPU's cache goes by the address. A long view over scattered pages is shown through a buffer
//! over an alias of them (`NativeHost::span`), a short view of the same pages through the pool's.
//! What a program wrote through one was read stale through the other, also behind a fence, a barrier
//! or a plain event. Here the alias is a pool: whoever asks where title memory lies, also at a
//! second title address, finds the pages in it, and follows as when the title maps other pages.
//! Before the title changes what the range shows, or releases a pool, the pages go back.

use super::{Inner, Map, PoolInfo, PoolTable};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The ids of these pools: the title's count from 1.
const FIRST_ID: usize = 1 << 48;

pub(crate) fn is_own(pool: usize) -> bool {
    pool >= FIRST_ID
}

pub(crate) fn next_id() -> usize {
    static MADE: AtomicUsize = AtomicUsize::new(FIRST_ID);
    MADE.fetch_add(1, Ordering::Relaxed)
}

/// `len` bytes of such a range, from title address `at`: their place (pool id, offset) without it,
/// and the one the table shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Move {
    pub at: usize,
    pub len: usize,
    pub from: (usize, usize),
    pub to: (usize, usize),
}

impl Move {
    /// Whether it moves a part of the `len` bytes at `offset` of `pool`.
    pub(crate) fn has(&self, pool: usize, offset: usize, len: usize) -> bool {
        let (first, end) = (self.from.1, offset.saturating_add(len));
        self.from.0 == pool && first < end && offset < first + self.len
    }

    pub(super) fn touches(&self, at: usize, len: usize) -> bool {
        self.at < at.saturating_add(len) && at < self.at + self.len
    }
}

impl Inner {
    /// Enters mapping `m` at `at`, the pages that `moves` names at their new places.
    pub(super) fn show(&mut self, moves: &[Move], at: usize, m: Map) {
        let end = m.offset.saturating_add(m.len);
        let Some(v) = moves.iter().find(|v| v.has(m.pool, m.offset, m.len)) else {
            self.maps.insert(at, m);
            return self.phys_add(m.pool, m.offset, end);
        };
        let (a, b) = (m.offset.max(v.from.1), end.min(v.from.1 + v.len));
        for (a, b, moved) in [(m.offset, a, false), (a, b, true), (b, end, false)] {
            let (at, mut part) = (at + (a - m.offset), m);
            (part.offset, part.len) = (a, b - a);
            if moved {
                (part.pool, part.offset) = (v.to.0, v.to.1 + (a - v.from.1));
                part.mapped_at = self.generation;
                self.note_change(at, at + part.len);
            }
            if part.len > 0 {
                self.show(if moved { &[] } else { moves }, at, part);
            }
        }
    }

    /// Shows the pages that `moves` names at their new places, at every title address.
    fn follow(&mut self, moves: &[Move]) {
        let hit = |m: &Map| moves.iter().any(|v| v.has(m.pool, m.offset, m.len));
        let maps = self.maps.iter().filter(|(_, m)| hit(m));
        let maps: Vec<(usize, Map)> = maps.map(|(&at, &m)| (at, m)).collect();
        for (at, m) in maps {
            self.maps.remove(&at);
            self.phys_sub(m.pool, m.offset, m.offset + m.len);
            self.show(moves, at, m);
        }
    }
}

impl PoolTable {
    /// The parts of the ranges in the table.
    pub(crate) fn own_moves(&self) -> Vec<Move> {
        self.read().own.clone()
    }

    /// Shows title range `[start, end)` as pool `id`. `make` maps its parts, given as (offset,
    /// address, length), side by side, and returns the address and length of that. An error, with
    /// nothing changed, where not every page can have one place.
    pub(crate) fn enter_own(
        &self,
        id: usize,
        (start, end): (usize, usize),
        make: impl FnOnce(&[(usize, *mut u8, usize)]) -> Result<(usize, usize), String>,
    ) -> Result<(), String> {
        let mut g = self.write();
        let (mut moves, mut parts) = (Vec::<Move>::new(), Vec::new());
        let mut at = start;
        while at < end {
            let before = g.maps.range(..=at).next_back();
            let here = before.filter(|(first, m)| at - **first < m.len);
            let Some((first, m, pool)) =
                here.and_then(|(&first, m)| Some((first, m, g.pools.get(&m.pool)?)))
            else {
                return Err("the title maps only a part of it".into());
            };
            let (offset, len) = (m.offset + (at - first), (first + m.len).min(end) - at);
            let whole = (at | len).is_multiple_of(1 << 16);
            if !whole || is_own(m.pool) || moves.iter().any(|v| v.has(m.pool, offset, len)) {
                return Err("a page is in it twice, in another such range or not whole".into());
            }
            parts.push((at - start, (pool.base + offset) as *mut u8, len));
            let (from, to) = ((m.pool, offset), (id, at - start));
            moves.push(Move { at, len, from, to });
            at += len;
        }
        let (base, len) = make(&parts)?;
        let pool = PoolInfo {
            id,
            base,
            len,
            memory_entry: None,
        };
        g.pools.insert(id, pool);
        g.generation += 1;
        g.follow(&moves);
        g.own.extend(moves);
        self.publish(&g);
        Ok(())
    }

    /// Gives back the ranges that lie in `[start, end)`.
    pub(crate) fn give_back_own(&self, start: usize, end: usize) {
        let mut g = self.write();
        let beyond = |v: &&Move| v.at < start || end < v.at + v.len;
        let others: Vec<usize> = g.own.iter().filter(beyond).map(|v| v.to.0).collect();
        self.give_back(&mut g, |v| !others.contains(&v.to.0));
        self.publish(&g);
    }

    /// Shows the pages of each range with a part that `which` names in their pools again, and
    /// releases the range's own. The caller publishes the change.
    pub(super) fn give_back(&self, g: &mut Inner, which: impl Fn(&Move) -> bool) {
        let mut ids: Vec<usize> = g.own.iter().filter(|v| which(v)).map(|v| v.to.0).collect();
        ids.dedup();
        if ids.is_empty() {
            return;
        }
        let mut back: Vec<Move> = g.own.extract_if(.., |v| ids.contains(&v.to.0)).collect();
        for v in &mut back {
            (v.from, v.to) = (v.to, v.from);
        }
        g.generation += 1;
        g.follow(&back);
        g.pools.retain(|id, _| !ids.contains(id));
        g.released.extend(ids);
        self.has_released.store(true, Ordering::Release);
    }

    fn publish(&self, g: &Inner) {
        let aliased = g.total_aliased_spans > 0;
        self.has_va_aliases.store(aliased, Ordering::Release);
        let generation = &self.published_generation;
        generation.store(g.generation, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::super::PoolObserver;
    use super::*;
    use std::collections::HashMap;

    const PAGE: usize = 1 << 16;
    const VA: usize = 0x7_4000_0000;
    const PAGES: usize = 48;

    fn pool(id: usize) -> PoolInfo {
        let base = if is_own(id) {
            (id - FIRST_ID + 1) << 32
        } else {
            id << 28
        };
        PoolInfo {
            id,
            base,
            len: 32 * PAGE,
            memory_entry: None,
        }
    }

    /// Gives `pages` pages from `at` a pool of their own.
    fn enter(t: &PoolTable, at: usize, pages: usize) -> bool {
        let own = pool(next_id());
        let range = (at, at + pages * PAGE);
        t.enter_own(own.id, range, |_| Ok((own.base, own.len)))
            .is_ok()
    }

    /// The place (pool, offset) of each title page in the table.
    fn shown(t: &PoolTable) -> Vec<Option<(usize, usize)>> {
        let place = |at: usize| {
            let m = t.mapping_at(at as u64)?;
            Some((m.pool, m.offset as usize + (at - m.at as usize)))
        };
        (0..PAGES).map(|k| place(VA + k * PAGE)).collect()
    }

    /// Whatever the title does, each page of its is where the title put it (a second table without
    /// such ranges says where), and at one place at all its addresses. What moves is in the change
    /// log the host follows, and a range that went back is a released pool.
    #[test]
    fn the_titles_pages_are_at_one_place_each() {
        let (plain, own) = (PoolTable::default(), PoolTable::default());
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize % n
        };
        let (mut first, mut entered, mut refused, mut returned) = (1, 0, 0, 0);
        let ids = |t: &PoolTable| t.own_moves().iter().map(|v| v.to.0).collect::<Vec<_>>();
        for step in 0..20_000 {
            let (generation, before, live) = (own.generation(), shown(&own), ids(&own));
            let (at, len) = (VA + PAGE * next(PAGES - 4), PAGE * (1 + next(4)));
            match next(12) {
                0..7 => {
                    let (from, offset) = (pool(first + next(3)), PAGE * next(28));
                    for t in [&plain, &own] {
                        t.mapped(at, len, &from, offset);
                    }
                }
                7 => _ = [&plain, &own].map(|t| t.unmapped(at, len)),
                8 if next(20) == 0 => {
                    for t in [&plain, &own] {
                        t.pool_released(&pool(first));
                    }
                    first += 1;
                }
                9 if next(8) == 0 => own.give_back_own(VA, VA + PAGES * PAGE),
                _ => {
                    let pages = 2 + next(8);
                    if enter(&own, at, pages) {
                        assert!(
                            own.resolve(at as u64, (pages * PAGE) as u64).is_some(),
                            "step {step}: one run"
                        );
                        entered += 1;
                    } else {
                        assert_eq!(
                            own.generation(),
                            generation,
                            "step {step}: a refusal changes nothing"
                        );
                        refused += 1;
                    }
                }
            }
            let now = shown(&own);
            let moves = own.own_moves();
            let home = |place: (usize, usize)| {
                let there =
                    |v: &&Move| v.to.0 == place.0 && (v.to.1..v.to.1 + v.len).contains(&place.1);
                moves
                    .iter()
                    .find(there)
                    .map_or(place, |v| (v.from.0, v.from.1 + place.1 - v.to.1))
            };
            let homes: Vec<_> = now.iter().map(|p| p.map(home)).collect();
            assert_eq!(
                homes,
                shown(&plain),
                "step {step}: the pages the title mapped"
            );
            let mut places = HashMap::new();
            for (home, place) in homes.iter().zip(&now) {
                assert_eq!(
                    places.entry(home).or_insert(place),
                    &place,
                    "step {step}: a second place"
                );
            }
            assert_eq!(own.has_va_aliases(), plain.has_va_aliases(), "step {step}");
            let log = own.changed_since(generation).unwrap();
            for k in (0..PAGES).filter(|&k| now[k] != before[k]) {
                let at = VA + k * PAGE;
                assert!(
                    log.iter().any(|r| r.0 <= at && at < r.1),
                    "step {step}: page {k} moved unseen"
                );
            }
            let (still, released) = (ids(&own), own.take_released());
            for id in live.iter().filter(|id| !still.contains(id)) {
                assert!(
                    released.contains(id),
                    "step {step}: the pool of a range that went back"
                );
                returned += 1;
            }
        }
        assert!(
            entered > 300 && refused > 300 && returned > 300,
            "{entered} {refused} {returned}"
        );
    }

    #[test]
    fn a_range_that_cannot_have_one_place_is_refused() {
        let t = PoolTable::default();
        t.mapped(VA, 2 * PAGE, &pool(1), 0);
        t.mapped(VA + 2 * PAGE, 2 * PAGE, &pool(1), 8 * PAGE);
        t.mapped(VA + 5 * PAGE, PAGE, &pool(2), 0);
        t.mapped(VA + 6 * PAGE, PAGE, &pool(2), 0);
        t.mapped(VA + 7 * PAGE, PAGE / 4, &pool(2), 4 * PAGE);
        t.mapped(VA + 7 * PAGE + PAGE / 4, PAGE, &pool(2), 8 * PAGE);
        assert!(!enter(&t, VA, 6), "a gap");
        assert!(!enter(&t, VA + 5 * PAGE, 2), "a page twice");
        assert!(!enter(&t, VA + 7 * PAGE, 1), "a part of a page");
        let range = (VA, VA + 4 * PAGE);
        let failed = t.enter_own(next_id(), range, |_| Err("no memory".into()));
        assert_eq!(failed, Err("no memory".into()));
        assert!(t.own_moves().is_empty());
        let mut parts = Vec::new();
        let own = pool(next_id());
        let make = |all: &[(usize, *mut u8, usize)]| {
            parts.extend(all.iter().map(|&(at, ptr, len)| (at, ptr as usize, len)));
            Ok((own.base, own.len))
        };
        t.enter_own(own.id, range, make).unwrap();
        let base = pool(1).base;
        let there = [(0, base, 2 * PAGE), (2 * PAGE, base + 8 * PAGE, 2 * PAGE)];
        assert_eq!(parts, there, "what the pool's mapping shows");
        t.mapped(VA + 4 * PAGE, PAGE, &pool(1), 12 * PAGE);
        assert!(!enter(&t, VA + 3 * PAGE, 2), "in another such range");
    }
}

//! `BAREMETAL_METAL_RT_TOP_REFIT`: where a top level's instances lie in it, so that it can be
//! refitted for the next frame's instead of built again.
//!
//! A refit keeps the tree of the last full build, which is only good while each seat in it keeps
//! its object. The title gives the instances in another order each frame, at positions relative to
//! the camera. So an instance keeps the seat it has: the camera's move is taken off (the middle
//! move of those whose bottom level nobody else has), what stands still is found by its bottom
//! level and spot, the rest by the nearest of their bottom level, and what is new takes the nearest
//! seat nobody has. A refit may not change the count, so there is some room.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), crates/winmac-gpu/src/metal/rt.rs.

use super::Metric;
use std::iter::successors;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The seat of an instance that no ray can meet. A builder leaves out what it cannot build, and a
/// refit does not bring its seat back for what comes to it.
pub(super) const NONE: u32 = u32::MAX;

/// An instance: its bottom level, its position, its seat ([`NONE`], or any number until
/// [`Seats::next`] gives it one).
#[derive(Clone, Copy, Debug)]
pub(super) struct Seated {
    pub(super) bottom: u64,
    pub(super) at: [f32; 3],
    pub(super) seat: u32,
}

/// Why a top level is built in full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// Nothing whole stands there that is its alone and known to have been built.
    New,
    /// It needs more room than that has, or far less.
    Room,
    /// More than one seat in 16 would get something new.
    Others,
    Due,
}

impl Why {
    pub(super) fn metric(self) -> Metric {
        match self {
            Why::New => Metric::RtTopFullNew,
            Why::Room => Metric::RtTopFullRoom,
            Why::Others => Metric::RtTopFullOthers,
            Why::Due => Metric::RtTopFullDue,
        }
    }
}

pub(super) struct Seats {
    /// The instances in the title's order.
    pub(super) list: Vec<Seated>,
    /// Each seat's position; of one nobody has, where its last instance would be.
    pub(super) now: Vec<[f32; 3]>,
    pub(super) free: Vec<u32>,
    /// Refits in a row.
    refits: u32,
    /// Set once the GPU has finished a full build with this room. A build still on its way there
    /// may be refused or fail, and a refit must not read what was never built.
    pub(super) built: Arc<AtomicBool>,
}

fn apart(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Old instances under a key as a chain in their order. Other keys may share it, so who looks for one
/// tells them apart: a hash table with the keys in it was half the time of [`Seats::keep`].
struct Chains {
    first: Vec<u32>,
    next: Vec<u32>,
}

impl Chains {
    fn new(n: usize, keys: impl DoubleEndedIterator<Item = (usize, u64)>) -> Chains {
        let mut c = Chains {
            first: vec![NONE; n.next_power_of_two()],
            next: vec![NONE; n],
        };
        for (k, key) in keys.rev() {
            let chain = c.chain(key);
            c.next[k] = std::mem::replace(&mut c.first[chain], k as u32);
        }
        c
    }

    fn chain(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.first.len() - 1)
    }

    fn under(&self, key: u64) -> impl Iterator<Item = usize> {
        let there = |k: u32| (k != NONE).then_some(k as usize);
        successors(there(self.first[self.chain(key)]), move |k| {
            there(self.next[*k])
        })
    }

    /// Takes the nearest under `key` that is nearer than `within`; one nearer than `enough` will do.
    /// The `distance` of one with another key is infinite.
    fn take(
        &mut self,
        key: u64,
        within: f32,
        enough: f32,
        distance: impl Fn(usize) -> f32,
    ) -> Option<usize> {
        let chain = self.chain(key);
        let first = &mut self.first[chain];
        let (mut before, mut at, mut best) = (NONE, *first, (within, NONE, NONE));
        while at != NONE && best.0 > enough {
            let d = distance(at as usize);
            if d < best.0 {
                best = (d, before, at);
            }
            (before, at) = (at, self.next[at as usize]);
        }
        let (_, before, found) = best;
        if found == NONE {
            return None;
        }
        let rest = self.next[found as usize];
        if before == NONE {
            *first = rest;
        } else {
            self.next[before as usize] = rest;
        }
        Some(found as usize)
    }
}

impl Seats {
    /// Lays `list` out: where `then` has its instances, if the level can be refitted for them
    /// (`None`), else in the title's order, for the reason given. After `most` refits in a row it
    /// is built in full; large levels a little later, so that not all are in one frame.
    pub(super) fn next(
        then: Option<Seats>,
        mut list: Vec<Seated>,
        most: u32,
    ) -> (Seats, Option<Why>) {
        let n = list.len();
        let fresh = (n + n / 16).next_multiple_of(64);
        let stands = then.as_ref().map(|t| t.now.len());
        let fits = stands.filter(|s| (n..=fresh + fresh / 8 + 64).contains(s));
        let room = fits.unwrap_or(fresh);
        let (why, built) = match then {
            None => (Why::New, Arc::default()),
            Some(_) if fits.is_none() => (Why::Room, Arc::default()),
            Some(t) if !t.built.load(Relaxed) => (Why::New, t.built),
            Some(t) if t.refits >= most + (room as u32 >> 9) % 4 => (Why::Due, t.built),
            Some(mut t) => {
                if t.keep(&mut list) {
                    t.list = list;
                    t.refits += 1;
                    return (t, None);
                }
                (Why::Others, t.built)
            }
        };
        let mut now: Vec<[f32; 3]> = Vec::with_capacity(room);
        for e in list.iter_mut().filter(|e| e.seat != NONE) {
            e.seat = now.len() as u32;
            now.push(e.at);
        }
        // The seats left lie among the others, so that what comes finds one near it.
        let had = now.len();
        for k in had..room {
            now.push(match had {
                0 => [0.0; 3],
                _ => now[(k - had) * had / (room - had)],
            });
        }
        let free = (had as u32..room as u32).collect();
        let seats = Seats {
            list,
            now,
            free,
            refits: 0,
            built,
        };
        (seats, Some(why))
    }

    /// Gives the instances of `list` their seats and moves the seats to them. False: too much of
    /// it is new.
    fn keep(&mut self, list: &mut [Seated]) -> bool {
        let old = &self.list;
        let had = |k: &usize| old[*k].seat != NONE;
        let bottoms = (0..old.len()).filter(had).map(|k| (k, old[k].bottom));
        let mut others = Chains::new(old.len(), bottoms);
        let mut moves: [Vec<f32>; 3] = Default::default();
        for e in list.iter().filter(|e| e.seat != NONE) {
            let mut of = others
                .under(e.bottom)
                .filter(|k| old[*k].bottom == e.bottom);
            if let (Some(k), None) = (of.next(), of.next()) {
                for (c, m) in moves.iter_mut().enumerate() {
                    m.push(e.at[c] - old[k].at[c]);
                }
                if moves[0].len() > 100 {
                    break;
                }
            }
        }
        let camera = moves.map(|mut m| {
            m.sort_by(f32::total_cmp);
            m.get(m.len() / 2).copied().unwrap_or(0.0)
        });
        for p in &mut self.now {
            *p = std::array::from_fn(|c| p[c] + camera[c]);
        }
        let now = &self.now;
        let apart_from = |k: usize, e: &Seated| match old[k].bottom == e.bottom {
            true => apart(&now[old[k].seat as usize], &e.at),
            false => f32::INFINITY,
        };
        // A bottom level and a cell of half a metre, whatever the order: finds nearly all.
        let spot = |bottom: u64, at: &[f32; 3]| {
            at.iter().fold(bottom, |h, c| {
                let mixed =
                    (h ^ (c * 2.0).floor() as i32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed.rotate_left(23)
            })
        };
        let spots = (0..old.len()).filter(had);
        let spots = spots.map(|k| (k, spot(old[k].bottom, &now[old[k].seat as usize])));
        let mut still = Chains::new(old.len(), spots);
        let mut taken = vec![false; old.len()];
        let mut left = Vec::new();
        for (i, e) in list.iter_mut().enumerate().filter(|(_, e)| e.seat != NONE) {
            match still.take(spot(e.bottom, &e.at), 0.01, 1e-4, |k| apart_from(k, e)) {
                Some(k) => (e.seat, taken[k]) = (old[k].seat, true),
                None => left.push(i),
            }
        }
        // They moved, or stand at a cell's edge: within 8 m.
        let mut new = Vec::new();
        for i in left {
            let e = &mut list[i];
            let distance = |k: usize| match taken[k] {
                true => f32::INFINITY,
                false => apart_from(k, e),
            };
            match others.take(e.bottom, 64.0, 1e-4, distance) {
                Some(k) => (e.seat, taken[k]) = (old[k].seat, true),
                None => new.push(i),
            }
            if new.len() > now.len() / 16 {
                return false;
            }
        }
        let gone = (0..old.len()).filter(|k| had(k) && !taken[*k]);
        self.free.extend(gone.map(|k| old[k].seat));
        for i in new {
            let far = |f: usize| apart(&now[self.free[f] as usize], &list[i].at);
            let near = (0..self.free.len()).min_by(|&a, &b| far(a).total_cmp(&far(b)));
            let near = near.expect("the room holds all of them");
            list[i].seat = self.free.swap_remove(near);
        }
        for e in list.iter().filter(|e| e.seat != NONE) {
            self.now[e.seat as usize] = e.at;
        }
        true
    }
}

/// The title's index of an instance, 16 bits, goes into the top bytes of its ID and its
/// contribution, 24 bits each: a ray program reads it there (`Bounds::seated`), as the hardware's
/// index is the seat.
pub(super) fn packed(index: usize, id: u32, contribution: u32) -> (u32, u32) {
    let index = index as u32;
    (
        id | (index >> 8 & 0xFF) << 24,
        contribution | (index & 0xFF) << 24,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 400 instances of 80 bottom levels, five of each, and 20 alone in theirs.
    fn scene() -> Vec<Seated> {
        (0..420u32)
            .map(|i| Seated {
                bottom: u64::from(if i < 400 { i % 80 } else { i }) << 8,
                at: [(i % 21) as f32 * 3.0, (i % 5) as f32, (i / 21) as f32 * 4.0],
                seat: 0,
            })
            .collect()
    }

    /// Everybody has a seat of his own, where he is.
    fn check(p: &Seats) {
        let mut had = vec![false; p.now.len()];
        for e in p.list.iter().filter(|e| e.seat != NONE) {
            assert!(!std::mem::replace(&mut had[e.seat as usize], true));
            assert_eq!(p.now[e.seat as usize], e.at);
        }
        for f in &p.free {
            assert!(!std::mem::replace(&mut had[*f as usize], true));
        }
        assert!(had.iter().all(|h| *h), "nobody has a seat that is not free");
    }

    #[test]
    fn instances_keep_their_seats_while_the_camera_moves_and_the_order_changes() {
        let mut list = scene();
        (list[7].seat, list[300].seat) = (NONE, NONE);
        let (p, why) = Seats::next(None, list.clone(), 12);
        assert_eq!((why, p.now.len()), (Some(Why::New), 448));
        let (mut p, why) = Seats::next(Some(p), list.clone(), 12);
        assert_eq!(why, Some(Why::New), "the first build may still fail");
        p.built.store(true, Relaxed);
        check(&p);
        let seat_of = |p: &Seats, i: usize| p.list[i].seat;
        let at_first: Vec<u32> = (0..420).map(|i| seat_of(&p, i)).collect();
        assert_eq!((at_first[7], at_first[300]), (NONE, NONE));

        // The camera moves, one walks a metre, and the title gives them the other way round.
        for e in &mut list {
            e.at[0] -= 0.7;
            e.at[2] += 1.9;
        }
        list[33].at[2] += 1.0;
        list.reverse();
        let why;
        (p, why) = Seats::next(Some(p), list.clone(), 12);
        assert_eq!(why, None);
        check(&p);
        assert!(
            (0..420).all(|i| seat_of(&p, 419 - i) == at_first[i]),
            "each keeps its seat"
        );

        // One goes, one becomes visible, one comes: near where the first was.
        list.reverse();
        let gone = list[200];
        list[200].seat = NONE;
        list[7].seat = 0;
        let mut came = Seated {
            bottom: 0xFFFF,
            ..gone
        };
        came.at[0] += 0.5;
        list.push(came);
        let why;
        (p, why) = Seats::next(Some(p), list.clone(), 12);
        assert_eq!(why, None);
        check(&p);
        assert_eq!(
            seat_of(&p, 420),
            at_first[200],
            "the nearest seat nobody has"
        );
        assert_ne!(seat_of(&p, 7), NONE);
        assert!((0..420).all(|i| [7, 200].contains(&i) || seat_of(&p, i) == at_first[i]));

        // Too many far away at once.
        for e in &mut list[..40] {
            e.at[1] += 50.0;
        }
        let why;
        (p, why) = Seats::next(Some(p), list.clone(), 12);
        assert_eq!(why, Some(Why::Others));
        check(&p);
        // Every 13th is full; so is one with more than there is room for, or few.
        for n in 1..=26 {
            let why;
            (p, why) = Seats::next(Some(p), list.clone(), 12);
            assert_eq!(why, (n % 13 == 0).then_some(Why::Due), "{n}");
        }
        let more: Vec<_> = list.iter().chain(&list).copied().collect();
        let why;
        (p, why) = Seats::next(Some(p), more, 12);
        assert_eq!((why, p.now.len()), (Some(Why::Room), 896));
        assert!(!p.built.load(Relaxed), "not with this room");
        assert_eq!(
            Seats::next(Some(p), list[..9].to_vec(), 12).1,
            Some(Why::Room)
        );
    }

    #[test]
    fn the_title_s_index_fits_beside_an_id_and_a_contribution() {
        for index in [0, 1, 255, 256, 4_600, 65_535] {
            let (id, contribution) = packed(index, 0xAB_CDEF, 0x12_3456);
            assert_eq!(
                [id, contribution].map(|w| w & 0xFF_FFFF),
                [0xAB_CDEF, 0x12_3456]
            );
            assert_eq!((id >> 16 & 0xFF00) | contribution >> 24, index as u32);
        }
    }
}

//! What the host keeps of the few entries of a heap that hold something at a time, by entry index. The title goes round in
//! its heaps, so more than a million entries have held something once: in [`Entries`] each of them keeps room for a value,
//! here only the 4 bytes that say where its value is (#8).
use super::entries::{self, Entries};
use std::num::NonZeroU32;

pub struct Packed<T> {
    /// Of each entry held the place of its value, counted from 1.
    places: Entries<NonZeroU32>,
    // shortcut: stays as long as the most entries held at once, give the end back if a burst ever makes that much.
    values: Vec<Option<T>>,
    free: Vec<NonZeroU32>,
}

#[inline]
fn at(place: NonZeroU32) -> usize {
    place.get() as usize - 1
}

impl<T> Packed<T> {
    pub fn new(count: usize, dense: bool) -> Self {
        Self {
            places: Entries::new(count, dense),
            values: Vec::new(),
            free: Vec::new(),
        }
    }

    #[inline]
    pub fn get(&self, index: &usize) -> Option<&T> {
        self.values[at(*self.places.get(index)?)].as_ref()
    }

    #[inline]
    pub fn insert(&mut self, index: usize, value: T) -> Option<T> {
        let place = self
            .places
            .get(&index)
            .copied()
            .or_else(|| self.free.pop())
            .unwrap_or_else(|| {
                self.values.push(None);
                NonZeroU32::try_from(self.values.len() as u32).expect("fewer entries than places")
            });
        // Of an entry held already too, for [`Entries::version`].
        self.places.insert(index, place);
        self.values[at(place)].replace(value)
    }

    #[inline]
    pub fn remove(&mut self, index: &usize) -> Option<T> {
        let place = self.places.remove(index)?;
        self.free.push(place);
        self.values[at(place)].take()
    }

    /// Every held entry in index order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> {
        self.places
            .iter()
            .filter_map(|(i, &place)| Some((i, self.values[at(place)].as_ref()?)))
    }

    /// See [`Entries::cursor`].
    pub fn cursor(&self) -> Cursor<'_, T> {
        Cursor {
            places: self.places.cursor(),
            values: &self.values,
        }
    }
}

impl<T> Default for Packed<T> {
    fn default() -> Self {
        Self::new(0, true)
    }
}

/// Which entries are held.
impl<T> std::ops::Deref for Packed<T> {
    type Target = Entries<NonZeroU32>;
    fn deref(&self) -> &Self::Target {
        &self.places
    }
}

impl<T> std::ops::Index<&usize> for Packed<T> {
    type Output = T;
    fn index(&self, index: &usize) -> &T {
        self.get(index).expect("occupied entry")
    }
}

/// See [`Entries::cursor`].
pub struct Cursor<'a, T> {
    places: entries::Cursor<'a, NonZeroU32>,
    values: &'a [Option<T>],
}

impl<'a, T> Cursor<'a, T> {
    #[inline]
    pub fn get(&mut self, index: usize) -> Option<&'a T> {
        self.values[at(*self.places.get(index)?)].as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A ring of which 40 entries hold something at a time, written all the way round again and again, against a plain map.
    #[test]
    fn a_ring_holds_what_a_map_does_and_keeps_room_only_for_what_it_held_at_once() {
        const N: usize = 5000;
        for dense in [true, false] {
            let (mut packed, mut map) = (Packed::new(N, dense), BTreeMap::new());
            for n in 0..4 * N {
                let i = n % N;
                assert_eq!(packed.insert(i, n), map.insert(i, n));
                // Written again, as an entry whose view changed.
                let version = packed.version();
                assert_eq!(packed.insert(i, n + 1), map.insert(i, n + 1));
                assert_ne!(packed.version(), version);
                let old = (n * 7919) % N;
                assert_eq!(packed.remove(&old), map.remove(&old));
                let gone = (i + N - 40) % N;
                assert_eq!(packed.remove(&gone), map.remove(&gone));
                assert_eq!(
                    (packed.get(&gone), packed.get(&i), packed.len()),
                    (None, map.get(&i), map.len())
                );
                if n % 499 == 0 {
                    assert!(packed.iter().eq(map.iter().map(|(&i, v)| (i, v))));
                    let mut cursor = packed.cursor();
                    assert!((0..N).all(|i| cursor.get(i) == map.get(&i)
                        && packed.contains_key(&i) == map.contains_key(&i)));
                }
            }
            assert!(
                packed.values.len() <= 41,
                "room for {}",
                packed.values.len()
            );
        }
    }
}

//! Dense descriptor-heap ownership: what each entry names, as a small id into a per-heap slab of
//! allocations with reference counts, instead of a hash map by entry index and another by
//! allocation pointer. An entry that keeps naming an allocation the heap already holds (the pool
//! buffer of every buffer view into one pool) costs an index and an increment: no hash, no retain,
//! no allocation.
//!
//! The residency rules of `Heap::commit_set` are kept by construction:
//! - each allocation carries the membership Metal last saw (`committed`); [`Dense::reconcile`]
//!   compares it with the desired one (`count != 0`) and issues at most one add or one remove per
//!   allocation, never both, never an add of a member or a remove of a non-member;
//! - an allocation no entry names any more stays owned by its slab slot until
//!   [`Dense::finish_commit`], which the caller runs only after the set was published, so a
//!   pending removal always names a live object and its address cannot be reused meanwhile.
use baremetal_core::fast_hash::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const PAGE: usize = 4096;

/// Pages and their bytes made by every live heap (`BAREMETAL_TRACE_MEMORY`).
static PAGES: AtomicUsize = AtomicUsize::new(0);
static PAGE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The pages all live dense heaps have made, and their bytes.
#[cfg(target_os = "macos")]
pub(crate) fn pages_live() -> (usize, usize) {
    (PAGES.load(Relaxed), PAGE_BYTES.load(Relaxed))
}
/// Direct-mapped Fibonacci cache of allocation keys -> slab ids: 256 slots (4 KiB L1D-resident)
/// eliminates `HashMap` lookups across both pool buffers and hot textures on ring-heap rewrites.
const DIRECT_SLOTS: usize = 256;
const DIRECT_FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn direct_slot(key: usize) -> usize {
    ((key as u64).wrapping_mul(DIRECT_FIB_MULT) >> 56) as usize
}

struct Slot<V> {
    /// Index into `allocations`; 0 names nothing.
    allocation: u32,
    read_only: bool,
    view: Option<V>,
}

struct Allocation<R> {
    key: usize,
    resource: R,
    /// Entries naming it: the desired membership is `count != 0`.
    count: usize,
    /// Whether the residency set holds it as of the last reconciliation.
    committed: bool,
    /// Already queued in `Dense::dirty_ids` for the next reconciliation.
    dirty: bool,
    /// Already queued in `Dense::sticky_ids` (was `committed && count == 0`).
    sticky: bool,
}

/// Whether a resource held by [`Dense`] is still live outside the heap (for sticky residency).
/// Resources that have already been destroyed/evicted outside the heap return `false` so
/// retiring their last descriptor slot marks the heap dirty immediately.
pub(crate) trait StickyAlive {
    #[inline]
    fn is_alive(&self) -> bool {
        true
    }
}

impl<T> StickyAlive for std::rc::Rc<T> {}

/// What one entry write changed, for the heap's dirty flag and typed-view count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Change {
    /// An allocation went from no entries to one.
    pub added: bool,
    /// An allocation lost its last entry.
    pub retired: bool,
    /// An allocation went from no entries to one and is not yet committed in the residency set.
    pub needs_add: bool,
    /// An allocation lost its last entry and is currently committed in the residency set.
    pub was_committed: bool,
    /// An allocation lost its last entry while already dead outside the heap.
    pub retired_dead: bool,
}

pub(crate) struct Dense<R, V> {
    pages: Vec<Option<Box<[Slot<V>]>>>,
    len: usize,
    /// Slot 0 is never used: id 0 means "names nothing".
    allocations: Vec<Option<Allocation<R>>>,
    free: Vec<u32>,
    ids: HashMap<usize, u32>,
    direct: Box<[(u64, u32); DIRECT_SLOTS]>,
    entries: usize,
    typed: usize,
    /// Allocations with entries (the old `alloc_counts.len()`).
    live: usize,
    /// Allocations with no entry, still owned for a pending reconciliation or sticky residency.
    retired: usize,
    /// Subset of `retired` that remain committed in Metal's residency set (`committed && count == 0`).
    sticky_count: usize,
    /// Uncommitted allocation ids whose membership changed since the last reconciliation.
    dirty_ids: Vec<u32>,
    /// Committed allocation ids that dropped to `count == 0` (candidates for lazy/sticky removal).
    sticky_ids: Vec<u32>,
    /// Allocation ids confirmed non-resident by reconciliation, waiting for [`Self::finish_commit`].
    retired_ids: Vec<u32>,
    /// Views of overwritten or cleared entries waiting for a commit, owned until [`Self::finish_commit`].
    views: Vec<V>,
    /// Whether retired allocations wait for a commit (a residency set exists). Without one they
    /// are released at once, as the per-encoder naming needs nothing kept.
    keep_retired: bool,
}

impl<R, V> Drop for Dense<R, V> {
    fn drop(&mut self) {
        let bytes: usize = self.pages.iter().flatten().map(|p| std::mem::size_of_val(&**p)).sum();
        PAGES.fetch_sub(self.pages_made(), Relaxed);
        PAGE_BYTES.fetch_sub(bytes, Relaxed);
    }
}

impl<R, V> Dense<R, V> {
    pub fn new(len: usize, keep_retired: bool) -> Self {
        Self {
            pages: std::iter::repeat_with(|| None).take(len.div_ceil(PAGE)).collect(),
            len,
            allocations: vec![None],
            free: Vec::new(),
            ids: HashMap::default(),
            direct: Box::new([(0, 0); DIRECT_SLOTS]),
            entries: 0,
            typed: 0,
            live: 0,
            retired: 0,
            sticky_count: 0,
            dirty_ids: Vec::new(),
            sticky_ids: Vec::new(),
            retired_ids: Vec::new(),
            views: Vec::new(),
            keep_retired,
        }
    }

    #[inline]
    fn slot(&self, index: usize) -> Option<&Slot<V>> {
        self.pages.get(index / PAGE)?.as_ref()?.get(index % PAGE)
    }

    /// The allocation key, resource and view of entry `index`, if it names an allocation.
    #[inline]
    pub fn get(&self, index: usize) -> Option<(usize, &R, Option<&V>)> {
        let slot = self.slot(index)?;
        let a = self.allocations[slot.allocation as usize].as_ref()?;
        Some((a.key, &a.resource, slot.view.as_ref()))
    }

    /// Whether entry `index` names allocation `key` with no view: the raw-buffer rewrite.
    #[inline]
    pub fn is_raw(&self, index: usize, key: usize) -> bool {
        self.slot(index).is_some_and(|slot| {
            slot.view.is_none()
                && !slot.read_only
                && self.allocations[slot.allocation as usize].as_ref().is_some_and(|a| a.key == key)
        })
    }

    #[inline]
    pub fn is_read_only(&self, index: usize) -> bool {
        self.slot(index).is_some_and(|slot| slot.read_only)
    }

    #[inline]
    pub fn set_read_only(&mut self, index: usize, read_only: bool) -> bool {
        if let Some(page) = self.pages.get_mut(index / PAGE).and_then(|p| p.as_mut()) {
            let slot = &mut page[index % PAGE];
            let changed = slot.read_only != read_only;
            slot.read_only = read_only;
            changed
        } else {
            false
        }
    }

    /// Every entry that names an allocation, in index order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, usize, &R, Option<&V>)> {
        let allocations = &self.allocations;
        self.pages.iter().enumerate().flat_map(move |(p, page)| {
            page.iter().flat_map(|slots| slots.iter().enumerate()).filter_map(move |(i, slot)| {
                let a = allocations[slot.allocation as usize].as_ref()?;
                Some((p * PAGE + i, a.key, &a.resource, slot.view.as_ref()))
            })
        })
    }

    /// The allocations entries name, with how many name each.
    pub fn counts(&self) -> impl Iterator<Item = (usize, usize, &R)> {
        self.allocations.iter().flatten().filter(|a| a.count != 0).map(|a| (a.key, a.count, &a.resource))
    }

    /// The pages of slots this heap has made.
    pub fn pages_made(&self) -> usize { self.pages.iter().flatten().count() }
    pub fn entries(&self) -> usize { self.entries }
    pub fn typed(&self) -> usize { self.typed }
    pub fn live(&self) -> usize { self.live }
    pub fn retired(&self) -> usize { self.retired }
    pub fn sticky_retired(&self) -> usize { self.sticky_count }
    pub fn uncommitted_retired(&self) -> usize { self.retired.saturating_sub(self.sticky_count) }
    pub fn retired_views(&self) -> usize { self.views.len() }

    /// Whether any sticky-retired allocation (`committed && count == 0`) satisfies `pred`.
    pub fn has_sticky_matching(&self, mut pred: impl FnMut(usize, &R) -> bool) -> bool {
        self.sticky_ids.iter().any(|&id| {
            self.allocations[id as usize]
                .as_ref()
                .is_some_and(|a| a.committed && a.count == 0 && pred(a.key, &a.resource))
        })
    }

    /// The keys the residency set holds as of the last reconciliation.
    #[cfg(test)]
    pub fn membership(&self) -> std::collections::HashSet<usize> {
        self.allocations.iter().flatten().filter(|a| a.committed).map(|a| a.key).collect()
    }

    /// The slab id of allocation `key`, made (with no entries yet) if the heap does not hold it.
    #[inline]
    fn id(&mut self, key: usize, make: impl FnOnce() -> R) -> u32 {
        let slot = direct_slot(key);
        // SAFETY: `slot < DIRECT_SLOTS` (256, top 8 bits of u64).
        let (k, id) = unsafe { *self.direct.get_unchecked(slot) };
        if id != 0 && k == key as u64 {
            return id;
        }
        self.id_slow(key, slot, make)
    }

    #[cold]
    fn id_slow(&mut self, key: usize, slot: usize, make: impl FnOnce() -> R) -> u32 {
        let id = match self.ids.get(&key) {
            Some(id) => *id,
            None => {
                let a = Some(Allocation {
                    key,
                    resource: make(),
                    count: 0,
                    committed: false,
                    dirty: false,
                    sticky: false,
                });
                let id = match self.free.pop() {
                    Some(id) => {
                        self.allocations[id as usize] = a;
                        id
                    }
                    None => {
                        let id = u32::try_from(self.allocations.len()).expect("allocation slab fits u32");
                        self.allocations.push(a);
                        id
                    }
                };
                self.ids.insert(key, id);
                // No entry yet: the caller's increment takes it out of the retired count again.
                self.retired += 1;
                id
            }
        };
        // SAFETY: `slot < DIRECT_SLOTS`.
        unsafe { *self.direct.get_unchecked_mut(slot) = (key as u64, id) };
        id
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn set(&mut self, index: usize, key: Option<usize>, make: impl FnOnce() -> R, view: Option<V>) -> Change
    where
        R: StickyAlive,
    {
        self.set_entry(index, key, make, view, false)
    }

    /// Combined check + update for `Metal::heap_entry_ref`: inspects `pages[index / PAGE][index % PAGE]`
    /// once instead of 2–3 times (`get` + `is_read_only` + `set_entry`). Returns `None` when the
    /// slot already holds the exact `(key, view_ptr, words)` (no write performed); otherwise writes
    /// `words` via `write_words` and returns `Some((change, ro_changed, view_changed))`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write_entry_fused(
        &mut self,
        index: usize,
        key: Option<usize>,
        same_view_fn: impl FnOnce(Option<&V>) -> bool,
        words_equal: impl FnOnce() -> bool,
        write_words: impl FnOnce(),
        make: impl FnOnce() -> R,
        view: impl FnOnce() -> Option<V>,
        read_only: bool,
    ) -> Option<(Change, bool, bool)>
    where
        R: StickyAlive,
    {
        assert!(index < self.len, "descriptor index {index} out of {}", self.len);
        let page_idx = index / PAGE;
        let slot_idx = index % PAGE;
        let (old_id, old_key, same_view, had_old_view, was_ro) =
            if let Some(page) = self.pages[page_idx].as_deref() {
                let s = &page[slot_idx];
                let old_id = s.allocation;
                let old_key = self.allocations[old_id as usize].as_ref().map(|a| a.key);
                let sv = same_view_fn(s.view.as_ref());
                (old_id, old_key, sv, s.view.is_some(), s.read_only)
            } else {
                let sv = same_view_fn(None);
                (0, None, sv, false, false)
            };
        if old_key == key && same_view && words_equal() {
            return None;
        }
        write_words();
        let new_ro = key.is_some() && read_only;
        if old_key == key && same_view {
            let ro_changed = if let Some(page) = self.pages[page_idx].as_deref_mut() {
                let s = &mut page[slot_idx];
                let ch = s.read_only != new_ro;
                s.read_only = new_ro;
                ch
            } else {
                false
            };
            return Some((Change::default(), ro_changed, false));
        }
        let new_view = view();
        let has_new_view = new_view.is_some();
        if self.pages[page_idx].is_none() {
            if key.is_none() {
                return Some((Change::default(), false, false));
            }
            let first = index - slot_idx;
            let made: Box<[Slot<V>]> = (0..PAGE.min(self.len - first))
                .map(|_| Slot { allocation: 0, read_only: false, view: None })
                .collect();
            PAGES.fetch_add(1, Relaxed);
            PAGE_BYTES.fetch_add(std::mem::size_of_val(&*made), Relaxed);
            self.pages[page_idx] = Some(made);
        }
        let new_id = if old_key == key {
            old_id
        } else {
            key.map_or(0, |k| self.id(k, make))
        };
        let mut change = Change::default();
        if old_id != new_id {
            if new_id != 0 {
                let a = self.allocations[new_id as usize].as_mut().expect("named allocation");
                if a.count == 0 {
                    self.retired -= 1;
                    self.live += 1;
                    change.added = true;
                    if a.committed {
                        self.sticky_count -= 1;
                    } else {
                        change.needs_add = true;
                        if self.keep_retired && !a.dirty {
                            a.dirty = true;
                            self.dirty_ids.push(new_id);
                        }
                    }
                }
                a.count += 1;
            }
            if old_id != 0 {
                let a = self.allocations[old_id as usize].as_mut().expect("counted allocation");
                a.count -= 1;
                if a.count == 0 {
                    self.retired += 1;
                    self.live -= 1;
                    change.retired = true;
                    if a.committed {
                        change.was_committed = true;
                        change.retired_dead = !a.resource.is_alive();
                        self.sticky_count += 1;
                        if self.keep_retired && !a.sticky {
                            a.sticky = true;
                            self.sticky_ids.push(old_id);
                        }
                    } else if self.keep_retired && !a.dirty {
                        a.dirty = true;
                        self.dirty_ids.push(old_id);
                    }
                }
            }
            self.entries = self.entries + usize::from(new_id != 0) - usize::from(old_id != 0);
        }
        let slot = &mut self.pages[page_idx].as_mut().expect("made")[slot_idx];
        slot.allocation = new_id;
        slot.read_only = new_id != 0 && read_only;
        if had_old_view || has_new_view {
            self.typed = self.typed + usize::from(has_new_view) - usize::from(had_old_view);
            let old_view = std::mem::replace(&mut slot.view, new_view);
            if self.keep_retired && let Some(old_view) = old_view {
                self.views.push(old_view);
            }
        }
        if change.retired && !self.keep_retired {
            drop(self.release(old_id));
        }
        Some((change, was_ro != (new_id != 0 && read_only), had_old_view || has_new_view))
    }

    /// Entry `index` now names allocation `key` (none: nothing) through `view`. `make` produces
    /// the owned resource only when the heap does not hold `key` yet (a retired allocation not
    /// yet reconciled is still held, so naming it again cancels its removal).
    #[inline]
    pub fn set_entry(
        &mut self,
        index: usize,
        key: Option<usize>,
        make: impl FnOnce() -> R,
        view: Option<V>,
        read_only: bool,
    ) -> Change
    where
        R: StickyAlive,
    {
        assert!(index < self.len, "descriptor index {index} out of {}", self.len);
        let page = &mut self.pages[index / PAGE];
        if page.is_none() {
            if key.is_none() { return Change::default(); }
            let first = index - index % PAGE;
            let made: Box<[Slot<V>]> = (0..PAGE.min(self.len - first))
                .map(|_| Slot { allocation: 0, read_only: false, view: None })
                .collect();
            PAGES.fetch_add(1, Relaxed);
            PAGE_BYTES.fetch_add(std::mem::size_of_val(&*made), Relaxed);
            *page = Some(made);
        }
        let old_id = page.as_ref().expect("made")[index % PAGE].allocation;
        let old_key = self.allocations[old_id as usize].as_ref().map(|a| a.key);
        let new_id = if old_key == key { old_id } else { key.map_or(0, |k| self.id(k, make)) };
        let mut change = Change::default();
        if old_id != new_id {
            if new_id != 0 {
                let a = self.allocations[new_id as usize].as_mut().expect("named allocation");
                if a.count == 0 {
                    self.retired -= 1;
                    self.live += 1;
                    change.added = true;
                    if a.committed {
                        self.sticky_count -= 1;
                    } else {
                        change.needs_add = true;
                        if self.keep_retired && !a.dirty {
                            a.dirty = true;
                            self.dirty_ids.push(new_id);
                        }
                    }
                }
                a.count += 1;
            }
            if old_id != 0 {
                let a = self.allocations[old_id as usize].as_mut().expect("counted allocation");
                a.count -= 1;
                if a.count == 0 {
                    self.retired += 1;
                    self.live -= 1;
                    change.retired = true;
                    if a.committed {
                        change.was_committed = true;
                        change.retired_dead = !a.resource.is_alive();
                        self.sticky_count += 1;
                        if self.keep_retired && !a.sticky {
                            a.sticky = true;
                            self.sticky_ids.push(old_id);
                        }
                    } else if self.keep_retired && !a.dirty {
                        a.dirty = true;
                        self.dirty_ids.push(old_id);
                    }
                }
            }
            self.entries = self.entries + usize::from(new_id != 0) - usize::from(old_id != 0);
        }
        let slot = &mut self.pages[index / PAGE].as_mut().expect("made")[index % PAGE];
        slot.allocation = new_id;
        slot.read_only = new_id != 0 && read_only;
        if slot.view.is_some() || view.is_some() {
            self.typed = self.typed + usize::from(view.is_some()) - usize::from(slot.view.is_some());
            let old_view = std::mem::replace(&mut slot.view, view);
            // Any overwritten or cleared view waits for the commit when residency sets are on,
            // even if another entry still keeps its backing allocation resident.
            if self.keep_retired && let Some(old_view) = old_view {
                self.views.push(old_view);
            }
        }
        if change.retired && !self.keep_retired { drop(self.release(old_id)); }
        change
    }

    /// Slab slot `id` has no entry and nothing pending in Metal: the heap lets the object go.
    fn release(&mut self, id: u32) -> R {
        let a = self.allocations[id as usize].take().expect("a retired allocation");
        assert!(a.count == 0 && !a.committed, "only an allocation Metal no longer holds is released");
        self.ids.remove(&a.key);
        self.free.push(id);
        self.retired -= 1;
        let slot = direct_slot(a.key);
        if self.direct[slot].1 == id {
            self.direct[slot] = (0, 0);
        }
        a.resource
    }

    /// Brings Metal's membership to the exact desired one in O(changed) time: one `add` for each
    /// allocation with entries the set does not hold, one `remove` for each it holds that has none.
    /// The caller publishes the set (if either count is not 0) and only then calls [`Self::finish_commit`].
    pub fn reconcile(&mut self, add: impl FnMut(&R), remove: impl FnMut(&R)) -> (u64, u64) {
        self.reconcile_sticky(add, remove, |_, _| true)
    }

    /// Brings Metal's membership up to date in O(changed + sticky) time, removing a committed
    /// `count == 0` allocation only when `should_remove(key, resource)` returns `true`.
    /// Live allocations where `should_remove` returns `false` remain committed and owned so
    /// ring-heap `1 -> 0 -> 1` overwrites trigger zero residency-set commits.
    pub fn reconcile_sticky(
        &mut self,
        mut add: impl FnMut(&R),
        mut remove: impl FnMut(&R),
        mut should_remove: impl FnMut(usize, &R) -> bool,
    ) -> (u64, u64) {
        let (mut adds, mut removes) = (0, 0);
        for id in self.dirty_ids.drain(..) {
            let Some(a) = self.allocations[id as usize].as_mut() else { continue };
            a.dirty = false;
            match (a.committed, a.count != 0) {
                (false, true) => {
                    add(&a.resource);
                    adds += 1;
                    a.committed = true;
                }
                (false, false) => {
                    self.retired_ids.push(id);
                }
                (true, false) => {
                    if should_remove(a.key, &a.resource) {
                        remove(&a.resource);
                        removes += 1;
                        a.committed = false;
                        self.sticky_count -= 1;
                        self.retired_ids.push(id);
                    } else if !a.sticky {
                        a.sticky = true;
                        self.sticky_ids.push(id);
                    }
                }
                (true, true) => {}
            }
        }
        let mut i = 0;
        while i < self.sticky_ids.len() {
            let id = self.sticky_ids[i];
            let Some(a) = self.allocations[id as usize].as_mut() else {
                self.sticky_ids.swap_remove(i);
                continue;
            };
            if a.count != 0 {
                // Re-used while still resident: leave committed, drop from sticky list.
                a.sticky = false;
                self.sticky_ids.swap_remove(i);
            } else if !a.committed {
                a.sticky = false;
                self.retired_ids.push(id);
                self.sticky_ids.swap_remove(i);
            } else if should_remove(a.key, &a.resource) {
                remove(&a.resource);
                removes += 1;
                a.committed = false;
                a.sticky = false;
                self.sticky_count -= 1;
                self.retired_ids.push(id);
                self.sticky_ids.swap_remove(i);
            } else {
                i += 1;
            }
        }
        (adds, removes)
    }

    /// The reconciled membership is published (or had no difference): the heap lets its retired
    /// non-committed objects and their views go, and returns them. Work submitted before may still
    /// read them (the caller keeps them until it has finished).
    pub fn finish_commit(&mut self) -> (Vec<R>, Vec<V>) {
        let mut gone = Vec::new();
        let mut retired = std::mem::take(&mut self.retired_ids);
        for id in retired.drain(..) {
            if self.allocations[id as usize].as_ref().is_some_and(|a| a.count == 0 && !a.committed) {
                gone.push(self.release(id));
            }
        }
        self.retired_ids = retired;
        debug_assert_eq!(self.retired, self.sticky_count);
        (gone, std::mem::take(&mut self.views))
    }

    /// Drains views of overwritten or cleared entries without reconciling allocations (when no
    /// residency-set membership changed).
    pub fn take_retired_views(&mut self) -> Vec<V> {
        std::mem::take(&mut self.views)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::{reconcile, replace};
    use std::{collections::HashSet, rc::Rc};

    /// The old maps and the dense state under the same random writes: counts after every write,
    /// the adds and removes of every commit, and the committed membership.
    #[test]
    fn pages_made_counts_pages_with_an_entry() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(10 * PAGE, false);
        assert_eq!(dense.pages_made(), 0);
        dense.set(7 * PAGE + 3, Some(1), || Rc::new(1), None);
        assert_eq!(dense.pages_made(), 1);
    }

    #[test]
    fn random_sequences_match_old_maps_and_retain_through_commit() {
        use std::collections::HashMap;
        const SLOTS: usize = 8195;
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(SLOTS, true);
        let mut slots: Vec<Option<(usize, bool)>> = vec![None; SLOTS];
        let (mut counts, mut retired, mut membership) = (HashMap::new(), HashMap::new(), HashSet::new());
        // One object per key while the old maps hold it, as one Metal object has one address.
        let mut objects: HashMap<usize, Rc<usize>> = HashMap::new();
        let mut seed = 0x243f6a8885a308d3u64;
        let mut commits = 0;
        for n in 0..200_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Fewer slots than keys (both ends and across a page boundary), so allocations do
            // lose their last entry between commits.
            let i = match (seed >> 20) as usize % 14 { 12 => 0, 13 => SLOTS - 1, w => 4090 + w };
            let key = (!(seed >> 16).is_multiple_of(4)).then_some((seed >> 32) as usize % 23);
            let typed = key.is_some() && (seed >> 40).is_multiple_of(3);
            let resource = key.map(|k| objects.entry(k).or_insert_with(|| Rc::new(k)).clone());
            let (added, gone) = replace(&mut counts, slots[i].map(|(k, _)| k), key.zip(resource.as_ref()));
            let old_retired = gone.is_some();
            if let Some((id, r)) = gone { retired.insert(id, r); }
            let made = std::cell::Cell::new(false);
            let change = dense.set(i, key, || { made.set(true); resource.clone().expect("a key") }, typed.then(|| Rc::new(n)));
            assert_eq!((change.added, change.retired), (added, old_retired));
            if made.get() { assert!(added, "an object is taken only for an allocation the heap did not hold"); }
            slots[i] = key.map(|k| (k, typed));
            assert_eq!(dense.get(i).map(|(k, r, v)| (k, **r, v.is_some())), key.map(|k| (k, k, typed)));
            if n % 64 == 0 {
                assert_eq!(dense.counts().map(|(k, n, _)| (k, n)).collect::<HashMap<_, _>>(), counts.iter().map(|(&k, (n, _))| (k, *n)).collect());
                assert_eq!(dense.live(), counts.len());
                assert_eq!(dense.entries(), slots.iter().flatten().count());
                assert_eq!(dense.typed(), slots.iter().flatten().filter(|s| s.1).count());
                assert_eq!(dense.iter().map(|(i, k, _, v)| (i, (k, v.is_some()))).collect::<Vec<_>>(),
                    slots.iter().enumerate().filter_map(|(i, s)| s.map(|s| (i, s))).collect::<Vec<_>>());
            }
            // Every member, old and new, is owned until the commit that removes it.
            for id in &membership { assert!(counts.contains_key(id) || retired.contains_key(id)); }
            if n % 37 == 0 || n == 199_999 {
                let (mut adds, mut removes) = (HashSet::new(), HashSet::new());
                let before = dense.membership();
                dense.reconcile(
                    |r| { assert!(adds.insert(**r), "added twice"); assert!(!before.contains(&**r), "added a member"); },
                    |r| { assert!(removes.insert(**r), "removed twice"); assert!(before.contains(&**r), "removed a non-member"); },
                );
                assert!(adds.is_disjoint(&removes));
                let (mut old_adds, mut old_removes) = (HashSet::new(), HashSet::new());
                reconcile(&counts, &mut membership, &retired, |r| { old_adds.insert(**r); }, |r| { old_removes.insert(**r); });
                commits += usize::from(!old_removes.is_empty());
                assert_eq!((adds, removes), (old_adds, old_removes));
                assert_eq!(dense.membership(), membership);
                dense.finish_commit();
                retired.clear();
                assert_eq!((dense.retired(), dense.retired_views()), (0, 0));
                objects.retain(|k, _| counts.contains_key(k));
            }
        }
        assert!(commits > 100, "the sequence must exercise removals: {commits}");
    }

    #[test]
    fn retirement_readdition_recycling_and_same_pool_do_not_clone() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(8195, true);
        let resource = Rc::new(7);
        let weak = Rc::downgrade(&resource);
        dense.set(4096, Some(7), || resource.clone(), None);
        dense.set(8194, Some(7), || panic!("the heap already holds it"), None);
        dense.set(4096, Some(7), || panic!("same allocation"), None);
        assert!(dense.is_raw(4096, 7) && !dense.is_raw(4096, 8) && !dense.is_raw(0, 7));
        assert_eq!(Rc::strong_count(&resource), 2);
        assert_eq!(dense.reconcile(|_| {}, |_| unreachable!()), (1, 0));
        dense.finish_commit();
        drop(resource);
        dense.set(4096, None, || unreachable!(), None);
        assert_eq!(dense.set(8194, None, || unreachable!(), None), Change { added: false, retired: true, needs_add: false, was_committed: true, retired_dead: false });
        assert!(weak.upgrade().is_some(), "owned until the removal is committed");
        // Named again before the commit: the removal is cancelled, with the object the heap kept.
        assert_eq!(dense.set(0, Some(7), || panic!("retired allocation reused"), None), Change { added: true, retired: false, needs_add: false, was_committed: false, retired_dead: false });
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| unreachable!()), (0, 0));
        dense.finish_commit();
        dense.set(0, None, || unreachable!(), None);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| assert!(weak.upgrade().is_some())), (0, 1));
        assert!(weak.upgrade().is_some());
        dense.finish_commit();
        assert!(weak.upgrade().is_none());
        // The slab slot and the recent list do not resurrect the old key.
        dense.set(0, Some(8), || Rc::new(8), None);
        assert_eq!(dense.counts().map(|(k, n, _)| (k, n)).collect::<Vec<_>>(), [(8, 1)]);
        assert!(dense.get(8194).is_none());
    }

    #[test]
    fn views_wait_with_their_retired_allocation_and_no_set_releases_at_once() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(4, true);
        let (buffer, view) = (Rc::new(1), Rc::new(2));
        dense.set(0, Some(1), || buffer.clone(), Some(view.clone()));
        dense.set(1, Some(1), || unreachable!(), None);
        assert_eq!(dense.typed(), 1);
        // Another entry still names the buffer: the replaced view still waits for finish_commit.
        dense.set(0, Some(1), || unreachable!(), None);
        assert_eq!((Rc::strong_count(&view), dense.retired_views(), dense.typed()), (2, 1, 0));
        dense.set(1, Some(1), || unreachable!(), Some(view.clone()));
        dense.set(0, None, || unreachable!(), None);
        dense.set(1, None, || unreachable!(), None);
        assert_eq!((dense.retired(), dense.retired_views(), Rc::strong_count(&view), Rc::strong_count(&buffer)), (1, 2, 3, 2));
        dense.reconcile(|_| unreachable!(), |_| unreachable!());
        dense.finish_commit();
        assert_eq!((Rc::strong_count(&view), Rc::strong_count(&buffer)), (1, 1));

        let mut unset = Dense::<Rc<usize>, Rc<usize>>::new(4, false);
        unset.set(0, Some(1), || buffer.clone(), Some(view.clone()));
        unset.set(0, None, || unreachable!(), None);
        assert_eq!((unset.retired(), unset.retired_views(), Rc::strong_count(&view), Rc::strong_count(&buffer)), (0, 0, 1, 1));
        unset.set(3, Some(1), || buffer.clone(), None);
        assert_eq!(unset.counts().count(), 1);
    }

    #[test]
    fn overwritten_or_cleared_view_waits_for_commit_even_when_allocation_stays_live() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(4, true);
        let (buffer, view1, view2) = (Rc::new(1), Rc::new(2), Rc::new(3));
        dense.set(0, Some(1), || buffer.clone(), Some(view1.clone()));
        dense.set(1, Some(1), || unreachable!(), None);
        assert_eq!(dense.reconcile(|_| {}, |_| unreachable!()), (1, 0));
        dense.finish_commit();
        assert_eq!(dense.typed(), 1);

        // Overwrite with a raw entry while slot 1 still holds allocation 1 (`!change.retired`),
        // and drain it through the views-only fast path without reconciling allocations.
        let change = dense.set(0, Some(1), || unreachable!(), None);
        assert!(!change.retired);
        assert_eq!(dense.retired_views(), 1);
        assert_eq!(Rc::strong_count(&view1), 2);
        let flushed = dense.take_retired_views();
        assert_eq!((flushed.len(), dense.retired_views(), Rc::strong_count(&view1)), (1, 0, 2));
        drop(flushed);
        assert_eq!(Rc::strong_count(&view1), 1);

        // Replace a typed view with another typed view, then clear it while slot 1 stays live.
        let change = dense.set(0, Some(1), || unreachable!(), Some(view2.clone()));
        assert!(!change.retired);
        let change = dense.set(0, None, || unreachable!(), None);
        assert!(!change.retired);
        assert_eq!(dense.retired_views(), 1);
        assert_eq!(Rc::strong_count(&view2), 2);

        dense.reconcile(|_| unreachable!(), |_| unreachable!());
        dense.finish_commit();
        assert_eq!((dense.retired_views(), Rc::strong_count(&view1), Rc::strong_count(&view2)), (0, 1, 1));
    }

    #[test]
    fn read_only_flags_track_live_entries() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(16, true);
        dense.set_entry(0, Some(1), || Rc::new(1), None, true);
        dense.set_entry(1, Some(2), || Rc::new(2), None, false);
        assert!(dense.is_read_only(0));
        assert!(!dense.is_read_only(1));

        assert_eq!(dense.reconcile(|_| {}, |_| {}), (2, 0));
        dense.finish_commit();

        dense.set_entry(0, None, || unreachable!(), None, false);
        dense.set_entry(1, None, || unreachable!(), None, false);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| {}), (0, 2));
        dense.finish_commit();
        assert_eq!(dense.retired(), 0);
    }

    #[test]
    fn sticky_reconcile_keeps_live_allocations_and_removes_only_evicted_or_swept() {
        let mut dense = Dense::<Rc<usize>, Rc<usize>>::new(16, true);
        let live_tex = Rc::new(10);
        let dead_tex = Rc::new(20);
        let c1 = dense.set_entry(0, Some(10), || live_tex.clone(), None, true);
        let c2 = dense.set_entry(1, Some(20), || dead_tex.clone(), None, true);
        assert!(c1.needs_add && c2.needs_add);
        assert_eq!(dense.reconcile_sticky(|_| {}, |_| unreachable!(), |_, _| false), (2, 0));
        dense.finish_commit();
        assert_eq!(dense.sticky_retired(), 0);

        // Both drop 1 -> 0 on ring-heap overwrite.
        let r1 = dense.set_entry(0, None, || unreachable!(), None, false);
        let r2 = dense.set_entry(1, None, || unreachable!(), None, false);
        assert!(r1.retired && r1.was_committed);
        assert!(r2.retired && r2.was_committed);
        assert_eq!(dense.sticky_retired(), 2);

        // Reconcile while only key 20 is evicted (dead): key 10 stays sticky-resident!
        let mut removed = Vec::new();
        let (adds, removes) = dense.reconcile_sticky(
            |_| unreachable!(),
            |r| removed.push(**r),
            |key, _| key == 20,
        );
        assert_eq!((adds, removes), (0, 1));
        assert_eq!(removed, [20]);
        let (gone, _) = dense.finish_commit();
        assert_eq!(gone.len(), 1);
        assert_eq!(*gone[0], 20);
        assert_eq!(dense.sticky_retired(), 1);
        assert_eq!(dense.membership(), HashSet::from([10]));

        // Ring heap re-binds key 10: zero clone, zero needs_add, zero commit!
        let readd = dense.set_entry(2, Some(10), || panic!("still owned by sticky dense"), None, true);
        assert!(readd.added && !readd.needs_add);
        assert_eq!(dense.sticky_retired(), 0);
        assert_eq!(dense.reconcile_sticky(|_| unreachable!(), |_| unreachable!(), |_, _| true), (0, 0));
        dense.finish_commit();
        assert_eq!(dense.membership(), HashSet::from([10]));

        // Clear key 10 again and sweep it via eager reconcile.
        dense.set_entry(2, None, || unreachable!(), None, false);
        assert_eq!(dense.sticky_retired(), 1);
        assert_eq!(dense.reconcile(|_| unreachable!(), |_| {}), (0, 1));
        let (gone, _) = dense.finish_commit();
        assert_eq!(gone.len(), 1);
        assert_eq!(dense.sticky_retired(), 0);
        assert!(dense.membership().is_empty());
    }
}

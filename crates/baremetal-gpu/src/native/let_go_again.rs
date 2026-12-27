//! `BAREMETAL_TARGETS_LET_GO`, the host's part: a render target that was let go (`textures/let_go.rs`) is made again for the
//! submission that names it, while the slots of its tables are read: for all commands together, or by each command where
//! `BAREMETAL_SLOT_RUNS` does not act (with `BAREMETAL_POOL_CHUNKS` only under `BAREMETAL_SLOT_PIECES`).
//!
//! No table names a texture that a program takes from the heap at an index of its own. For one that is only read, the bake
//! finds the index (`textures/bake.rs`). 123 of the title's 19,106 programs write one, and with each the index is one word of a
//! buffer in its tables. That word is read here, and the slot it says as if a table named it.
use super::*;
use crate::native::textures::bake::{CBV_BYTES, read_title_bytes};
use baremetal_core::fast_hash::HashSet;
use baremetal_metal::frame_time::{count, maximum};

/// The textures that the programs of a submission pick to write.
pub(super) struct Picks<B: GraphicsBackend> {
    /// Their heap slots.
    pub(super) slots: Vec<(Rc<NativeHeap<B>>, usize)>,
    /// The words read so far: the heap and the entry of the buffer's view, and the byte in the buffer.
    read: HashSet<(u64, usize, Option<u32>)>,
    /// One is not known.
    any: bool,
}

impl<B: DescriptorBackend> Picks<B> {
    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            read: HashSet::default(),
            any: false,
        }
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Gives up target `key` as [`Self::evict_texture`] does. One made as `desc` says and filled with `packed` is the same.
    pub(in crate::native) fn let_target_go(
        &self,
        key: usize,
        desc: TextureDesc,
        packed: Option<Packed>,
    ) {
        let unordered = self.ever_unordered(key);
        self.evict_texture(key);
        self.let_go
            .borrow_mut()
            .insert(key, (desc, unordered, packed));
    }

    /// Makes target `key` that was let go as `desc` says, with what it held, before any work can name it.
    pub(in crate::native) fn make_filled(
        &self,
        key: usize,
        desc: &TextureDesc,
    ) -> Result<Rc<B::Texture>, String> {
        if crate::native::textures::is_placed_key(key) {
            self.backend.trace_placed_request(desc);
        }
        let texture = {
            let _time = baremetal_metal::frame_time::placed_timer(Metric::PlacedAlloc);
            self.texture(desc)?
        };
        if let Some((.., Some(packed))) = self.let_go.borrow().get(&key) {
            let (_time, start) = (
                Timer::counted(Metric::TargetsUnpack, Metric::TargetsUnpacked),
                std::time::Instant::now(),
            );
            let fits = self.backend.unpack_texture(packed, &texture);
            maximum(
                Metric::TargetsUnpackMostUs,
                start.elapsed().as_micros() as u64,
            );
            if !fits {
                count(Metric::TargetsPackWrong, 1);
                tracing::warn!(
                    target = format!("{key:#x}"),
                    ?desc,
                    "a packed target does not fit the one made again"
                );
            }
        }
        Ok(texture)
    }

    /// The textures that programs picked to write since the last call, and whether one was not known. The first call begins
    /// this.
    pub(in crate::native) fn take_picked(&self) -> (CacheSet<usize>, bool) {
        self.picked
            .replace(Some(Default::default()))
            .unwrap_or_default()
    }

    /// Adds what a command with this program and these arguments picks to write.
    pub(super) fn note_picks(
        &self,
        root: &[Option<Root<B>>],
        binding: Option<&Binding>,
        picks: &mut Picks<B>,
    ) {
        if self.picked.borrow().is_none() {
            return;
        }
        let Some(Binding { picks_written, .. }) = binding else {
            return;
        };
        let known = picks_written.as_ref().is_some_and(|words| {
            words
                .iter()
                .all(|&(table, entry, at)| match root.get(usize::from(table)) {
                    Some(Some(Root::Table(heap, first))) => {
                        self.read_picks(heap, first + entry as usize, at, picks)
                    }
                    _ => false,
                })
        });
        picks.any |= !known;
    }

    /// Adds the slots of `heap` that the buffer in its entry `entry` says at byte `at`, or at any of its first. Whether it was
    /// read.
    fn read_picks(
        &self,
        heap: &Rc<NativeHeap<B>>,
        entry: usize,
        at: Option<u32>,
        picks: &mut Picks<B>,
    ) -> bool {
        if !picks.read.insert((heap.start, entry, at)) {
            return true;
        }
        let Some((address, size)) = self.entry_buffer(heap, entry) else {
            return false;
        };
        let at_end = at.map_or(u64::from(size), |at| u64::from(at) + 4);
        // shortcut: a computed place is taken to be in the first CBV_BYTES, as the bake takes it; the title has a handful of indices
        // there, one for each level it writes.
        let from = u64::from(at.unwrap_or(0));
        let mut words = vec![0; (at_end - from).min(CBV_BYTES as u64) as usize];
        if at_end > size.into() || !read_title_bytes(&self.memory(), address + from, &mut words) {
            return false;
        }
        let slots = words
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word) as usize);
        picks.slots.extend(
            slots
                .filter(|&slot| slot < heap.count)
                .map(|slot| (heap.clone(), slot)),
        );
        true
    }

    /// Makes the targets again that were let go and that the slots read so far name. `Title` takes them over at the next sync
    /// ([`Self::take_wanted`]). Whether one was made.
    pub(in crate::native) fn make_let_go_again(&self) -> bool {
        let named: Vec<_> = self
            .wanted
            .borrow()
            .iter()
            .copied()
            .filter(|key| self.let_go.borrow().contains_key(key))
            .collect();
        let mut made = false;
        for key in named {
            let Some(desc) = self.let_go.borrow().get(&key).map(|let_go| let_go.0) else {
                continue;
            };
            match self.make_filled(key, &desc) {
                Ok(texture) => {
                    self.register_made(key, &texture, &desc);
                    self.remirror_shown(key);
                    made = true;
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?desc, "a target let go was not made again for its submission")
                }
            }
        }
        made
    }

    /// Reads what the programs of `lists` pick to write, where the commands read their tables themselves.
    pub(super) fn read_picked(&self, lists: &[&NativeList<B>]) {
        if self.picked.borrow().is_none() {
            return;
        }
        let mut picks = Picks::new();
        for (root, binding) in self.table_commands(lists) {
            self.note_picks(root, binding, &mut picks);
        }
        loop {
            // Not as a table of one: that reads the slots after it too, and what they name would never stay away.
            for (heap, slot) in &picks.slots {
                let _ = self.mirror(heap.start + *slot as u64 * Self::step(heap.kind));
            }
            if !self.make_picked_again(&picks) {
                return;
            }
        }
    }

    /// [`Self::make_let_go_again`] once the slots of `picks` are read, too: all that a program can write if it is not known which
    /// one it picks.
    pub(super) fn make_picked_again(&self, picks: &Picks<B>) -> bool {
        if picks.any {
            self.wanted.borrow_mut().extend(
                self.let_go
                    .borrow()
                    .iter()
                    .filter(|(_, let_go)| let_go.1)
                    .map(|(&key, _)| key),
            );
        }
        let made = self.make_let_go_again();
        if let Some((keys, any)) = &mut *self.picked.borrow_mut() {
            *any |= picks.any;
            keys.extend(
                picks
                    .slots
                    .iter()
                    .filter_map(|(heap, slot)| self.shows_at(heap, *slot)),
            );
        }
        made
    }

    /// What a submission does once its slots are read, if its programs pick `slots` to write, and one that is not known if `any`.
    #[cfg(test)]
    pub(in crate::native) fn submit_picks(
        &self,
        slots: Vec<(Rc<NativeHeap<B>>, usize)>,
        any: bool,
    ) {
        self.make_picked_again(&Picks {
            slots,
            any,
            ..Picks::new()
        });
    }
}

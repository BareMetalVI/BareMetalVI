//! Immutable two-level tables for the rare case where every staging slot is busy.
//!
//! In a large submission, mapping changes can arrive between any two commands.
//! Reusing a table by overwriting it would retroactively change earlier commands.
//! Instead grow backwards in a shared allocation. Every new directory can still
//! reach all previous L2 blocks using positive, whole-block offsets. Only the
//! directory, its null block and changed L2 blocks are new. A GPU reader never
//! sees a write to any part of its previous table.

use super::{BLOCK, ComputeBackend, DirtyL2Runs, LEVEL_1, Pages, Rc};

const BLOCK_BYTES: usize = BLOCK * 4;
const HEAD_BLOCKS: usize = (LEVEL_1 + BLOCK).div_ceil(BLOCK);

pub(in crate::native) struct Burst<B: ComputeBackend> {
    storage: Pages<B>,
    // Offset of the newest directory, measured in whole L2 blocks.
    start: usize,
    // Relative to storage plus the directory size. Zero still means unmapped.
    absolute: Vec<u32>,
    directory: Vec<u32>,
}

impl<B: ComputeBackend> Burst<B> {
    /// Preserve each distinct address map, including generations prepared together
    /// before any work is submitted. If reserve space is unavailable the caller
    /// can still use an exact-size allocation.
    pub(in crate::native) fn publish(
        active: &mut Option<Self>,
        backend: &B,
        words: &[u32],
        dirty: &DirtyL2Runs,
    ) -> Option<Rc<Pages<B>>> {
        if !dirty.full_rebuild
            && let Some(frame) = active
            && frame.append(words, dirty)
        {
            return Some(frame.current());
        }
        *active = None;
        let bytes = std::mem::size_of_val(words);
        // One extra table's worth of edits, bounded even for very sparse pools.
        let extra = bytes.clamp(2 << 20, 8 << 20).div_ceil(BLOCK_BYTES);
        let storage = Pages::new(backend, bytes + extra * BLOCK_BYTES).ok()?;
        storage.write_slice_at(extra * BLOCK, words);
        let mut absolute = words[..LEVEL_1].to_vec();
        for slot in &mut absolute {
            if *slot != 0 {
                *slot += extra as u32;
            }
        }
        let frame = Self {
            storage,
            start: extra,
            absolute,
            directory: vec![0; LEVEL_1],
        };
        let view = frame.current();
        *active = Some(frame);
        Some(view)
    }

    fn append(&mut self, words: &[u32], dirty: &DirtyL2Runs) -> bool {
        let changed = &dirty.dirty_l1_blocks;
        // A removed block needs only a zero in the new directory.
        let live = changed
            .iter()
            .filter(|&&i| words[usize::from(i)] != 0)
            .count();
        let Some(start) = self.start.checked_sub(HEAD_BLOCKS + live) else {
            return false;
        };
        let at = start * BLOCK;
        let mut next = 1;
        for &slot in changed {
            let i = usize::from(slot);
            let block = words[i] as usize;
            if block == 0 {
                self.absolute[i] = 0;
                continue;
            }
            let src = LEVEL_1 + block * BLOCK;
            self.storage
                .write_slice_at(at + LEVEL_1 + next * BLOCK, &words[src..src + BLOCK]);
            self.absolute[i] = (start + next) as u32;
            next += 1;
        }
        for (entry, &block) in self.directory.iter_mut().zip(&self.absolute) {
            *entry = if block == 0 { 0 } else { block - start as u32 };
        }
        self.storage.write_slice_at(at, &self.directory);
        self.storage
            .write_slice_at(at + LEVEL_1, &words[LEVEL_1..LEVEL_1 + BLOCK]);
        self.start = start;
        true
    }

    pub(in crate::native) fn shares_storage(&self, view: &Pages<B>) -> bool {
        Rc::ptr_eq(&self.storage.buf, &view.buf)
    }

    fn current(&self) -> Rc<Pages<B>> {
        let offset = self.start * BLOCK_BYTES;
        debug_assert!(offset + (LEVEL_1 + BLOCK) * 4 <= self.storage.byte_len());
        Rc::new(Pages {
            buf: self.storage.buf.clone(),
            ptr: self.storage.ptr().wrapping_add(offset),
            len: self.storage.byte_len() - offset,
        })
    }
}

//! `BAREMETAL_TRACE_EMPTY_TEXTURES=1`: textures that a submission names by a heap index while they have nothing at the
//! level their view shows: not read yet, or all zero. What is drawn with one is black, or missing if it is a mask.
//!
//! Each is told when the first submission goes that names it so, and again once it has contents, with the number of
//! presents before.

use std::cell::RefCell;
use std::sync::{LazyLock, Mutex};

use baremetal_backend::resources::PresentBackend;
use baremetal_core::fast_hash::HashMap;

use super::super::glue::presents;
use super::super::host::DescriptorBackend;
use super::Title;

thread_local! {
    /// The textures that the submission this thread puts together names.
    static NAMED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn on() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| baremetal_core::switches::TRACE_EMPTY_TEXTURES.on());
    *ON
}

pub(super) fn named(key: usize) {
    NAMED.with_borrow_mut(|keys| keys.push(key));
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// The submission has its textures and is about to get its work.
    pub(super) fn trace_empty(&self) {
        /// By texture, the presents before the submission that named it first.
        static TOLD: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
        if !on() {
            return;
        }
        let present = presents();
        let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
        let told = told.get_or_insert_default();
        told.retain(|&key, since| {
            let empty = self.empty_level(key).is_some();
            if !empty {
                let there = self.textures.contains_key(&self.owner_of(key));
                tracing::info!(
                    present,
                    after = present - *since,
                    there,
                    "empty texture filled: {key:#x}"
                );
            }
            empty
        });
        for key in NAMED.take() {
            let Some(level) = self.empty_level(key) else {
                continue;
            };
            if told.insert(key, present).is_some() {
                continue;
            }
            let t = &self.textures[&self.owner_of(key)];
            tracing::info!(
                present,
                level,
                read = t.last.is_some(),
                uploads = t.uploads,
                filled = format!("{:#x}", t.uploaded_mips),
                dropped = t.dropped,
                partial = t.partial,
                "empty texture named: {key:#x} f{} {}x{}, levels {}",
                t.info.format,
                t.info.width,
                t.info.height,
                t.info.layout.mips.len()
            );
        }
    }
}

//! `BAREMETAL_TEXELS_STAY`: a typed buffer view that is read again stays a texel buffer.
//!
//! The heap entry of such a view has two forms. A plain buffer serves shaders that read bytes, but a typed read of it gives 0
//! and a typed write to it is lost. A texel buffer serves both, and needs a texture: it was only made when a command that
//! reads the view as typed was prepared. But the title maps memory before nearly every submission, and then the slots are read
//! again. A view whose texel buffer was not at hand became plain until that command came, for all the milliseconds that the
//! submission took to prepare, and the GPU was still at work on earlier submissions that read the same entry as typed.
//!
//! Now an entry that shows texels and is written again for the same view (its record, with number and generation) is
//! written as a texel buffer at once ([`NativeHost::texels_stay`]). That is made from what the view resolves to then: nothing
//! that the entry showed before stays by itself, and a slot that the title gives another view starts as a plain buffer.
use super::*;

/// The switch, with what `verify` looks at.
pub(in crate::native) struct TexelsStay {
    pub(in crate::native) mode: PrepMode,
    /// `verify`: the entries of this submission that stayed, with the heap of each, the record it was written for and the
    /// memory generation then.
    stayed: RefCell<Vec<(u64, usize, [u8; 12], u64)>>,
    pub(in crate::native) misfits: Cell<u64>,
}

impl TexelsStay {
    pub(super) fn new(mode: PrepMode) -> Self {
        Self {
            mode,
            stayed: RefCell::default(),
            misfits: Cell::new(0),
        }
    }

    #[inline]
    pub(in crate::native) fn on(&self) -> bool {
        super::super::super::super::ab::Switch::TexelsStay.enabled(self.mode != PrepMode::Off)
    }

    /// Entry `index` of the heap at `start` kept its texels.
    pub(in crate::native) fn note(&self, start: u64, index: usize, record: [u8; 12], memory: u64) {
        frame_time::count(Metric::TexelsStayed, 1);
        if self.mode == PrepMode::Verify {
            self.stayed
                .borrow_mut()
                .push((start, index, record, memory));
        }
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// `verify`, once all commands of a submission are prepared: makes the texel buffer of each entry that stayed one anew,
    /// from the view its slot names now. The address, the size and what the texture shows must come out the same.
    pub(super) fn check_texels(&self) {
        let stay = &self.typed_once.stay;
        for (start, index, record, memory) in stay.stayed.take() {
            // The title can have given the slot another view since: that is the next submission's.
            let Some((heap, _)) = self
                .heap_at(start)
                .filter(|(heap, _)| self.entry_record(heap, index) == record)
            else {
                continue;
            };
            let view = crate::descriptor::view_records().get(record).ok().cloned();
            let resources = self.resources.borrow();
            let typed = view.and_then(|view| {
                match (decode(&view, &resources), typed_buffer(&view, &resources)) {
                    (Some(Decoded::Buffer { addr, size }), Some((format, writable, _))) => {
                        Some((addr, size, format, writable))
                    }
                    _ => None,
                }
            });
            let buffer = typed.and_then(|(addr, size, ..)| {
                let pooled = self.resolve_view(addr, size.into()).ok();
                pooled
                    .map(|v| (v.buf, v.ptr))
                    .or_else(|| self.title_alias(addr, size.into()).map(|a| (a.0, a.1)))
            });
            // So that the back end knows it as this slot's own.
            self.settle(&heap, index..index + 1);
            let shown = || {
                let words = self.backend.argument_words(&heap.heap, index);
                let entry = self.backend.capture_descriptor(&heap.heap, index);
                // The back end can have forgotten a texture and make the same again.
                (
                    words.map(|[gpu, texture, last]| [gpu, u64::from(texture != 0), last]),
                    self.backend.typed_texture(&entry),
                )
            };
            let ours = shown();
            if let (Some((_, size, format, writable)), Some((buf, ptr))) = (typed, buffer) {
                self.backend
                    .write_typed_buffer(&heap.heap, index, &buf, ptr, size, format, writable);
            }
            let anew = shown();
            let fits = typed.is_some() && ours == anew && ours.0.is_none_or(|words| words[1] != 0);
            // Where the title has mapped memory meanwhile the next submission reads the slot again.
            if !fits && self.memory.generation() != memory {
                continue;
            }
            frame_time::count(Metric::TexelsChecked, 1);
            if !fits {
                frame_time::count(Metric::TexelsMisfit, 1);
                stay.misfits.set(stay.misfits.get() + 1);
                if stay.misfits.get() <= 16 {
                    tracing::warn!(
                        "BAREMETAL_TEXELS_STAY=verify: slot {index} of the heap at {start:#x} with {record:x?} shows {ours:x?}, anew {anew:x?}"
                    );
                }
            }
        }
    }
}

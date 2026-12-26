//! `BAREMETAL_TRACE_SLOT_ROUNDS=1`: a submission whose slots were all read more than once, and what each reading did.
//!
//! The slots are read again when something moves while they are read, and the GPU still runs earlier submissions that read
//! the same entries. A slot that the title left alone must show them the same after each reading.
use super::*;
use std::collections::BTreeMap;

/// So many slots of a kind are written out.
const SHOWN: usize = 6;

/// A slot, by its heap and place there, and its entry.
type Seen = (u64, usize, Option<GuestSlot>, Option<[u64; 3]>);

pub(super) struct Rounds {
    seen: Vec<Seen>,
    told: Vec<String>,
}

/// What became of an entry, if an earlier submission can find less there than before.
fn change(was: [u64; 3], now: [u64; 3]) -> Option<&'static str> {
    let bytes = |entry: [u64; 3]| (entry[0], entry[2] & 0xffff_ffff);
    match (was, now) {
        _ if was == now || was == [0; 3] => None,
        (_, [0, 0, 0]) => Some("emptied"),
        ([0, ..], _) => Some("another texture"),
        _ if bytes(was) != bytes(now) => Some("another buffer"),
        ([_, 0, _], _) => None,
        (_, [_, 0, _]) => Some("without texels"),
        _ => Some("other texels"),
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    fn seen(&self, heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)]) -> Vec<Seen> {
        let mut seen = Vec::new();
        for (heap, _, wanted) in heaps {
            let slots = self.slot_bytes(heap, wanted).into_iter();
            seen.extend(slots.map(|(index, slot)| {
                let entry = self.backend.argument_words(&heap.heap, index);
                (heap.start, index, slot, entry)
            }));
        }
        seen
    }

    /// Before the slots of a submission are read, with the switch on.
    pub(super) fn begin_rounds(
        &self,
        heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)],
    ) -> Option<Rounds> {
        baremetal_core::switches::TRACE_SLOT_ROUNDS
            .on()
            .then(|| Rounds {
                seen: self.seen(heaps),
                told: Vec::new(),
            })
    }

    /// After a reading that began at `deps`.
    pub(super) fn note_round(
        &self,
        rounds: &mut Rounds,
        heaps: &[(Rc<NativeHeap<B>>, bool, Wanted)],
        deps: table_clean::Dependencies,
    ) {
        let after = self.batch_dependencies();
        let seen = self.seen(heaps);
        let mut changes: BTreeMap<&str, (usize, Vec<String>)> = BTreeMap::new();
        for (was, now) in rounds.seen.iter().zip(&seen).filter(|(a, b)| a.2 == b.2) {
            let (Some(before), Some(after)) = (was.3, now.3) else {
                continue;
            };
            let Some(what) = change(before, after) else {
                continue;
            };
            let (count, slots) = changes.entry(what).or_default();
            *count += 1;
            if slots.len() < SHOWN {
                let record = was.2.map(|slot| {
                    let word = |at: usize| slot[at..at + 4].try_into().expect("4 bytes");
                    [4, 8].map(|at| u32::from_le_bytes(word(at)))
                });
                slots.push(format!("{} {record:x?} {before:x?} -> {after:x?}", was.1));
            }
        }
        rounds.told.push(format!(
            "memory {} to {}, resources {} to {}, spans {} to {}: {changes:?}",
            deps.memory, after.memory, deps.resources, after.resources, deps.spans, after.spans
        ));
        rounds.seen = seen;
    }

    pub(super) fn tell_rounds(&self, rounds: &Rounds) {
        if rounds.told.len() > 1 {
            tracing::info!(
                present = crate::native::glue::presents(),
                submission = self.submissions.get(),
                slots = rounds.seen.len(),
                rounds = ?rounds.told,
                "slots read again"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::change;

    #[test]
    fn a_change_that_an_earlier_submission_can_miss_is_named() {
        let typed = [0x4000, 7, 0x100 | 3 << 32];
        for (was, now, what) in [
            (typed, typed, None),
            (typed, [0x4000, 0, 0x100], Some("without texels")),
            (typed, [0x4000, 8, 0x100 | 3 << 32], Some("other texels")),
            (typed, [0x8000, 7, 0x100 | 3 << 32], Some("another buffer")),
            (typed, [0; 3], Some("emptied")),
            ([0x4000, 0, 0x100], typed, None),
            ([0, 7, 1], [0, 8, 1], Some("another texture")),
            ([0; 3], [0, 8, 1], None),
        ] {
            assert_eq!(change(was, now), what, "{was:x?} -> {now:x?}");
        }
    }
}

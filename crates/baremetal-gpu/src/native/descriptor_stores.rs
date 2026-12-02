//! Slot notifications from checked Rosetta store sites and CRT copies.
//! The audit still uses the ordered descriptor reader for every accessed slot.

use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, Ordering};

const STRIDE: usize = 32;
const CHUNK: usize = 128;

// The Rosetta trampoline publishes byte value 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Source {
    Store = 1,
    Copy = 2,
}
const MAX_SLOTS: usize = 1 << 22;
const MAX_GENERATIONS: usize = 8;

#[repr(C)]
struct Header {
    start: usize,
    len: usize,
    slots: usize,
    chunks: usize,
}

const _: () = assert!(std::mem::size_of::<Header>() == 32);
static HEADER: AtomicPtr<Header> = AtomicPtr::new(ptr::null_mut());
static INSTALLED: AtomicBool = AtomicBool::new(false);
static MAPS: Mutex<Maps> = Mutex::new(Maps {
    active: None,
    retired: Vec::new(),
});

struct Mapping {
    heap: usize,
    header: Box<Header>,
    slots: Box<[AtomicU8]>,
    chunks: Box<[AtomicU8]>,
}

#[derive(Default)]
struct Maps {
    active: Option<Mapping>,
    // A guest store might have read the old pointer when a heap is released.
    // Retain the whole generation for the process lifetime and bound adoption.
    retired: Vec<Mapping>,
}

impl Mapping {
    fn new(heap: usize, start: usize, count: usize) -> Self {
        let slots: Box<[_]> = (0..count).map(|_| AtomicU8::new(0)).collect();
        let chunks: Box<[_]> = (0..count.div_ceil(CHUNK))
            .map(|_| AtomicU8::new(0))
            .collect();
        let header = Box::new(Header {
            start,
            len: count * STRIDE,
            slots: slots.as_ptr() as usize,
            chunks: chunks.as_ptr() as usize,
        });
        Self {
            heap,
            header,
            slots,
            chunks,
        }
    }

    fn copied(&self, start: usize, bytes: usize) {
        let end = start
            .saturating_add(bytes)
            .min(self.header.start + self.header.len);
        let start = start.max(self.header.start);
        if start >= end {
            return;
        }
        let first = (start - self.header.start) / STRIDE;
        let last = (end - self.header.start).div_ceil(STRIDE);
        for index in first..last {
            self.slots[index].store(Source::Copy as u8, Ordering::Release);
            self.chunks[index / CHUNK].store(1, Ordering::Release);
        }
    }

    fn take(&self) -> Vec<(usize, Source)> {
        let mut dirty = Vec::new();
        for (block, marked) in self.chunks.iter().enumerate() {
            if marked.load(Ordering::Relaxed) == 0 || marked.swap(0, Ordering::AcqRel) == 0 {
                continue;
            }
            let first = block * CHUNK;
            let last = (first + CHUNK).min(self.slots.len());
            for (offset, slot) in self.slots[first..last].iter().enumerate() {
                if slot.load(Ordering::Relaxed) == 0 {
                    continue;
                }
                let source = match slot.swap(0, Ordering::AcqRel) {
                    1 => Source::Store,
                    2 => Source::Copy,
                    _ => continue,
                };
                dirty.push((first + offset, source));
            }
        }
        dirty
    }
}

pub(super) fn coverage_enabled() -> bool {
    use baremetal_core::switches::{DESCRIPTOR_BATCH_SYNC, TRACE_DESCRIPTOR_WRITE_MARKS};
    static CHECK: OnceLock<bool> = OnceLock::new();
    *CHECK.get_or_init(|| {
        DESCRIPTOR_BATCH_SYNC.var().as_deref() == Ok("check") && TRACE_DESCRIPTOR_WRITE_MARKS.on()
    })
}

pub fn profile_enabled() -> bool {
    coverage_enabled() || super::ready_sync::mode() != super::ready_sync::Mode::Off
}

#[cfg(target_arch = "x86_64")]
pub fn marks_cell() -> usize {
    ptr::from_ref(&HEADER) as usize
}

#[cfg(target_arch = "x86_64")]
pub fn installed() {
    INSTALLED.store(true, Ordering::Release);
}

pub(super) fn disarm() {
    let _maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    INSTALLED.store(false, Ordering::Release);
    // Keep the active generation alive for a guest thread that already loaded it.
    HEADER.store(ptr::null_mut(), Ordering::Release);
}

pub(crate) fn adopt(heap: usize, start: usize, count: usize) {
    if !INSTALLED.load(Ordering::Acquire)
        || !start.is_multiple_of(STRIDE)
        || count == 0
        || count > MAX_SLOTS
        || start.checked_add(count * STRIDE).is_none()
    {
        return;
    }
    let mut maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    if !INSTALLED.load(Ordering::Acquire)
        || maps.active.is_some()
        || maps.retired.len() == MAX_GENERATIONS
    {
        return;
    }
    let mapping = Mapping::new(heap, start, count);
    HEADER.store(
        ptr::from_ref(&*mapping.header).cast_mut(),
        Ordering::Release,
    );
    maps.active = Some(mapping);
}

pub(crate) fn release(heap: usize) {
    if !INSTALLED.load(Ordering::Acquire) {
        return;
    }
    let mut maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    if maps
        .active
        .as_ref()
        .is_some_and(|active| active.heap == heap)
    {
        HEADER.store(ptr::null_mut(), Ordering::Release);
        let old = maps
            .active
            .take()
            .expect("the active registration was matched");
        maps.retired.push(old);
    }
}

pub fn note_descriptor_copy(start: usize, bytes: usize) {
    let header = HEADER.load(Ordering::Acquire);
    // SAFETY: adoption publishes valid immutable headers. Release retains them
    // so a thread that loaded an old address may still read its range.
    let Some(candidate) = (unsafe { header.as_ref() }) else {
        return;
    };
    if bytes == 0
        || start >= candidate.start + candidate.len
        || start.saturating_add(bytes) <= candidate.start
    {
        return;
    }
    let maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = maps.active.as_ref()
        && ptr::eq(&*active.header, header)
    {
        active.copied(start, bytes);
    }
}

pub(super) fn take() -> Option<(u64, Vec<(usize, Source)>)> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }
    let maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    let active = maps.active.as_ref()?;
    Some((active.header.start as u64, active.take()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_each_copied_slot_once_and_marks_partial_records() {
        let start = 0x4000;
        let map = Mapping::new(1, start, CHUNK + 1);
        map.copied(start - 2, 3);
        map.copied(start + CHUNK * STRIDE - 1, 2);
        map.copied(start + (CHUNK + 1) * STRIDE, 32);
        map.slots[CHUNK].store(Source::Store as u8, Ordering::Release);
        assert_eq!(
            map.take(),
            [
                (0, Source::Copy),
                (CHUNK - 1, Source::Copy),
                (CHUNK, Source::Store)
            ]
        );
        assert!(map.take().is_empty());
        map.copied(start + 5, 1);
        assert_eq!(map.take(), [(0, Source::Copy)]);
    }
}

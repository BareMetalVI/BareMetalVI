use std::ops::Range;

/// Groups 12-byte descriptor records on the same VM page. A record that itself straddles
/// a page boundary is read alone, so an unreadable part cannot hide complete records nearby.
pub(super) fn visit(
    heap: u64,
    slots: Range<usize>,
    stride: usize,
    mut visit: impl FnMut(usize, usize),
) {
    let page = baremetal_platform::mem::page_size();
    let mut start = slots.start;
    while start < slots.end {
        let address = heap as usize + start * stride;
        let remaining = page - address % page;
        let count = 1 + remaining.saturating_sub(12) / stride;
        let end = (start + count).min(slots.end);
        visit(start, end);
        start = end;
    }
}

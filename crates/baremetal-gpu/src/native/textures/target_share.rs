//! Which render targets could lie in one place: the title gives targets whose passes never overlap the
//! same physical pages, the host makes each a texture of its own.
//!
//! The packing is WinMac's (sahib453/WinMac), `crates/winmac-gpu/src/metal/poolheap.rs` (`pack`): two
//! textures overlap only where the title has them share a page. What a target holds is undefined on the
//! console once another on its pages was written, and the title takes it into use with a discard or a clear.

/// Physical ranges of a texture's title memory: pool, first byte, bytes ([`PoolTable::pool_ranges`]).
///
/// [`PoolTable::pool_ranges`]: super::super::memory::PoolTable::pool_ranges
pub(super) type Pages = Vec<(usize, u64, u64)>;

/// Whether two textures may lie over each other: where the title has them share memory, or, with `inside`,
/// only where all memory of one of them is the other's too. Of two that share a part both can be in use.
fn share(a: &Pages, b: &Pages, inside: bool) -> bool {
    let common = |&(pool, at, len): &(usize, u64, u64)| {
        b.iter()
            .filter(|r| r.0 == pool)
            .map(|&(_, from, n)| (at + len).min(from + n).saturating_sub(at.max(from)))
            .sum::<u64>()
    };
    let common: u64 = a.iter().map(common).sum();
    let bytes = |pages: &Pages| pages.iter().map(|r| r.2).sum::<u64>();
    common > 0 && (!inside || common == bytes(a).min(bytes(b)))
}

/// A place for each texture of `sizes` (bytes, alignment), and the bytes all of them take: largest first,
/// each at the lowest end of another where it may lie over everything there ([`share`]).
pub(super) fn pack(sizes: &[(u64, u64)], pages: &[&Pages], inside: bool) -> (Vec<u64>, u64) {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].0), i));
    let (mut placed, mut ends) = (Vec::<(u64, u64, usize)>::new(), vec![0]);
    let mut offsets = vec![0; sizes.len()];
    for i in order {
        let (size, align) = sizes[i];
        let free = |at: u64| {
            placed.iter().all(|&(from, to, j)| {
                to <= at || from >= at + size || share(pages[i], pages[j], inside)
            })
        };
        // The last end is behind all of them.
        let at = ends
            .iter()
            .map(|end: &u64| end.next_multiple_of(align.max(1)))
            .find(|&at| free(at))
            .expect("a free end");
        offsets[i] = at;
        placed.push((at, at + size, i));
        if let Err(spot) = ends.binary_search(&(at + size)) {
            ends.insert(spot, at + size);
        }
    }
    (offsets, ends[ends.len() - 1])
}

#[cfg(test)]
#[test]
fn targets_overlap_only_where_the_title_has_them_share_memory() {
    let page = |n: u64| (1, n << 16, 1 << 16);
    // 0 and 1 share page 0 only; all of 2 lies in 1; 3 lies in another pool at the offset of 0; 4 has no pages.
    let pages = [
        vec![page(0), page(1)],
        vec![page(0), page(2)],
        vec![page(2)],
        vec![(2, 0, 1 << 16)],
        vec![],
    ];
    let pages = pages.each_ref();
    let sizes = [(100, 16), (90, 16), (50, 16), (40, 16), (40, 16)];
    // Loosely 1 lies over 0, and 2 finds no place over both; strictly 1 stands beside 0, with 2 in it.
    for (inside, over_wanted) in [(false, vec![(1, 0)]), (true, vec![(2, 1)])] {
        let (at, bytes) = pack(&sizes, &pages, inside);
        let mut over = Vec::new();
        for i in 0..sizes.len() {
            assert_eq!(at[i] % 16, 0);
            assert!(at[i] + sizes[i].0 <= bytes);
            over.extend(
                (0..i)
                    .filter(|&j| at[i] < at[j] + sizes[j].0 && at[j] < at[i] + sizes[i].0)
                    .map(|j| (i, j)),
            );
        }
        assert_eq!(over, over_wanted, "inside {inside}");
    }
    assert_eq!(pack(&[], &[], false), (vec![], 0));
}

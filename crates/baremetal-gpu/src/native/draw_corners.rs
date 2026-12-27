//! `BAREMETAL_TRACE_DRAW_CORNERS=<hash>,...` (diagnostic, off unless set): what the draws of those
//! programs are made of, as title memory holds it when each is recorded. For a rectangle of which
//! only one half shows: the first 200 are listed (`draw corners`) with their arguments, primitive
//! type, first corners in every bound vertex stream, layout, state and the title's functions that
//! asked for them. `corner_draws` counts them all, `corner_open` those of one or two triangles that
//! are no whole rectangle in title memory: then what the title asks for is wrong already, else the
//! fault comes after. A named draw takes the title's lock once, which writes out what its list kept
//! to itself: a fault that goes away with this trace lies there.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use baremetal_metal::frame_time::{Metric, count};

use super::glue::{self, MetalList, MetalTitle};
use super::state::Input;
use crate::object::This;

const LINES: u64 = 200;
/// The most corners read of a draw: two triangles.
const MOST: i64 = 6;

fn named() -> &'static [String] {
    static NAMED: OnceLock<Vec<String>> = OnceLock::new();
    NAMED.get_or_init(|| {
        baremetal_core::switches::TRACE_DRAW_CORNERS
            .var()
            .map_or_else(|_| Vec::new(), |v| crate::pipeline::parse_skip_hashes(&v))
    })
}

/// The `N` dwords at `at`, if they can be read.
fn dwords<const N: usize>(at: i64) -> Option<[u32; N]> {
    let mut bytes = vec![0u8; N * 4];
    super::safe_read(at as *const u8, &mut bytes).then(|| {
        std::array::from_fn(|k| u32::from_le_bytes(std::array::from_fn(|b| bytes[k * 4 + b])))
    })
}

/// Whether the two triangles of a draw fill one parallelogram: they share an edge, and its ends add
/// up to what the corner on either side of it does.
pub(super) fn whole(strip: bool, corners: &[[f32; 3]]) -> bool {
    let (one, two) = match *corners {
        [a, b, c, d] if strip => ([a, b, c], [b, c, d]),
        [a, b, c, d, e, f] if !strip => ([a, b, c], [d, e, f]),
        _ => return false,
    };
    let (edge, near): (Vec<&[f32; 3]>, Vec<&[f32; 3]>) = one.iter().partition(|c| two.contains(c));
    let far: Vec<&[f32; 3]> = two.iter().filter(|c| !one.contains(c)).collect();
    let ([p, q], [r], [s]) = (&edge[..], &near[..], &far[..]) else {
        return false;
    };
    let size = corners.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    (0..3).all(|k| (p[k] + q[k] - r[k] - s[k]).abs() <= size * 1e-4)
}

/// A draw about to be recorded. `args`: count, instances, first vertex or index, base vertex, first instance.
pub(super) fn note(this: This, args: [i64; 5], indexed: bool) {
    if named().is_empty() || this.is_null() {
        return;
    }
    let pipeline = crate::list::native(this)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pipeline;
    if crate::pipeline::has_shader(pipeline as This, named()) {
        glue::with_list(this, |t, l| read(t, l, args, indexed));
    }
}

/// The same for the first record of an indirect draw, as the CPU sees it now.
pub(super) fn note_record(this: This, record: u64, indexed: bool) {
    if named().is_empty() {
        return;
    }
    let [a, b, c, d, e] = dwords::<5>(record as i64)
        .unwrap_or_default()
        .map(|w| i64::from(w as i32));
    note(
        this,
        if indexed {
            [a, b, c, d, e]
        } else {
            [a, b, c, 0, d]
        },
        indexed,
    );
}

/// The vertices a draw reads first, their positions, and whether it is one of `corner_open`.
fn corners(
    l: &MetalList,
    [asked, _, start, base, _]: [i64; 5],
    indexed: bool,
    layout: &[Input],
) -> (Vec<i64>, Vec<[f32; 3]>, bool) {
    let index = l.list.index_buffer().filter(|_| indexed);
    let vertices: Vec<i64> = (start..start + asked.clamp(0, MOST))
        .map(|k| match index {
            Some((at, _, wide)) => {
                let word =
                    dwords::<1>(at as i64 + k * if wide { 4 } else { 2 }).map_or(0, |w| w[0]);
                base + i64::from(if wide { word } else { word & 0xFFFF })
            }
            None => k,
        })
        .collect();
    let (slot, offset) = layout
        .iter()
        .find(|i| i.name.eq_ignore_ascii_case("POSITION"))
        .map_or((0, 0), |i| (i.slot as usize, i64::from(i.offset)));
    let position =
        |at: i64| dwords::<3>(at + offset).map_or([f32::NAN; 3], |w| w.map(f32::from_bits));
    let places: Vec<[f32; 3]> =
        l.list
            .vertex_state()
            .0
            .get(&slot)
            .map_or_else(Vec::new, |&(at, ..)| {
                vertices
                    .iter()
                    .map(|v| position(at as i64 + v * stride(l, slot)))
                    .collect()
            });
    // Of a list or a strip of triangles, at most two of them; other forms are only listed.
    let two = match l.topology {
        4 => 6,
        5 => 4,
        _ => 0,
    };
    let open = (1..=two).contains(&asked) && !whole(l.topology == 5, &places);
    (vertices, places, open)
}

fn stride(l: &MetalList, slot: usize) -> i64 {
    i64::from(l.strides.get(slot).copied().unwrap_or(0))
}

fn read(t: &MetalTitle, l: &MetalList, args: [i64; 5], indexed: bool) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let made = crate::pipeline::native_stages(l.pipeline as This).and_then(|(_, g)| g);
    let (vertices, corners, open) =
        corners(l, args, indexed, made.as_ref().map_or(&[], |g| g.inputs()));
    count(Metric::CornerDraws, 1);
    count(Metric::CornerOpen, u64::from(open));
    let draw = SEEN.fetch_add(1, Relaxed);
    if draw >= LINES {
        return;
    }
    // Seven dwords: a position, a colour of four floats at most.
    let streams: Vec<String> = l
        .list
        .vertex_state()
        .0
        .iter()
        .map(|(&slot, &(at, size, _))| {
            let all = t.host.memory().resolve(at, u64::from(size)).is_some();
            let words = vertices.iter().map(|v| {
                dwords::<7>(at as i64 + v * stride(l, slot))
                    .map_or("unread".into(), |w| format!("{w:08x?}"))
            });
            format!(
                "slot {slot} at {at:#x} size {size} in one buffer {all} stride {}: {}",
                stride(l, slot),
                words.collect::<Vec<_>>().join(" ")
            )
        })
        .collect();
    let state = l.list.draw_state(false).1;
    let made = made.as_ref().map(|g| {
        format!(
            "cull {:?} depth {:?} stencil {:?} layout {:?}",
            g.cull(),
            g.depth_test(),
            g.stencil(),
            g.inputs()
        )
    });
    let callers = baremetal_core::wait_trace::title_callers();
    let [asked, instances, start, base, first_instance] = args;
    tracing::info!(
        draw,
        present = glue::presents(),
        open,
        topology = l.topology,
        indexed,
        asked,
        instances,
        start,
        base,
        first_instance,
        ?vertices,
        ?corners,
        ?streams,
        ?state,
        ?made,
        ?callers,
        "draw corners"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const UL: [f32; 3] = [0.0, 0.0, 0.0];
    const UR: [f32; 3] = [1920.0, 0.0, 0.0];
    const LR: [f32; 3] = [1920.0, 1080.0, 0.0];
    const LL: [f32; 3] = [0.0, 1080.0, 0.0];

    #[test]
    fn a_rectangle_is_whole_in_each_form_the_title_draws_it() {
        assert!(whole(true, &[UL, UR, LL, LR]), "a strip");
        assert!(
            whole(false, &[UL, UR, LR, UL, LR, LL]),
            "a quad's or a fan's two triangles"
        );
    }

    #[test]
    fn half_a_rectangle_is_not() {
        assert!(!whole(false, &[UL, UR, LR]), "three corners asked for");
        assert!(
            !whole(false, &[UL, UR, LR, LL]),
            "four corners as a list are one triangle"
        );
        assert!(
            !whole(false, &[UL, UR, LR, UL, LR, UL]),
            "the fourth corner reads as zero"
        );
        assert!(
            !whole(true, &[UL, UR, [7.0, 1080.0, 0.0], LR]),
            "the fourth corner lies elsewhere"
        );
        assert!(
            !whole(true, &[UL, UR, LR, LL]),
            "a strip whose corners go round"
        );
        assert!(
            !whole(false, &[UL, UR, LR, UL, UR, LL]),
            "two triangles that lie over each other"
        );
        assert!(
            !whole(true, &[UL, UR, [f32::NAN; 3], LR]),
            "a corner that cannot be read"
        );
    }

    #[test]
    fn the_corners_are_found_through_what_a_list_has_bound() {
        if glue::with_title(|_| ()).is_none() {
            return;
        }
        // Position and four floats of colour; the first vertex is not drawn.
        let mut memory = [[9.0; 3], UL, UR, LL, LR].map(|[x, y, z]| [x, y, z, 0.1, 0.1, 0.2, 1.0]);
        let list = crate::list::new_for_native_test();
        let view = [memory.as_ptr() as u64, (5 * 28) | (28 << 32)];
        // SAFETY: the title's own form of a view: address, size and stride.
        glue::vertex_buffers(list, 0, 1, unsafe {
            std::slice::from_raw_parts(view.as_ptr().cast(), 1)
        });
        let look =
            |args, indexed| glue::with_list(list, |_, l| corners(l, args, indexed, &[])).unwrap();

        glue::topology(list, 5);
        assert_eq!(
            look([4, 1, 1, 0, 0], false),
            (vec![1, 2, 3, 4], vec![UL, UR, LL, LR], false)
        );
        assert!(look([3, 1, 1, 0, 0], false).2, "one triangle asked for");

        let indices = [7u16, 0, 1, 3, 0, 3, 2];
        glue::topology(list, 4);
        glue::index_buffer(list, Some((indices.as_ptr() as u64, 14, false)));
        assert_eq!(
            look([6, 1, 1, 1, 0], true),
            (vec![1, 2, 4, 1, 4, 3], vec![UL, UR, LR, UL, LR, LL], false)
        );

        memory[3][..3].fill(0.0);
        assert!(
            look([6, 1, 1, 1, 0], true).2,
            "the lower left corner is zero in memory"
        );
    }
}

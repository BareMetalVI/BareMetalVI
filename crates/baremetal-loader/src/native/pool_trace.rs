//! How full a title pool is (#28: the "Building" pool fills up and the title stops at its own
//! pool breakpoint).
//!
//! Diagnostics, all off by default, numbers and addresses only:
//!
//! - [`at_trap`], with `BAREMETAL_FIND_POOL=<slot bytes>,<slots>`: at the first pool breakpoint
//!   that `BAREMETAL_STEP_OVER=pool` steps over, looks for the pool by those two numbers: a
//!   128-byte window holding both as 32-bit words, reached from the trapping thread's registers
//!   and top stack words (or one pointer further), in the image, or through an image qword. Each
//!   window is logged with its fields and the image qwords that point at it, which is what
//!   `BAREMETAL_TRACE_POOL_FIELDS` takes. It also logs descriptors of #9's shape (slots at +0,
//!   stride at +8, generation words through +0x28) among the registers and stack.
//! - [`start`]: `BAREMETAL_TRACE_POOL_FIELDS=<d|p><hex rva>[,<seconds>]` logs a structure's first
//!   32 words when they change (which field counts the slots in use is read off the log), and
//!   `BAREMETAL_TRACE_POOL=<d|p|g><hex rva>,<slots>[,<seconds>]` counts the live slots of a pool of
//!   #9's shape every few seconds and logs the count and its peak.
//!
//! Guess (from #9's runs, not documented): a slot's 32-bit generation word has its low 17 bits all
//! set while the slot is live, and holds a free-list link while it is free. A pool whose slots are
//! all live has an empty free list, which is when the title's allocator reaches its `int3`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::dump::{self, PoolDesc};
use super::seh::context::{Context, RSP};
use super::seh::unwind;

/// The low bits of a live slot's generation word.
const LIVE: u32 = 0x1_ffff;
/// Stack words searched at the trap (as the spin probe does).
const STACK_WORDS: usize = 256;
/// Generation words counted for a descriptor found at the trap, whose slot count is not known.
const PROBE_SLOTS: usize = 0x1_0000;
/// The descriptor qwords logged at the trap, to find its other fields by eye.
const DESC_QWORDS: usize = 8;

/// Live and free slots among generation words, and one past the highest live slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Count {
    pub live: usize,
    pub free: usize,
    pub end: usize,
}

pub(crate) fn count(words: &[u32]) -> Count {
    let mut c = Count::default();
    for (i, &w) in words.iter().enumerate() {
        if w & LIVE == LIVE {
            c.live += 1;
            c.end = i + 1;
        } else {
            c.free += 1;
        }
    }
    c
}

/// Reads `slots` generation words from `at` in chunks and counts them; `None` if the first chunk
/// can not be read. A later chunk that can not be read ends the count there.
fn count_at(at: usize, slots: usize) -> Option<(Count, usize)> {
    let mut words = Vec::with_capacity(slots);
    let mut chunk = vec![0u64; 0x1000];
    while words.len() < slots {
        let want = (slots - words.len()).div_ceil(2).min(chunk.len());
        if !dump::read_into(at + 4 * words.len(), &mut chunk[..want]) {
            break;
        }
        for &q in &chunk[..want] {
            words.push(q as u32);
            words.push((q >> 32) as u32);
        }
    }
    words.truncate(slots);
    (!words.is_empty()).then(|| (count(&words), words.len()))
}

/// The distinct pool descriptors that `values` (registers and stack words) point at.
pub(crate) fn descriptors(
    values: &[usize],
    read: &dyn Fn(usize) -> Option<usize>,
) -> Vec<PoolDesc> {
    let mut found: Vec<PoolDesc> = Vec::new();
    for &v in values {
        if let Some(d) = dump::pool_desc(v, read)
            && !found.iter().any(|f| f.at == d.at)
        {
            found.push(d);
        }
    }
    found
}

/// The two numbers `BAREMETAL_FIND_POOL` looks for: the pool's slot size and slot count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Find {
    pub stride: u32,
    pub slots: u32,
}

/// `<slot bytes>,<slots>`, decimal or `0x` hex; two different numbers above zero.
pub(crate) fn parse_find(v: &str) -> Option<Find> {
    let num = |s: &str| {
        let s = s.trim();
        match s.strip_prefix("0x") {
            Some(h) => u32::from_str_radix(h, 16).ok(),
            None => s.parse::<u32>().ok(),
        }
    };
    let mut it = v.split(',');
    let (stride, slots) = (num(it.next()?)?, num(it.next()?)?);
    (it.next().is_none() && stride > 0 && slots > 0 && stride != slots)
        .then_some(Find { stride, slots })
}

/// Qwords of a window searched for the two numbers (128 bytes).
const WINDOW: usize = 16;

/// The byte offsets in `window` of the first 32-bit word equal to the slot size and of the first
/// equal to the slot count, if it holds both.
pub(crate) fn fingerprint(window: &[u64], f: Find) -> Option<(usize, usize)> {
    let word = |i: usize| (window[i / 2] >> (32 * (i % 2))) as u32;
    let find = |x: u32| (0..window.len() * 2).find(|&i| word(i) == x).map(|i| 4 * i);
    Some((find(f.stride)?, find(f.slots)?))
}

/// A window that holds both numbers: where it starts, the two offsets, and how it was reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Hit {
    pub at: usize,
    pub offsets: (usize, usize),
    pub via: String,
}

fn pointer(v: usize) -> bool {
    (0x1_0000..0x8000_0000_0000).contains(&v) && v.is_multiple_of(8)
}

/// Windows that hold both numbers at the addresses in `values` and at the addresses their
/// windows hold (one pointer further). `read` reads a window.
pub(crate) fn search_values(
    values: &[usize],
    f: Find,
    read: &dyn Fn(usize) -> Option<[u64; WINDOW]>,
) -> Vec<Hit> {
    let mut hits: Vec<Hit> = Vec::new();
    let add = |hits: &mut Vec<Hit>, at: usize, offsets, via: String| {
        if !hits.iter().any(|h| h.at == at) {
            hits.push(Hit { at, offsets, via });
        }
    };
    for (i, &v) in values.iter().enumerate() {
        if !pointer(v) {
            continue;
        }
        let Some(w) = read(v) else { continue };
        if let Some(o) = fingerprint(&w, f) {
            add(&mut hits, v, o, format!("value {i}"));
        }
        for (j, &q) in w.iter().enumerate() {
            if let Some(o) = pointer(q as usize)
                .then(|| read(q as usize))
                .flatten()
                .and_then(|w| fingerprint(&w, f))
            {
                add(&mut hits, q as usize, o, format!("value {i} +{:#x}", 8 * j));
            }
        }
    }
    hits
}

/// Windows that hold both numbers in the image itself, and at addresses image qwords hold:
/// seconds, once (one read per pointer-like qword of the image).
fn search_image((base, len): (usize, usize), f: Find) -> Vec<Hit> {
    let read = |at: usize| {
        let mut w = [0u64; WINDOW];
        dump::read_into(at, &mut w).then_some(w)
    };
    let mut hits = Vec::new();
    let mut chunk = vec![0u64; 0x2_0000];
    let mut at = base;
    while at < base + len && hits.len() < 64 {
        let n = ((base + len - at) / 8).min(chunk.len());
        if n < WINDOW || !dump::read_into(at, &mut chunk[..n]) {
            at += n.max(1) * 8;
            continue;
        }
        for i in 0..=n - WINDOW {
            if let Some(o) = fingerprint(&chunk[i..i + WINDOW], f)
                && (o.0 < 8 || o.1 < 8)
            {
                // In the image: only windows starting at one of the two words, so a structure is
                // found once, not at every window over it.
                hits.push(Hit {
                    at: at + 8 * i,
                    offsets: o,
                    via: "in the image".into(),
                });
            }
            let q = chunk[i] as usize;
            if pointer(q)
                && !(base..base + len).contains(&q)
                && let Some(o) = read(q).and_then(|w| fingerprint(&w, f))
                && !hits.iter().any(|h: &Hit| h.at == q)
            {
                hits.push(Hit {
                    at: q,
                    offsets: o,
                    via: format!("image+{:#x} points at it", at + 8 * i - base),
                });
            }
        }
        at += (n - WINDOW + 1) * 8;
    }
    hits
}

/// At the title's pool breakpoint, stepped over (`BAREMETAL_STEP_OVER=pool`), with
/// `BAREMETAL_FIND_POOL` set: the first time, copies the thread's registers and top stack words
/// and logs, from another thread, where the pool may be. Runs on the host dispatcher, not in the
/// signal handler.
pub(crate) fn at_trap(ctx: &Context, at: usize) {
    use std::sync::OnceLock;
    static FIND: OnceLock<Option<Find>> = OnceLock::new();
    static DONE: AtomicBool = AtomicBool::new(false);
    let Some(find) = *FIND.get_or_init(|| {
        let v = std::env::var("BAREMETAL_FIND_POOL").ok()?;
        let f = parse_find(&v);
        if f.is_none() {
            tracing::warn!("BAREMETAL_FIND_POOL={v}: not <slot bytes>,<slots>; nothing searched");
        }
        f
    }) else {
        return;
    };
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    let mut values: Vec<usize> = ctx.gpr.iter().map(|&v| v as usize).collect();
    let mut stack = [0u64; STACK_WORDS];
    if dump::read_into(ctx.gpr[RSP] as usize, &mut stack) {
        values.extend(stack.iter().map(|&v| v as usize));
    }
    let image = unwind::image_of(at);
    let regs = ctx.gpr;
    std::thread::spawn(move || {
        for line in probe_lines(&values, &regs, image, at) {
            tracing::warn!("pool trace: {line}");
        }
        for line in find_lines(&values, find, image) {
            tracing::warn!("pool find: {line}");
        }
    });
}

/// The `BAREMETAL_FIND_POOL` lines: every window found, with its fields and the image qwords
/// holding its address.
fn find_lines(values: &[usize], f: Find, image: Option<(usize, usize)>) -> Vec<String> {
    let read = |at: usize| {
        let mut w = [0u64; WINDOW];
        dump::read_into(at, &mut w).then_some(w)
    };
    let started = Instant::now();
    let mut hits = search_values(values, f, &read);
    let from_values = hits.len();
    if let Some(i) = image {
        for h in search_image(i, f) {
            if !hits.iter().any(|k| k.at == h.at) {
                hits.push(h);
            }
        }
    }
    let rel = |v: usize| image.map_or(v, |(b, _)| v.wrapping_sub(b));
    let mut lines = vec![format!(
        "{} window(s) hold slot size {} and slot count {} ({} from the registers and stack, the rest from the image), {:.1} s",
        hits.len(),
        f.stride,
        f.slots,
        from_values,
        started.elapsed().as_secs_f64()
    )];
    for h in hits.iter().take(24) {
        let words = read(h.at).map(|w| {
            w.iter()
                .flat_map(|&q| [q as u32, (q >> 32) as u32])
                .map(|x| format!("{x:x}"))
                .collect::<Vec<_>>()
                .join(" ")
        });
        let refs = image.map_or(Vec::new(), |i| dump::image_refs(h.at, i));
        let inside = image.is_some_and(|(b, l)| (b..b + l).contains(&h.at));
        lines.push(format!(
            "{}{:#x} ({}): slot size at +{:#x}, slot count at +{:#x}; words [{}]; image qwords holding its address at image+ {:x?}",
            if inside { "image+" } else { "" },
            if inside { rel(h.at) } else { h.at },
            h.via,
            h.offsets.0,
            h.offsets.1,
            words.unwrap_or_default(),
            refs,
        ));
    }
    lines
}

/// `BAREMETAL_TRACE_POOL_FIELDS`'s value: a structure at image+rva (`d`) or at the address an
/// image qword holds (`p`), and how often to read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fields {
    pub pointer: bool,
    pub rva: usize,
    pub every: Duration,
}

pub(crate) fn parse_fields(v: &str) -> Option<Fields> {
    let mut it = v.split(',');
    let first = it.next()?.trim();
    let pointer = match first.as_bytes().first()? {
        b'd' => false,
        b'p' => true,
        _ => return None,
    };
    let rva = usize::from_str_radix(first[1..].trim_start_matches("0x"), 16).ok()?;
    let secs = match it.next() {
        Some(s) => s
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s >= 0.1)?,
        None => 5.0,
    };
    it.next().is_none().then_some(Fields {
        pointer,
        rva,
        every: Duration::from_secs_f64(secs),
    })
}

/// `BAREMETAL_TRACE_POOL_FIELDS=<d|p><hex rva>[,<seconds>]` (off by default): every `seconds`
/// (default 5) the structure's first 32 words, logged when they changed: `pool fields: <at>:
/// [<hex words>], <t> s into the run`.
fn start_fields(image: usize) {
    let Ok(v) = std::env::var("BAREMETAL_TRACE_POOL_FIELDS") else {
        return;
    };
    let Some(spec) = parse_fields(&v) else {
        tracing::warn!(
            "BAREMETAL_TRACE_POOL_FIELDS={v}: not <d|p><hex rva>[,<seconds>]; nothing traced"
        );
        return;
    };
    tracing::warn!("BAREMETAL_TRACE_POOL_FIELDS: reading {spec:?}");
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut last = None;
        loop {
            std::thread::sleep(spec.every);
            let at = if spec.pointer {
                dump::read_checked(image + spec.rva)
            } else {
                Some(image + spec.rva)
            };
            let Some(at) = at.filter(|&a| pointer(a)) else {
                continue;
            };
            let mut w = [0u64; WINDOW];
            if !dump::read_into(at, &mut w) || last == Some((at, w)) {
                continue;
            }
            let words: Vec<String> = w
                .iter()
                .flat_map(|&q| [q as u32, (q >> 32) as u32])
                .map(|x| format!("{x:x}"))
                .collect();
            tracing::warn!(
                "pool fields: {at:#x}: [{}], {:.1} s into the run",
                words.join(" "),
                start.elapsed().as_secs_f64()
            );
            last = Some((at, w));
        }
    });
}

fn probe_lines(
    values: &[usize],
    regs: &[u64; 16],
    image: Option<(usize, usize)>,
    at: usize,
) -> Vec<String> {
    let rel = |v: usize| image.map_or(v, |(b, _)| v.wrapping_sub(b));
    let descs = descriptors(values, &|a| dump::read_checked(a));
    let mut lines = vec![format!(
        "at the first pool breakpoint (image+{:#x}): {} descriptor(s) among the registers and top {} stack words; registers {:x?}",
        rel(at),
        descs.len(),
        STACK_WORDS,
        regs
    )];
    for d in descs {
        let mut head = [0u64; DESC_QWORDS];
        let head = dump::read_into(d.at, &mut head).then_some(head);
        let counted = count_at(d.generations, PROBE_SLOTS);
        let refs = |v| image.map_or(Vec::new(), |i| dump::image_refs(v, i));
        lines.push(format!(
            "descriptor {:#x}: slots {:#x}, stride {:#x} ({}), generation words {:#x}; first qwords {:x?}; \
             of the first {} generation words {}; image qwords holding the descriptor at image+ {:x?}, \
             the generation words' address at image+ {:x?}",
            d.at,
            d.base,
            d.stride,
            d.stride,
            d.generations,
            head,
            counted.map_or(0, |c| c.1),
            counted.map_or("none readable".to_string(), |(c, _)| format!(
                "{} live, {} free, highest live slot {}",
                c.live,
                c.free,
                c.end as isize - 1
            )),
            refs(d.at),
            refs(d.generations),
        ));
    }
    lines
}

/// `BAREMETAL_TRACE_POOL`'s value: where the generation words are (as `BAREMETAL_WATCH_POOL`
/// names them), how many slots the pool has, and how often to count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Spec {
    pub watch: super::pool_watch::Spec,
    pub slots: usize,
    pub every: Duration,
}

pub(crate) fn parse(v: &str) -> Option<Spec> {
    let mut it = v.split(',');
    let watch = super::pool_watch::parse(it.next()?.trim())?;
    let slots = it
        .next()?
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| (1..=1 << 17).contains(&n))?;
    let secs = match it.next() {
        Some(s) => s
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s >= 0.1)?,
        None => 5.0,
    };
    it.next().is_none().then_some(Spec {
        watch,
        slots,
        every: Duration::from_secs_f64(secs),
    })
}

/// `BAREMETAL_TRACE_POOL=<d|p|g><hex rva>,<slots>[,<seconds>]` (off by default): every `seconds`
/// (default 5) the pool's generation words are found as `BAREMETAL_WATCH_POOL` finds them and
/// counted: `pool trace: <live> of <slots> live (<share>), <free> free, highest live slot <n>,
/// peak <live>, <t> s into the run`.
pub fn start(image: usize) {
    start_fields(image);
    let Ok(v) = std::env::var("BAREMETAL_TRACE_POOL") else {
        return;
    };
    let Some(spec) = parse(&v) else {
        tracing::warn!(
            "BAREMETAL_TRACE_POOL={v}: not <d|p|g><hex rva>,<slots>[,<seconds>]; nothing traced"
        );
        return;
    };
    tracing::warn!(
        "BAREMETAL_TRACE_POOL: counting {} slots every {:?} ({:?})",
        spec.slots,
        spec.every,
        spec.watch
    );
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut peak = 0usize;
        let mut last = None;
        loop {
            std::thread::sleep(spec.every);
            let Some(at) =
                super::pool_watch::resolve(spec.watch, image, &|a| dump::read_checked(a))
            else {
                continue;
            };
            let Some((c, n)) = count_at(at, spec.slots) else {
                continue;
            };
            peak = peak.max(c.live);
            if last != Some((at, c)) {
                tracing::warn!(
                    "pool trace: {} of {} live ({:.1}%), {} free, highest live slot {}, peak {}, {:.1} s into the run{}",
                    c.live,
                    spec.slots,
                    100.0 * c.live as f64 / spec.slots as f64,
                    c.free,
                    c.end as isize - 1,
                    peak,
                    start.elapsed().as_secs_f64(),
                    if n < spec.slots {
                        format!(" (only {n} words readable at {at:#x})")
                    } else {
                        String::new()
                    },
                );
                last = Some((at, c));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn live_words_have_their_low_17_bits_set_and_free_ones_hold_a_link() {
        let words = [
            0x0042_0000 | LIVE,
            0x0001_0005,
            0x7fe0_0000 | LIVE,
            0,
            0x0003_1fff,
        ];
        assert_eq!(
            count(&words),
            Count {
                live: 2,
                free: 3,
                end: 3
            }
        );
        assert_eq!(count(&[]), Count::default());
        assert_eq!(
            count(&[0x10]).end,
            0,
            "no live slot: nothing past the highest"
        );
    }

    #[test]
    fn the_spec_takes_a_watch_place_a_slot_count_and_an_interval() {
        let s = parse("p4b3a2c0,22500").unwrap();
        assert_eq!(
            s.watch,
            super::super::pool_watch::parse("p4b3a2c0").unwrap()
        );
        assert_eq!((s.slots, s.every), (22500, Duration::from_secs(5)));
        assert_eq!(
            parse("d10,8,0.5").unwrap().every,
            Duration::from_millis(500)
        );
        for bad in [
            "",
            "p10",
            "x10,8",
            "p10,0",
            "p10,200000",
            "p10,8,0",
            "p10,8,1,2",
            "p10,eight",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_find_switch_takes_two_different_numbers_in_decimal_or_hex() {
        assert_eq!(
            parse_find("224,22500"),
            Some(Find {
                stride: 224,
                slots: 22500
            })
        );
        assert_eq!(
            parse_find("0xe0, 0x57e4"),
            Some(Find {
                stride: 0xe0,
                slots: 0x57e4
            })
        );
        for bad in [
            "",
            "224",
            "224,0",
            "0,22500",
            "8,8",
            "224,22500,1",
            "e0,57e4",
        ] {
            assert_eq!(parse_find(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_window_holds_the_fingerprint_when_both_numbers_are_32_bit_words_in_it() {
        let f = Find {
            stride: 0xe0,
            slots: 22500,
        };
        let mut w = [0u64; WINDOW];
        w[1] = 0xe0; // low half of qword 1: +0x8
        w[3] = (22500u64 << 32) | 7; // high half of qword 3: +0x1c
        assert_eq!(fingerprint(&w, f), Some((0x8, 0x1c)));
        w[3] = 7;
        assert_eq!(fingerprint(&w, f), None, "the slot count is missing");
    }

    #[test]
    fn the_search_finds_a_window_at_a_value_and_one_pointer_further_once() {
        let f = Find {
            stride: 0xe0,
            slots: 22500,
        };
        let mut pool = [0u64; WINDOW];
        pool[0] = 0x55_0000;
        pool[2] = (22500 << 32) | 0xe0;
        let mut owner = [0u64; WINDOW];
        owner[4] = 0x40_0000;
        let mem: HashMap<usize, [u64; WINDOW]> = [(0x40_0000, pool), (0x30_0000, owner)].into();
        let read = |a: usize| mem.get(&a).copied();
        let hits = search_values(&[0x30_0000, 0x40_0000, 12, 0x30_0000], f, &read);
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!((hits[0].at, hits[0].offsets), (0x40_0000, (0x10, 0x14)));
        assert_eq!(
            hits[0].via, "value 0 +0x20",
            "found first one pointer further"
        );
    }

    #[test]
    fn the_fields_switch_names_a_structure_or_a_pointer_to_one() {
        assert_eq!(
            parse_fields("p5ad8e40"),
            Some(Fields {
                pointer: true,
                rva: 0x5ad8e40,
                every: Duration::from_secs(5)
            })
        );
        assert_eq!(
            parse_fields("d0x10,1").map(|f| (f.pointer, f.rva)),
            Some((false, 0x10))
        );
        for bad in ["", "g10", "p", "pzz", "p10,0", "p10,1,2"] {
            assert_eq!(parse_fields(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn descriptors_are_found_once_through_the_values_that_point_at_them() {
        // A descriptor at 0x20000: slots at 0x40000, stride 0xe0, generation words at 0x60000.
        let mem: HashMap<usize, usize> = [
            (0x20000, 0x40000),
            (0x20008, 0xe0),
            (0x20028, 0x60000),
            (0x40000, 0),
        ]
        .into();
        let read = |a: usize| mem.get(&a).copied();
        let found = descriptors(&[0x20000, 0x1234, 0x20000, 0x40000, 0], &read);
        assert_eq!(found.len(), 1);
        assert_eq!(
            (
                found[0].at,
                found[0].base,
                found[0].stride,
                found[0].generations
            ),
            (0x20000, 0x40000, 0xe0, 0x60000)
        );
    }
}

//! A way out of the title's object lookup that never ends (#9). Ported from maaalrey's
//! `VICTORY_LOOKUP_EXIT` (Native-Victory-macOS #565), with the build's offsets moved to
//! `baremetal-game` (`KnownBuild::lookup_exit`) and the patch made through the byte-checked
//! `resolution::write`. On by default for the known build; `BAREMETAL_LOOKUP_EXIT=0` leaves the
//! title's code as it is.
//!
//! The title keeps a hash table of pooled objects by handle (pool slot, pool id and the slot's
//! generation). One of its job functions looks objects up there with a probe that has no "not
//! there" exit: on a miss in one group of sixteen entries it goes to the next group, for good.
//! Here the title sometimes frees an object while such a job still holds it; the handle rebuilt
//! from the freed slot carries the next generation, is in no group, and the job thread spins.
//! The job that empties the table waits for the lookups to finish, the main thread waits for that
//! job, and the title stops.
//!
//! Before the title runs, the first byte of the probe's miss path (the `inc eax` and jump back to
//! the loop head) becomes an `int3` ([`arm`] is told where once the patch is in). Its handler does
//! what those two instructions did, unless the group just probed has an empty entry: then the
//! function returns through its own epilogue, the way it does for an object with nothing to draw.
//!
//! Guesses (docs/native-host-2.md, "A lookup that never ends"):
//!
//! * A group with an empty control byte (0x80) ends a probe: a key that is in the table is never
//!   beyond one. The title's insert takes the first control byte with bit 7 set on the same probe
//!   sequence, and the job that empties the table sets every control byte to 0x80; nothing was
//!   seen removing single entries. Only 0x80 ends the probe here.
//! * From #565's reading of the function (not traced here): at the miss path `eax` is the group
//!   number, masked at the loop head, `rdx` the table and `rcx` the handle; the loop does not move
//!   `rsp`; the loop head's first instruction sets the flags again before anything reads them; the
//!   epilogue sets no return value and the caller on the stuck chain reads none.
//! * Not checked: what else the early return leaves out for that object in that frame.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::seh::context::{Context, EXCEPTION_BREAKPOINT, ExceptionRecord, RAX, RCX, RDX};

/// The three places in the image, as offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sites {
    /// The miss path (`inc eax`, then a jump to `loop_head`), now an `int3`.
    pub miss: usize,
    /// The head of the probe loop.
    pub loop_head: usize,
    /// The function's epilogue.
    pub ret: usize,
}

/// One group: sixteen control bytes, then sixteen eight-byte entries.
const GROUP: usize = 0x90;
/// The control byte of an entry never used since the table was last emptied.
const EMPTY: u8 = 0x80;

/// The image base once the miss path is patched (0: not), and the sites' offsets.
static BASE: AtomicUsize = AtomicUsize::new(0);
static MISS: AtomicUsize = AtomicUsize::new(0);
static LOOP: AtomicUsize = AtomicUsize::new(0);
static RET: AtomicUsize = AtomicUsize::new(0);
/// Lookups that returned through the exit, and miss paths that went on to the next group.
static EXITS: AtomicU64 = AtomicU64::new(0);
static STEPS: AtomicU64 = AtomicU64::new(0);

/// Whether the exit is wanted: `BAREMETAL_LOOKUP_EXIT=0` turns it off, `1` on; unset, `default`.
pub fn wanted(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

/// The `int3` is in at `base + sites.miss`: from now on the breakpoint there is handled here.
pub fn arm(base: usize, sites: Sites) {
    MISS.store(sites.miss, Ordering::Relaxed);
    LOOP.store(sites.loop_head, Ordering::Relaxed);
    RET.store(sites.ret, Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
}

/// What the miss path does for a group with these control bytes.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    /// An empty entry in the group: the probe ends without its key.
    Return,
    /// No empty entry: the key may be in the next group.
    NextGroup,
}

fn step(control: [u8; 16]) -> Step {
    if control.contains(&EMPTY) { Step::Return } else { Step::NextGroup }
}

/// The breakpoint at the miss path in `ctx`: sets the registers the two replaced instructions
/// would have set, or returns from the function. `control` reads a group's sixteen control bytes.
/// `None`, with `ctx` untouched, for any other address.
fn handle(ctx: &mut Context, base: usize, sites: Sites, control: impl Fn(usize) -> Option<[u8; 16]>) -> Option<Step> {
    if ctx.rip as usize != base + sites.miss {
        return None;
    }
    let group = (ctx.gpr[RDX] as usize).wrapping_add(ctx.gpr[RAX] as u32 as usize * GROUP);
    // Control bytes that cannot be read: the title's own next step, never the exit.
    let next = control(group).map_or(Step::NextGroup, step);
    match next {
        Step::Return => ctx.rip = (base + sites.ret) as u64,
        Step::NextGroup => {
            // `inc eax` clears the upper half of `rax`; its flags are set again at the loop head.
            ctx.gpr[RAX] = u64::from((ctx.gpr[RAX] as u32).wrapping_add(1));
            ctx.rip = (base + sites.loop_head) as u64;
        }
    }
    Some(next)
}

fn control_at(group: usize) -> Option<[u8; 16]> {
    let (a, b) = (super::dump::read_checked(group)?, super::dump::read_checked(group + 8)?);
    let mut out = [0; 16];
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..].copy_from_slice(&b.to_le_bytes());
    Some(out)
}

/// The title's breakpoint `rec` with registers `ctx`: true if it was the patched miss path, and
/// `ctx` then says where the thread goes on. One atomic load when not armed.
pub fn on_breakpoint(ctx: &mut Context, rec: &ExceptionRecord) -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || rec.code != EXCEPTION_BREAKPOINT {
        return false;
    }
    let sites = Sites {
        miss: MISS.load(Ordering::Relaxed),
        loop_head: LOOP.load(Ordering::Relaxed),
        ret: RET.load(Ordering::Relaxed),
    };
    match handle(ctx, base, sites, control_at) {
        None => false,
        Some(Step::NextGroup) => {
            STEPS.fetch_add(1, Ordering::Relaxed);
            true
        }
        Some(Step::Return) => {
            let n = EXITS.fetch_add(1, Ordering::Relaxed) + 1;
            // The first few, then at each power of two.
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    handle = format_args!("{:#x}", ctx.gpr[RCX] as u32),
                    exits = n,
                    steps = STEPS.load(Ordering::Relaxed),
                    "lookup exit: a lookup met an empty entry before its handle; it returns (#9)"
                );
            }
            true
        }
    }
}

/// Lookups that took the exit, and miss paths stepped, so far.
pub fn counts() -> (u64, u64) {
    (EXITS.load(Ordering::Relaxed), STEPS.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_AT: usize = 0x1_4000_0000;
    const SITES: Sites = Sites { miss: 0x50e_b9d1, loop_head: 0x50e_b80f, ret: 0x50e_b910 };

    #[test]
    fn the_switch_is_off_only_for_0_and_on_for_1() {
        assert!(wanted(None, true) && wanted(Some("1"), false) && wanted(Some(" 1 "), false));
        assert!(!wanted(Some("0"), true) && !wanted(None, false));
        // Anything else: the default.
        assert!(wanted(Some("yes"), true) && !wanted(Some(""), false));
    }

    #[test]
    fn a_group_with_an_empty_entry_ends_the_probe() {
        assert_eq!(step([0x12; 16]), Step::NextGroup);
        let mut one_empty = [0x7f; 16];
        one_empty[9] = EMPTY;
        assert_eq!(step(one_empty), Step::Return);
        assert_eq!(step([EMPTY; 16]), Step::Return);
        // Another value with bit 7 set is not the emptied table's: the probe goes on.
        let mut other = [0x7f; 16];
        other[3] = 0xfe;
        assert_eq!(step(other), Step::NextGroup);
    }

    #[test]
    fn a_missing_key_leaves_the_loop_at_the_first_group_with_an_empty_entry() {
        // Three groups: full, full, one empty entry. The key is in none of them.
        let mut table = vec![0x11u8; 3 * GROUP];
        table[2 * GROUP + 5] = EMPTY;
        let at = table.as_ptr() as usize;
        let control = |group: usize| {
            let k = group - at;
            Some(<[u8; 16]>::try_from(&table[k..k + 16]).unwrap())
        };
        let mut ctx = Context::zeroed();
        ctx.gpr[RDX] = at as u64;
        // Upper half set: `inc eax` clears it.
        ctx.gpr[RAX] = 0xdead_beef_0000_0000;
        ctx.gpr[RCX] = 0x88_0eab;
        for expected in [1u64, 2] {
            ctx.rip = (BASE_AT + SITES.miss) as u64;
            assert_eq!(handle(&mut ctx, BASE_AT, SITES, control), Some(Step::NextGroup));
            assert_eq!(ctx.rip as usize, BASE_AT + SITES.loop_head);
            assert_eq!(ctx.gpr[RAX], expected);
        }
        ctx.rip = (BASE_AT + SITES.miss) as u64;
        assert_eq!(handle(&mut ctx, BASE_AT, SITES, control), Some(Step::Return));
        assert_eq!(ctx.rip as usize, BASE_AT + SITES.ret);
        assert_eq!((ctx.gpr[RAX], ctx.gpr[RCX]), (2, 0x88_0eab));
    }

    #[test]
    fn other_breakpoints_are_left_alone_and_unreadable_tables_take_the_titles_own_step() {
        let mut ctx = Context::zeroed();
        ctx.rip = (BASE_AT + SITES.miss + 1) as u64;
        ctx.gpr[RAX] = 7;
        assert_eq!(handle(&mut ctx, BASE_AT, SITES, |_| Some([EMPTY; 16])), None);
        assert_eq!((ctx.rip as usize, ctx.gpr[RAX]), (BASE_AT + SITES.miss + 1, 7));
        ctx.rip = (BASE_AT + SITES.miss) as u64;
        assert_eq!(handle(&mut ctx, BASE_AT, SITES, |_| None), Some(Step::NextGroup));
        assert_eq!((ctx.rip as usize, ctx.gpr[RAX]), (BASE_AT + SITES.loop_head, 8));
        // The group number wraps in 32 bits, as `inc eax` does.
        ctx.rip = (BASE_AT + SITES.miss) as u64;
        ctx.gpr[RAX] = 0xffff_ffff;
        assert_eq!(handle(&mut ctx, BASE_AT, SITES, |_| None), Some(Step::NextGroup));
        assert_eq!(ctx.gpr[RAX], 0);
    }

    #[test]
    fn nothing_is_handled_before_the_patch_is_in() {
        // No test arms the process-wide exit.
        let mut ctx = Context::zeroed();
        ctx.rip = (BASE_AT + SITES.miss) as u64;
        ctx.gpr[RAX] = 3;
        let rec = ExceptionRecord::new(EXCEPTION_BREAKPOINT, 0, BASE_AT + SITES.miss);
        assert!(!on_breakpoint(&mut ctx, &rec));
        assert_eq!((ctx.rip as usize, ctx.gpr[RAX]), (BASE_AT + SITES.miss, 3));
    }

    #[test]
    fn control_bytes_are_read_from_memory_and_unmapped_memory_reads_as_none() {
        let mut group = [0u8; 16];
        for (i, b) in group.iter_mut().enumerate() {
            *b = 0x70 + i as u8;
        }
        assert_eq!(control_at(group.as_ptr() as usize), Some(group));
        assert_eq!(control_at(0x10), None);
    }
}

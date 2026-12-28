//! Real branches for compute whose lanes read each other in code only some of them run (#745,
//! `BAREMETAL_SHADER_OPT` bit 33554432).
//!
//! The console's compiler puts `s_cbranch_execz` round code no lane of the wave is left for. The
//! per-lane form makes it a branch on the lane's own bit, so the lanes outside EXEC go round the
//! code and no group barrier can stand there. A program that reads across its two 32-lane halves in
//! such code is refused, and the console flow, if-conversion or schedule then runs all of it in
//! step: a program counter or a guard for every block, and every live value selected at every join.
//!
//! Here the group votes on the skips round those reads, and only on those: it goes round the code
//! where no lane of it is left, else every lane walks it, its EXEC bit clear where it would have
//! gone round, as it does on the console while another lane of its wave is inside. Vector
//! instructions keep EXEC as their guard there. Every other branch stays the lane's own.
//!
//! The form is taken only where each lane does in it what it did before:
//!
//! 1. the skip goes round a region of one way in and one way out whose scalars nothing after it
//!    reads, and that writes no memory from scalars and changes no mode ([`skip`]);
//! 2. a lane outside the EXEC the skip tested does nothing in the region that anything sees, comes
//!    out of it outside EXEC, and reads no memory the console would not ([`idle`], [`reads_apart`]);
//! 3. every read across the halves is exchanged, or gives the same in both (`Lower::exchange_site`
//!    refuses the others); in code some lanes skip, every lane write is read back only as the
//!    spilled SGPR it is, and nothing takes what registers hold in the lanes around ([`lanes_apart`]);
//! 4. every group barrier is met by every thread of the group: an exchange stands only in the
//!    blocks the group runs together ([`together`]), and the finished module is checked again for
//!    it on its own (`Module::group_meets_barriers`);
//! 5. a lane that goes another way than its wave misses nothing that it needs: a test of the whole
//!    wave sends every lane the wave's way ([`Lower::answered_apart`]), and a scalar read where
//!    lanes meet, or after a loop they leave at different passes, is the same on every way
//!    ([`parted`], [`read_after_a_loop`]).
//!
//! Where one fails, the program is lowered as it was.
//!
//! With bit 131072 too, a program of exactly one console wave a group that fails there has another way
//! ([`one_wave`]). A vote of its group is the answer of its wave, so one can stand on any branch, and the
//! lanes outside EXEC then walk what their wave walks, as on the console, with nothing to prove of that
//! code. It votes where a lane would miss something its wave does, or do something its wave does not
//! ([`Lower::goes_apart`]), and round what the whole group has to run together.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later): the regions, [`idle`] and its whole-wave
//! rule from crates/winmac-shader/src/ir/walk.rs and emit/walk.rs, the blocks the group runs together
//! from emit/lower/together.rs and emit/lower/lds_rounds.rs. New here: the vote, the rules for
//! scalar loads and loops, and the check of the module.

use super::apart::asks;
use super::*;
use crate::ir::VCC;

/// How often a program is opened further: an exchange made in opened code can uncover the next.
const ROUNDS: usize = 4;

/// What this form may cost one program: the steps of its own searches (a block, a value or a split of a
/// condition each), and the blocks and values its lowering may make for each instruction of the program.
/// Past that the program keeps the form it had. The most any of the 644 programs of a corpus took that
/// try this form: 668,029 steps, 0.5 blocks and 22 values an instruction.
const STEPS: usize = 1 << 22;
const GROWTH: (usize, usize) = (2, 100);

/// The refusal of a program that went past those.
pub(super) const TOO_LARGE: Why = "too large with real branches";

/// The refusal of a program whose lanes would answer a test of the whole wave each on its own
/// ([`Lower::answered_apart`]).
pub(super) const ANSWERED_APART: Why = "a test of the whole wave its lanes can answer apart";

/// What the lowering of a program in this form knows beyond the program.
#[derive(Default)]
struct Walk {
    /// The blocks the whole group runs together ([`together`]).
    together: Vec<bool>,
    /// The blocks of the regions opened so far.
    opened: Vec<bool>,
    /// While [`exact`] looks for the places to open: what the lowering needed.
    asked: Option<Vec<Ask>>,
    /// Whether that may be a vote on any branch ([`one_wave`]).
    votes: bool,
}

/// What a lowering needed where the lanes on their own branches do not give it.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Ask {
    /// The whole group in this block.
    Met(usize),
    /// All lanes the way of their wave at the end of this block.
    Vote(usize),
    /// All lanes in this block by the way of their wave.
    Join(usize),
}

thread_local! {
    static WALK: std::cell::RefCell<Option<Walk>> = const { std::cell::RefCell::new(None) };
    /// The steps the program has left, and those it gets (fewer in a test).
    static LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MOST: std::cell::Cell<usize> = const { std::cell::Cell::new(STEPS) };
}

/// Takes `n` steps: whether the program has some left. A search stops where it has none, whatever it
/// found, as [`exact`] refuses the program then.
pub(super) fn step(n: usize) -> bool {
    LEFT.set(LEFT.get().saturating_sub(n));
    LEFT.get() > 0
}

/// The next of a search's `work`.
pub(super) fn next<T>(work: &mut Vec<T>) -> Option<T> {
    if step(1) { work.pop() } else { None }
}

/// [`crate::structure::Bools::meet`] out of those steps.
pub(super) fn meet(st: &Structured, all: &[(Bool, bool)]) -> bool {
    let mut left = LEFT.get();
    let met = st.bools.meet_within(all, &mut left);
    LEFT.set(left);
    step(1);
    met
}

/// Whether `atom` holds in every lane meeting `facts`, out of those steps.
fn holds(st: &Structured, facts: &[(Bool, bool)], atom: Atom) -> bool {
    st.bools.atom_bool(atom).is_some_and(|x| {
        let can = |value| meet(st, &[facts, &[(x, value)]].concat());
        !can(false) && can(true)
    })
}

/// In this form, the most blocks and values the lowering of `p` may make ([`GROWTH`]).
pub(super) fn most(p: &Program) -> Option<(usize, usize)> {
    let insts: usize = p.blocks.iter().map(|b| b.insts.len() + 1).sum();
    on().then_some((GROWTH.0 * insts, GROWTH.1 * insts))
}

/// Programs that keep the form in step, by the MD5 of their code (#745). These ran slower on their own
/// branches on an M5 Pro.
const SLOWER: [u128; 8] = [
    0x74e2_5c6e_f28a_5ff5_adf7_417c_4d2d_13d9,
    0x5646_47f1_e19f_d2d1_8559_3299_e7cc_cc28,
    0xaf5b_e36c_a536_28d6_93a3_c3fc_3210_eb4f,
    0xd6b4_c15c_ea56_f367_6a9e_d37c_8af6_a61b,
    0x86c5_a493_347c_7178_15cb_8734_dac0_74f7,
    0xde1a_3395_1db0_7292_772b_a46f_5797_a4dc,
    0x7ea4_e2cc_6def_292b_7e24_1e5f_216f_fe40,
    0x8977_62cd_a308_5423_0192_eff5_6413_b3b0,
];
/// The lanes of these take turns at an atomic, which may then come in another order.
const TURNS: [u128; 3] = [
    0xc0bf_8130_375a_1e8f_be5c_df74_dbe4_a566,
    0x0b84_27ec_8564_17a6_bdd9_772e_dcbe_3f3c,
    0xb593_bec9_a8d4_8b25_ac23_9ba2_7fe2_d849,
];
/// Nothing has compared these with the form in step: most have no made-up input that takes them
/// through. Behind an entry: the program's hash in the shader corpus.
const UNTESTED: [u128; 32] = [
    0xa51f_6592_e986_e8dd_0b8d_1d76_5ca8_2c94,
    0x7e6b_2547_5365_ef46_c75d_8437_b848_3677,
    0xaf87_d979_c9dd_f5d4_b5e5_08d2_16e8_7294,
    0x1cb7_c43a_1ad9_41f6_a754_09c1_f615_daa4,
    0x9764_c5fc_45e0_d965_68a5_1f53_4d7b_a3b5,
    0x17aa_4059_e9c6_e9a7_696f_6fb0_650f_025a,
    0x25dd_6bde_0e44_7c15_e343_eb42_4ba5_1eb8,
    0xcbb3_4968_a20a_8977_999d_3ec0_d98b_17a5,
    0x36b0_903c_1320_deb6_6067_bc8b_0555_3056,
    0x3ac3_7146_f162_5ac9_8fe1_d4d4_9610_dec0,
    0x7331_02b6_d5b3_8fd4_7699_883d_9bb9_7cee,
    0x7fef_4016_1083_5ca4_9911_7575_e05a_79c6,
    0x3169_3f40_34c6_3f82_178d_76df_baff_51a6,
    0xb564_debf_3b49_1bcc_bdd6_1571_742c_e0d7,
    0x3c7b_0d8b_ae98_feb9_977e_38a6_94a4_77f9, // 0ea6fac38d096770
    0xa4e7_a079_1e44_b15a_a69d_c47f_b2d5_228b, // 11eeb27c2d15980d
    0x6238_3a3a_4e3b_1500_54c3_a1d6_abfb_20a1, // 2620618869072a85
    0x5459_70a3_f4dd_c0ee_6a35_2ef0_703d_4131, // 2b4d837bac705f57
    0xbe10_eccf_6f94_ed51_0990_ad3d_9c91_a962, // 2cfa4a6ad9ef005a
    0xa630_4345_bd27_5fed_c3ff_cb8e_4c4f_ae26, // 3e28ebd6128bd351
    0x6e64_c814_99e6_30aa_469d_faa8_edc2_3948, // 98fef92f7a6d825e
    0xdabf_278b_0ef2_c6db_0ddf_93a0_26c4_0e4b, // 9fe711566bec0d0a
    0x213b_7f86_a325_16d5_6a3d_8635_3488_9364, // a09f0c1fae2b5ca3
    0xc093_53ec_53aa_888e_bf4d_6b46_2fc0_a95a, // a4cb3ce527ad8569
    0x68ef_4759_0f6a_0e1c_6ba7_c768_df76_39b3, // a7ea75e2653e54d1
    0xe506_6bc6_47fe_3dac_1bdd_e190_a6e0_2acf, // aeac9d880daff3ba
    0xcb69_d57a_31d1_c3f5_2fc4_f4fe_9d7f_76f9, // b1eb5db361c10621
    0xc705_2818_abe0_7aec_e85d_d0f5_404e_31b4, // c07823591d4c66c0
    0xa12e_e4ea_92fc_623d_3df4_2af3_ae3f_25bd, // c4183d3cbee28e8e
    0x0d3e_5fd0_314a_21ce_ce9d_edbc_3cf4_f78d, // c82b690ff676472a
    0xfad7_4ab2_d74d_1488_bc51_a331_9b88_35c0, // cf0742ec8079a6eb
    0x2785_ae44_35d9_9d6f_88d9_884e_b838_cb7f, // ffa3a7645374474b
];

/// The programs that bit 1 of `BAREMETAL_SHADER_OPT` lets end their lanes early (#745), by the MD5 of
/// their code too: they stored the same on an M5 Pro as in step, and ran faster.
const ENDS_EARLY: [u128; 6] = [
    0x78d0_6d3c_4a8f_4981_2089_9200_8f26_290d,
    0xf1d7_8044_bbf3_f095_02b5_4945_5532_d98e,
    0x0af0_3c3e_4e62_ed51_64d2_bcb1_23bd_6b7d,
    0xedb0_7731_926f_a20f_96ab_815b_aff9_a946,
    0xa5e3_c20b_f981_f639_3cfa_8029_64d2_7178,
    0x27cd_538d_b544_fc72_6b29_2cdf_e55a_5b83,
];

pub(super) fn ends_early(code: &[u8]) -> bool {
    ENDS_EARLY.contains(&u128::from_be_bytes(crate::emit::container::md5(code)))
}

pub(super) fn stays_in_step(code: &[u8]) -> bool {
    let code = u128::from_be_bytes(crate::emit::container::md5(code));
    SLOWER.contains(&code) || TURNS.contains(&code) || UNTESTED.contains(&code)
}

/// Runs `lower` as a lowering in this form: its result, and the places it asked for.
fn within<T>(walk: Walk, lower: impl FnOnce() -> T) -> (T, Vec<Ask>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WALK.set(None);
        }
    }
    let _reset = Reset;
    WALK.set(Some(walk));
    let made = lower();
    (made, WALK.take().and_then(|w| w.asked).unwrap_or_default())
}

/// Whether a lowering that only looks for the places to open is running; it then goes on past
/// `blocks`, and is thrown away.
pub(super) fn asked(blocks: impl IntoIterator<Item = usize>) -> bool {
    blocks.into_iter().all(|b| ask(Ask::Met(b)))
}

/// As [`asked`], of anything a lowering can need.
pub(super) fn ask(what: Ask) -> bool {
    WALK.with_borrow_mut(|w| {
        w.as_mut()
            .filter(|w| w.votes || matches!(what, Ask::Met(_)))
            .and_then(|w| w.asked.as_mut())
            .map(|a| a.push(what))
            .is_some()
    })
}

/// Whether a lowering in this form is running whose result may be taken; one of [`one_wave`] at its
/// end, if it needed nothing.
pub(super) fn taken() -> bool {
    WALK.with_borrow(|w| {
        w.as_ref()
            .is_some_and(|w| w.asked.as_ref().is_none_or(|a| w.votes && a.is_empty()))
    })
}

/// Whether the group, one wave of the console, may vote on any branch ([`one_wave`]).
pub(super) fn votes() -> bool {
    WALK.with_borrow(|w| w.as_ref().is_some_and(|w| w.votes))
}

/// Whether a lowering in this form is running.
pub(super) fn on() -> bool {
    WALK.with_borrow(Option::is_some)
}

/// Whether `inst` of block `b` reads memory in code opened to lanes that went round it: they may hold
/// no address or descriptor for it, so it goes behind a branch on the lane's EXEC bit.
pub(super) fn reads_apart(b: usize, inst: &Inst) -> bool {
    matches!(
        inst.fields,
        Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. }
    ) && !inst.writes.is_empty()
        && walked_outside(b)
}

/// Whether lanes that went round block `b` walk it, in this form.
pub(super) fn walked_outside(b: usize) -> bool {
    WALK.with_borrow(|w| w.as_ref().is_some_and(|w| w.opened[b]))
}

/// Adds the blocks the whole group runs together to `once`, in this form.
pub(super) fn add_together(once: &mut [bool]) {
    WALK.with_borrow(|w| {
        for (o, t) in once.iter_mut().zip(w.iter().flat_map(|w| &w.together)) {
            *o |= t;
        }
    });
}

/// [`split_wave_barriers_in`] in this form: barriers can also stand where the whole group runs
/// together, and accesses of one and the same thread need none between them. `None` outside it.
pub(super) fn lds_barriers(x: &Parts, uniform: &[bool]) -> Option<Option<Set<(usize, usize)>>> {
    let mut uniform = uniform.to_vec();
    on().then(|| add_together(&mut uniform))?;
    let mut threads = Map::default();
    for (b, block) in x.p.blocks.iter().enumerate() {
        for i in
            (0..block.insts.len()).filter(|&i| matches!(block.insts[i].fields, Fields::Ds { .. }))
        {
            threads.extend(only_thread(x, b, i).map(|t| ((b, i), t)));
        }
    }
    let made = split_wave_barriers_by(x.p, x.st, &uniform, &|b, i| threads.get(&(b, i)).copied());
    Some(
        made.or_else(|apart| asked(apart).then(Set::default).ok_or(()))
            .ok(),
    )
}

/// The one thread of the group that runs instruction `i` of block `b`, by its number: every other
/// was turned away by a compare of a thread's own number with that constant.
fn only_thread(x: &Parts, b: usize, i: usize) -> Option<u32> {
    let (p, st) = (x.p, x.st);
    let StageIo::Cs(cs) = &x.native.io else {
        return None;
    };
    // (a number along X names one thread only in a group of one row)
    if cs.threads[1] != 1 || cs.threads[2] != 1 {
        return None;
    }
    let mut facts = vec![(st.reach[b], true)];
    facts.extend(st.guards[b][i].map(|g| (g, true)));
    p.blocks.iter().flat_map(|q| &q.insts).find_map(|c| {
        let Fields::Valu(f) = &c.fields else {
            return None;
        };
        let (Operand::Const(k), Operand::Vector { reg, .. }) = (f.src.first()?, f.src.get(1)?)
        else {
            return None;
        };
        let own =
            x.io.inputs.iter().any(|n| {
                Some(n.0) == c.read(Reg::V(*reg)) && matches!(n.1, Input::ThreadIdInGroup(0))
            });
        let equal = matches!(
            c.name(),
            "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_u32" | "v_cmpx_eq_i32"
        );
        (own && equal && plain(c))
            .then(|| crate::resource::inline(*k))?
            .filter(|_| c.writes.iter().any(|w| holds(st, &facts, Atom::Lane(w.1))))
    })
}

/// Whether a vector instruction takes its operands as they are.
fn plain(i: &Inst) -> bool {
    matches!(&i.fields, Fields::Valu(f)
        if f.neg == 0 && f.abs == 0 && f.opsel == 0 && f.sdwa.is_none() && f.dpp.is_none())
}

/// A skip the whole group takes together or not at all.
struct Skip {
    /// The blocks it goes round.
    inside: Vec<bool>,
    /// EXEC as it tests it, and at the end of each block of the region that leaves for the join.
    exec: Value,
    leaves: Vec<(usize, Value)>,
    /// The block where the region joins the code after it; none where the skipped lanes only end.
    join: Option<usize>,
}

/// Compute program `x` in the per-lane form, as it stands or else with the skips round its exchanges
/// voted on by the group, if it is exact there and not [`TOO_LARGE`].
pub(super) fn exact(
    x: &Parts,
    guessed: bool,
    keep: Option<&KeptOutputs>,
    options: super::super::Options,
) -> Result<Lowered, Why> {
    LEFT.set(MOST.get());
    let made = opened(x, guessed, keep, options);
    if step(0) { made } else { Err(TOO_LARGE) }
}

fn opened(
    x: &Parts,
    guessed: bool,
    keep: Option<&KeptOutputs>,
    options: super::super::Options,
) -> Result<Lowered, Why> {
    if !x.wave32_host || !x.native.wave64 {
        return Err("not a wave the host splits");
    }
    // `emit::unrolled` makes such a loop straight, with its constants worked out, in this form too.
    let cycle = cycle_blocks(x.p);
    if x.p
        .blocks
        .iter()
        .zip(&cycle)
        .any(|(b, c)| *c && b.insts.iter().any(|i| i.name() == "s_barrier"))
    {
        return Err("a title barrier in a loop");
    }
    if read_after_a_loop(x.p, x.st) {
        return Err("a scalar made in a loop lanes leave at different passes, read after it");
    }
    let why = |e: ShaderError| match e {
        ShaderError::Unsupported { what, .. } => what,
        _ => "malformed code",
    };
    let n = x.p.blocks.len();
    let mut skips: std::collections::BTreeMap<usize, Skip> = Default::default();
    let mut form: Option<(Structured, Resources)> = None;
    for _ in 0..=ROUNDS {
        let mut now = x.clone();
        if let Some((st, res)) = &form {
            (now.st, now.res) = (st, res);
        }
        let met = together(&now).0;
        idle(&now, &met, skips.values())?;
        let opened: Vec<bool> = (0..n)
            .map(|b| skips.values().any(|s| s.inside[b]))
            .collect();
        let lower = || lower_program_with(&now, guessed, Flow::Host, keep, options).map_err(why);
        let walk = |asked| Walk {
            together: met.clone(),
            opened: opened.clone(),
            asked,
            votes: false,
        };
        let refused = if lanes_apart(&now, &met, false).is_empty() {
            match within(walk(None), lower).0 {
                Ok(made) => return Ok(made),
                Err(why) => why,
            }
        } else {
            "a lane access in code some lanes skip"
        };
        let (made, asked) = within(walk(Some(Vec::new())), lower);
        made?;
        let found = skips.len();
        for b in (0..n)
            .filter(|b| !skips.contains_key(b))
            .collect::<Vec<_>>()
        {
            skips.extend(
                skip(x.p, b)
                    .filter(|s| {
                        asked
                            .iter()
                            .any(|&a| matches!(a, Ask::Met(a) if s.inside[a]))
                    })
                    .map(|s| (b, s)),
            );
        }
        if skips.len() == found {
            return Err(refused);
        }
        let votes = skips.keys().map(|&b| (b, false)).collect();
        let st = crate::structure::structure_wide_host(x.p, votes).map_err(why)?;
        let res = crate::resource::track_graphics(
            x.p,
            &x.native.layout,
            HwStage::Cs,
            Some(&st),
            x.zero_copy_memory,
        )
        .map_err(why)?;
        form = Some((st, res));
    }
    Err("exchanges behind too many skips")
}

/// Compute program `x`, whose group is one wave of the console, in the per-lane form with the votes of
/// the group it needs, if that is exact and not [`TOO_LARGE`].
///
/// A branch the group votes on goes the way the console's wave goes there, for the lanes outside EXEC
/// too: they walk the code it leads to with their bit clear, as they do on the console. So nothing need
/// be shown of such code, where [`idle`] must for groups of several waves. With a vote on every branch
/// this is the wave of the console; each branch without one is one where a lane that goes its own way
/// misses nothing and does nothing its wave does not ([`Lower::goes_apart`]). The lowering names what
/// it needs the whole group for ([`Ask`]), and the branches in the way of that are voted on, until it
/// needs nothing more.
pub(super) fn one_wave(
    x: &Parts,
    guessed: bool,
    keep: Option<&KeptOutputs>,
    options: super::super::Options,
) -> Result<Lowered, Why> {
    LEFT.set(MOST.get());
    let made = voted(x, guessed, keep, options);
    if step(0) { made } else { Err(TOO_LARGE) }
}

fn voted(
    x: &Parts,
    guessed: bool,
    keep: Option<&KeptOutputs>,
    options: super::super::Options,
) -> Result<Lowered, Why> {
    // (with fewer threads the wave has lanes that no thread is, and a test of all 64 bits sees them)
    if !x.wave32_host || !x.native.wave64 || threads(x) != 64 {
        return Err("not a group of one whole wave the host splits");
    }
    let p = x.p;
    let why = |e: ShaderError| match e {
        ShaderError::Unsupported { what, .. } => what,
        _ => "malformed code",
    };
    let after = postdominators(&successors(p));
    let mut votes: std::collections::BTreeMap<usize, bool> = Default::default();
    let mut form: Option<(Structured, Resources)> = None;
    loop {
        let mut now = x.clone();
        if let Some((st, res)) = &form {
            (now.st, now.res) = (st, res);
        }
        let (met, apart) = together(&now);
        let mut opened = vec![false; p.blocks.len()];
        for &b in votes.keys() {
            let round = round(p, b, after[b]);
            round.into_iter().for_each(|b| opened[b] = true);
        }
        let mut asked: Vec<Ask> = votes
            .keys()
            .copied()
            .filter(|&b| !met[b])
            .map(Ask::Met)
            .collect();
        asked.extend(lanes_apart(&now, &met, true).into_iter().map(Ask::Met));
        for body in loops_read_after(p, now.st) {
            asked.extend(lane_exits(now.st, &body).into_iter().map(Ask::Vote));
        }
        let walk = Walk {
            together: met,
            opened,
            asked: Some(asked),
            votes: true,
        };
        let lower = || lower_program_with(&now, guessed, Flow::Host, keep, options).map_err(why);
        let (made, asked) = within(walk, lower);
        if asked.is_empty() {
            return made;
        }
        let joins = partings(p, now.st);
        let more: Vec<usize> = asked
            .into_iter()
            .flat_map(|ask| match ask {
                Ask::Vote(b) => vec![b],
                Ask::Met(b) => apart
                    .iter()
                    .filter(|a| a.1.contains(&b))
                    .map(|a| a.0)
                    .collect(),
                Ask::Join(b) => joins.iter().filter(|j| j.1 == b).map(|j| j.0).collect(),
            })
            .filter(|b| !votes.contains_key(b))
            .collect();
        if more.is_empty() || !step(1) {
            return Err(made.err().unwrap_or("nothing more to vote on"));
        }
        for b in more {
            let (Some(asks), Exit::Branch { taken, .. }) = (asks(p, now.st, b), &p.blocks[b].exit)
            else {
                return Err("a vote on no branch");
            };
            votes.insert(b, asks.wave == *taken);
        }
        let st = crate::structure::structure_wide_host(
            p,
            votes.iter().map(|(&b, &any)| (b, any)).collect(),
        )
        .map_err(why)?;
        let res = crate::resource::track_graphics(
            p,
            &x.native.layout,
            HwStage::Cs,
            Some(&st),
            x.zero_copy_memory,
        )
        .map_err(why)?;
        form = Some((st, res));
    }
}

/// Whether the scalar load at `at` only names descriptors: no instruction reads what it gives but
/// those that take a descriptor there, so the host does nothing before they run (`Lower::smem`).
fn names_descriptors(p: &Program, res: &Resources, at: Site) -> bool {
    use crate::resource::{CODE, MEMORY, USER_DATA};
    let load = &p.blocks[at.0].insts[at.1];
    let mine = |v: Value| load.writes.iter().any(|w| w.1 == v);
    let as_number = |i: &Inst| match &i.fields {
        Fields::Smem { soffset, .. } | Fields::Buffer { soffset, .. } => {
            matches!(soffset, Operand::Scalar { code, .. } if i.read(Reg::S(*code)).is_some_and(mine))
        }
        Fields::Image { .. } => false,
        _ => i.reads.iter().any(|r| mine(r.1)),
    };
    load.name().starts_with("s_load_dword")
        && res
            .scalar
            .iter()
            .any(|s| s.0 == at && ![CODE, MEMORY, USER_DATA].contains(&s.1.param))
        && p.blocks.iter().all(|b| {
            !b.phis.iter().any(|f| f.args.iter().any(|&a| mine(a)))
                && !b.insts.iter().any(as_number)
        })
}

/// Whether the scalar load at `at` reads a place the program has whichever way it goes: a descriptor
/// of the root signature's at a fixed place, at a fixed offset.
fn fixed_place(p: &Program, res: &Resources, at: Site) -> bool {
    use crate::resource::{Address, MEMORY};
    let address = |a: &Address| a.param != MEMORY && a.dynamic.is_none();
    let scalar = |site: Site| {
        res.scalar
            .iter()
            .find(|s| s.0 == site)
            .is_none_or(|s| address(&s.1))
    };
    let source = |s: &Source| {
        s.leaves().into_iter().all(|s| match s {
            Source::Loaded { load, .. } => scalar(*load),
            Source::Built { address: a, .. } => address(a),
            Source::Constant(_) => true,
            _ => false,
        })
    };
    let inst = &p.blocks[at.0].insts[at.1];
    let plain = !matches!(&inst.fields, Fields::Smem { soffset, .. } if !matches!(soffset, Operand::Scalar { code: NULL, .. }));
    plain
        && scalar(at)
        && res
            .descriptors
            .iter()
            .filter(|d| d.site == at)
            .all(|d| source(&d.source))
}

/// The blocks with a lane access to which the per-lane form neither gives the console's value nor
/// refuses it. A lane read or write ignores EXEC, so a lane that is elsewhere counts too. Between
/// 32-lane halves such a read is refused; inside one host wave it is not. A write reaches a lane on
/// another path only as a spilled SGPR, which its reads take from the SGPR itself
/// (`Structured::restored`). To a barrier of the title's own the lanes outside EXEC come as well. A way
/// a wave takes as one brings the others there too, as the title may put it nowhere else; `votes`: the
/// group votes on that way.
fn lanes_apart(x: &Parts, together: &[bool], votes: bool) -> Vec<usize> {
    let (p, bools) = (x.p, &x.st.bools);
    let as_one = |b: usize| bools.support(x.st.reach[b]).into_iter().all(wave_wide);
    let threads = threads(x);
    let every = if threads <= 64 {
        wave_blocks(p, x.st)
    } else {
        once_blocks(p)
    };
    p.blocks
        .iter()
        .enumerate()
        .filter(|&(b, _)| !every[b] && !together[b])
        .filter(|&(b, block)| {
            let sections: Vec<_> = super::super::wave::section_ranges(p, b).collect();
            block
                .insts
                .iter()
                .enumerate()
                .filter(|(i, _)| !sections.iter().any(|s| s.contains(i)))
                .any(|(_, inst)| match inst.name() {
                    "s_barrier" => votes || !as_one(b),
                    "v_readlane_b32" => threads <= 32 && !restored(x.st, inst),
                    "v_writelane_b32" => !only_spilled(p, x.st, inst.writes[0].1),
                    _ => reads_around(inst),
                })
        })
        .map(|(b, _)| b)
        .collect()
}

/// The threads of a group; 0 where there is none.
fn threads(x: &Parts) -> u32 {
    match &x.native.io {
        StageIo::Cs(cs) => cs.threads.iter().product(),
        _ => 0,
    }
}

/// Whether `inst` takes what registers hold in the lanes around it, in EXEC or not. The console has
/// their old values there; the lanes that went another way have none.
fn reads_around(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            inst.name().starts_with("v_permlane")
                || matches!(
                    v.dpp,
                    Some(Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. })
                )
        }
        // (a sample's gradients)
        _ => matches!(
            inst.name(),
            "ds_swizzle_b32"
                | "image_sample"
                | "image_sample_o"
                | "image_sample_b"
                | "image_sample_b_o"
        ),
    }
}

fn restored(st: &Structured, inst: &Inst) -> bool {
    inst.name() == "v_readlane_b32" && inst.writes.iter().all(|w| st.restored.contains_key(&w.1))
}

/// Whether VGPR value `v` is read only by lane writes that keep it, and by reads of its lanes that
/// give the spilled SGPR.
fn only_spilled(p: &Program, st: &Structured, v: Value) -> bool {
    let mut work = vec![v];
    let mut seen = Set::default();
    while let Some(v) = next(&mut work) {
        if !seen.insert(v) {
            continue;
        }
        for block in &p.blocks {
            work.extend(
                block
                    .phis
                    .iter()
                    .filter(|f| f.args.contains(&v))
                    .map(|f| f.value),
            );
            for inst in block
                .insts
                .iter()
                .filter(|i| i.reads.iter().any(|r| r.1 == v))
            {
                match inst.name() {
                    "v_writelane_b32" => work.push(inst.writes[0].1),
                    _ if restored(st, inst) => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// The blocks every thread of the group runs as often as every other, all in one order: those no
/// branch leads round but one the whole group takes alike. From a branch that lanes or waves take
/// apart, no block counts before its post-dominator, where their ways meet; a branch made of SCC
/// values that are the group's own ([`group_values`]) sends every thread the same way. So any two
/// threads always have the same such block next. The two lean on each other (a loop's counter is the
/// group's because its head is run together, and that is because the counter decides the way out),
/// so they start from every block, and what is left holds by induction over the group's steps.
///
/// With them, the branches that do lead round some block, and the blocks each leads round.
///
/// (WinMac, emit/lower/lds_rounds.rs, `met_with`, and together.rs)
fn together(x: &Parts) -> (Vec<bool>, Vec<(usize, Vec<usize>)>) {
    let (p, st) = (x.p, x.st);
    let n = p.blocks.len();
    let after = postdominators(&successors(p));
    // An end no path comes to: nothing is known to be met past there.
    if after[..n].contains(&usize::MAX) || p.blocks.iter().any(|b| b.exit == Exit::Indirect) {
        return (vec![false; n], vec![]);
    }
    let rounds: Vec<(usize, Bool, Vec<usize>)> = (0..n)
        .filter_map(|d| {
            let LaneExit::Branch { when, .. } = st.exits[d] else {
                return None;
            };
            Some((d, when, round(p, d, after[d])))
        })
        .collect();
    let mut met = vec![true; n];
    while step(n) {
        let same = group_values(x, &met);
        let alike = |when: Bool| {
            // (every voted branch of this form is the whole group's, `Lower::group_skip`)
            st.bools.support(when).iter().all(|a| match a {
                Atom::Uniform(v) => same.contains(v),
                Atom::HostBranch(_) => true,
                _ => false,
            })
        };
        let mut now = vec![true; n];
        for (_, _, round) in rounds.iter().filter(|r| !alike(r.1)) {
            round.iter().for_each(|&b| now[b] = false);
        }
        if now == met {
            let apart = rounds.into_iter().filter(|r| !alike(r.1));
            return (met, apart.map(|(d, _, round)| (d, round)).collect());
        }
        met = now;
    }
    (vec![false; n], vec![])
}

/// The blocks between the branch at the end of block `d` and block `after`, where its ways meet.
fn round(p: &Program, d: usize, after: usize) -> Vec<usize> {
    let mut seen = vec![false; p.blocks.len()];
    let mut work = p.blocks[d].exit.successors();
    while let Some(b) = next(&mut work) {
        if b != after && !std::mem::replace(&mut seen[b], true) {
            work.extend(p.blocks[b].exit.successors());
        }
    }
    (0..seen.len()).filter(|&b| seen[b]).collect()
}

/// Each block's place in reverse postorder.
fn ranks(p: &Program) -> Vec<usize> {
    let mut rank = vec![usize::MAX; p.blocks.len()];
    let order = crate::ir::reverse_postorder(&p.blocks);
    order.into_iter().enumerate().for_each(|(n, b)| rank[b] = n);
    rank
}

/// Whether a scalar of the last pass of a loop lanes leave at different passes is read after it, a
/// spilled one too: a lane on its own branches has that of its own last pass.
fn read_after_a_loop(p: &Program, st: &Structured) -> bool {
    !loops_read_after(p, st).is_empty()
}

/// Those loops, by their blocks.
fn loops_read_after(p: &Program, st: &Structured) -> Vec<Set<usize>> {
    let mut loops = lane_loops(p, st, &ranks(p), true);
    loops.retain(|body| {
        let inside: Vec<bool> = (0..p.blocks.len()).map(|b| body.contains(&b)).collect();
        let mut writes = body.iter().flat_map(|&b| &p.blocks[b].insts);
        scalar_read_after(p, st, body)
            || writes.any(|i| i.name() == "v_writelane_b32" && !spilled_inside(p, st, &inside, i))
    });
    loops
}

/// The branches lanes leave the loop `body` by, each by its own bit.
pub(super) fn lane_exits(st: &Structured, body: &Set<usize>) -> Vec<usize> {
    let leaves = |b: &usize| match st.exits[*b] {
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } => {
            !(body.contains(&taken) && body.contains(&not_taken))
                && !st.bools.support(when).into_iter().all(wave_wide)
        }
        _ => false,
    };
    body.iter().copied().filter(leaves).collect()
}

/// By block, whether lanes of one wave can meet there by different ways: from each branch a lane
/// takes by its own bit, the blocks its two ways out come to apart. A lane that waits there missed
/// what the wave wrote on the way it took. (The joins of a divergent branch, as LLVM's
/// `SyncDependenceAnalysis` finds them.)
pub(super) fn parted(p: &Program, st: &Structured) -> Vec<bool> {
    let mut joins = vec![false; p.blocks.len()];
    for (_, b) in partings(p, st) {
        joins[b] = true;
    }
    joins
}

/// Those blocks, each with the branch that parts the lanes.
fn partings(p: &Program, st: &Structured) -> Vec<(usize, usize)> {
    const NONE: usize = usize::MAX;
    let n = p.blocks.len();
    let (after, rank) = (postdominators(&successors(p)), ranks(p));
    let mut joins = vec![];
    for d in 0..n {
        let (Exit::Branch { taken, not_taken }, LaneExit::Branch { when, .. }) =
            (&p.blocks[d].exit, st.exits[d])
        else {
            continue;
        };
        if taken == not_taken || st.bools.support(when).into_iter().all(wave_wide) {
            continue;
        }
        let mut blocks = vec![];
        let mut seen = Set::default();
        let mut work = vec![*taken, *not_taken];
        while let Some(b) = next(&mut work) {
            if seen.insert(b) {
                blocks.push(b);
                if b != after[d] && b != d {
                    work.extend(p.blocks[b].exit.successors());
                }
            }
        }
        blocks.sort_unstable_by_key(|&b| rank[b]);
        // The way a lane came to each: one of the two (`n`, `n + 1`), or the last block where they met.
        let mut way = vec![NONE; n];
        let mut settled = false;
        for _ in 0..8 {
            let before = way.clone();
            for &b in &blocks {
                let mut ways = p.blocks[b].preds.iter().filter_map(|&q| match way[q] {
                    _ if q == d => Some(n + usize::from(b == *not_taken)),
                    w => (w != NONE).then_some(w),
                });
                let first = ways.next().unwrap_or(NONE);
                way[b] = if ways.all(|w| w == first) { first } else { b };
            }
            settled = way == before;
            if settled || !step(blocks.len()) {
                break;
            }
        }
        let meet = blocks.into_iter().filter(|&b| !settled || way[b] == b);
        joins.extend(meet.map(|b| (d, b)));
    }
    joins
}

/// Whether every lane of a wave has the same `atom`.
pub(super) fn wave_wide(atom: Atom) -> bool {
    matches!(atom, Atom::Uniform(_) | Atom::HostBranch(_))
}

/// The scalar values that are the same in every thread of a group, `met` the blocks it runs
/// together: SGPRs the hardware sets (not the wave's own index), what scalar instructions make of
/// such values and constants, what a scalar load reads at such an address, and the joins of them
/// where the group comes as one.
///
/// The loads rest on memory that does not change while the group runs: D3D12 allows no write to a
/// buffer a dispatch reads as a constant or shader resource. A program that writes memory by
/// address, or the buffer itself, has none.
fn group_values(x: &Parts, met: &[bool]) -> Set<Value> {
    let p = x.p;
    let stores = |i: &Inst| i.name().contains("store") || i.name().contains("atomic");
    let by_address = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i.fields, Fields::Flat { .. }) && stores(i));
    let source = |site: Site| {
        x.res
            .descriptors
            .iter()
            .find(|d| d.site == site && d.role == Role::Resource)
            .map(|d| &d.source)
    };
    let written: Vec<&Source> = x
        .res
        .descriptors
        .iter()
        .filter(|d| d.role == Role::Resource && stores(&p.blocks[d.site.0].insts[d.site.1]))
        .map(|d| &d.source)
        .collect();
    let set = x.io.initialized_sgprs.unwrap_or(0).min(VCC);
    let own = |v: Value| {
        x.io.inputs
            .iter()
            .any(|i| i.0 == v && !matches!(i.1, Input::GroupId(_)))
    };
    let inputs = p
        .inputs
        .iter()
        .filter(|&&(r, v)| matches!(r, Reg::S(c) if c < set) && !own(v));
    let read = |at: Site| {
        let name = p.blocks[at.0].insts[at.1].name();
        !by_address
            && (name.starts_with("s_load_dword")
                || name.starts_with("s_buffer_load_dword")
                    && source(at).is_some_and(|s| !written.contains(&s)))
    };
    made_of(p, inputs.map(|i| i.1).collect(), &read, &|b| {
        met[b] && p.blocks[b].preds.iter().all(|&q| met[q])
    })
}

/// The scalar values made of constants alone, the counters of loops too (`rank`: the blocks' order):
/// a join at a loop's head with one way in from outside. In every lane they are the same at the same
/// pass, whatever brought the lane there.
fn counted(p: &Program, rank: &[usize]) -> Set<Value> {
    made_of(p, Set::default(), &|_| false, &|b| {
        p.blocks[b]
            .preds
            .iter()
            .filter(|&&q| rank[q] < rank[b])
            .count()
            == 1
    })
}

/// The scalar values made of `from` and constants by scalar instructions (never of EXEC or another
/// lane mask), by the loads `read` allows, and by joins in the blocks `join` names.
fn made_of(
    p: &Program,
    from: Set<Value>,
    read: &dyn Fn(Site) -> bool,
    join: &dyn Fn(usize) -> bool,
) -> Set<Value> {
    let scalar = |r: Reg| matches!(r, Reg::Scc) || matches!(r, Reg::S(c) if c < VCC);
    // (all taken to hold first, as in `together`)
    let mut joins: Vec<&Phi> = (0..p.blocks.len())
        .filter(|&b| join(b))
        .flat_map(|b| p.blocks[b].phis.iter().filter(|f| scalar(f.reg)))
        .collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    while step(order.len()) {
        let mut made = from.clone();
        made.extend(joins.iter().map(|f| f.value));
        // A value's instruction comes before its uses there, but for joins.
        for &b in &order {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let pure = match inst.fields {
                    Fields::Sop { .. } => ![
                        "s_getreg",
                        "s_setreg",
                        "s_movrel",
                        "s_setpc",
                        "s_swappc",
                        "s_call",
                        "s_rfe",
                        "s_subvector",
                        "s_wqm",
                    ]
                    .iter()
                    .any(|n| inst.name().starts_with(n)),
                    Fields::Smem { .. } => read((b, i)),
                    _ => false,
                };
                let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
                if pure && inst.reads.iter().all(|r| !exec(r.0) && made.contains(&r.1)) {
                    made.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        let held = joins.len();
        joins.retain(|f| f.args.iter().all(|a| made.contains(a)));
        if joins.len() == held {
            return made;
        }
    }
    Set::default()
}

impl Lower<'_> {
    /// The vote of the whole group on the branch at the end of block `b`, `vote` that of this host wave:
    /// whether some lane takes it (`any`), or no lane is left that does not, as at a skip round code.
    pub(super) fn group_skip(&mut self, b: usize, at: usize, vote: V, any: bool) -> Result<V, Why> {
        if !self.halves {
            return Err(FIRST_LANE_ACROSS_HALVES);
        }
        self.exchange_site(b)?;
        let t = self.s.m.bool(true);
        let some = if any {
            vote
        } else {
            self.s.m.bin(at, Bin::Xor, vote, t)
        };
        let start = self.s.m.exchange_start(at);
        let (some, _) = self.group_vote(at, some, None);
        self.s.m.exchange_end(at, start);
        let vote = if any {
            some
        } else {
            self.s.m.bin(at, Bin::Xor, some, t)
        };
        self.votes.insert(b, vote);
        Ok(vote)
    }

    /// In this form, the loops with a way back no condition guards, by header, each with a branch
    /// that every pass comes to and the block it leaves the loop for. The iteration limit goes there
    /// ([`LOOP_LIMIT`]): a lane it stops leaves as any other does, where one that ended the program
    /// would be missing at the group barriers after the loop.
    pub(super) fn pass_exits(&self) -> Map<usize, (usize, usize)> {
        if !on() {
            return Map::default();
        }
        let loops = wide_loops::natural_loops(self.x.p, &self.rpo);
        loops
            .into_iter()
            .filter_map(|(head, body)| {
                let back = |b: usize| {
                    matches!(self.x.st.exits[b], LaneExit::Jump(t) if t == head)
                        && self.rpo[head] <= self.rpo[b]
                };
                let latches: Vec<usize> = body.iter().copied().filter(|&b| back(b)).collect();
                let out = body.iter().filter_map(|&b| match self.x.st.exits[b] {
                    LaneExit::Branch {
                        taken, not_taken, ..
                    } => match (body.contains(&taken), body.contains(&not_taken)) {
                        (false, true) => Some((b, taken)),
                        (true, false) => Some((b, not_taken)),
                        _ => None,
                    },
                    _ => None,
                });
                let every = out.filter(|e| latches.iter().all(|&q| self.dominates(e.0, q)));
                (!latches.is_empty()).then_some((head, every.min_by_key(|e| self.rpo[e.0])?))
            })
            .collect()
    }

    /// The condition `cond` of the branch at the end of block `b`, with the limit of the loops it
    /// stops ([`Self::pass_exits`]).
    pub(super) fn limited_exit(&mut self, b: usize, mut cond: V, taken: usize) -> V {
        let mut loops: Vec<_> = self
            .pass_exits
            .iter()
            .filter(|e| e.1.0 == b)
            .map(|(&head, e)| (head, e.1))
            .collect();
        loops.sort_unstable();
        for (head, out) in loops {
            let (passes, limit) = (
                self.counters[&head].0,
                self.s.m.i32(super::super::loop_limit()),
            );
            let (p, op) = if out == taken {
                (pred::IUGE, Bin::Or)
            } else {
                (pred::IULT, Bin::And)
            };
            let limited = self.s.m.cmp(self.cur, p, passes, limit);
            cond = self.s.m.bin(self.cur, op, cond, limited);
        }
        cond
    }

    /// Whether lanes that come to the end of block `b`, if a test of the whole wave stands there, can go
    /// another way by their own bit than their wave does: one lane that has the bit sends all of it,
    /// off or on. One that has not may only go round what it does nothing in. It is off there, as at
    /// an `s_cbranch_execz`, or it goes straight to where they meet and the wave's way turns it off
    /// first (at the end of a loop, which goes on for the lanes that are left). Else the lanes that are
    /// on answer alike.
    pub(super) fn answered_apart(&self, b: usize) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        let Some(asks) = asks(p, st, b) else {
            return false;
        };
        let name = p.blocks[b].insts.last().map_or("", |i| i.name());
        let one = |m: (Bool, bool)| st.bools.support(m.0).into_iter().all(wave_wide);
        if name.starts_with("s_cbranch_exec") || asks.bit.is_some_and(one) {
            return false;
        }
        let (Some(exec), Some(bit)) = (asks.exec, asks.bit) else {
            return true;
        };
        let [here, round] = asks.round;
        let on = [here, (exec, true)];
        let (to, own) = (asks.wave, asks.own);
        // (on a way of its own it would do there what its wave goes round)
        let waits = || postdominators(&successors(p))[b] == own;
        if !meet(st, &[here, round, (exec, true)])
            || self.turned_off(b, to, &[here, round]) && waits()
        {
            return false;
        }
        let same = self.alike_atoms(round.0, b, &on, 0);
        let alike = |a: Atom| wave_wide(a) || same.contains(&a);
        let without = [here, (exec, true), round];
        st.bools
            .share_uniform(&[here, (exec, true), bit], &without, &alike)
            || st
                .bools
                .share_uniform(&[(exec, false), bit], &without, &wave_wide)
    }

    /// Whether the lanes meeting `facts` at the end of block `b` are off from the first EXEC that the
    /// way to block `to` sets, before anything there runs by it.
    fn turned_off(&self, b: usize, to: usize, facts: &[(Bool, bool)]) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        let (mut from, mut at) = (b, to);
        for _ in 0..8 {
            let block = &p.blocks[at];
            let edge = block.preds.iter().position(|&q| q == from);
            // (a join there holds what this way brings)
            let brought = |v: Value| {
                let phi = block.phis.iter().find(|f| f.value == v);
                phi.zip(edge).map_or(v, |(f, k)| f.args[k])
            };
            let off = |v: Value| {
                let v = brought(v);
                let m = st.masks.get(&v).or_else(|| st.other.get(&v));
                m.is_some_and(|&m| !meet(st, &[facts, &[(m, true)]].concat()))
            };
            for i in &block.insts {
                if let Some(new) = i.write(Reg::S(EXEC)) {
                    let within =
                        matches!(i.name(), "s_mov_b64" | "s_and_b64" | "s_and_saveexec_b64");
                    let mut operands = i.reads.iter().filter(|r| matches!(r.0, Reg::S(_)));
                    return off(new) || within && operands.any(|r| off(r.1));
                }
                let vector = !matches!(
                    i.fields,
                    Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                );
                if vector && i.read(Reg::S(EXEC)).is_some() {
                    return false;
                }
            }
            match block.exit {
                Exit::Jump(next) => (from, at) = (at, next),
                _ => return false,
            }
        }
        false
    }

    /// The atoms of `x` that are the same in every lane meeting `on`, as read in block `at`.
    pub(super) fn alike_atoms(
        &self,
        x: Bool,
        at: usize,
        on: &[(Bool, bool)],
        depth: usize,
    ) -> Vec<Atom> {
        let atoms = self.x.st.bools.support(x).into_iter();
        atoms
            .filter(|&a| matches!(a, Atom::Lane(v) if self.alike(v, at, on, depth)))
            .collect()
    }

    /// Whether every lane meeting `on` has the same in `v`, what a vector instruction made of scalars
    /// and such values in all of them, as read in block `at`.
    fn alike(&self, v: Value, at: usize, on: &[(Bool, bool)], depth: usize) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        let Some((b, i)) = self.def_site(v).filter(|_| depth < 48 && step(1)) else {
            return false;
        };
        let inst = &p.blocks[b].insts[i];
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        let name = inst.name();
        let of_lanes = [
            "v_mbcnt",
            "v_permlane",
            "v_movrel",
            "v_writelane",
            "v_div_fmas",
        ];
        let skipped = st.guards[b][i].is_some_and(|g| meet(st, &[on, &[(g, false)]].concat()));
        if skipped
            || f.dpp.is_some()
            || of_lanes.iter().any(|n| name.starts_with(n))
            || f.src.iter().any(|o| matches!(o, Operand::Attr { .. }))
            || (self.lane_loops().iter()).any(|l| l.contains(&b) && !l.contains(&at))
        {
            return false;
        }
        let made = Self::sources(inst, p.wave64).is_some_and(|all| {
            all.into_iter().all(|r| {
                inst.read(Reg::V(r))
                    .is_some_and(|w| self.alike(w, b, on, depth + 1))
            })
        });
        // The lane's own bit of the mask a select or a carry takes, its last operand.
        let by_mask = name.starts_with("v_cndmask") || name.contains("_ci_");
        made && (!by_mask
            || matches!(f.src.last(), Some(&Operand::Scalar { code, .. }) if {
                let half = |k| inst.read(Reg::S(code + k));
                half(0).and_then(|lo| st.mask_or_other(lo, half(1))).is_some_and(|m| {
                    let same = self.alike_atoms(m, b, on, depth + 1);
                    let side = |value| [on, &[(m, value)]].concat();
                    !st.bools.share_uniform(&side(true), &side(false), &|a| {
                        wave_wide(a) || same.contains(&a)
                    })
                })
            }))
    }

    /// Whether one lane of a console wave at most runs the instruction being lowered, in this form:
    /// the one thread of [`only_thread`], or every lane that comes to it passed a compare of its own
    /// number in the wave with one number of the wave. What it reads of the first lane is then its own.
    pub(super) fn alone(&self) -> bool {
        let (p, st, b) = (self.x.p, self.x.st, self.cur_ir);
        if !on() || st.guards[b][self.here].is_some() {
            return false;
        }
        if only_thread(self.x, b, self.here).is_some() {
            return true;
        }
        let reach = [(st.reach[b], true)];
        // The instruction every lane that comes here ran for its VGPR value `v`, and what it reads.
        let made = |v: Value, name: &str| {
            let (b, i) = self.def_site(v)?;
            let inst = &p.blocks[b].insts[i];
            let Fields::Valu(f) = &inst.fields else {
                return None;
            };
            let ran = st.guards[b][i].is_none_or(|g| !meet(st, &[reach[0], (g, false)]));
            (inst.name() == name && plain(inst) && ran).then_some((inst, &f.src))
        };
        let constant =
            |o: &Operand| matches!(*o, Operand::Const(c) if crate::resource::inline(c).is_some());
        let is = |o: &Operand, x: u32| matches!(*o, Operand::Const(c) if crate::resource::inline(c) == Some(x));
        let number = |v: Value| {
            made(v, "v_mbcnt_hi_u32_b32").is_some_and(|(hi, src)| match &src[..] {
                [all, Operand::Vector { reg, .. }] => {
                    is(all, u32::MAX)
                        && hi
                            .read(Reg::V(*reg))
                            .and_then(|v| made(v, "v_mbcnt_lo_u32_b32"))
                            .is_some_and(|(_, src)| matches!(&src[..], [all, none] if is(all, u32::MAX) && is(none, 0)))
                }
                _ => false,
            })
        };
        p.wave64
            && p.blocks.iter().flat_map(|q| &q.insts).any(|c| {
                let Fields::Valu(f) = &c.fields else {
                    return false;
                };
                let of_number = match &f.src[..] {
                    [one, Operand::Vector { reg, .. }] | [Operand::Vector { reg, .. }, one] => {
                        (matches!(one, Operand::Scalar { .. }) || constant(one))
                            && c.read(Reg::V(*reg)).is_some_and(number)
                    }
                    _ => false,
                };
                matches!(
                    c.name(),
                    "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_u32" | "v_cmpx_eq_i32"
                ) && plain(c)
                    && of_number
                    && c.writes.iter().any(|w| holds(st, &reach, Atom::Lane(w.1)))
            })
    }
}

/// The `s_cbranch_execz` at the end of block `b`, if the lanes it turns away can walk its region.
fn skip(p: &Program, b: usize) -> Option<Skip> {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return None;
    };
    let test = p.blocks[b].insts.last()?;
    if test.name() != "s_cbranch_execz" || taken == not_taken {
        return None;
    }
    let ends = |x: usize| {
        p.blocks[x].exit == Exit::End
            && p.blocks[x]
                .insts
                .iter()
                .all(|i| matches!(i.fields, Fields::Sopp { .. }))
    };
    let join = (!ends(taken)).then_some(taken);
    let mut inside = vec![false; p.blocks.len()];
    let mut work = vec![not_taken];
    while let Some(x) = next(&mut work) {
        if Some(x) == join || inside[x] || join.is_none() && ends(x) {
            continue;
        }
        let block = &p.blocks[x];
        let writes = |i: &Inst| {
            matches!(i.fields, Fields::Smem { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        };
        let mode = |i: &Inst| {
            ["s_setreg", "s_round_mode", "s_denorm_mode"]
                .iter()
                .any(|n| i.name().starts_with(n))
        };
        // (the masks are known by the low dword)
        let half =
            |i: &Inst| i.write(Reg::S(EXEC)).is_some() != i.write(Reg::S(EXEC + 1)).is_some();
        // A way back to the skip, a way out past the join, or a write or mode a wave with no lane
        // left does not make.
        if x == b
            || block.exit == Exit::Indirect
            || block.exit == Exit::End && join.is_some()
            || block.insts.iter().any(|i| writes(i) || mode(i) || half(i))
        {
            return None;
        }
        inside[x] = true;
        work.extend(block.exit.successors());
    }
    let mut leaves = Vec::new();
    if let Some(j) = join {
        if (0..inside.len())
            .any(|x| inside[x] && p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]))
        {
            return None;
        }
        for f in &p.blocks[j].phis {
            let from = || {
                p.blocks[j]
                    .preds
                    .iter()
                    .copied()
                    .zip(f.args.iter().copied())
            };
            match f.reg {
                Reg::V(_) => {}
                // (without a join of EXEC there, it is unread or what the skip tested)
                Reg::S(EXEC) => leaves = from().filter(|a| inside[a.0]).collect(),
                Reg::S(r) if r == EXEC + 1 => {}
                // Lanes that went round kept the scalars from before; now they have the region's.
                _ => {
                    let before = from().find(|a| a.0 == b)?.1;
                    if from().any(|a| inside[a.0] && a.1 != before) {
                        return None;
                    }
                }
            }
        }
    }
    Some(Skip {
        inside,
        exec: test.read(Reg::S(EXEC))?,
        leaves,
        join,
    })
}

/// Refuses a region a lane outside the EXEC its skip tested would do something in that anything
/// sees, or might not come out of: no instruction there that touches memory can run in it, what
/// whole-wave code leaves in its VGPRs is not read after the region ([`unread_after`]), it leaves
/// outside EXEC, it goes round no loop but as often as the whole group does or as constants count
/// ([`counted`]), and a scalar load there reads a place a wave with no lane inside could have read:
///
/// - one every way through the program has ([`fixed_place`]), or none at all ([`names_descriptors`]);
/// - one only lanes inside that EXEC come to, whose wave reads it on the console;
/// - in a block the whole group runs (`met`), one that is the same in all of it. The group is there
///   because a lane of it voted for the region, and every branch since then sends all its waves the
///   same way, so that lane's wave reads this very place on the console.
fn idle<'s>(x: &Parts, met: &[bool], skips: impl Iterator<Item = &'s Skip>) -> Result<(), Why> {
    let (p, st) = (x.p, x.st);
    let mask = |v: Value| st.masks.get(&v).or_else(|| st.other.get(&v)).copied();
    let same = group_values(x, met);
    let rank = ranks(p);
    let counts = counted(p, &rank);
    for s in skips {
        let tested = mask(s.exec).ok_or("a skip on an untracked mask")?;
        let joins = joins_inside(p, st, s, tested, &mask);
        // Whether a lane at block `at` can meet `fact` outside that EXEC.
        let outside = |at: usize, fact: (Bool, bool)| {
            let mut all = vec![(st.reach[at], true), fact, (tested, false)];
            all.extend(joins.iter().map(|&j| (j, false)));
            meet(st, &all)
        };
        let mut left = Set::default();
        for b in (0..p.blocks.len()).filter(|&b| s.inside[b]) {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let vgprs = || {
                    inst.writes
                        .iter()
                        .filter_map(|w| if let Reg::V(v) = w.0 { Some(v) } else { None })
                };
                match inst.fields {
                    Fields::Sop { .. } | Fields::Sopp { .. } => {}
                    Fields::Smem { .. } => {
                        let alike = met[b] && inst.reads.iter().all(|r| same.contains(&r.1));
                        if !(alike
                            || names_descriptors(p, x.res, (b, i))
                            || fixed_place(p, x.res, (b, i))
                            || !outside(b, (Bool::TRUE, true)))
                        {
                            return Err("a scalar load only the skipped code has an address for");
                        }
                    }
                    _ if inst.name() == "v_writelane_b32" => {
                        if !spilled_inside(p, st, &s.inside, inst) {
                            return Err("a lane write in the skipped code read after it");
                        }
                    }
                    _ if inst.read(Reg::S(EXEC)).is_none() && vgprs().next().is_none() => {}
                    _ if inst.read(Reg::S(EXEC)).is_some()
                        && !outside(b, (st.guards[b][i].unwrap_or(Bool::TRUE), true)) => {}
                    Fields::Valu(_) if inst.read(Reg::S(EXEC)).is_some() => left.extend(vgprs()),
                    _ => return Err("a lane outside EXEC would act in the code opened to it"),
                }
            }
            let ways = match st.exits[b] {
                LaneExit::Jump(t) => vec![(t, (Bool::TRUE, true))],
                LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } => vec![(taken, (when, true)), (not_taken, (when, false))],
                _ => vec![],
            };
            let mut back = ways
                .iter()
                .filter(|w| s.inside[w.0] && rank[w.0] <= rank[b]);
            let known = |when: Bool| {
                when != Bool::TRUE
                    && st
                        .bools
                        .support(when)
                        .iter()
                        .all(|a| matches!(a, Atom::Uniform(v) if counts.contains(v)))
            };
            if back.any(|w| !(met[b] && met[w.0]) && !known(w.1.0) && outside(b, w.1)) {
                return Err("a loop in the skipped code a lane outside EXEC might not leave");
            }
        }
        if !left.is_empty() && s.join.is_some_and(|j| !unread_after(p, st, j, &left)) {
            return Err("whole-wave results of the skipped code read after it");
        }
        if !s
            .leaves
            .iter()
            .all(|&(b, e)| mask(e).is_some_and(|m| !outside(b, (m, true))))
        {
            return Err("a lane outside EXEC would come out of the skipped code inside it");
        }
    }
    Ok(())
}

/// Whether the SGPR lane write `inst` of the blocks `inside` spills is restored there only: a wave
/// that went round them kept what the lane held.
fn spilled_inside(p: &Program, st: &Structured, inside: &[bool], inst: &Inst) -> bool {
    let lane = |i: &Inst| match &i.fields {
        Fields::Valu(f) => crate::resource::lane_of(*f.src.get(1)?, p.wave64),
        _ => None,
    };
    let Some(mine) = lane(inst) else { return false };
    let mut work = vec![inst.writes[0].1];
    let mut seen = Set::default();
    while let Some(v) = next(&mut work) {
        if !seen.insert(v) {
            continue;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            work.extend(
                block
                    .phis
                    .iter()
                    .filter(|f| f.args.contains(&v))
                    .map(|f| f.value),
            );
            for i in block
                .insts
                .iter()
                .filter(|i| i.reads.iter().any(|r| r.1 == v))
            {
                match (i.name(), lane(i)) {
                    ("v_writelane_b32", Some(k)) if k == mine => {}
                    ("v_writelane_b32", Some(_)) => work.push(i.writes[0].1),
                    ("v_readlane_b32", Some(k)) if restored(st, i) && (k != mine || inside[b]) => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Whether no lane reads, from block `join` on, what is in a VGPR of `left` there. An instruction
/// every lane that reaches it runs ends that, a guarded one only for a later read under its guard.
/// Reads of other lanes (DPP, lane reads) see lanes that are elsewhere too: only whole-wave code
/// ends it for them. Over the program's edges and its per-lane form's, so every way a lane goes.
pub(super) fn unread_after(p: &Program, st: &Structured, join: usize, left: &Set<u8>) -> bool {
    let mut seen = Set::default();
    let mut work: Vec<(usize, Vec<u8>)> = vec![(join, left.iter().copied().collect())];
    while let Some((b, mut held)) = next(&mut work) {
        held.retain(|&v| seen.insert((b, v)));
        if held.is_empty() {
            continue;
        }
        let mut under: Map<u8, Bool> = Map::default();
        // Written in every lane that is here, not in those elsewhere.
        let mut here = Set::default();
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if held.is_empty() {
                break;
            }
            if matches!(
                inst.fields,
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
            ) {
                continue;
            }
            let Some(mut reads) = crate::ir::operand_vgprs(inst, p.wave64) else {
                return false;
            };
            let whole = inst.read(Reg::S(EXEC)).and_then(|e| st.masks.get(&e)) == Some(&Bool::TRUE);
            if adds_to_its_result(inst, whole) {
                let own = inst.writes.iter().filter_map(|w| match w.0 {
                    Reg::V(v) => Some(v),
                    _ => None,
                });
                reads.extend(own);
            }
            let guard = st.guards[b][i].filter(|&g| g != Bool::TRUE);
            let across = !matches!(&inst.fields, Fields::Valu(f) if f.dpp.is_none() && !inst.name().contains("lane"))
                && !matches!(
                    inst.fields,
                    Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. }
                );
            if reads.iter().any(|v| {
                held.contains(v)
                    && (across || !here.contains(v))
                    && (guard.is_none() || under.get(v) != guard.as_ref())
            }) {
                return false;
            }
            for v in inst
                .writes
                .iter()
                .filter_map(|w| if let Reg::V(v) = w.0 { Some(v) } else { None })
            {
                match guard {
                    None if whole => held.retain(|&h| h != v),
                    None => drop(here.insert(v)),
                    Some(g) => drop(under.insert(v, g)),
                }
            }
        }
        let mut next = p.blocks[b].exit.successors();
        match st.exits[b] {
            LaneExit::Jump(t) => next.push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => next.extend([taken, not_taken]),
            _ => {}
        }
        // (those written only here may still be read in lanes that were elsewhere)
        held.retain(|v| !here.contains(v));
        work.extend(next.into_iter().map(|t| (t, held.clone())));
    }
    true
}

/// Whether `inst` takes the old value of a VGPR it writes in a lane it runs for: it adds to it, keeps
/// half of it, or keeps all of it where the lane it would read is off (`whole`: none is) or there is
/// none.
fn adds_to_its_result(inst: &Inst, whole: bool) -> bool {
    let Fields::Valu(f) = &inst.fields else {
        return inst.name().contains("_d16");
    };
    let shuffled = match f.dpp {
        None => false,
        Some(Dpp::Lanes { .. }) => !whole,
        Some(Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        }) => {
            let shift = (0x101..0x120).contains(&ctrl);
            !whole || (row_mask, bank_mask) != (0xF, 0xF) || shift && !bound_ctrl
        }
    };
    shuffled || Lower::reads_own_dst(inst) && !(whole && inst.name().starts_with("v_permlane"))
}

/// The lane-mask joins in the region of `s` (each a mask of its own, an [`Atom::Phi`]) that hold no
/// lane outside `tested`: all are taken to, then those go that take in a mask which, the others still
/// granted, can hold such a lane. What is left holds at every step of a lane, as a join's value is
/// one of its incoming masks, made of masks that held it before.
fn joins_inside(
    p: &Program,
    st: &Structured,
    s: &Skip,
    tested: Bool,
    mask: &dyn Fn(Value) -> Option<Bool>,
) -> Vec<Bool> {
    let own = |f: &Phi| {
        mask(f.value).filter(|&m| {
            matches!(st.bools.node(m), Some((Atom::Phi(v), Bool::FALSE, Bool::TRUE)) if v == f.value)
        })
    };
    let mut joins: Vec<(usize, &Phi, Bool)> = (0..p.blocks.len())
        .filter(|&b| s.inside[b])
        .flat_map(|b| p.blocks[b].phis.iter().map(move |f| (b, f)))
        .filter_map(|(b, f)| own(f).map(|m| (b, f, m)))
        .collect();
    while step(1) {
        let granted: Vec<(Bool, bool)> = joins.iter().map(|j| (j.2, false)).collect();
        let before = joins.len();
        joins.retain(|&(b, f, _)| {
            p.blocks[b].preds.iter().zip(&f.args).all(|(&q, &a)| {
                mask(a).is_some_and(|m| {
                    let mut all = vec![(st.reach[q], true), (m, true), (tested, false)];
                    all.extend(&granted);
                    !meet(st, &all)
                })
            })
        });
        if joins.len() == before {
            return joins.iter().map(|j| j.2).collect();
        }
    }
    Vec::new()
}

#[cfg(test)]
#[test]
fn a_program_past_the_limit_keeps_todays_form() {
    use crate::emit::{Options, console_tests::lower_body_options};
    // An `if` round a read of lane 40, as `IN_AN_IF` of tests/fixtures/walk_cases.rs.
    let body = [
        0x7E04_0285,
        0x7D88_0094,
        0xBE8A_246A,
        0xBF88_0003,
        0xD760_0009,
        0x0001_5100,
        0x4A04_0009,
        0x88FE_0A7E,
    ];
    let lower = |shader_opt| {
        lower_body_options(
            &body,
            128,
            1024,
            Options {
                shader_opt,
                ..Default::default()
            },
        )
        .unwrap()
    };
    // Whatever `BAREMETAL_SHADER_OPT` says.
    shader_opt::BITS.set(Some(0));
    assert!(lower(33554432).walked);
    MOST.set(20);
    let refused = lower(33554432);
    MOST.set(STEPS);
    assert!(!refused.walked);
    assert_eq!(refused.dxil, lower(0).dxil);
    shader_opt::BITS.set(None);
}

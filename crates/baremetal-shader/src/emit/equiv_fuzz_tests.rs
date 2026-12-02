//! Differential equivalence fuzzer for the multi-wave split-LDS rules
//! (#297): the first slice of a shader equivalence harness, after the
//! pattern of the external rdna2-metal-lab.
//!
//! The corpus sweep catches a shader that stops translating or whose output
//! changes; it cannot catch a **wrong-accept**, a shader that still
//! translates - fingerprint stable - to something computing wrong values.
//! This test closes that gap for one rule family: it generates random
//! synthetic GFX10 wave64 compute programs of several console waves that
//! share LDS inside each wave across the host's 32-lane halves (the class
//! of #253: divergent EXEC sections, `s_barrier`, non-returning commutative
//! `ds_*` atomics, per-lane trip loops), renders each program twice from the
//! same random shape - as GFX10 words for the translator, and as a reference
//! interpretation of the console semantics - lowers it as a title's program
//! is lowered, runs the *emitted* DXIL on the CPU executor
//! (`emit::bitcode::execute`) for both host-wave arrival orders, and
//! compares every lane's stored result with the reference. A rule break
//! that drops or moves an LDS fence while translation still succeeds fails
//! here, whatever the sweep says.
//!
//! No game data is involved; the programs are synthetic. The generator is
//! deterministic (seed below); `BAREMETAL_EQUIV_SEED` and
//! `BAREMETAL_EQUIV_CASES` override it for local hunting, and
//! `BAREMETAL_EQUIV_DUMP=1` prints each case's shape and disassembly.

use super::Options;
use super::console_tests::lower_body_options;

/// Two console waves of 64 lanes: the smallest multi-wave group whose waves
/// the 32-lane host splits in half.
const THREADS: usize = 128;
/// One LDS dword per lane.
const LDS_BYTES: u32 = 512;

// ---- deterministic generator ----

/// xorshift64*, so a failing case is reproducible from its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn u32(&mut self) -> u32 {
        (self.next() >> 33) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.u32() % n
    }
}

// ---- the generated shape ----

/// `v2 = src <op> v2`, or `v2 <op>= k` for the shifts.
#[derive(Clone, Copy, Debug)]
enum MixOp {
    Add,
    And,
    Or,
    Xor,
    Shl(u32),
    Shr(u32),
}

#[derive(Clone, Copy, Debug)]
enum Src {
    Lit(u32),
    V2,
    V5,
}

#[derive(Clone, Copy, Debug)]
enum Cmp {
    Eq,
    Lt,
    Gt,
    Ne,
}

#[derive(Clone, Copy, Debug)]
enum DsOp {
    Add,
    Sub,
    MinI,
    MaxI,
    MinU,
    MaxU,
    And,
    Or,
    Xor,
}

impl DsOp {
    const ALL: [DsOp; 9] = [
        DsOp::Add,
        DsOp::Sub,
        DsOp::MinI,
        DsOp::MaxI,
        DsOp::MinU,
        DsOp::MaxU,
        DsOp::And,
        DsOp::Or,
        DsOp::Xor,
    ];

    fn apply(self, old: u32, v: u32) -> u32 {
        match self {
            DsOp::Add => old.wrapping_add(v),
            DsOp::Sub => old.wrapping_sub(v),
            DsOp::MinI => (old as i32).min(v as i32) as u32,
            DsOp::MaxI => (old as i32).max(v as i32) as u32,
            DsOp::MinU => old.min(v),
            DsOp::MaxU => old.max(v),
            DsOp::And => old & v,
            DsOp::Or => old | v,
            DsOp::Xor => old ^ v,
        }
    }
}

/// The LDS word a `ds_*` op touches.
#[derive(Clone, Copy, Debug)]
enum Place {
    /// Word `lane ^ mask` of the lane's own wave (`mask < 64`; bit 5 crosses
    /// the host's halves, the sharing #253 is about).
    Wave(u32),
    /// One word of the lane's own wave, the same for every lane of it: only
    /// a non-returning commutative atomic may target it, whose batch is
    /// order-free (a write there would race, the console not defining the
    /// order of two lanes writing one word).
    Own(u32),
    /// A word of the whole group, reached only by commutative non-returning
    /// atomics between `s_barrier`s, so the batch they form is order-free.
    Shared(u32),
}

/// One generated step. The renderer and the reference interpreter below walk
/// the same tree, so the words and the expected values cannot drift apart.
#[derive(Clone, Debug)]
enum Seg {
    /// `v2 = src`.
    MovV2(Src),
    /// `v2 = src <op> v2` (`v2 <<= k` / `>>= k` for the shifts).
    Mix(MixOp, Src),
    /// `v4 = src`: the data of the next write or atomic.
    MovV4(Src),
    /// `lds[place] = v4`.
    DsWrite(Place),
    /// `v5 = lds[place]`.
    DsRead(Place),
    /// `lds[place] <dsop>= v4`, the result unread.
    DsAtomic(DsOp, Place),
    /// `s_barrier`.
    Barrier,
    /// Branch per lane on `a <cmp> b`; each arm runs under the saved EXEC.
    If {
        cmp: Cmp,
        a: Src,
        b: Src,
        then: Vec<Seg>,
        els: Vec<Seg>,
    },
    /// `for trip in 0..=(lane & mask) { body }`, per lane.
    Loop { mask: u32, body: Vec<Seg> },
}

// ---- GFX10 rendering ----
//
// The encodings are the ones the hand-written test bodies use; the first test
// below pins the parameterised helpers against those exact words.

/// An integer 0..=64 inline in a 9-bit source field.
const fn int(n: u32) -> u16 {
    (128 + n) as u16
}

/// A 9-bit source field: a VGPR (`256 + n`), an inline integer, or a literal
/// whose word follows the instruction.
fn src9(src: Src) -> (u16, Option<u32>) {
    match src {
        Src::Lit(l) if l <= 64 => (int(l), None),
        Src::Lit(l) => (0xFF, Some(l)),
        Src::V2 => (256 + 2, None),
        Src::V5 => (256 + 5, None),
    }
}

/// A VOP2 instruction `vdst = src0 <op> src1` (`op` is the 7-bit opcode).
const fn vop2(op: u32, vdst: u8, src1: u8, src0: u16) -> u32 {
    op << 25 | (vdst as u32) << 17 | (src1 as u32) << 9 | src0 as u32
}

/// A VOP1 instruction `vdst = op src0`.
const fn vop1(op: u32, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0 as u32
}

/// A VOPC compare into `vcc` (`op` is the 8-bit compare number).
const fn vopc(op: u32, src1: u8, src0: u16) -> u32 {
    0x7C00_0000 | op << 17 | (src1 as u32) << 9 | src0 as u32
}

/// An SOP2 instruction `sdst = src0 <op> src1` (8-bit sources).
const fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | op << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

/// An SOP1 instruction `sdst = op src0` (8-bit source).
const fn sop1(op: u32, sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | op << 8 | src0 as u32
}

/// `s_waitcnt lgkmcnt(0)`, as the test bodies write it.
const WAITCNT: u32 = 0xBF8C_C07F;

/// The EXEC save pair of the `depth`th nested branch (`s[12:13]`, `s[14:15]`).
const fn exec_pair(depth: usize) -> u8 {
    (12 + 2 * depth) as u8
}

/// `v3 = <the byte offset of place>`, from `v1` (the lane in its wave) and
/// `v6` (its wave's base byte offset).
fn place_words(place: Place, words: &mut Vec<u32>) {
    match place {
        Place::Wave(mask) => {
            if mask == 0 {
                words.push(vop1(0x001, 3, 256 + 1)); // v_mov_b32 v3, v1
            } else {
                words.push(vop2(0x1D, 3, 1, int(mask))); // v_xor_b32 v3, mask, v1
            }
            words.push(vop2(0x1A, 3, 3, int(2))); // v_lshlrev_b32 v3, 2, v3
            words.push(vop2(0x1C, 3, 6, 256 + 3)); // v_or_b32 v3, v3, v6
        }
        Place::Own(word) => {
            mov_lit(3, word * 4, words); // v_mov_b32 v3, word*4
            words.push(vop2(0x1C, 3, 6, 256 + 3)); // v_or_b32 v3, v3, v6
        }
        Place::Shared(word) => mov_lit(3, word * 4, words), // v_mov_b32 v3, word*4
    }
}

/// `vdst = lit`, inline where the console has the constant.
fn mov_lit(vdst: u8, lit: u32, words: &mut Vec<u32>) {
    if lit <= 64 {
        words.push(vop1(0x001, vdst, int(lit)));
    } else {
        words.push(vop1(0x001, vdst, 0xFF));
        words.push(lit);
    }
}

/// The whole body `console_tests::lower_body` runs between its prologue and
/// epilogue: `v0` is the flat thread id on entry, and the places read `v1`
/// (the lane's index in its wave) and `v6` (its wave's base byte offset), so
/// the first words set them up. `v2` holds the result the epilogue stores.
fn render_program(segs: &[Seg]) -> Vec<u32> {
    let mut words = vec![
        vop2(0x1B, 1, 0, int(63)), // v_and_b32 v1, 63, v0
        vop2(0x16, 6, 0, int(6)),  // v_lshrrev_b32 v6, 6, v0
        vop2(0x1A, 6, 6, int(8)),  // v_lshlrev_b32 v6, 8, v6
    ];
    render(segs, 0, &mut words);
    words
}

/// `segs` as GFX10 words. Branch targets are patched once the sizes of the
/// arms are known; a branch's offset counts from the word after it.
fn render(segs: &[Seg], depth: usize, words: &mut Vec<u32>) {
    for seg in segs {
        match *seg {
            Seg::MovV2(src) => {
                let (s, lit) = src9(src);
                words.push(vop1(0x001, 2, s));
                if let Some(l) = lit {
                    words.push(l);
                }
            }
            Seg::Mix(op, src) => match op {
                MixOp::Shl(k) => words.push(vop2(0x1A, 2, 2, int(k))), // v_lshlrev_b32 v2, k, v2
                MixOp::Shr(k) => words.push(vop2(0x16, 2, 2, int(k))), // v_lshrrev_b32 v2, k, v2
                op => {
                    let code = match op {
                        MixOp::Add => 0x25, // v_add_nc_u32
                        MixOp::And => 0x1B,
                        MixOp::Or => 0x1C,
                        MixOp::Xor => 0x1D,
                        MixOp::Shl(_) | MixOp::Shr(_) => unreachable!(),
                    };
                    let (s, lit) = src9(src);
                    words.push(vop2(code, 2, 2, s));
                    if let Some(l) = lit {
                        words.push(l);
                    }
                }
            },
            Seg::MovV4(src) => {
                let (s, lit) = src9(src);
                words.push(vop1(0x001, 4, s));
                if let Some(l) = lit {
                    words.push(l);
                }
            }
            Seg::DsWrite(place) => {
                place_words(place, words);
                words.push(0xD800_0000 | 0x00D << 18); // ds_write_b32
                words.push(3 | 4 << 8); // v3 (address), v4 (data)
                words.push(WAITCNT);
            }
            Seg::DsRead(place) => {
                place_words(place, words);
                words.push(0xD800_0000 | 0x036 << 18); // ds_read_b32
                words.push(3 | 5 << 24); // v3 (address), v5 (result)
                words.push(WAITCNT);
            }
            Seg::DsAtomic(op, place) => {
                place_words(place, words);
                let code = match op {
                    DsOp::Add => 0x000,
                    DsOp::Sub => 0x001,
                    DsOp::MinI => 0x005,
                    DsOp::MaxI => 0x006,
                    DsOp::MinU => 0x007,
                    DsOp::MaxU => 0x008,
                    DsOp::And => 0x009,
                    DsOp::Or => 0x00A,
                    DsOp::Xor => 0x00B,
                };
                words.push(0xD800_0000 | code << 18); // ds_<op>_u32/i32/b32
                words.push(3 | 4 << 8); // v3 (address), v4 (data); no result
                words.push(WAITCNT);
            }
            Seg::Barrier => words.push(0xBF8A_0000), // s_barrier
            Seg::If {
                cmp,
                a,
                b,
                ref then,
                ref els,
            } => {
                let (code, a) = match cmp {
                    Cmp::Eq => (0x0C2, a), // v_cmp_eq_u32
                    Cmp::Lt => (0x0C1, a), // v_cmp_lt_u32
                    Cmp::Gt => (0x0C4, a), // v_cmp_gt_u32
                    Cmp::Ne => (0x0C5, a), // v_cmp_ne_u32
                };
                let (a, lit) = src9(a);
                let b = match b {
                    // VOPC's second source is an 8-bit VGPR field.
                    Src::V2 => 2,
                    Src::V5 => 5,
                    Src::Lit(_) => panic!("the generator compares against a register"),
                };
                words.push(vopc(code, b, a));
                if let Some(l) = lit {
                    words.push(l);
                }
                let pair = exec_pair(depth);
                words.push(sop1(0x24, pair, 106)); // s_and_saveexec_b64 s[p:p+1], vcc
                let skip_then = words.len();
                words.push(0xBF88_0000); // s_cbranch_execz <else>
                render(then, depth + 1, words);
                words.push(sop2(0x15, 126, pair, 126)); // s_andn2_b64 exec, s[p], exec
                let skip_else = words.len();
                words.push(0xBF88_0000); // s_cbranch_execz <join>
                render(els, depth + 1, words);
                words.push(sop1(0x04, 126, pair)); // join: s_mov_b64 exec, s[p:p+1]
                // A branch's offset counts from the word after it: the else
                // label is the `s_andn2_b64`, the join the restore.
                words[skip_then] |= (skip_else - skip_then - 2) as u32;
                words[skip_else] |= (words.len() - skip_else - 2) as u32;
            }
            Seg::Loop { mask, ref body } => {
                let pair = exec_pair(depth);
                words.push(vop2(0x1B, 7, 1, int(mask))); // v_and_b32 v7, mask, v1
                words.push(vop2(0x25, 7, 7, int(1))); // v_add_nc_u32 v7, 1, v7
                words.push(sop1(0x04, pair, 126)); // s_mov_b64 s[p:p+1], exec
                let head = words.len();
                words.push(vopc(0x0C5, 7, int(0))); // v_cmp_ne_u32 vcc, 0, v7
                words.push(sop2(0x0F, 126, 126, 106)); // s_and_b64 exec, exec, vcc
                let leave = words.len();
                words.push(0xBF88_0000); // s_cbranch_execz <exit>
                render(body, depth + 1, words);
                words.push(vop2(0x25, 7, 7, 193)); // v_add_nc_u32 v7, -1, v7
                let back = words.len();
                words.push(0xBF82_0000); // s_branch <head>
                words.push(sop1(0x04, 126, pair)); // exit: s_mov_b64 exec, s[p:p+1]
                words[leave] |= (words.len() - leave - 2) as u32;
                let to_head = head as i64 - back as i64 - 1;
                words[back] |= (to_head as u32) & 0xFFFF;
            }
        }
    }
}

// ---- the reference: the console semantics of the same shape ----

/// One lane's registers (only those the shape touches) and the group's LDS.
struct State {
    v2: Vec<u32>,
    v4: Vec<u32>,
    v5: Vec<u32>,
    v7: Vec<u32>,
    lds: Vec<u32>,
}

/// The word `place` touches for `lane`, in the group's LDS.
fn word_of(place: Place, lane: usize) -> usize {
    let (wave, in_wave) = (lane >> 6, lane & 63);
    match place {
        Place::Wave(mask) => wave * 64 + (in_wave ^ mask as usize),
        Place::Own(word) => wave * 64 + word as usize,
        Place::Shared(word) => word as usize,
    }
}

fn value(src: Src, st: &State, lane: usize) -> u32 {
    match src {
        Src::Lit(l) => l,
        Src::V2 => st.v2[lane],
        Src::V5 => st.v5[lane],
    }
}

/// Runs `segs` for the lanes in `exec` (a bit per lane). Each instruction
/// gathers first and applies after, as one wave's lanes execute it
/// together; the shape only shares LDS inside a wave (bar the barriered
/// commutative atomics), so the order the two waves run in cannot show.
fn run(segs: &[Seg], st: &mut State, exec: u128) {
    let lanes = |exec: u128| (0..THREADS).filter(move |&l| exec >> l & 1 == 1);
    for seg in segs {
        match *seg {
            Seg::MovV2(src) => {
                for l in lanes(exec) {
                    st.v2[l] = value(src, st, l);
                }
            }
            Seg::Mix(op, src) => {
                for l in lanes(exec) {
                    let (s, v) = (value(src, st, l), st.v2[l]);
                    st.v2[l] = match op {
                        MixOp::Add => s.wrapping_add(v),
                        MixOp::And => s & v,
                        MixOp::Or => s | v,
                        MixOp::Xor => s ^ v,
                        MixOp::Shl(k) => v << k,
                        MixOp::Shr(k) => v >> k,
                    };
                }
            }
            Seg::MovV4(src) => {
                for l in lanes(exec) {
                    st.v4[l] = value(src, st, l);
                }
            }
            Seg::DsWrite(place) => {
                let writes: Vec<_> = lanes(exec).map(|l| (word_of(place, l), st.v4[l])).collect();
                for (w, v) in writes {
                    st.lds[w] = v;
                }
            }
            Seg::DsRead(place) => {
                let reads: Vec<_> = lanes(exec)
                    .map(|l| (l, st.lds[word_of(place, l)]))
                    .collect();
                for (l, v) in reads {
                    st.v5[l] = v;
                }
            }
            Seg::DsAtomic(op, place) => {
                let updates: Vec<_> = lanes(exec).map(|l| (word_of(place, l), st.v4[l])).collect();
                for (w, v) in updates {
                    st.lds[w] = op.apply(st.lds[w], v);
                }
            }
            Seg::Barrier => {} // every lane of the group reaches it
            Seg::If {
                cmp,
                a,
                b,
                ref then,
                ref els,
            } => {
                let mut taken = 0u128;
                for l in lanes(exec) {
                    let (x, y) = (value(a, st, l), value(b, st, l));
                    let holds = match cmp {
                        Cmp::Eq => x == y,
                        Cmp::Lt => x < y,
                        Cmp::Gt => x > y,
                        Cmp::Ne => x != y,
                    };
                    if holds {
                        taken |= 1 << l;
                    }
                }
                run(then, st, taken);
                run(els, st, exec & !taken);
            }
            Seg::Loop { mask, ref body } => {
                for l in lanes(exec) {
                    st.v7[l] = ((l & 63) as u32 & mask) + 1;
                }
                let mut live = exec;
                loop {
                    let mut alive = 0u128;
                    for l in lanes(live) {
                        if st.v7[l] != 0 {
                            alive |= 1 << l;
                        }
                    }
                    if alive == 0 {
                        break;
                    }
                    run(body, st, alive);
                    for l in lanes(alive) {
                        st.v7[l] -= 1;
                    }
                    live = alive;
                }
            }
        }
    }
}

/// The value each lane's `v2` holds at the epilogue, what the body's last
/// `buffer_store_dword` writes out.
fn reference(segs: &[Seg]) -> Vec<u32> {
    let mut st = State {
        v2: vec![0; THREADS],
        v4: vec![0; THREADS],
        v5: vec![0; THREADS],
        v7: vec![0; THREADS],
        lds: vec![0; THREADS],
    };
    run(segs, &mut st, u128::MAX);
    st.v2
}

// ---- the generator ----

fn gen_mix(rng: &mut Rng) -> Seg {
    match rng.below(6) {
        0 => Seg::Mix(MixOp::Add, Src::Lit(rng.u32())),
        1 => Seg::Mix(MixOp::And, Src::Lit(1 << rng.below(31))),
        2 => Seg::Mix(MixOp::Or, Src::Lit(1 << rng.below(31))),
        3 => Seg::Mix(MixOp::Xor, Src::Lit(rng.u32())),
        4 => Seg::Mix(MixOp::Shl(1 + rng.below(4)), Src::Lit(rng.u32())),
        _ => Seg::Mix(MixOp::Shr(rng.below(4)), Src::Lit(rng.u32())),
    }
}

/// The place of a write: a word of the lane's own wave that only that lane
/// writes this instruction (`lane ^ mask` is one-to-one in the wave), so two
/// lanes never write the same word with two values - an order the console
/// does not define. Most cross the host's halves.
fn gen_write_place(rng: &mut Rng) -> Place {
    if rng.below(2) == 0 {
        Place::Wave(32 | rng.below(32)) // the partner half
    } else {
        Place::Wave(rng.below(64))
    }
}

/// The place of a non-returning atomic: any word of the lane's own wave (one
/// word for the whole wave included - the batch a commutative family forms
/// is order-free, #253).
fn gen_atomic_place(rng: &mut Rng) -> Place {
    match rng.below(3) {
        0 => Place::Own(rng.below(64)),
        1 => Place::Wave(32 | rng.below(32)), // the partner half
        _ => Place::Wave(rng.below(64)),
    }
}

/// The place of a read: a word of the lane's own wave, so the slot exists -
/// the shape's first steps write every lane's own word, and a wave shares no
/// word with another wave.
fn gen_read_place(rng: &mut Rng) -> Place {
    if rng.below(2) == 0 {
        Place::Wave(32 | rng.below(32)) // the partner half
    } else {
        Place::Wave(rng.below(64))
    }
}

/// A run of steps under the current EXEC, no branching inside.
fn gen_uniform(rng: &mut Rng, len: u32) -> Vec<Seg> {
    let mut segs = Vec::new();
    for _ in 0..len {
        match rng.below(4) {
            0 => segs.push(gen_mix(rng)),
            1 => {
                segs.push(Seg::MovV4(if rng.below(2) == 0 {
                    Src::V2
                } else {
                    Src::Lit(rng.u32())
                }));
                segs.push(Seg::DsWrite(gen_write_place(rng)));
            }
            2 => {
                segs.push(Seg::DsRead(gen_read_place(rng)));
                segs.push(Seg::Mix(MixOp::Add, Src::V5));
            }
            _ => {
                segs.push(Seg::MovV4(Src::Lit(rng.u32())));
                segs.push(Seg::DsAtomic(
                    DsOp::ALL[rng.below(9) as usize],
                    gen_atomic_place(rng),
                ));
            }
        }
    }
    segs
}

/// A per-lane trip loop whose body shares LDS inside the wave - the shape
/// whose fast path is refused ("LDS shared in a wave the host splits, in
/// divergent code"), so the whole program lowers through a value-checked
/// path. Every generated program carries one.
fn gen_loop(rng: &mut Rng, depth: usize) -> Seg {
    let mask = [0, 1, 3][rng.below(3) as usize];
    let mut body = vec![
        gen_mix(rng),
        Seg::MovV4(Src::V2),
        Seg::DsWrite(gen_write_place(rng)),
        Seg::DsRead(Place::Wave(32 | rng.below(32))), // across the halves
        Seg::Mix(MixOp::Add, Src::V5),
    ];
    if rng.below(2) == 0 {
        body.push(Seg::MovV4(Src::Lit(rng.u32())));
        body.push(Seg::DsAtomic(
            DsOp::ALL[rng.below(9) as usize],
            gen_atomic_place(rng),
        ));
    }
    if depth == 0 && rng.below(2) == 0 {
        // The entry read covers the back-edge half of the block-entry rule.
        let mut entry = vec![
            Seg::DsRead(gen_read_place(rng)),
            Seg::Mix(MixOp::Add, Src::V5),
        ];
        entry.extend(body);
        body = entry;
    }
    if depth == 0 && rng.below(2) == 0 {
        let (inner, _) = gen_if(rng, depth + 1);
        body.push(inner);
    }
    Seg::Loop { mask, body }
}

/// A divergent section. The arms end the way the block-entry fence rule is
/// about (#253): the `then` arm in a write, the `else` arm in a read, so the
/// join's first read follows an RPO block that ended in a read, whatever the
/// other arm wrote. Returns the shape and the `then` arm's write place, for
/// the join read the caller may add.
fn gen_if(rng: &mut Rng, depth: usize) -> (Seg, Place) {
    let cmp = [Cmp::Eq, Cmp::Lt, Cmp::Gt, Cmp::Ne][rng.below(4) as usize];
    // `v5` is undefined until a lane's first `ds_read_b32`, and an arm's read
    // does not reach the lanes that skipped it, so a branch only compares
    // `v2` (set for every lane by the seed move) against a constant.
    let a = match rng.below(2) {
        0 => Src::Lit(rng.below(64)),
        _ => Src::V2,
    };
    let b = Src::V2;
    let then_len = rng.below(2);
    let els_len = rng.below(2);
    let mut then = gen_uniform(rng, then_len);
    let place = gen_write_place(rng);
    then.push(Seg::MovV4(Src::V2));
    then.push(Seg::DsWrite(place));
    let mut els = gen_uniform(rng, els_len);
    els.push(Seg::DsRead(gen_read_place(rng)));
    els.push(Seg::Mix(MixOp::Add, Src::V5));
    if depth == 0 && rng.below(3) == 0 {
        // One nesting level: a branch inside a branch, with its own save pair.
        let (inner, _) = gen_if(rng, depth + 1);
        (if rng.below(2) == 0 {
            &mut then
        } else {
            &mut els
        })
        .push(inner);
    }
    (
        Seg::If {
            cmp,
            a,
            b,
            then,
            els,
        },
        place,
    )
}

/// Every lane of the group folds its `v2` into one word between two
/// barriers, then reads the word: the commutative batch the lowering models
/// as needing no barrier of its own (#253).
fn gen_shared_sum(rng: &mut Rng) -> Vec<Seg> {
    let word = rng.below(8);
    vec![
        Seg::Barrier,
        Seg::MovV4(Src::V2),
        Seg::DsAtomic(DsOp::ALL[rng.below(9) as usize], Place::Shared(word)),
        Seg::Barrier,
        Seg::DsRead(Place::Shared(word)),
        Seg::Mix(MixOp::Add, Src::V5),
    ]
}

/// One random program: the anchor loop plus 2..5 more sections.
fn gen_program(rng: &mut Rng) -> Vec<Seg> {
    // The seed, then each lane's own LDS word: every later read inside the
    // lane's wave touches a word some lane of it wrote.
    let mut segs = vec![
        Seg::MovV2(Src::Lit(rng.u32())),
        Seg::MovV4(Src::V2),
        Seg::DsWrite(Place::Wave(0)),
    ];
    segs.push(gen_loop(rng, 0));
    for _ in 0..2 + rng.below(4) {
        let uniform_len = 1 + rng.below(3);
        match rng.below(5) {
            0 => segs.extend(gen_uniform(rng, uniform_len)),
            1 => {
                let (i, place) = gen_if(rng, 0);
                segs.push(i);
                if rng.below(2) == 0 {
                    // A read at the join, of a word another lane's `then` arm
                    // wrote - not the word the reading lane wrote itself, and
                    // not its partner's either (both are same-thread in the
                    // paired form): the fence #253 puts at a block entry with
                    // predecessors is the only thing that makes the writer's
                    // word visible in time.
                    let Place::Wave(m) = place else {
                        unreachable!()
                    };
                    let mut k = 1 + rng.below(62);
                    if k >= 32 {
                        k += 1; // never the partner-pair xor, which stays in-thread
                    }
                    segs.push(Seg::DsRead(Place::Wave(m ^ k)));
                    segs.push(Seg::Mix(MixOp::Add, Src::V5));
                }
            }
            2 => segs.push(gen_loop(rng, 0)),
            3 => segs.extend(gen_shared_sum(rng)),
            _ => segs.push(Seg::Barrier),
        }
    }
    segs
}

// ---- the harness ----

/// The shape as the repo's own decoder reads it back, for failure messages
/// and for the encoding test below.
fn disassembly(words: &[u32]) -> String {
    // The decoder reads to `s_endpgm`; a body alone has none.
    let all = [words, &[0xBF81_0000]].concat();
    let bytes: Vec<u8> = all.iter().flat_map(|w| w.to_le_bytes()).collect();
    match crate::gfx10::decode(&bytes) {
        Ok(list) => list
            .iter()
            .map(|i| i.text(true))
            .collect::<Vec<_>>()
            .join("\n"),
        Err(e) => format!("decode failed: {e}"),
    }
}

/// What the generated programs exercised, so a generator change that stops
/// producing a rule family fails the test instead of passing it emptily.
#[derive(Debug, Default)]
struct Coverage {
    programs: usize,
    divergent_ifs: usize,
    else_arms: usize,
    loops: usize,
    barriers: usize,
    writes: usize,
    reads: usize,
    /// Writes or reads whose partner word is in the other 32-lane half.
    cross_half: usize,
    atomics: usize,
    shared_atomics: usize,
    /// Which `DsOp`s were generated, by discriminant.
    atomic_ops: [usize; 9],
}

impl Coverage {
    fn add(&mut self, segs: &[Seg]) {
        // Bit 5 of the mask moves a lane to the other half of its wave.
        let cross = |place: &Place| matches!(place, Place::Wave(m) if m & 32 != 0);
        for seg in segs {
            match seg {
                Seg::DsWrite(p) => {
                    self.writes += 1;
                    self.cross_half += usize::from(cross(p));
                }
                Seg::DsRead(p) => {
                    self.reads += 1;
                    self.cross_half += usize::from(cross(p));
                }
                Seg::DsAtomic(op, p) => {
                    self.atomics += 1;
                    self.atomic_ops[*op as usize] += 1;
                    self.shared_atomics += usize::from(matches!(p, Place::Shared(_)));
                }
                Seg::Barrier => self.barriers += 1,
                Seg::If { then, els, .. } => {
                    self.divergent_ifs += 1;
                    self.else_arms += usize::from(!els.is_empty());
                    self.add(then);
                    self.add(els);
                }
                Seg::Loop { body, .. } => {
                    self.loops += 1;
                    self.add(body);
                }
                Seg::MovV2(_) | Seg::Mix(..) | Seg::MovV4(_) => {}
            }
        }
    }
}

/// One generated program through both value-checked lowerings and both
/// host-wave arrival orders, against the reference.
#[test]
fn generated_split_lds_programs_agree_with_the_console_semantics() {
    let seed = std::env::var("BAREMETAL_EQUIV_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let cases: u64 = std::env::var("BAREMETAL_EQUIV_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(48);
    let mut coverage = Coverage::default();
    for case in 0..cases {
        // A per-case stream, so one failing case names its seed alone.
        let case_seed = seed ^ (case + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rng = Rng(case_seed);
        let segs = gen_program(&mut rng);
        coverage.programs += 1;
        coverage.add(&segs);
        let words = render_program(&segs);
        let want = reference(&segs);
        if std::env::var("BAREMETAL_EQUIV_DUMP").is_ok() {
            eprintln!("segs: {segs:#?}");
            eprintln!("disasm:\n{}", disassembly(&words));
        }

        let failed = |what: &str, extra: String| -> String {
            format!(
                "case {case} (seed {case_seed:#x}) {what}\n{extra}\nthe shape:\n{segs:#?}\n\
                 the words:\n{:08x?}\nthe disassembly:\n{}",
                words,
                disassembly(&words),
            )
        };

        let scheduled = lower_body_options(&words, THREADS as u32, LDS_BYTES, Options::default())
            .unwrap_or_else(|e| panic!("{}", failed("was refused", format!("{e}"))));
        assert!(
            scheduled.synchronized,
            "{}",
            failed("lowered without the synchronized path", String::new())
        );
        let scheduled = scheduled.values.as_ref().expect("synchronized values");
        for reverse in [false, true] {
            let got = scheduled.run(THREADS, &[], reverse);
            assert_eq!(
                got.writes,
                vec![1; THREADS],
                "{}",
                failed(
                    &format!("reverse={reverse} lost a lane's store"),
                    String::new()
                )
            );
            for (lane, (&g, &w)) in got.output.iter().zip(&want).enumerate() {
                assert_eq!(
                    g,
                    w,
                    "{}",
                    failed(
                        &format!("reverse={reverse} lane {lane}"),
                        format!("got {g:#x}, the console semantics say {w:#x}")
                    )
                );
            }
        }

        let paired = lower_body_options(
            &words,
            THREADS as u32,
            LDS_BYTES,
            Options {
                wave32_host: true,
                paired_waves: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{}",
                failed("was refused in the paired form", format!("{e}"))
            )
        });
        let paired = paired.values.as_ref().expect("paired values");
        for reverse in [false, true] {
            let got = paired.run_paired(THREADS / 2, reverse);
            assert_eq!(
                got.writes,
                vec![1; THREADS],
                "{}",
                failed(
                    &format!("paired reverse={reverse} lost a lane's store"),
                    String::new()
                )
            );
            assert_eq!(
                got.output,
                want,
                "{}",
                failed(&format!("paired reverse={reverse}"), String::new())
            );
        }
    }
    eprintln!("equivalence fuzzer coverage: {coverage:?}");
    // With the default seed and case count every rule family must appear;
    // `BAREMETAL_EQUIV_*` overrides may run fewer cases.
    if std::env::var("BAREMETAL_EQUIV_SEED").is_err()
        && std::env::var("BAREMETAL_EQUIV_CASES").is_err()
    {
        assert_eq!(coverage.programs, 48);
        for (name, n) in [
            ("divergent ifs", coverage.divergent_ifs),
            ("else arms", coverage.else_arms),
            ("per-lane loops", coverage.loops),
            ("barriers", coverage.barriers),
            ("ds writes", coverage.writes),
            ("ds reads", coverage.reads),
            ("cross-half accesses", coverage.cross_half),
            ("ds atomics", coverage.atomics),
            ("shared-word atomics", coverage.shared_atomics),
        ] {
            assert!(
                n > 0,
                "the generator no longer produces {name}: {coverage:?}"
            );
        }
        for (op, n) in DsOp::ALL.iter().zip(coverage.atomic_ops) {
            assert!(n > 0, "the generator no longer produces ds atomic {op:?}");
        }
    }
}

/// The renderer's parameterised encodings are the hand-checked words of the
/// other test bodies, so a change in either side fails here.
#[test]
fn the_renderers_encodings_are_the_test_bodies_words() {
    // `v_and_b32 v6, 63, v0` (multi_wave_divergent_lds_is_refused...).
    assert_eq!(vop2(0x1B, 6, 0, int(63)), 0x360C_00BF);
    // `v_lshlrev_b32 v7, 8, v7` and `v_lshrrev_b32 v7, 6, v0`.
    assert_eq!(vop2(0x1A, 7, 7, int(8)), 0x340E_0E88);
    assert_eq!(vop2(0x16, 7, 0, int(6)), 0x2C0E_0086);
    // `v_xor_b32 v3, <literal 0x80>, v1` (multi_wave_divergent_lds_is_refused...).
    assert_eq!(vop2(0x1D, 3, 1, 0xFF), 0x3A06_02FF);
    // The renderer's own form, `v_xor_b32 v2, <literal 0x80>, v2`.
    let mut words = Vec::new();
    render(&[Seg::Mix(MixOp::Xor, Src::Lit(0x80))], 0, &mut words);
    assert_eq!(words, [0x3A04_04FF, 0x0000_0080]);
    // `v_add_nc_u32 v4, v4, v6` and `v_add_nc_u32 v4, -1, v4`.
    assert_eq!(vop2(0x25, 4, 6, 256 + 4), 0x4A08_0D04);
    assert_eq!(vop2(0x25, 7, 7, 193), 0x4A0E_0EC1);
    // `v_mov_b32 v2, v5`.
    assert_eq!(vop1(0x001, 2, 256 + 5), 0x7E04_0305);
    // `v_cmp_eq_u32 vcc, 0, v4` and `v_cmp_ne_u32 vcc, 0, v4`.
    assert_eq!(vopc(0x0C2, 4, int(0)), 0x7D84_0880);
    assert_eq!(vopc(0x0C5, 7, int(0)), 0x7D8A_0E80);
    // `s_and_saveexec_b64 s[12:13], vcc`, `s_mov_b64 s[12:13], exec` and back.
    assert_eq!(sop1(0x24, 12, 106), 0xBE8C_246A);
    assert_eq!(sop1(0x04, 12, 126), 0xBE8C_047E);
    assert_eq!(sop1(0x04, 126, 12), 0xBEFE_040C);
    // `s_andn2_b64 exec, s[12:13], exec` and `s_and_b64 exec, exec, vcc`.
    assert_eq!(sop2(0x15, 126, 12, 126), 0x8AFE_7E0C);
    assert_eq!(sop2(0x0F, 126, 126, 106), 0x87FE_6A7E);
    // `ds_write_b32 v3, v4`, `ds_read_b32 v5, v3` and `ds_add_u32 v3, v4`.
    let mut words = Vec::new();
    render(
        &[
            Seg::MovV4(Src::V5),
            Seg::DsWrite(Place::Own(0)),
            Seg::DsRead(Place::Own(0)),
            Seg::DsAtomic(DsOp::Add, Place::Own(0)),
        ],
        0,
        &mut words,
    );
    assert_eq!(
        words,
        [
            // v_mov_b32 v4, v5
            0x7E08_0305,
            // v_mov_b32 v3, 0; v_or_b32 v3, v3, v6
            0x7E06_0280,
            0x3806_0D03,
            // ds_write_b32 v3, v4; s_waitcnt
            0xD834_0000,
            0x0000_0403,
            0xBF8C_C07F,
            // v_mov_b32 v3, 0; v_or_b32 v3, v3, v6
            0x7E06_0280,
            0x3806_0D03,
            // ds_read_b32 v5, v3; s_waitcnt
            0xD8D8_0000,
            0x0500_0003,
            0xBF8C_C07F,
            // v_mov_b32 v3, 0; v_or_b32 v3, v3, v6
            0x7E06_0280,
            0x3806_0D03,
            // ds_add_u32 v3, v4; s_waitcnt
            0xD800_0000,
            0x0000_0403,
            0xBF8C_C07F,
        ]
    );
}

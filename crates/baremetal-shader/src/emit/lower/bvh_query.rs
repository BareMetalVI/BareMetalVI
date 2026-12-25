//! A walk of a ray-tracing structure lowered as a host ray query (`emit::queries`): the
//! instructions that stand for it, and the loads of its hit's fields.
//!
//! Ported from WinMac (sahib453/WinMac, GPL-3.0-or-later), `crates/winmac-shader/src/emit/lower/bvh.rs`.

use super::{Lower, Why};
use crate::RootType;
use crate::emit::UserData;
use crate::emit::bitcode::{Attr, Bin, Term, V, pred};
use crate::emit::queries::{Planned, SLOT_STRUCTURE, Structure, USER_STRUCTURE, pointer};
use crate::gfx10::{Fields, Operand};
use crate::ir::sites::{BEFORE, BEGAN, Candidates, Count, Cull, Fed, Field, Mask, Opaque, Role, SCRATCH, TMin, TRIANGLE_ORDER, BOTTOM_FRAME};
use crate::ir::{Inst, Reg};

impl Lower<'_> {
    /// The structure's handle, with the user-data dword that names its view to the host.
    fn query_structure(&mut self, Structure { k, slot, dword }: Structure) -> V {
        let free = self.x.native.layout.iter().map(|rp| u32::from(rp.user_data) + rp.sgprs).max().unwrap_or(0);
        let index = free + 4 + u32::from(k);
        let root = RootType::Other(USER_STRUCTURE + u32::from(k));
        self.user_reads.insert(index, UserData { index, slot, root, dword });
        self.s.user_data = self.s.user_data.max(index + 1);
        self.s.structure_handle(SLOT_STRUCTURE + k)
    }

    /// Before a counted walk (`ir::sites::counted`): the lanes that begin it, and what the register a
    /// hit changes holds.
    pub(super) fn count_before(&mut self, inst: &Inst, count: Count, b: usize, i: usize) -> Result<(), Why> {
        let hit = inst.read(count.hit).ok_or("a counted walk's register that is not read")?;
        let hit = self.i32_of(hit)?;
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let began = match self.guard(b, i)? {
            Some(g) => self.s.m.select(self.cur, g, one, zero),
            None => one,
        };
        self.write(inst, BEGAN, began, None);
        self.write(inst, BEFORE, hit, None);
        Ok(())
    }

    /// After it: one more ray, and one more miss or hit at its distance, in the counters from `word`.
    pub(super) fn count_after(&mut self, inst: &Inst, count: Count, word: u32) -> Result<(), Why> {
        let mut read = |reg: Reg| -> Result<V, Why> {
            let v = inst.read(reg).ok_or("a counted walk's register that is not read")?;
            self.i32_of(v)
        };
        let (began, before, now) = (read(BEGAN)?, read(BEFORE)?, read(count.hit)?);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (zero, one) = (k(self, 0), k(self, 1));
        let ran = self.s.m.cmp(self.cur, pred::NE, began, zero);
        let locks = self.s.view_writes_handle();
        let at = self.begin_guarded(Some(ran));
        let c = self.cur;
        let first = k(self, crate::emit::queries::COUNT_DISTANCES);
        let mut bin = first;
        if count.is_t {
            // The exponent and two bits of the fraction; a t that is not above 0 is the smallest.
            let (shift, smallest) = (k(self, 21), k(self, crate::emit::queries::COUNT_SMALLEST));
            let last = k(self, crate::emit::queries::COUNT_WORDS - 1);
            let bits = self.s.m.bin(c, Bin::LShr, now, shift);
            let above = self.s.m.cmp(c, pred::IUGT, bits, smallest);
            let bits = self.s.m.select(c, above, bits, smallest);
            let bits = self.s.m.bin(c, Bin::Sub, bits, smallest);
            let bits = self.s.m.bin(c, Bin::Add, bits, first);
            let fits = self.s.m.cmp(c, pred::IULT, bits, last);
            bin = self.s.m.select(c, fits, bits, last);
        }
        let hit = self.s.m.cmp(c, pred::NE, now, before);
        let bin = self.s.m.select(c, hit, bin, one);
        let (two, base) = (k(self, 2), k(self, crate::emit::ATOMIC_LOCKS_AT + 4 * word));
        let bin = self.s.m.bin(c, Bin::Shl, bin, two);
        let bin = self.s.m.bin(c, Bin::Add, bin, base);
        let (i32t, undef) = (self.s.t.i32, self.s.m.undef(self.s.t.i32));
        for word in [base, bin] {
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[locks, zero, word, undef, undef, one]);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// A walk as a host ray query (`emit::queries`; `ir::sites::substitute`
    /// says what `inst` reads and writes). D3D12's inline query: allocated
    /// in the entry block with its constant flags, traced with the walk's
    /// ray, t min and instance mask, and proceeded to its end. The walks
    /// taken have no candidate code: either every triangle is opaque to
    /// the query (a walk with no opacity test) or the non-opaque ones are
    /// left out (a walk that takes only opaque triangles), and the query
    /// commits the closest by itself.
    ///
    /// What the code after the walk finds in its registers:
    /// * the extent, or a t the walk computed: the committed t, or the
    ///   value on entry (the ray's t max) on a miss;
    /// * a barycentric: the committed triangle's, I its x and J its y;
    /// * the hit kind: 0xFE where the committed triangle faces the ray,
    ///   else 0xFF (the query's own facing, which takes the instance's
    ///   winding into account);
    /// * a node pointer: 1 on a hit (the code tests it against 0), the
    ///   value on entry on a miss;
    /// * a pass count: the value on entry. The count is of the console
    ///   walk's node tests against the title's cap on them, past which the
    ///   code takes the ray as a hit; the host's structure is another tree
    ///   whose traversal is not counted and not capped;
    /// * a flag that the walk reached its cap on passes: the constant it is
    ///   under the cap;
    /// * a register nothing reads, or one the walk leaves as it was: its
    ///   value on entry.
    pub(super) fn query(&mut self, inst: &Inst, q: &Planned, b: usize, i: usize) -> Result<(), Why> {
        const FORCE_OPAQUE: u32 = 0x01;
        const ACCEPT_FIRST_HIT: u32 = 0x04;
        const CULL_BACK: u32 = 0x10;
        const CULL_FRONT: u32 = 0x20;
        const CULL_NON_OPAQUE: u32 = 0x80;
        const SKIP_PROCEDURAL: u32 = 0x200;
        /// `COMMITTED_TRIANGLE_HIT`.
        const TRIANGLE_HIT: u32 = 1;
        let guard = self.guard(b, i)?;
        let mut ray = Vec::new();
        for v in q.query.ray {
            let x = self.i32_of(v)?;
            ray.push(self.as_float(x));
        }
        let t_min = match q.query.t_min {
            TMin::Zero => self.s.m.f32(0),
            TMin::Value(v) => {
                let x = self.i32_of(v)?;
                self.as_float(x)
            }
        };
        let mut entry = Vec::new();
        for out in &q.query.results {
            entry.push(match out.entry {
                Some(v) => self.i32_of(v)?,
                None => self.s.m.i32(0),
            });
        }
        // The host is told which of the title's views the structure is by a
        // user-data dword it does not fill.
        let structure = self.query_structure(q.structure);
        // Occlusion-only walks that read no distance, barycentrics, facing, or
        // committed hit fields can end BVH traversal on the first opaque hit.
        let accept_first = q.query.fields.is_empty()
            && q.query.results.iter().all(|o| {
                matches!(
                    o.role,
                    Role::Pointer(_) | Role::Count | Role::Exec | Role::Kept | Role::Fixed(_)
                )
            });
        let flags = match q.query.opaque {
            Opaque::Force => FORCE_OPAQUE,
            Opaque::Only => CULL_NON_OPAQUE,
            Opaque::Found => 0,
            Opaque::ForceNon => 0x02,
        } | SKIP_PROCEDURAL
            | if accept_first { ACCEPT_FIRST_HIT } else { 0 }
            | match q.query.cull {
                Cull::None => 0,
                Cull::Back => CULL_BACK,
                Cull::Front => CULL_FRONT,
            };
        let flags = self.s.m.i32(flags);
        let (i32t, f32t, i1t, void) = (self.s.t.i32, self.s.t.f32, self.s.t.i1, self.s.t.void);
        let top = self.s.entry;
        let rq = self.s.op(top, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        self.query_handles.push((q.query.at, rq));
        // Only a ray the host can be given is traced; another is a miss.
        let dyn_flags = match q.query.flags {
            None => self.s.m.i32(0),
            Some(v) => {
                let x = self.i32_of(v)?;
                let valid_bits = self.s.m.i32(0x3FF);
                self.s.m.bin(self.cur, Bin::And, x, valid_bits)
            }
        };
        self.shorten(&mut ray, q);
        let valid = self.ray_valid(&ray, t_min);
        let traced = match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, valid),
            None => valid,
        };
        let at = self.begin_guarded(Some(traced));
        let c = self.cur;
        let mask = self.s.m.i32(u32::from(q.query.mask));
        self.s.op(
            c,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[rq, structure, dyn_flags, mask, ray[1], ray[2], ray[3], t_min, ray[4], ray[5], ray[6], ray[0]],
        );
        let (step, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::Br(step));
        let count = self.s.m.phi(step, i32t);
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1t, 180, &[rq]);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let next = self.s.m.bin(step, Bin::Add, count, one);
        self.s.m.set_phi(count, vec![(zero, c), (next, step)]);
        let cap = self.s.m.i32(u32::from(q.bounds.candidates));
        let within = self.s.m.cmp(step, pred::IULT, count, cap);
        let more = self.s.m.bin(step, Bin::And, more, within);
        self.s.m.terminate(step, Term::CondBr(more, step, done));
        self.cur = done;
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let committed = self.s.m.i32(TRIANGLE_HIT);
        let hit = self.s.m.cmp(done, pred::EQ, status, committed);
        let roles: Vec<Role> = q.query.results.iter().map(|o| o.role).collect();
        let t = (roles.contains(&Role::Extent) || roles.contains(&Role::T)).then(|| {
            let f = self.s.op(done, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            self.as_int(f)
        });
        // The committed triangle's barycentrics and facing, read where a
        // result asks for them.
        let mut bary = [None, None];
        for (k, role) in [Role::BaryI, Role::BaryJ].into_iter().enumerate() {
            if roles.contains(&role) {
                let component = self.s.m.i8(k as u8);
                let f = self.s.op(done, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 194, &[rq, component]);
                bary[k] = Some(self.as_int(f));
            }
        }
        let kind = roles.contains(&Role::HitKind).then(|| {
            let front = self.s.op(done, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, 192, &[rq]);
            let (fe, ff) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
            self.s.m.select(done, front, fe, ff)
        });
        let mut values = Vec::new();
        for (out, &entry) in q.query.results.iter().zip(&entry) {
            let x = match out.role {
                Role::Extent | Role::T => self.s.m.select(done, hit, t.unwrap(), entry),
                Role::BaryI => self.s.m.select(done, hit, bary[0].unwrap(), entry),
                Role::BaryJ => self.s.m.select(done, hit, bary[1].unwrap(), entry),
                Role::HitKind => self.s.m.select(done, hit, kind.unwrap(), entry),
                Role::Pointer(_) => {
                    let pointer = self.s.m.i32(pointer(q.id));
                    self.s.m.select(done, hit, pointer, entry)
                }
                Role::Fixed(k) => self.s.m.i32(k),
                _ => entry,
            };
            // (A ray that is not traced: the walk's constants all the
            // same, and each other result as on a miss.)
            values.push((x, if matches!(out.role, Role::Fixed(_)) { x } else { entry }));
        }
        let values = self.end_guarded(at, &values);
        for (out, x) in q.query.results.iter().zip(values) {
            self.write(inst, out.reg, x, guard);
        }
        Ok(())
    }

    /// The ray no longer than the query's bound (`Bounds::reach`).
    fn shorten(&mut self, ray: &mut [V], q: &Planned) {
        if let Some(reach) = q.bounds.reach {
            let reach = self.s.m.f32(reach);
            let longer = self.s.m.cmp(self.cur, pred::OGT, ray[0], reach);
            ray[0] = self.s.m.select(self.cur, longer, reach, ray[0]);
        }
    }

    /// What kind of pass the walk's loop is in ([`SCRATCH`], below the count of its candidates).
    fn pass_kind(&mut self, inst: &Inst) -> Result<V, Why> {
        let pass = inst.read(SCRATCH).ok_or("a query's pass that is not read")?;
        let pass = self.i32_of(pass)?;
        let three = self.s.m.i32(3);
        Ok(self.s.m.bin(self.cur, Bin::And, pass, three))
    }

    /// Whether a ray is one to trace on the host: t min not above t max, every component finite and
    /// a direction that is not zero (a denormal counts as zero: the host flushes it). The console's
    /// walk of any other ray tests nodes and commits nothing; the host's answer to one is not
    /// defined. Read from the exponent bits, which no float optimisation folds.
    fn ray_valid(&mut self, ray: &[V], t_min: V) -> V {
        let c = self.cur;
        let mut ok = self.s.m.cmp(c, pred::OLE, t_min, ray[0]);
        let (exponent, zero) = (self.s.m.i32(0x7F80_0000), self.s.m.i32(0));
        let mut direction = zero;
        for (k, &x) in ray[1..7].iter().enumerate() {
            let bits = self.as_int(x);
            let e = self.s.m.bin(c, Bin::And, bits, exponent);
            let finite = self.s.m.cmp(c, pred::NE, e, exponent);
            ok = self.s.m.bin(c, Bin::And, ok, finite);
            if k >= 3 {
                direction = self.s.m.bin(c, Bin::Or, direction, e);
            }
        }
        let moves = self.s.m.cmp(c, pred::NE, direction, zero);
        self.s.m.bin(c, Bin::And, ok, moves)
    }

    /// The tracing instruction of a walk whose candidate code stays
    /// (`ir::sites::feed`): allocates the query and traces it with the ray
    /// in the walk's registers.
    pub(super) fn query_trace(
        &mut self,
        inst: &Inst,
        q: &Planned,
        c: &Candidates,
        b: usize,
        i: usize,
    ) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let read = |l: &mut Self, reg: Reg| -> Result<V, Why> {
            let v = inst.read(reg).ok_or("a query's register that is not read")?;
            l.i32_of(v)
        };
        let mut ray = Vec::new();
        for reg in c.ray {
            let x = read(self, reg)?;
            ray.push(self.as_float(x));
        }
        let t_min = match c.t_min {
            None => self.s.m.f32(0),
            Some(reg) => {
                let x = read(self, reg)?;
                self.as_float(x)
            }
        };
        let mask = match c.mask {
            Mask::Fixed(m) => self.s.m.i32(u32::from(m)),
            Mask::Register(reg) => {
                let x = read(self, reg)?;
                let low = self.s.m.i32(0xFF);
                self.s.m.bin(self.cur, Bin::And, x, low)
            }
        };
        let dyn_flags = match c.flags {
            None => self.s.m.i32(0),
            Some(reg) => {
                let x = read(self, reg)?;
                let valid_bits = self.s.m.i32(0x3FF);
                self.s.m.bin(self.cur, Bin::And, x, valid_bits)
            }
        };
        let structure = self.query_structure(q.structure);
        let flags = match q.query.opaque {
            Opaque::Force => 0x01,
            Opaque::Only => 0x80,
            Opaque::Found => 0,
            Opaque::ForceNon => 0x02,
        } | 0x200
            // A walk that ends a lane at its first commit: the host's
            // search ends there too (accept the first hit).
            | if c.state_kept { 0x04 } else { 0 }
            | match q.query.cull {
                Cull::None => 0,
                Cull::Back => 0x10,
                Cull::Front => 0x20,
            };
        let flags = self.s.m.i32(flags);
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let top = self.s.entry;
        let rq = self.s.op(top, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        self.query_handles.push((q.query.at, rq));
        // Only a ray the host can be given is traced, and only a traced
        // query is stepped: the stepping instruction reads which in the
        // pass's register.
        self.shorten(&mut ray, q);
        let valid = self.ray_valid(&ray, t_min);
        let traced = match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, valid),
            None => valid,
        };
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let pass = self.s.m.select(self.cur, traced, one, zero);
        self.write(inst, SCRATCH, pass, None);
        let at = self.begin_guarded(Some(traced));
        self.s.op(
            self.cur,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[rq, structure, dyn_flags, mask, ray[1], ray[2], ray[3], t_min, ray[4], ray[5], ray[6], ray[0]],
        );
        self.end_guarded(at, &[]);
        for &(reg, k) in &c.fixed {
            let x = self.s.m.i32(k);
            self.write(inst, reg, x, None);
        }
        for &(reg, scalar) in &c.copied {
            let x = read(self, scalar)?;
            self.write(inst, reg, x, None);
        }
        for &reg in &c.pointers {
            let x = self.s.m.i32(pointer(q.id));
            self.write(inst, reg, x, None);
        }
        Ok(())
    }

    /// The stepping instruction: the query's next candidate, or once its
    /// committed hit where the walk has not seen it, as what the walk's
    /// triangle code reads of a triangle node (`ir::sites::Fed`).
    pub(super) fn query_step(
        &mut self,
        inst: &Inst,
        q: &Planned,
        c: &Candidates,
        b: usize,
        i: usize,
    ) -> Result<(), Why> {
        let Some(&(_, rq)) = self.query_handles.iter().find(|h| h.0 == q.query.at) else {
            return Err("a ray query stepped before it is traced");
        };
        let guard = self.guard(b, i)?;
        let extent = inst.read(c.ray[0]).ok_or("a query's extent that is not read")?;
        let extent = self.i32_of(extent)?;
        let extent = self.as_float(extent);
        let (i32t, f32t, i1t) = (self.s.t.i32, self.s.t.f32, self.s.t.i1);
        // Only a query that was traced and has not ended (the pass before
        // was a candidate's, or this is the first).
        let before = inst.read(SCRATCH).ok_or("a query's pass that is not read")?;
        let before = self.i32_of(before)?;
        let kind = self.pass_kind(inst)?;
        let one_ = self.s.m.i32(1);
        let live = self.s.m.cmp(self.cur, pred::EQ, kind, one_);
        let stepped = match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, live),
            None => live,
        };
        let at = self.begin_guarded(Some(stepped));
        let c0 = self.cur;
        let more = self.s.op(c0, "rayQuery_Proceed.i1", Attr::NoUnwind, i1t, 180, &[rq]);
        // The pass counts its candidates above its low two bits.
        let (four, cap) = (self.s.m.i32(4), self.s.m.i32(u32::from(q.bounds.candidates) << 2));
        let counted = self.s.m.bin(c0, Bin::Add, before, four);
        let within = self.s.m.cmp(c0, pred::IULT, before, cap);
        let more = self.s.m.bin(c0, Bin::And, more, within);
        let (cand, last, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c0, Term::CondBr(more, cand, last));
        let (x0, x1) = (self.s.m.i8(0), self.s.m.i8(1));
        // The candidate: t, the facing, the barycentrics, the instance's
        // contribution.
        let t_c = self.s.op(cand, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front_c = self.s.op(cand, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, 191, &[rq]);
        let u_c = self.s.op(cand, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 193, &[rq, x0]);
        let v_c = self.s.op(cand, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 193, &[rq, x1]);
        let n_c = self.s.op(cand, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 214, &[rq]);
        let g_c = self.s.op(cand, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 203, &[rq]);
        let p_c = self.s.op(cand, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 204, &[rq]);
        self.s.m.terminate(cand, Term::Br(join));
        // No candidate: the committed hit, where it is nearer than the
        // walk's extent (an opaque triangle the host committed itself).
        let status = self.s.op(last, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(last, pred::EQ, status, one);
        let t_l = self.s.op(last, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
        let front_l = self.s.op(last, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, 192, &[rq]);
        let u_l = self.s.op(last, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 194, &[rq, x0]);
        let v_l = self.s.op(last, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 194, &[rq, x1]);
        let n_l = self.s.op(last, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 215, &[rq]);
        let g_l = self.s.op(last, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
        let p_l = self.s.op(last, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 210, &[rq]);
        let nearer = self.s.m.cmp(last, pred::OLT, t_l, extent);
        let unseen = self.s.m.bin(last, Bin::And, hit, nearer);
        let (zero, two) = (self.s.m.i32(0), self.s.m.i32(2));
        let pass_l = self.s.m.select(last, unseen, two, zero);
        self.s.m.terminate(last, Term::Br(join));
        self.cur = join;
        let joined = |l: &mut Self, ty, a: V, b2: V| {
            let phi = l.s.m.phi(join, ty);
            l.s.m.set_phi(phi, vec![(a, cand), (b2, last)]);
            phi
        };
        let t = joined(self, f32t, t_c, t_l);
        let front = joined(self, i1t, front_c, front_l);
        let u = joined(self, f32t, u_c, u_l);
        let v = joined(self, f32t, v_c, v_l);
        let n = joined(self, i32t, n_c, n_l);
        let geometry = joined(self, i32t, g_c, g_l);
        let primitive = joined(self, i32t, p_c, p_l);
        let pass = joined(self, i32t, counted, pass_l);
        // The node test's dwords: the sign 1.0 for a front face and -1.0
        // for a back face, and the others times it, so the walk's own
        // division by it gives them back exactly.
        let (plus, minus, sign) = (self.s.m.i32(0x3F80_0000), self.s.m.i32(0xBF80_0000), self.s.m.i32(0x8000_0000));
        let flip = self.s.m.select(join, front, zero, sign);
        let den = self.s.m.select(join, front, plus, minus);
        let signed = |l: &mut Self, f: V| {
            let x = l.as_int(f);
            l.s.m.bin(l.cur, Bin::Xor, x, flip)
        };
        let dwords = [signed(self, t), den, signed(self, u), signed(self, v)];
        let none = self.s.m.cmp(join, pred::EQ, pass, zero);
        let seven = self.s.m.i32(7);
        let kind = self.s.m.select(join, none, seven, zero);
        let is_last = self.s.m.cmp(join, pred::EQ, pass, two);
        let opaque = self.s.m.select(join, is_last, one, zero);
        // The triangle node's words from +48: the geometry's index above
        // the low byte with the opaque bit below, the primitive's index
        // (twice: a node holds two triangles), and the order of the
        // vertices, each triangle's as stored.
        let eight = self.s.m.i32(8);
        let word = self.s.m.bin(join, Bin::Shl, geometry, eight);
        let word = self.s.m.bin(join, Bin::Or, word, opaque);
        let order = self.s.m.i32(TRIANGLE_ORDER);
        // A node pointer: 1 while there is a triangle, 0 when the walk is
        // over (it ends at the top level, in no instance).
        let pointer = self.s.m.i32(pointer(q.id));
        let pointer = self.s.m.select(join, none, zero, pointer);
        let low = self.s.m.i32(0x00FF_FFFF);
        let n = self.s.m.bin(join, Bin::And, n, low);
        let instance = self.s.m.bin(join, Bin::Shl, n, seven);
        let mut values: Vec<(V, V)> = Vec::new();
        for &(_, fed) in &c.fed {
            values.push(match fed {
                Fed::Dword(k) => (dwords[usize::from(k)], zero),
                Fed::Kind => (kind, seven),
                Fed::Pointer => (pointer, zero),
                Fed::Node(0) => (word, zero),
                Fed::Node(1 | 2) => (primitive, zero),
                Fed::Node(_) => (order, zero),
                Fed::Instance => (instance, zero),
            });
        }
        values.push((pass, zero));
        let values = self.end_guarded(at, &values);
        for (&reg, &x) in c.fed.iter().map(|f| &f.0).chain([&SCRATCH]).zip(&values) {
            self.write(inst, reg, x, None);
        }
        Ok(())
    }

    /// The committing instruction: where the walk's triangle code
    /// shortened its extent to the candidate's t, the candidate is
    /// committed on the host. The lane goes round again after a candidate.
    pub(super) fn query_commit(
        &mut self,
        inst: &Inst,
        q: &Planned,
        c: &Candidates,
        b: usize,
        i: usize,
    ) -> Result<(), Why> {
        let Some(&(_, rq)) = self.query_handles.iter().find(|h| h.0 == q.query.at) else {
            return Err("a ray query committed before it is traced");
        };
        let guard = self.guard(b, i)?;
        let extent = inst.read(c.ray[0]).ok_or("a query's extent that is not read")?;
        let extent = self.i32_of(extent)?;
        let pass = self.pass_kind(inst)?;
        let (f32t, void) = (self.s.t.f32, self.s.t.void);
        let one = self.s.m.i32(1);
        let candidate = self.s.m.cmp(self.cur, pred::EQ, pass, one);
        let ran = match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, candidate),
            None => candidate,
        };
        let at = self.begin_guarded(Some(ran));
        let t = self.s.op(self.cur, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let t = self.as_int(t);
        let taken = self.s.m.cmp(self.cur, pred::EQ, t, extent);
        let inner = self.begin_guarded(Some(taken));
        self.s.op(self.cur, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        self.end_guarded(inner, &[]);
        self.end_guarded(at, &[]);
        // The lane goes round again after a candidate: by the triangle
        // code's own state where it writes one (a walk that ends at its
        // first commit), else always.
        let go = if c.state_kept {
            let old = inst.read(c.state.0).ok_or("a query's state that is not read")?;
            self.i32_of(old)?
        } else {
            self.s.m.i32(c.state.1)
        };
        let stop = self.s.m.i32(u32::from(c.state.1 == 0));
        let x = self.s.m.select(self.cur, ran, go, stop);
        self.write(inst, c.state.0, x, None);
        for &reg in &c.more {
            self.write(inst, reg, one, None);
        }
        Ok(())
    }

    /// A load, after a walk taken as a query, of a field of the committed
    /// hit (`ir::sites::Field`): the query's committed field. The load ran
    /// where the walk left a node pointer, a hit; on a miss the code does
    /// not use what it reads.
    pub(super) fn query_field(
        &mut self,
        inst: &Inst,
        queries: &[(usize, u32)],
        field: Field,
        candidate: bool,
        pointer: Option<crate::ir::Value>,
        b: usize,
        i: usize,
    ) -> Result<(), Why> {
        // Of each query its handle, its number and which structure it traces.
        let plan = crate::emit::queries::current();
        let seated = plan.iter().flat_map(|p| &p.queries).any(|q| q.bounds.seated);
        let mut handles = Vec::new();
        for &(at, id) in queries {
            let planned = plan.iter().flat_map(|p| &p.queries).find(|q| q.query.at == at);
            let (Some(&(_, rq)), Some(q)) = (self.query_handles.iter().find(|h| h.0 == at), planned) else {
                return Err("a committed field read before its ray query");
            };
            handles.push((rq, id, q.structure.k));
        }
        // Which of the node's vertex slots the load reads.
        let slot = match field {
            Field::TriangleVertex => {
                let (lo, _) = self.global_address(inst)?;
                let low = self.s.m.i32(63);
                Some(self.s.m.bin(self.cur, Bin::And, lo, low))
            }
            _ => None,
        };
        let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } = inst.fields else {
            return Err("a global load result");
        };
        let guard = self.guard(b, i)?;
        // Only in the lanes the load ran in: a query that was not traced,
        // or committed nothing, has no field to read.
        let guarded = self.begin_guarded(guard);
        let i32t = self.s.t.i32;
        let f32t = self.s.t.f32;
        // The dwords of the field of the query `rq`'s committed hit (`false`) or candidate.
        let of = |l: &mut Self, candidate: bool, (rq, _, k): (V, u32, u8)| -> Vec<V> {
            let c = l.cur;
            let state = |l: &mut Self, opcode: u32| l.s.op(l.cur, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, opcode, &[rq]);
            let (id, contribution) = if candidate { (202, 214) } else { (208, 215) };
            // What of them is the title's (`Bounds::seated`).
            let low = |l: &mut Self, opcode: u32| {
                let x = state(l, opcode);
                if !seated {
                    return x;
                }
                let mask = l.s.m.i32(0x00FF_FFFF);
                l.s.m.bin(c, Bin::And, x, mask)
            };
            match field {
                Field::InstanceBase => vec![l.s.m.i32(0)],
                Field::InstanceIndex if seated => {
                    let (high, by) = (state(l, id), l.s.m.i32(16));
                    let high = l.s.m.bin(c, Bin::LShr, high, by);
                    let mask = l.s.m.i32(0xFF00);
                    let high = l.s.m.bin(c, Bin::And, high, mask);
                    let (low, by) = (state(l, contribution), l.s.m.i32(24));
                    let low = l.s.m.bin(c, Bin::LShr, low, by);
                    vec![l.s.m.bin(c, Bin::Or, high, low)]
                }
                // CommittedInstanceIndex / CandidateInstanceIndex.
                Field::InstanceIndex => vec![state(l, if candidate { 201 } else { 207 })],
                // InstanceID.
                Field::InstanceId => vec![low(l, id)],
                // InstanceContributionToHitGroupIndex.
                Field::InstanceContribution => vec![low(l, contribution)],
                // GeometryIndex, in the node's place: above its low byte.
                Field::TriangleGeometry => {
                    let g = state(l, if candidate { 203 } else { 209 });
                    let eight = l.s.m.i32(8);
                    vec![l.s.m.bin(c, Bin::Shl, g, eight)]
                }
                // PrimitiveIndex.
                Field::TrianglePrimitive => vec![state(l, if candidate { 204 } else { 210 })],
                // A row of CommittedObjectToWorld3x4 /
                // CandidateObjectToWorld3x4.
                Field::InstanceTransform(row) => {
                    let opcode = if candidate { 186 } else { 188 };
                    let row = l.s.m.i32(u32::from(row));
                    (0..4)
                        .map(|col| {
                            let col = l.s.m.i8(col);
                            let x = l.s.op(c, "rayQuery_StateMatrix.f32", Attr::ReadOnly, f32t, opcode, &[rq, row, col]);
                            l.as_int(x)
                        })
                        .collect()
                }
                Field::TriangleOrder => vec![l.s.m.i32(TRIANGLE_ORDER)],
                Field::BottomFrame => vec![l.s.m.i32(BOTTOM_FRAME)],
                Field::TriangleVertex => {
                    let hit = if candidate { [201, 203, 204] } else { [207, 209, 210] };
                    let hit = hit.map(|opcode| state(l, opcode));
                    l.hit_vertex(slot.expect("set for this field"), k, hit)
                }
            }
        };
        let zeros = |l: &mut Self, xs: &[V]| -> Vec<(V, V)> {
            let zero = l.s.m.i32(0);
            xs.iter().map(|&x| (x, zero)).collect()
        };
        let x = if candidate {
            // Inside the loop of a walk whose candidate code stays: the
            // candidate's, but in the last pass, which feeds the committed
            // hit (the query has no candidate then), the committed hit's.
            let pass = self.pass_kind(inst)?;
            // (0 before 2, as the constants were first numbered.)
            let (_, two) = (self.s.m.i32(0), self.s.m.i32(2));
            let last = self.s.m.cmp(self.cur, pred::EQ, pass, two);
            let one = self.s.m.i32(1);
            let stepping = self.s.m.cmp(self.cur, pred::EQ, pass, one);
            let at_last = self.begin_guarded(Some(last));
            let committed = of(self, false, handles[0]);
            let pairs = zeros(self, &committed);
            let committed = self.end_guarded(at_last, &pairs);
            let at_candidate = self.begin_guarded(Some(stepping));
            let candidate = of(self, true, handles[0]);
            let pairs = zeros(self, &candidate);
            let candidate = self.end_guarded(at_candidate, &pairs);
            committed.iter().zip(&candidate).map(|(&a, &b)| self.s.m.select(self.cur, last, a, b)).collect()
        } else if let (Some(pointer), true) = (pointer, handles.len() > 1) {
            // Of the query whose number the lane's node pointer holds.
            let pointer = self.i32_of(pointer)?;
            let three = self.s.m.i32(3);
            let number = self.s.m.bin(self.cur, Bin::LShr, pointer, three);
            let mut x: Vec<V> = Vec::new();
            let zero = self.s.m.i32(0);
            for &handle in &handles {
                let id = self.s.m.i32(handle.1);
                let this = self.s.m.cmp(self.cur, pred::EQ, number, id);
                let at = self.begin_guarded(Some(this));
                let y = of(self, false, handle);
                let pairs = zeros(self, &y);
                let y = self.end_guarded(at, &pairs);
                x.resize(y.len(), zero);
                x = y.iter().zip(&x).map(|(&y, &x)| self.s.m.select(self.cur, this, y, x)).collect();
            }
            x
        } else {
            of(self, false, handles[0])
        };
        let pairs = zeros(self, &x);
        let x = self.end_guarded(guarded, &pairs);
        for (d, &x) in x.iter().enumerate() {
            self.write(inst, Reg::V(reg + d as u8), x, guard);
        }
        Ok(())
    }
}

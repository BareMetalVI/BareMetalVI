//! `BAREMETAL_ARG_PLAN`: a stage's argument bytes written from a plan made once per pipeline: runs
//! of root constants copied together, table offsets, and the root views apart. The plan needs only
//! [`Roots`] and [`Addresses`], not the host, so a thread that records draws can run it too.
//! `NativeHost::translated_args` stays the reference and takes whatever the plan does not.
//!
//! The idea of a per-stage plan is WinMac's (sahib453/WinMac, pull requests 329 and 627); no code
//! is taken from it.
use super::super::command_verify::PrepMode;
use super::super::list::{Binding, View};
use super::*;
use baremetal_shader::RootType;
use baremetal_shader::emit::{
    DISPATCH_THREADS, FRAME_SECONDS, QUAD_SAMPLE_MASK, ROOT_SRV_VIEW, ROOT_UAV_VIEW,
    ROOT_VIEW_OFFSET, UserData, VIEW_ENTRIES, VIEW_STRIDES,
};

/// A draw's root parameters. `None`: the slot is unset or holds another kind.
pub(crate) trait Roots {
    fn constants(&self, slot: u8) -> Option<&[u32]>;
    /// The byte offset of the table's first entry in its heap.
    fn table(&self, slot: u8) -> Option<u32>;
    fn view(&self, slot: u8) -> Option<u64>;
}

/// What title addresses resolve to. `None` sends the stage to the reference path.
pub(crate) trait Addresses {
    /// The heap index of the view of the pool that holds `address`, and the offset in it.
    fn pool_view(&mut self, address: u64) -> Option<(u32, u32)>;
    /// The GPU address of a root view.
    fn root(&mut self, address: u64, kind: View) -> Option<u64>;
    /// The GPU address of the bound heap's view strides.
    fn strides(&mut self) -> Option<u64>;
    /// GPU address of the same resource heap the shader indexes.
    fn entries(&mut self) -> Option<u64>;
}

/// Values known only when the work is submitted or that come from the command itself.
#[derive(Clone, Copy)]
pub(crate) struct Late {
    pub threads: [u32; 3],
    pub quad_sample_mask: u32,
    pub frame_seconds: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    /// `len` constants of `slot` from dword `from` on.
    Constants {
        slot: u8,
        from: u32,
        len: u32,
    },
    Table {
        slot: u8,
    },
    /// Half `dword` of the root view's title address.
    Address {
        slot: u8,
        dword: u32,
    },
    PoolView {
        slot: u8,
        part: u32,
    },
    Threads {
        dword: u32,
    },
    QuadSampleMask,
    FrameSeconds,
}

/// See the module's notes. Each [`Op`] is with the user-data dword it writes first.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ArgPlan {
    dwords: usize,
    ops: Box<[(u32, Op)]>,
    views: Box<[(u8, View)]>,
}

impl ArgPlan {
    /// `None`: a dword the reference path refuses, or two for one place.
    pub(crate) fn new(b: &Binding) -> Option<Self> {
        let mut data: Vec<&UserData> = b.user_data.iter().collect();
        data.sort_by_key(|u| u.index);
        if data.windows(2).any(|w| w[0].index == w[1].index)
            || data.last().is_some_and(|u| u.index as usize >= b.dwords)
        {
            return None;
        }
        let mut ops: Vec<(u32, Op)> = Vec::new();
        for &&UserData {
            index,
            slot,
            root,
            dword,
        } in &data
        {
            let op = match (slot, root) {
                (DISPATCH_THREADS, _) => Op::Threads { dword },
                (FRAME_SECONDS, _) => Op::FrameSeconds,
                (QUAD_SAMPLE_MASK, _) => Op::QuadSampleMask,
                (_, RootType::Constants) => {
                    if let Some((at, Op::Constants { slot: s, from, len })) = ops.last_mut()
                        && *s == slot
                        && *at + *len == index
                        && from.checked_add(*len) == Some(dword)
                    {
                        *len += 1;
                        continue;
                    }
                    Op::Constants {
                        slot,
                        from: dword,
                        len: 1,
                    }
                }
                (_, RootType::Table) => Op::Table { slot },
                (_, RootType::Descriptor) if dword < 2 => Op::Address { slot, dword },
                (_, RootType::Descriptor)
                    if matches!(dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW | ROOT_VIEW_OFFSET) =>
                {
                    Op::PoolView { slot, part: dword }
                }
                _ => return None,
            };
            ops.push((index, op));
        }
        Some(Self {
            dwords: b.dwords,
            ops: ops.into(),
            views: b.views.as_slice().into(),
        })
    }

    /// Appends the stage's arguments to `out`: its user-data block, then its root views.
    /// `None` leaves `out` partly written; the caller drops what was added.
    pub(crate) fn write(
        &self,
        roots: &(impl Roots + ?Sized),
        late: Late,
        addresses: &mut impl Addresses,
        out: &mut Vec<u8>,
    ) -> Option<()> {
        let start = out.len();
        out.reserve(self.dwords * 4 + self.views.len() * 8 + 8);
        out.resize(start + self.dwords * 4, 0);
        let block = &mut out[start..];
        let mut last: Option<(u64, (u32, u32))> = None;
        for &(at, op) in &self.ops {
            let at = at as usize * 4;
            let value = match op {
                Op::Constants { slot, from, len } => {
                    // Constants the title never set read 0, which the block holds already.
                    let words = roots.constants(slot)?.get(from as usize..).unwrap_or(&[]);
                    let to = block[at..at + len as usize * 4].as_chunks_mut::<4>().0;
                    to.iter_mut()
                        .zip(words)
                        .for_each(|(to, w)| *to = w.to_le_bytes());
                    continue;
                }
                Op::Table { slot } => roots.table(slot)?,
                Op::Address { slot, dword } => (roots.view(slot)? >> (32 * dword)) as u32,
                Op::PoolView { slot, part } => {
                    let address = roots.view(slot)?;
                    let (view, offset) = match last {
                        Some((a, found)) if a == address => found,
                        _ => addresses.pool_view(address)?,
                    };
                    last = Some((address, (view, offset)));
                    match part {
                        ROOT_SRV_VIEW => view,
                        ROOT_UAV_VIEW => view + 1,
                        _ => offset,
                    }
                }
                Op::Threads { dword } => late
                    .threads
                    .get(dword as usize)
                    .copied()
                    .unwrap_or(u32::MAX),
                Op::QuadSampleMask => late.quad_sample_mask,
                Op::FrameSeconds => late.frame_seconds,
            };
            block[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for &(slot, kind) in &self.views {
            let gpu = match slot {
                VIEW_ENTRIES => addresses.entries()?,
                VIEW_STRIDES => addresses.strides()?,
                _ => addresses.root(roots.view(slot)?, kind)?,
            };
            // `RootArgs::address`: 8-byte aligned.
            out.resize(out.len().next_multiple_of(8), 0);
            out.extend(gpu.to_le_bytes());
        }
        Some(())
    }
}

impl<B: DescriptorBackend> Roots for [Option<Root<B>>] {
    fn constants(&self, slot: u8) -> Option<&[u32]> {
        match self.get(usize::from(slot))? {
            Some(Root::Constants(c)) => Some(c),
            _ => None,
        }
    }

    fn table(&self, slot: u8) -> Option<u32> {
        match self.get(usize::from(slot))? {
            Some(Root::Table(h, at)) => Some((*at as u64 * NativeHost::<B>::step(h.kind)) as u32),
            _ => None,
        }
    }

    fn view(&self, slot: u8) -> Option<u64> {
        match self.get(usize::from(slot))? {
            Some(Root::View(a)) => Some(*a),
            _ => None,
        }
    }
}

/// [`Addresses`] on the submit thread. It notes the buffers and the heap the work needs, as the
/// reference path does.
struct Submitting<'a, B: DescriptorBackend> {
    host: &'a NativeHost<B>,
    bound: Option<&'a Rc<NativeHeap<B>>>,
    heap: &'a mut Option<Rc<NativeHeap<B>>>,
    untracked: &'a mut bool,
    bufs: &'a mut Vec<Rc<B::Buffer>>,
    root_cbv_reads: &'a mut Vec<(u64, u64)>,
}

impl<B: DescriptorBackend> Submitting<'_, B> {
    fn host_heap(&self) -> Option<Rc<NativeHeap<B>>> {
        self.host.host_heap().ok()
    }
}

impl<B: DescriptorBackend> Addresses for Submitting<'_, B> {
    fn pool_view(&mut self, address: u64) -> Option<(u32, u32)> {
        if self.heap.is_none() {
            *self.heap = self.bound.cloned().or_else(|| self.host_heap());
        }
        Some(self.host.root_view_memo(self.heap.as_ref()?, address))
    }

    fn root(&mut self, address: u64, kind: View) -> Option<u64> {
        let (buf, gpu) = self.host.root_buffer(address).ok()?;
        self.bufs.push(buf);
        match kind {
            // As in the reference: at most 64 KiB of constants.
            View::Cbv => self.root_cbv_reads.push((gpu, 65536)),
            _ => *self.untracked = true,
        }
        Some(gpu)
    }

    fn entries(&mut self) -> Option<u64> {
        if self.heap.is_none() && self.bound.is_none() {
            *self.heap = self.host_heap();
        }
        self.host.view_entries(self.heap.as_ref().or(self.bound)?)
    }

    fn strides(&mut self) -> Option<u64> {
        if self.heap.is_none() && self.bound.is_none() {
            *self.heap = self.host_heap();
        }
        let pages = self
            .host
            .view_strides(self.heap.as_ref().or(self.bound)?)
            .ok()?;
        self.bufs.push(pages.buf.clone());
        Some(self.host.backend.gpu_address(&pages.buf, pages.ptr()))
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// [`Self::translated_args`] through the stage's plan. `false`: nothing was added, and the
    /// reference path does the stage (and reports what is wrong with it, if anything is).
    #[allow(clippy::too_many_arguments)]
    fn planned_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        bound: Option<&Rc<NativeHeap<B>>>,
        late: Late,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        root_cbv_reads: &mut Vec<(u64, u64)>,
    ) -> bool {
        // Both keep notes on the reference path.
        if self.pool_chunks.enabled() || super::super::silent::on() {
            return false;
        }
        let Some(plan) = b.arg_plan() else {
            return false;
        };
        let before = (
            p.root.0.len(),
            bufs.len(),
            root_cbv_reads.len(),
            p.heap.is_some(),
            p.untracked_resources,
        );
        let mut addresses = Submitting {
            host: self,
            bound,
            heap: &mut p.heap,
            untracked: &mut p.untracked_resources,
            bufs,
            root_cbv_reads,
        };
        let done = plan
            .write(root, late, &mut addresses, &mut p.root.0)
            .is_some();
        if !done {
            p.root.0.truncate(before.0);
            bufs.truncate(before.1);
            root_cbv_reads.truncate(before.2);
            if !before.3 {
                p.heap = None;
            }
            p.untracked_resources = before.4;
        }
        done
    }

    /// The arguments of a stage, by its plan or by [`Self::translated_args`] (`BAREMETAL_ARG_PLAN`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        bound: Option<&Rc<NativeHeap<B>>>,
        threads: [u32; 3],
        quad_sample_mask: Option<u8>,
        p: &mut Prep<B>,
        bufs: &mut Vec<Rc<B::Buffer>>,
        root_cbv_reads: &mut Vec<(u64, u64)>,
    ) -> Result<(), PrepError> {
        let on = super::super::ab::Switch::ArgPlan.enabled(self.arg_plan != PrepMode::Off);
        if !on {
            return self.translated_args(
                root,
                b,
                bound,
                threads,
                quad_sample_mask,
                p,
                bufs,
                root_cbv_reads,
            );
        }
        let late = Late {
            threads,
            quad_sample_mask: u32::from(quad_sample_mask.unwrap_or(0xf)),
            frame_seconds: super::super::exposure::step_bits(),
        };
        let verify = self.arg_plan == PrepMode::Verify;
        let before = (
            p.root.0.len(),
            bufs.len(),
            root_cbv_reads.len(),
            p.untracked_resources,
        );
        let heap_before = if verify { p.heap.clone() } else { None };
        let planned = self.planned_args(root, b, bound, late, p, bufs, root_cbv_reads);
        #[cfg(target_os = "macos")]
        if planned {
            frame_time::count(Metric::ArgPlanStages, 1);
        }
        if planned && !verify {
            return Ok(());
        }
        if !planned {
            return self.translated_args(
                root,
                b,
                bound,
                threads,
                quad_sample_mask,
                p,
                bufs,
                root_cbv_reads,
            );
        }
        let bytes = p.root.0.split_off(before.0);
        let made = bufs.split_off(before.1);
        let reads = root_cbv_reads.split_off(before.2);
        let heap = std::mem::replace(&mut p.heap, heap_before);
        let untracked = std::mem::replace(&mut p.untracked_resources, before.3);
        let reference = self.translated_args(
            root,
            b,
            bound,
            threads,
            quad_sample_mask,
            p,
            bufs,
            root_cbv_reads,
        );
        let same = reference.is_ok()
            && bytes == p.root.0[before.0..]
            && made.len() == bufs.len() - before.1
            && made
                .iter()
                .zip(&bufs[before.1..])
                .all(|(a, b)| Rc::ptr_eq(a, b))
            && reads == root_cbv_reads[before.2..]
            && heap.as_ref().map(Rc::as_ptr) == p.heap.as_ref().map(Rc::as_ptr)
            && untracked == p.untracked_resources;
        if !same {
            super::super::fast_trace::arg_plan_mismatch(
                &b.name,
                bytes.len(),
                p.root.0.len() - before.0,
            );
        }
        reference
    }
}

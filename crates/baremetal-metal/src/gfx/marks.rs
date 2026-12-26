//! `BAREMETAL_MARK_UNREADY` (a test, off): what work under way reads through an entry that is not ready has a colour.
//!
//! The GPU reads an entry when a shader runs, so work sent earlier finds what the host writes there for the next
//! submission. Until the heap's residency set is committed that is a texture in no set, or none at all: a thing is
//! black in one picture, or not there if the texture cuts it out, and the picture does not tell why. With the switch
//! the entry names a texture of one opaque texel for just that time, in the colour of the reason ([`Why`]). The commit
//! puts back what belongs there, and the next command buffer that uses the heap makes one before its own work. So work
//! sent later never finds a mark, and an entry that is ready never gets one.
//!
//! The title shows red, yellow, turquoise and pink areas of its own, so four colours are left for the six reasons, the
//! brightest for those that `BAREMETAL_LOADED_RESIDENT` and `BAREMETAL_GROWN_RESIDENT` spare that work. Between two of one
//! colour the counters tell.
//!
//! A mark stands for a texture of four colour parts that shaders cannot write, plain or an array. Another would show as
//! something else (a normal, a depth), or would hide the fault (a mask): `mark_left_out` and `mark_left_mask` count
//! those. A colour says that the entry was read while it was not ready, not that it would have been black. The counters
//! count entries that changed while work was under way, whether it read them or not.
use super::*;
use std::time::Instant;

/// Why an entry is written, for the colour of its mark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Its texture was read from memory since the last submission.
    Loaded,
    /// Its texture was made again with more levels.
    Grown,
    /// Its texture is made, but not read from memory yet.
    Made,
    /// For any other reason.
    Other,
    /// Its texture was let go, and it shows nothing.
    Gone,
    /// The host has no texture for the title's view, and it shows nothing.
    NoView,
    /// No shader reads it.
    Aside,
}

/// The counter and the colour of each reason that has one, in the order of [`Why`].
const COLOURS: [(Metric, [u8; 4]); 6] = [
    (Metric::MarkLoaded, [0, 255, 0, 255]),
    (Metric::MarkGrown, [255, 0, 255, 255]),
    (Metric::MarkMade, [255; 4]),
    (Metric::MarkOther, [255; 4]),
    (Metric::MarkGone, [0, 0, 255, 255]),
    (Metric::MarkNoView, [0, 0, 255, 255]),
];

thread_local!(static WHY: Cell<Why> = const { Cell::new(Why::Other) });

/// This thread writes entries for the reason `why` until the value returned is dropped.
#[must_use]
pub fn because(why: Why) -> Because {
    Because(WHY.replace(why))
}

pub struct Because(Why);

impl Drop for Because {
    fn drop(&mut self) {
        WHY.set(self.0);
    }
}

#[cfg(test)]
thread_local!(static TEST_ON: Cell<bool> = const { Cell::new(false) });

pub(super) type Entries = crate::dense::Dense<DenseAlloc, TextureObject>;

/// Of an entry that names a texture: which mark can stand for it, a plain one (0) or one in an array (1), or what counts
/// that none can.
type Stand = Option<Result<usize, Metric>>;

fn stand(entries: &Entries, index: usize) -> Stand {
    use MTLPixelFormat as F;
    let (_, a, view) = entries.get(index).filter(|(_, a, _)| a.is_texture)?;
    // SAFETY: `is_texture` says that it is one.
    let texture = view
        .cloned()
        .unwrap_or_else(|| unsafe { Retained::cast_unchecked(a.res.clone()) });
    let format = texture.pixelFormat();
    if [F::R8Unorm, F::A8Unorm, F::BC4_RUnorm].contains(&format) {
        return Some(Err(Metric::MarkLeftMask));
    }
    let colour = [
        F::RGBA8Unorm,
        F::RGBA8Unorm_sRGB,
        F::BGRA8Unorm,
        F::BGRA8Unorm_sRGB,
        F::BC1_RGBA,
        F::BC1_RGBA_sRGB,
        F::BC2_RGBA,
        F::BC2_RGBA_sRGB,
        F::BC3_RGBA,
        F::BC3_RGBA_sRGB,
        F::BC7_RGBAUnorm,
        F::BC7_RGBAUnorm_sRGB,
        F::BC6H_RGBFloat,
        F::BC6H_RGBUfloat,
        F::RGB10A2Unorm,
        F::B5G6R5Unorm,
        F::BGR5A1Unorm,
    ]
    .contains(&format);
    let array = match texture.textureType() {
        MTLTextureType::Type2D => Some(0),
        MTLTextureType::Type2DArray => Some(1),
        _ => None,
    };
    Some(
        array
            .filter(|_| colour && entries.is_read_only(index))
            .ok_or(Metric::MarkLeftOut),
    )
}

pub(super) struct Marks {
    /// A plain one and one in an array for each of [`COLOURS`].
    textures: Vec<Texture>,
    /// The entries that got one since the last commit: the mark, and what belongs there.
    standing: RefCell<FastMap<usize, (u64, [u64; 3])>>,
    /// When the first of them did.
    since: Cell<Option<Instant>>,
}

impl Marks {
    pub(super) fn at_launch(metal: &Metal) -> Result<Option<Self>, String> {
        let on = baremetal_core::switch_on!(baremetal_core::switches::MARK_UNREADY);
        #[cfg(test)]
        let on = on || TEST_ON.get();
        on.then(|| Self::new(metal)).transpose()
    }

    fn new(metal: &Metal) -> Result<Self, String> {
        let mut textures = Vec::new();
        for (_, colour) in &COLOURS {
            for dim in [TexDim::D2, TexDim::D2Array] {
                let texture = metal.create_texture(&TextureDesc {
                    dim,
                    ..TextureDesc::d2(Format::Rgba8Unorm, 1, 1)
                })?;
                metal.upload_texture(&texture, 0, 0, colour, 4, 0);
                textures.push(texture);
            }
        }
        Ok(Self {
            textures,
            standing: RefCell::default(),
            since: Cell::new(None),
        })
    }

    /// What the heap's set holds beside what the entries name, from its first commit on.
    pub(super) fn allocations(
        &self,
    ) -> impl Iterator<Item = NonNull<ProtocolObject<dyn MTLAllocation>>> {
        self.textures
            .iter()
            .map(|t| NonNull::from(ProtocolObject::from_ref(&*t.tex)))
    }

    /// What belongs in entry `index`, where `words` are.
    pub(super) fn under(&self, index: usize, words: [u64; 3]) -> [u64; 3] {
        match self.standing.borrow().get(&index) {
            Some(&(mark, right)) if words == [0, mark, 0] => right,
            _ => words,
        }
    }
}

/// Marks entry `index` when dropped, after it was written.
pub(super) struct Marking<'a> {
    heap: &'a Heap,
    index: usize,
    before: Stand,
}

impl Drop for Marking<'_> {
    fn drop(&mut self) {
        if let Some(entries) = &self.heap.dense {
            self.heap
                .mark(&entries.borrow(), self.index, self.index, self.before);
        }
    }
}

impl Heap {
    /// Entry `index` is about to be written, with the entries not borrowed.
    #[inline]
    pub(super) fn marking(&self, index: usize) -> Option<Marking<'_>> {
        self.marks.as_ref()?;
        let entries = self.dense.as_ref()?.borrow();
        let before = matches!(WHY.get(), Why::Gone | Why::NoView)
            .then(|| stand(&entries, index))
            .flatten();
        Some(Marking {
            heap: self,
            index,
            before,
        })
    }

    /// Marks entry `index`, just written, if it is not ready: the set lacks what entry `owner` names (itself, but for
    /// words copied by hand), or it was emptied and showed a texture `before`.
    pub(super) fn mark(&self, entries: &Entries, index: usize, owner: usize, before: Stand) {
        let Some(marks) = &self.marks else { return };
        // Without work under way nothing reads the entry before the commit: such a mark does not count.
        let count = |metric| {
            if !work_done(work_mark()) {
                frame_time::count(metric, 1)
            }
        };
        let why = WHY.get();
        let stand = match why {
            Why::Aside => return,
            Why::Gone | Why::NoView => before,
            _ if entries.is_committed(owner) => return,
            _ => stand(entries, owner),
        };
        let layout = match stand {
            None => return,
            Some(Err(left_out)) => return count(left_out),
            Some(Ok(layout)) => layout,
        };
        let mark = marks.textures[2 * why as usize + layout].gpu_id;
        let right = self.argument_words(index);
        // SAFETY: `argument_words` checked the slot of this coherent heap, which only its writer, the caller, changes now.
        unsafe { self.contents_ptr().add(index).write([0, mark, 0]) };
        marks.standing.borrow_mut().insert(index, (mark, right));
        marks
            .since
            .set(marks.since.get().or_else(|| Some(Instant::now())));
        // The next command buffer that uses the heap takes it away, even if nothing joins the set.
        self.dirty.set(true);
        count(COLOURS[why as usize].0);
    }

    /// The set was committed: each entry that still has its mark gets what belongs there.
    pub(super) fn unmark(&self) {
        let Some(marks) = &self.marks else { return };
        for (index, (mark, right)) in marks.standing.borrow_mut().drain() {
            // SAFETY: [`Self::mark`] checked the slot, as there.
            unsafe {
                let slot = self.contents_ptr().add(index);
                if slot.read() == [0, mark, 0] {
                    slot.write(right);
                }
            }
        }
        if let Some(since) = marks.since.take() {
            frame_time::maximum(Metric::MarkUs, since.elapsed().as_micros() as u64);
        }
    }

    /// Entry `index` got the words of entry `owner` by a store in the heap's memory: it is no more ready than that one.
    #[inline]
    pub fn words_copied(&self, index: usize, owner: impl FnOnce() -> usize) {
        if self.marks.is_some()
            && let Some(entries) = &self.dense
        {
            self.mark(&entries.borrow(), index, owner(), None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain() -> TextureDesc {
        TextureDesc::d2(Format::Rgba8Unorm, 4, 4)
    }

    /// A heap of `n` entries with marks, if the system has residency sets.
    fn marked(m: &Metal, n: usize) -> Option<Heap> {
        TEST_ON.set(true);
        let heap = m.create_heap_as(HeapKind::Resource, n, true).unwrap();
        TEST_ON.set(false);
        heap.set.is_some().then_some(heap)
    }

    /// What a shader reads in entry `index`.
    fn read(heap: &Heap, index: usize) -> [u64; 3] {
        // SAFETY: a slot of the heap, which nothing writes now.
        unsafe { heap.contents_ptr().add(index).read() }
    }

    fn mark(heap: &Heap, why: Why) -> [u64; 3] {
        [
            0,
            heap.marks.as_ref().unwrap().textures[2 * why as usize].gpu_id,
            0,
        ]
    }

    /// What a command buffer that uses the heap does before its work.
    fn commit(m: &Metal, heap: &Heap) {
        m.use_heap_cb(heap, &mut Vec::new(), |_| {});
    }

    #[test]
    fn an_entry_has_the_colour_of_its_reason_until_its_texture_is_resident() {
        let m = Metal::new().unwrap().with_heap_sets();
        let Some(heap) = marked(&m, 3) else { return };
        for why in [Why::Loaded, Why::Grown, Why::Made, Why::Other] {
            let _why = because(why);
            let texture = m.create_texture(&plain()).unwrap();
            let right = [0, texture.gpu_id, 0];
            m.write_texture(&heap, 0, &texture, 0.0);
            // Its words copied into the memory of another, and the whole entry into a third.
            // SAFETY: a slot of the heap, which nothing reads now.
            unsafe { heap.contents_ptr().add(1).write(heap.argument_words(0)) };
            heap.words_copied(1, || 0);
            m.write_descriptor(&heap, 2, &heap.capture_descriptor(0));
            for index in 0..3 {
                assert_eq!(
                    (read(&heap, index), heap.argument_words(index)),
                    (mark(&heap, why), right),
                    "{why:?}"
                );
            }
            commit(&m, &heap);
            assert_eq!(
                [0, 1, 2].map(|index| read(&heap, index)),
                [right; 3],
                "{why:?}"
            );
            // Resident now: work under way can have it at once.
            m.clear_entry(&heap, 2);
            m.write_texture(&heap, 2, &texture, 0.0);
            assert_eq!(read(&heap, 2), right);
        }
    }

    #[test]
    fn an_emptied_entry_has_a_colour_only_for_a_reason() {
        let m = Metal::new().unwrap().with_heap_sets();
        let Some(heap) = marked(&m, 2) else { return };
        let texture = m.create_texture(&plain()).unwrap();
        for (why, colour) in [
            (Why::Gone, true),
            (Why::NoView, true),
            (Why::Other, false),
            (Why::Aside, false),
        ] {
            m.write_texture(&heap, 0, &texture, 0.0);
            commit(&m, &heap);
            let _why = because(why);
            for index in 0..2 {
                m.clear_entry(&heap, index);
            }
            assert_eq!(
                read(&heap, 0),
                if colour { mark(&heap, why) } else { [0; 3] },
                "{why:?}"
            );
            assert_eq!(
                (read(&heap, 1), heap.argument_words(0)),
                ([0; 3], [0; 3]),
                "it showed nothing"
            );
            commit(&m, &heap);
            assert_eq!(read(&heap, 0), [0; 3]);
        }
    }

    #[test]
    fn what_no_colour_can_stand_for_stays_and_so_does_what_was_written_since() {
        let m = Metal::new().unwrap().with_heap_sets();
        let Some(heap) = marked(&m, 1) else { return };
        for desc in [
            TextureDesc {
                format: Format::R8Unorm,
                ..plain()
            },
            TextureDesc {
                format: Format::Rgba16Float,
                ..plain()
            },
            TextureDesc {
                dim: TexDim::D3,
                depth_or_layers: 2,
                ..plain()
            },
            TextureDesc {
                unordered_access: true,
                ..plain()
            },
        ] {
            let texture = m.create_texture(&desc).unwrap();
            m.write_texture(&heap, 0, &texture, 0.0);
            assert_eq!(read(&heap, 0), [0, texture.gpu_id, 0], "{desc:?}");
        }
        let [first, second] = [(); 2].map(|()| m.create_texture(&plain()).unwrap());
        m.write_texture(&heap, 0, &first, 0.0);
        assert_eq!(read(&heap, 0), mark(&heap, Why::Other));
        let since = [1, 2, 3];
        // SAFETY: a slot of the heap, which nothing reads now.
        unsafe { heap.contents_ptr().write(since) };
        assert_eq!(heap.argument_words(0), since);
        commit(&m, &heap);
        assert_eq!(read(&heap, 0), since);
        {
            let _why = because(Why::Aside);
            m.write_texture(&heap, 0, &second, 0.0);
        }
        assert_eq!(read(&heap, 0), [0, second.gpu_id, 0], "no shader reads it");
    }

    /// Work that waits on the GPU while its entry changes finds the colour there, and work sent later the texture.
    #[test]
    fn only_work_under_way_reads_the_colour() {
        let Some(m) = Metal::for_shader_test().map(Metal::with_heap_sets) else {
            return;
        };
        let Some(heap) = marked(&m, 2) else { return };
        let grey = |level: u8| {
            let texture = m
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1))
                .unwrap();
            m.upload_texture(&texture, 0, 0, &[level, level, level, 255], 4, 0);
            texture
        };
        let (old, new) = (grey(51), grey(102));
        let out = crate::mem::Region::new(crate::mem::page_size(), None).unwrap();
        let buffer = m.wrap_title_memory(out.ptr, out.len).unwrap();
        let samplers = m.create_heap(HeapKind::Sampler, 1).unwrap();
        m.write_sampler(
            &samplers,
            0,
            &m.create_sampler(&SamplerDesc::default()).unwrap(),
            0.0,
        );
        m.write_texture(&heap, 0, &old, 0.0);
        m.write_buffer(&heap, 1, &buffer, out.ptr, 4 * 4 * 16);
        let pipeline = m
            .create_compute_pipeline(include_bytes!("../../tests/fixtures/sample2d.dxil"))
            .unwrap();
        let (queue, go, done) = (
            m.create_queue().unwrap(),
            m.create_fence(0).unwrap(),
            m.create_fence(0).unwrap(),
        );
        let send = |waits: &[(&crate::metal::Fence, u64)], value| {
            let root = crate::backend::RootArgs::default()
                .constants(&[4u32, 4])
                .address(m.heap_address(&heap, 0))
                .address(m.heap_address(&samplers, 0));
            let dispatches = [crate::backend::Dispatch {
                pipeline: &pipeline,
                root: &root.0,
                resources: &[],
                heaps: Heaps {
                    resource: Some(&heap),
                    sampler: Some(&samplers),
                },
                heap_access: Default::default(),
                root_heap_views: None,
                groups: [1, 1, 1],
                threads_per_group: [4, 4, 1],
                indirect: None,
                count: None,
                barrier_before: crate::backend::BarrierBefore::None,
            }];
            m.submit(
                &queue,
                &crate::backend::Submission {
                    waits,
                    dispatches: &dispatches,
                    signals: &[(&done, value)],
                },
            )
            .unwrap();
        };
        let texel = || {
            // SAFETY: the shader wrote four floats there, and is done.
            unsafe { out.ptr.cast::<[f32; 4]>().read() }.map(|part| (part * 255.0).round() as u8)
        };
        send(&[(&go, 1)], 1);
        let _why = because(Why::Loaded);
        m.write_texture(&heap, 0, &new, 0.0);
        m.signal(&go, 1);
        assert!(m.wait(&done, 1, 10_000));
        assert_eq!(texel(), COLOURS[Why::Loaded as usize].1);
        send(&[], 2);
        assert!(m.wait(&done, 2, 10_000));
        assert_eq!(texel(), [102, 102, 102, 255]);
    }
}

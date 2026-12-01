//! A paged staging ring for fresh sampled textures and fenced dirty rows (#745).
//! Each page belongs to one command buffer until Metal reports completion or error.

use crate::frame_time::{self, Metric};
use crate::gfx::{Encoding, Texture, mtl_texture_slices, transfer_need};
use crate::metal::Metal;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

const PAGES: usize = 4;
const PAGE_BYTES: usize = 16 * 1024 * 1024;

type Buffer = ProtocolObject<dyn MTLBuffer>;
type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Blit = ProtocolObject<dyn MTLBlitCommandEncoder>;
type MetalTexture = ProtocolObject<dyn MTLTexture>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::TEXTURE_UPLOAD_RING
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    })
}

/// Counts committed graphics work across all queues. Bindless resources can be read through
/// any heap entry, so an empty count is the proof that a reused texture has no earlier reader.
#[derive(Clone, Default)]
pub struct TextureReaders(Arc<AtomicUsize>);

impl TextureReaders {
    fn start(&self) -> Self {
        self.0.fetch_add(1, Ordering::Release);
        self.clone()
    }

    pub(crate) fn completed(&self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }

    fn idle(&self) -> bool {
        self.0.load(Ordering::Acquire) == 0
    }

    /// Wait once per submission outside TITLE. A reader can depend on future work, so the wait
    /// is bounded. Staging rechecks the fence under TITLE before it admits any dirty rows.
    pub fn wait_briefly(&self) {
        const BUDGET: Duration = Duration::from_millis(1);
        const INTERVAL: Duration = Duration::from_micros(100);
        let started = Instant::now();
        while !self.idle() {
            let remaining = BUDGET.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return;
            }
            std::thread::sleep(remaining.min(INTERVAL));
        }
    }
}

/// The same subresource and host pitches the synchronous upload accepts.
pub struct TextureUpload<'a> {
    pub mip: usize,
    pub slice: usize,
    pub rows: Option<Range<usize>>,
    pub bytes: &'a [u8],
    pub row_pitch: usize,
    pub slice_pitch: usize,
}

struct Copy {
    texture: Retained<MetalTexture>,
    reference: Option<Retained<MetalTexture>>,
    mip: usize,
    slice: usize,
    size: MTLSize,
    y: usize,
    dirty: bool,
    offset: usize,
    len: usize,
    row: usize,
    image: usize,
}

impl Copy {
    fn region(&self) -> MTLRegion {
        MTLRegion {
            origin: MTLOrigin {
                x: 0,
                y: self.y,
                z: 0,
            },
            size: self.size,
        }
    }

    fn replace(&self, destination: &MetalTexture, bytes: NonNull<std::ffi::c_void>) {
        // SAFETY: callers supply the original bytes or their retained staging range.
        unsafe {
            destination.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                self.region(),
                self.mip,
                self.slice,
                bytes,
                self.row,
                self.image,
            );
        }
    }

    fn read(&self, texture: &MetalTexture) -> Vec<u8> {
        let mut bytes = vec![0; self.len];
        // SAFETY: Metal finished the write and the slice covers the validated region.
        unsafe {
            texture.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                NonNull::new(bytes.as_mut_ptr().cast()).unwrap(),
                self.row,
                self.image,
                self.region(),
                self.mip,
                self.slice,
            );
        }
        bytes
    }

    fn check(&self) -> Option<bool> {
        let expected = self.read(self.reference.as_ref()?);
        let matches = self.read(&self.texture) == expected;
        frame_time::count(Metric::UploadChecked, 1);
        if self.dirty {
            frame_time::count(Metric::UploadCheckedRows, 1);
        }
        if !matches {
            frame_time::count(Metric::UploadDifferences, 1);
            tracing::error!(
                mip = self.mip,
                slice = self.slice,
                "staged texture upload differs from replaceRegion"
            );
            self.replace(&self.texture, NonNull::from(expected.as_slice()).cast());
        }
        Some(matches)
    }
}

struct Lease {
    cb: Retained<CommandBuffer>,
    copies: Vec<Copy>,
    end: usize,
}

struct Open {
    page: usize,
    lease: Lease,
    encoder: Encoding<Blit>,
}

pub(crate) struct Ring {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    buffer: Retained<Buffer>,
    pages: [Option<Lease>; PAGES],
    next: usize,
    open: Option<Open>,
}

impl Ring {
    fn new(metal: &Metal) -> Option<Self> {
        let queue = metal.dev.newCommandQueue()?;
        crate::metal::queue_made();
        let buffer = metal.dev.newBufferWithLength_options(
            PAGES * PAGE_BYTES,
            MTLResourceOptions::StorageModeShared,
        )?;
        Some(Self {
            queue,
            buffer,
            pages: Default::default(),
            next: 0,
            open: None,
        })
    }

    fn stage(&mut self, texture: &Texture, uploads: &[TextureUpload<'_>], mode: Mode) -> bool {
        if self.open.is_none() && !self.open_page(mode) {
            return false;
        }
        let open = self.open.as_mut().expect("open page");
        let Some(copies) = plan(texture, uploads, open.page, open.lease.end) else {
            // Try a fresh page only when the whole texture fits there.
            if open.lease.end == 0 || plan(texture, uploads, 0, 0).is_none() {
                return false;
            }
            self.commit();
            return self.stage(texture, uploads, mode);
        };
        let reference = (mode == Mode::Check)
            .then(|| reference_texture(&self.queue, &texture.tex))
            .flatten();
        if mode == Mode::Check && reference.is_none() {
            frame_time::count(Metric::UploadCheckSkipped, copies.len() as u64);
            tracing::warn!("could not allocate texture upload reference");
            return false;
        }
        for (mut copy, upload) in copies.into_iter().zip(uploads) {
            if let Some(reference) = &reference {
                copy.replace(reference, NonNull::from(upload.bytes).cast());
                copy.reference = Some(reference.clone());
            }
            // SAFETY: this page is CPU-owned and each range fits within the page.
            unsafe {
                let data = self.buffer.contents().add(copy.offset);
                std::ptr::copy_nonoverlapping(
                    upload.bytes.as_ptr(),
                    data.as_ptr().cast(),
                    copy.len,
                );
                open.encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                    &self.buffer,
                    copy.offset,
                    copy.row,
                    if copy.texture.textureType() == MTLTextureType::Type3D { copy.image } else { 0 },
                    copy.size,
                    &copy.texture,
                    copy.slice,
                    copy.mip,
                    copy.region().origin,
                    MTLBlitOption::None,
                );
            }
            frame_time::count(Metric::UploadStagedBytes, copy.len as u64);
            if copy.dirty {
                frame_time::count(Metric::UploadStagedRowBytes, copy.len as u64);
            }
            open.lease.end = copy.offset + copy.len - open.page * PAGE_BYTES;
            open.lease.copies.push(copy);
        }
        frame_time::maximum(
            Metric::UploadRingBytes,
            (open.lease.end
                + self
                    .pages
                    .iter()
                    .flatten()
                    .map(|page| page.end)
                    .sum::<usize>()) as u64,
        );
        true
    }

    fn has_texture(&self, texture: &MetalTexture) -> bool {
        self.pages
            .iter()
            .flatten()
            .chain(self.open.iter().map(|open| &open.lease))
            .flat_map(|page| &page.copies)
            .any(|copy| std::ptr::eq(&*copy.texture, texture))
    }

    fn open_page(&mut self, mode: Mode) -> bool {
        self.retire(false, mode);
        let Some(page) = (0..PAGES)
            .map(|i| (self.next + i) % PAGES)
            .find(|&i| self.pages[i].is_none())
        else {
            frame_time::count(Metric::UploadRingFull, 1);
            return false;
        };
        let Some(cb) = self.queue.commandBuffer() else {
            return false;
        };
        let Some(encoder) = cb.blitCommandEncoder() else {
            return false;
        };
        self.open = Some(Open {
            page,
            lease: Lease {
                cb,
                copies: Vec::new(),
                end: 0,
            },
            encoder: Encoding::new(encoder),
        });
        self.next = (page + 1) % PAGES;
        true
    }

    fn commit(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        open.encoder.end();
        if open.lease.copies.is_empty() {
            return;
        }
        let cb = &open.lease.cb;
        let timing = frame_time::start().map(frame_time::GpuSubmission::begin);
        let done = block2::RcBlock::new(move |cb: NonNull<CommandBuffer>| {
            if let Some(timing) = &timing {
                // SAFETY: Metal supplies the command buffer for this callback.
                let cb = unsafe { cb.as_ref() };
                timing.execution(cb.GPUStartTime(), cb.GPUEndTime());
            }
            crate::gfx::notify_completion();
        });
        // SAFETY: Metal copies the handler and holds it until completion.
        unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
        cb.commit();
        self.pages[open.page] = Some(open.lease);
    }

    fn retire(&mut self, wait: bool, mode: Mode) -> bool {
        let mut ready = true;
        for page in &mut self.pages {
            let Some(lease) = page.as_ref() else {
                continue;
            };
            if wait && !terminal(&lease.cb) {
                frame_time::count(Metric::UploadRingWaits, 1);
                lease.cb.waitUntilCompleted();
            }
            if !terminal(&lease.cb) {
                ready = false;
                continue;
            }
            let lease = page.take().expect("terminal page");
            if lease.cb.status() == MTLCommandBufferStatus::Error {
                tracing::warn!("staged texture upload failed. Restoring it with replaceRegion");
                frame_time::count(Metric::UploadRingFailures, 1);
                for copy in lease.copies {
                    if let Some(reference) = &copy.reference {
                        let expected = copy.read(reference);
                        copy.replace(&copy.texture, NonNull::from(expected.as_slice()).cast());
                    } else {
                        // SAFETY: the lease's range is still held in the shared ring.
                        let bytes = unsafe { self.buffer.contents().add(copy.offset) };
                        copy.replace(&copy.texture, bytes);
                    }
                }
            } else if mode == Mode::Check {
                for copy in lease.copies {
                    let _ = copy.check();
                }
            }
        }
        ready
    }
}

fn terminal(cb: &CommandBuffer) -> bool {
    matches!(
        cb.status(),
        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
    )
}

fn plan(
    texture: &Texture,
    uploads: &[TextureUpload<'_>],
    page: usize,
    mut end: usize,
) -> Option<Vec<Copy>> {
    let tex = &texture.tex;
    let (block, pixel_bytes) = texture.format.block();
    let mut copies = Vec::with_capacity(uploads.len());
    for upload in uploads {
        let mip = upload.mip;
        if mip >= tex.mipmapLevelCount() || upload.slice >= mtl_texture_slices(tex) {
            return None;
        }
        let [w, height, d] = [tex.width(), tex.height(), tex.depth()].map(|n| (n >> mip).max(1));
        let (y, h) = if let Some(rows) = &upload.rows {
            if tex.textureType() == MTLTextureType::Type3D
                || rows.is_empty()
                || rows.end > height
                || !rows.start.is_multiple_of(block)
                || (rows.end != height && !rows.end.is_multiple_of(block))
            {
                return None;
            }
            (rows.start, rows.len())
        } else {
            (0, height)
        };
        let row = upload.row_pitch;
        let image = upload.slice_pitch;
        if row > PAGE_BYTES
            || image > PAGE_BYTES
            || !row.is_multiple_of(pixel_bytes)
            || !image.is_multiple_of(pixel_bytes)
        {
            return None;
        }
        let len = transfer_need(texture.format, [w, h, d], row, image, upload.bytes.len()).ok()?;
        let offset = (page * PAGE_BYTES + end).next_multiple_of(pixel_bytes.max(4));
        end = offset.checked_add(len)?.checked_sub(page * PAGE_BYTES)?;
        if end > PAGE_BYTES {
            return None;
        }
        copies.push(Copy {
            texture: tex.clone(),
            reference: None,
            mip,
            slice: upload.slice,
            size: MTLSize {
                width: w,
                height: h,
                depth: d,
            },
            y,
            dirty: upload.rows.is_some(),
            offset,
            len,
            row,
            image,
        });
    }
    Some(copies)
}

fn reference_texture(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    tex: &MetalTexture,
) -> Option<Retained<MetalTexture>> {
    let desc = MTLTextureDescriptor::new();
    desc.setTextureType(tex.textureType());
    desc.setPixelFormat(tex.pixelFormat());
    // SAFETY: copy the live texture's validated dimensions, type and mip count.
    unsafe {
        desc.setWidth(tex.width());
        desc.setHeight(tex.height());
        desc.setDepth(tex.depth());
        desc.setArrayLength(tex.arrayLength());
        desc.setMipmapLevelCount(tex.mipmapLevelCount());
    }
    desc.setStorageMode(MTLStorageMode::Shared);
    queue.device().newTextureWithDescriptor(&desc)
}

impl Metal {
    pub(crate) fn upload_birth(&self, cpu_owned: bool) -> Option<u64> {
        (cpu_owned && mode() != Mode::Off).then(|| self.texture_use_generation.get())
    }

    pub(crate) fn note_texture_use(&self) {
        if mode() != Mode::Off {
            self.texture_use_generation
                .set(self.texture_use_generation.get().wrapping_add(1));
        }
    }

    pub fn texture_upload_ring_enabled(&self) -> bool {
        mode() != Mode::Off
    }

    pub fn texture_upload_readers(&self) -> Option<TextureReaders> {
        self.texture_upload_ring_enabled()
            .then(|| self.texture_readers.clone())
    }

    pub(crate) fn track_texture_readers(&self) -> Option<TextureReaders> {
        self.texture_upload_ring_enabled()
            .then(|| self.texture_readers.start())
    }

    /// New allocations have no earlier reader. Reused roots require completed graphics work.
    pub fn stage_texture_upload(&self, texture: &Texture, uploads: &[TextureUpload<'_>]) -> bool {
        self.stage_texture_upload_with_mode(texture, uploads, mode())
    }

    fn stage_texture_upload_with_mode(
        &self,
        texture: &Texture,
        uploads: &[TextureUpload<'_>],
        mode: Mode,
    ) -> bool {
        let Some(birth) = texture.upload_birth else {
            return false;
        };
        let Some(first) = uploads.first() else {
            return false;
        };
        let dirty = first.rows.is_some();
        if mode == Mode::Off
            || uploads.iter().any(|upload| upload.rows.is_some() != dirty)
            || matches!(
                texture.tex.textureType(),
                MTLTextureType::Type1D | MTLTextureType::Type1DArray
            )
        {
            return false;
        }
        if dirty {
            // Completion callbacks are the only writers that can reduce the reader fence.
            // TITLE prevents another graphics commit until the ring takes ownership.
            if !self.texture_readers.idle() {
                return false;
            }
        } else if birth != self.texture_use_generation.get() {
            return false;
        }
        objc2::rc::autoreleasepool(|_| {
            let mut state = self.texture_upload_ring.borrow_mut();
            if state.is_none() {
                *state = Ring::new(self);
            }
            state.as_mut().is_some_and(|ring| {
                // CPU fallback serializes a second update to the same root. This also keeps
                // the check-mode comparison tied to the bytes written by this batch.
                ring.retire(false, mode);
                !ring.has_texture(&texture.tex) && ring.stage(texture, uploads, mode)
            })
        })
    }

    pub fn commit_texture_uploads(&self) {
        if let Some(ring) = self.texture_upload_ring.borrow_mut().as_mut() {
            ring.commit();
            if mode() == Mode::Check {
                ring.retire(true, Mode::Check);
            }
        }
    }

    pub(crate) fn wait_texture_uploads(&self, texture: Option<&Texture>) {
        let mut ring = self.texture_upload_ring.borrow_mut();
        let Some(ring) = ring.as_mut() else {
            return;
        };
        if let Some(texture) = texture {
            let mut root = texture.tex.clone();
            while let Some(parent) = root.parentTexture() {
                root = parent;
            }
            if !ring.has_texture(&root) {
                return;
            }
        }
        ring.commit();
        ring.retire(true, mode());
    }

    pub(crate) fn poll_texture_uploads(&self) -> bool {
        let mut ring = self.texture_upload_ring.borrow_mut();
        let Some(ring) = ring.as_mut() else {
            return true;
        };
        ring.commit();
        let ready = ring.retire(false, mode());
        if !ready {
            frame_time::count(Metric::UploadRingDeferrals, 1);
        }
        ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::{Format, ResourceBackend, TexDim, TextureDesc};

    #[test]
    fn live_command_buffers_keep_every_page_leased() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let mut ring = Ring::new(&metal).expect("staging ring");
        let event = metal.dev.newSharedEvent().expect("test event");
        for page in &mut ring.pages {
            let cb = ring.queue.commandBuffer().expect("test command buffer");
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
            cb.commit();
            *page = Some(Lease {
                cb,
                copies: Vec::new(),
                end: 8,
            });
        }
        let blocked = !ring.open_page(Mode::On);
        let held = ring.pages.iter().all(Option::is_some);
        event.setSignaledValue(1);
        assert!(ring.retire(true, Mode::On));
        assert!(blocked && held);
        assert!(ring.open_page(Mode::On));
    }

    #[test]
    fn dirty_rows_wait_for_readers_on_both_queues_and_match_replace_region() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        for (format, rows) in [(Format::Rgba8Unorm, 3..6), (Format::Bc1, 4..9)] {
            let desc = TextureDesc {
                dim: TexDim::D2Array,
                depth_or_layers: 2,
                ..TextureDesc::d2(format, 13, 9)
            };
            let mut texture = metal.create_texture(&desc).expect("texture");
            let reference = metal.create_texture(&desc).expect("reference");
            texture.upload_birth = Some(0);
            // This is a reused texture. The fresh-allocation shortcut cannot admit it.
            metal.texture_use_generation.set(1);
            let block = format.block().0;
            let row = format.row_bytes(desc.width);
            let image = row * desc.height.div_ceil(block);
            let original = vec![37; image];
            for target in [&texture, &reference] {
                for slice in 0..2 {
                    metal.upload_texture(target, 0, slice, &original, row, image);
                }
            }
            let len = row * rows.len().div_ceil(block);
            let bytes: Vec<_> = (0..len).map(|i| (i % 251) as u8).collect();
            let upload = [TextureUpload {
                mip: 0,
                slice: 1,
                rows: Some(rows.clone()),
                bytes: &bytes,
                row_pitch: row,
                slice_pitch: len,
            }];

            let blocked_reader = || {
                let queue = metal.dev.newCommandQueue().expect("reader queue");
                let event = metal.dev.newSharedEvent().expect("reader event");
                let cb = queue.commandBuffer().expect("reader command buffer");
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
                let readers = metal.texture_readers.start();
                let completed =
                    block2::RcBlock::new(move |_: NonNull<CommandBuffer>| readers.completed());
                // SAFETY: Metal retains the handler and calls it on terminal completion.
                unsafe { cb.addCompletedHandler(&*completed as *const _ as *mut _) };
                cb.commit();
                (cb, event)
            };
            let (first, first_event) = blocked_reader();
            let (second, second_event) = blocked_reader();
            metal.texture_readers.wait_briefly();
            let blocked_twice =
                !metal.stage_texture_upload_with_mode(&texture, &upload, Mode::Check);
            first_event.setSignaledValue(1);
            first.waitUntilCompleted();
            let blocked_once =
                !metal.stage_texture_upload_with_mode(&texture, &upload, Mode::Check);
            second_event.setSignaledValue(1);
            second.waitUntilCompleted();
            assert!(blocked_twice && blocked_once);
            assert!(metal.stage_texture_upload_with_mode(&texture, &upload, Mode::Check));
            metal.upload_texture_rows(&reference, (0, 1), rows, &bytes, row);
            {
                let mut state = metal.texture_upload_ring.borrow_mut();
                let ring = state.as_mut().expect("staging ring");
                let page = ring.open.as_ref().expect("open page").page;
                ring.commit();
                let lease = ring.pages[page].as_ref().expect("committed page");
                lease.cb.waitUntilCompleted();
                assert_eq!(
                    lease.cb.status(),
                    MTLCommandBufferStatus::Completed,
                    "{:?}",
                    lease.cb.error()
                );
                assert_eq!(lease.copies.len(), 1);
                assert_eq!(lease.copies[0].check(), Some(true));
                assert!(ring.retire(false, Mode::On));
            }
            for slice in 0..2 {
                let mut actual = vec![0; image];
                let mut expected = vec![0; image];
                metal.read_texture(&texture, 0, slice, &mut actual, row, image);
                metal.read_texture(&reference, 0, slice, &mut expected, row, image);
                assert_eq!(actual, expected, "{format:?} slice {slice}");
            }
        }
    }

    #[test]
    fn blit_bytes_match_replace_region_for_mips_slices_and_compressed_blocks() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let mut ring = Ring::new(&metal).expect("staging ring");
        for (format, dim) in [
            (Format::Rgba8Unorm, TexDim::D2Array),
            (Format::Bc1, TexDim::D2Array),
            (Format::Rgba8Unorm, TexDim::D3),
        ] {
            let desc = TextureDesc {
                dim,
                depth_or_layers: 2,
                mips: 2,
                ..TextureDesc::d2(format, 13, 9)
            };
            let texture = metal.create_texture(&desc).expect("texture");
            let mut uploads = Vec::new();
            let mut data = Vec::new();
            for mip in 0..2 {
                let row = format.row_bytes(desc.width >> mip);
                let rows = (desc.height >> mip).div_ceil(format.block().0);
                let image = row * rows;
                let (slices, depth) = if dim == TexDim::D3 {
                    (1, 2 >> mip)
                } else {
                    (2, 1)
                };
                for slice in 0..slices {
                    let bytes: Vec<u8> = (0..image * depth)
                        .map(|i| (i + 17 * mip + 123 * slice) as u8)
                        .collect();
                    data.push((mip, slice, row, image, bytes));
                }
            }
            for (mip, slice, row, image, bytes) in &data {
                uploads.push(TextureUpload {
                    mip: *mip,
                    slice: *slice,
                    rows: None,
                    bytes,
                    row_pitch: *row,
                    slice_pitch: *image,
                });
            }
            assert!(ring.stage(&texture, &uploads, Mode::Check));
            let page = ring.open.as_ref().expect("open page").page;
            ring.commit();
            let lease = ring.pages[page].as_ref().expect("committed page");
            lease.cb.waitUntilCompleted();
            assert_eq!(
                lease.cb.status(),
                MTLCommandBufferStatus::Completed,
                "{:?}",
                lease.cb.error()
            );
            assert_eq!(lease.copies.len(), uploads.len());
            for (copy, upload) in lease.copies.iter().zip(&uploads) {
                assert_eq!(copy.check(), Some(true));
                let mut actual = vec![0; upload.bytes.len()];
                metal.read_texture(
                    &texture,
                    upload.mip,
                    upload.slice,
                    &mut actual,
                    upload.row_pitch,
                    upload.slice_pitch,
                );
                assert_eq!(actual, upload.bytes);
            }
            assert!(ring.retire(false, Mode::On));
        }
    }
}

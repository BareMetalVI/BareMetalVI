//! A paged staging ring for first uploads to freshly allocated sampled textures (#745).
//! Each page belongs to one command buffer until Metal reports completion or error.

use crate::frame_time::{self, Metric};
use crate::gfx::{Encoding, Texture, mtl_texture_slices, transfer_need};
use crate::metal::Metal;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use std::ptr::NonNull;

const PAGES: usize = 4;
const PAGE_BYTES: usize = 16 * 1024 * 1024;

type Buffer = ProtocolObject<dyn MTLBuffer>;
type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Blit = ProtocolObject<dyn MTLBlitCommandEncoder>;
type MetalTexture = ProtocolObject<dyn MTLTexture>;

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        baremetal_core::switches::TEXTURE_UPLOAD_RING
            .var()
            .as_deref()
            == Ok("1")
    })
}

/// The same subresource and host pitches the synchronous upload accepts.
pub struct TextureUpload<'a> {
    pub mip: usize,
    pub slice: usize,
    pub bytes: &'a [u8],
    pub row_pitch: usize,
    pub slice_pitch: usize,
}

struct Copy {
    texture: Retained<MetalTexture>,
    mip: usize,
    slice: usize,
    size: MTLSize,
    offset: usize,
    len: usize,
    row: usize,
    image: usize,
}

impl Copy {
    fn region(&self) -> MTLRegion {
        MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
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

    fn stage(&mut self, texture: &Texture, uploads: &[TextureUpload<'_>]) -> bool {
        if self.open.is_none() && !self.open_page() {
            return false;
        }
        let open = self.open.as_mut().expect("open page");
        let Some(copies) = plan(texture, uploads, open.page, open.lease.end) else {
            // Try a fresh page only when the whole texture fits there.
            if open.lease.end == 0 || plan(texture, uploads, 0, 0).is_none() {
                return false;
            }
            self.commit();
            return self.stage(texture, uploads);
        };
        for (copy, upload) in copies.into_iter().zip(uploads) {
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

    fn open_page(&mut self) -> bool {
        self.retire(false);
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

    fn retire(&mut self, wait: bool) -> bool {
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
                    // SAFETY: the lease's range is still held in the shared ring.
                    let bytes = unsafe { self.buffer.contents().add(copy.offset) };
                    copy.replace(&copy.texture, bytes);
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
    let (_, pixel_bytes) = texture.format.block();
    let mut copies = Vec::with_capacity(uploads.len());
    for upload in uploads {
        let mip = upload.mip;
        if mip >= tex.mipmapLevelCount() || upload.slice >= mtl_texture_slices(tex) {
            return None;
        }
        let [w, h, d] = [tex.width(), tex.height(), tex.depth()].map(|n| (n >> mip).max(1));
        let row = upload.row_pitch;
        let image = upload.slice_pitch;
        let len = transfer_need(texture.format, [w, h, d], row, image, upload.bytes.len()).ok()?;
        if !row.is_multiple_of(pixel_bytes) || !image.is_multiple_of(pixel_bytes) {
            return None;
        }
        let offset = (page * PAGE_BYTES + end).next_multiple_of(pixel_bytes.max(4));
        end = offset.checked_add(len)?.checked_sub(page * PAGE_BYTES)?;
        if end > PAGE_BYTES {
            return None;
        }
        copies.push(Copy {
            texture: tex.clone(),
            mip,
            slice: upload.slice,
            size: MTLSize {
                width: w,
                height: h,
                depth: d,
            },
            offset,
            len,
            row,
            image,
        });
    }
    Some(copies)
}

impl Metal {
    pub(crate) fn upload_birth(&self, cpu_owned: bool) -> Option<u64> {
        (cpu_owned && enabled()).then(|| self.texture_use_generation.get())
    }

    pub(crate) fn note_texture_use(&self) {
        if enabled() {
            self.texture_use_generation
                .set(self.texture_use_generation.get().wrapping_add(1));
        }
    }

    /// A prior commit on any queue might have sampled an existing allocation through a
    /// heap. Stage only root allocations made since the last possible GPU consumer.
    pub fn stage_texture_upload(&self, texture: &Texture, uploads: &[TextureUpload<'_>]) -> bool {
        if texture.upload_birth != self.upload_birth(true)
            || texture.upload_birth.is_none()
            || uploads.is_empty()
            || matches!(
                texture.tex.textureType(),
                MTLTextureType::Type1D | MTLTextureType::Type1DArray
            )
        {
            return false;
        }
        objc2::rc::autoreleasepool(|_| {
            let mut state = self.texture_upload_ring.borrow_mut();
            if state.is_none() {
                *state = Ring::new(self);
            }
            state
                .as_mut()
                .is_some_and(|ring| ring.stage(texture, uploads))
        })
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
            let copies = ring
                .pages
                .iter()
                .flatten()
                .chain(ring.open.iter().map(|open| &open.lease));
            if !copies
                .flat_map(|page| &page.copies)
                .any(|copy| Retained::as_ptr(&copy.texture) == Retained::as_ptr(&root))
            {
                return;
            }
        }
        ring.commit();
        ring.retire(true);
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
        let blocked = !ring.open_page();
        let held = ring.pages.iter().all(Option::is_some);
        event.setSignaledValue(1);
        assert!(ring.retire(true));
        assert!(blocked && held);
        assert!(ring.open_page());
    }

    #[test]
    fn blits_upload_mips_slices_and_compressed_blocks() {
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
                    bytes,
                    row_pitch: *row,
                    slice_pitch: *image,
                });
            }
            assert!(ring.stage(&texture, &uploads));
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
            for upload in &uploads {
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
            assert!(ring.retire(false));
        }
    }
}

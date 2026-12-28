//! The pictures of `BAREMETAL_PRESENT_INTERPOLATION=on` on their way to the screen (#153).
//!
//! The title's queue draws both pictures of a real frame, the generated one and the real one, into
//! textures of our own ([`Pair`]). The GPU may finish them a whole frame after the title's present
//! call, so they are timed from there: the completion handler hands the pair to the drawable
//! worker, which puts the generated picture on screen at once and the real one half a measured
//! frame later ([`crate::present_pair::Spacing`]). Timed from the present call, the real picture
//! was due before the generated one existed, and the two came up back to back.
//!
//! A drawable is taken only when its picture is due: a layer has at most three, and the compositor
//! of a window holds up to two of them. The copies run on a queue of their own; on the title's
//! they would wait for the frames behind the pair.

use crate::frame_time::{Metric, count};
use crate::present_interp::{SHOWN, dump, present_lag, when_done};
use crate::present_pair::Evenness;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use objc2_quartz_core::{CACurrentMediaTime, CAMetalDrawable};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// Pairs of textures made at most: one the GPU draws, one that waits for its time, and one for the
/// next frame. With all in use the title's present waits.
pub(crate) const SPARES: usize = 3;

/// What the presents ask of the drawable worker.
pub(crate) enum Request {
    /// A drawable of this colour mode (HDR or not), handed back through the results channel.
    Acquire(bool),
    /// The GPU finished drawing this pair at this time (`GPUEndTime`): show it.
    Show(Arc<Pair>, f64),
}

/// The instant of a `GPUEndTime`, which is past.
pub(crate) fn instant(end: f64) -> Instant {
    let ago = Duration::from_secs_f64((CACurrentMediaTime() - end).max(0.0));
    let now = Instant::now();
    now.checked_sub(ago).unwrap_or(now)
}

/// What the worker put on screen for a surface, for the log line of [`crate::present_interp`].
#[derive(Default)]
pub(crate) struct OnScreen {
    /// Generated pictures shown.
    pub(crate) shown: AtomicU64,
    /// Generated pictures left out ([`crate::present_pair::Spacing`]).
    pub(crate) left_out: AtomicU64,
    /// By when the GPU had drawn the pictures on their drawables.
    drawn: Mutex<Evenness>,
    /// By when the screen showed them: a layer with no window on a lit screen has no such times.
    seen: Mutex<Evenness>,
}

impl OnScreen {
    /// The means since the last call, for the log line; empty without a shown pair.
    pub(crate) fn take(&self) -> String {
        let [drawn, seen] =
            [&self.drawn, &self.seen].map(|e| e.lock().unwrap_or_else(|e| e.into_inner()).take());
        let mut line = String::new();
        if let Some(m) = drawn {
            line += &format!(
                " lag_ms={:.1} gap_ms={:.1} late={}",
                m.lag_ms, m.gap_ms, m.late
            );
        }
        if let Some(m) = seen {
            line += &format!(
                " screen_lag_ms={:.1} screen_gap_ms={:.1} screen_late={} unseen={}",
                m.lag_ms, m.gap_ms, m.late, m.unseen
            );
        }
        line
    }
}

/// The textures of a pair from [`Spares`], which go back there when dropped.
pub(crate) struct Spare {
    /// For the generated pictures and, the last, for the real one.
    pub(crate) pictures: Vec<Tex>,
    back: Sender<Vec<Tex>>,
}

impl Drop for Spare {
    fn drop(&mut self) {
        let _ = self.back.send(std::mem::take(&mut self.pictures));
    }
}

/// The pictures of one real frame and how the worker shows them.
pub(crate) struct Pair {
    pub(crate) spare: Spare,
    /// The number of the real frame, from 1.
    pub(crate) frame: u64,
    /// How many generated pictures there are.
    pub(crate) made: usize,
    /// The colour mode of the drawables (HDR or not).
    pub(crate) hdr: bool,
    /// The present copy pipeline for the drawables' format, without blending.
    pub(crate) pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub(crate) queue: CommandQueue,
    /// When the title first asked for the present (`CACurrentMediaTime` seconds).
    pub(crate) called: f64,
    pub(crate) screen: Arc<OnScreen>,
}

// SAFETY: command queues, pipeline states and textures may be used from any thread; nothing else in
// a pair is bound to one.
unsafe impl Send for Pair {}
// SAFETY: as above; a shared pair is only read.
unsafe impl Sync for Pair {}

/// `BAREMETAL_DUMP_SHOWN`: the folder where the pictures are saved as they come on screen,
/// `<frame>.created.ppm` (the second and third `created2` and `created3`) and `<frame>.real.ppm`, while it holds a file called `on`. In `scene` the
/// title's depth and motion of the frame lie beside them, `<frame>.depth.bin` and `.motion.bin`.
pub(crate) fn dump_shown() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        baremetal_core::switches::DUMP_SHOWN
            .var()
            .ok()
            .map(PathBuf::from)
    });
    dir.as_deref().filter(|dir| dir.join("on").exists())
}

impl Pair {
    /// Puts one of the pictures on `drawable` (any size: the copy samples it) and presents it at
    /// once: the generated one of this place among them, which is to stand for so long, or the real one
    /// (`None`). Without a drawable it is not shown.
    pub(crate) fn show(
        self: &Arc<Self>,
        drawable: Option<&ProtocolObject<dyn CAMetalDrawable>>,
        made: Option<(usize, Duration)>,
    ) {
        let drawn = objc2::rc::autoreleasepool(|_| {
            drawable.and_then(|drawable| self.draw(drawable, made))
        });
        if drawn.is_none() {
            tracing::warn!("present interpolation: a picture was not shown");
        } else if made.is_some() {
            count(Metric::InterpShown, 1);
            SHOWN.fetch_add(1, Relaxed);
            self.screen.shown.fetch_add(1, Relaxed);
        }
    }

    fn draw(
        self: &Arc<Self>,
        drawable: &ProtocolObject<dyn CAMetalDrawable>,
        made: Option<(usize, Duration)>,
    ) -> Option<()> {
        let cb = self.queue.commandBuffer()?;
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&drawable.texture()));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        let e = cb.renderCommandEncoderWithDescriptor(&pass)?;
        e.setRenderPipelineState(&self.pipeline);
        let picture = match made {
            Some((n, _)) => self.spare.pictures.get(n)?,
            None => self.spare.pictures.last()?,
        };
        // SAFETY: slot 0 of the fragment stage takes the source texture.
        unsafe { e.setFragmentTexture_atIndex(Some(picture), 0) };
        // SAFETY: three vertices, no buffers.
        unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        e.endEncoding();
        let generated = made.map(|(_, stands)| (self.called, stands.as_secs_f64()));
        let shown = move |e: &Mutex<Evenness>, at| {
            e.lock()
                .unwrap_or_else(|e| e.into_inner())
                .shown(at, generated);
        };
        let (screen, called) = (self.screen.clone(), self.called);
        let presented = block2::RcBlock::new(move |d: NonNull<ProtocolObject<dyn MTLDrawable>>| {
            // SAFETY: Metal gives the callback the drawable it just presented.
            let at = unsafe { d.as_ref() }.presentedTime();
            shown(&screen.seen, at);
            crate::present_sync::seen(at, generated.is_none().then_some(called));
            if at > 0.0 {
                crate::present::reached_window();
            }
        });
        let presentable = ProtocolObject::<dyn MTLDrawable>::from_ref(drawable);
        // SAFETY: Metal copies the block before returning.
        unsafe { presentable.addPresentedHandler(&*presented as *const _ as *mut _) };
        cb.presentDrawable(presentable);
        let saved = dump_shown();
        let pair = Cell::new(Some(self.clone()));
        when_done(&cb, move |_, end| {
            // Taken out: the textures are free now, not when Metal drops the block.
            if let Some(pair) = pair.take() {
                if saved.is_some() {
                    // The line may come late, behind the writing of other pictures; `at` does not.
                    tracing::info!(
                        frame = pair.frame,
                        created = generated.is_some(),
                        at = end,
                        "picture shown"
                    );
                }
                shown(&pair.screen.drawn, end);
                if generated.is_none() {
                    present_lag(pair.called, end);
                }
            }
        });
        if let Some(dir) = saved {
            let name = match made {
                Some((0, _)) => "created",
                Some((1, _)) => "created2",
                Some(_) => "created3",
                None => "real",
            };
            dump(
                &cb,
                &[(name, &**picture)],
                &dir.join(self.frame.to_string()),
            );
        }
        cb.commit();
        Some(())
    }
}

/// The textures the pairs are drawn into, the channel they come back through, and the queue of the
/// copies.
pub(crate) struct Spares {
    back: Sender<Vec<Tex>>,
    returned: Receiver<Vec<Tex>>,
    free: Vec<Vec<Tex>>,
    /// Made and not dropped (free, or out in a pair).
    made: usize,
    queue: Option<CommandQueue>,
}

impl Default for Spares {
    fn default() -> Self {
        let (back, returned) = channel();
        Self {
            back,
            returned,
            free: Vec::new(),
            made: 0,
            queue: None,
        }
    }
}

impl Spares {
    /// `many` textures of this size and format (render targets, readable), or `None` when [`SPARES`]
    /// pairs are out. Returned ones of another size or format are dropped.
    pub(crate) fn take(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        [w, h]: [usize; 2],
        format: MTLPixelFormat,
        many: usize,
    ) -> Option<Spare> {
        self.free.extend(self.returned.try_iter());
        let before = self.free.len();
        self.free
            .retain(|p| p.len() == many && p.iter().all(|t| {
                t.width() == w && t.height() == h && t.pixelFormat() == format
            }));
        self.made -= before - self.free.len();
        let pictures = match self.free.pop() {
            Some(pictures) => pictures,
            None if self.made >= SPARES => return None,
            None => {
                // SAFETY: the drawables' size and format; Metal validates them at creation.
                let td = unsafe {
                    MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                        format, w, h, false,
                    )
                };
                // Shared: `read_last` (the frame dump) reads the real picture back from it. Private ones are drawn
                // and read no faster (`what_the_last_draws_cost`).
                td.setStorageMode(MTLStorageMode::Shared);
                td.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                let pictures = (0..many).map(|_| dev.newTextureWithDescriptor(&td)).collect::<Option<_>>()?;
                self.made += 1;
                pictures
            }
        };
        Some(Spare {
            pictures,
            back: self.back.clone(),
        })
    }

    /// The queue the pictures are copied to the drawables on.
    pub(crate) fn queue(&mut self, dev: &ProtocolObject<dyn MTLDevice>) -> Option<CommandQueue> {
        if self.queue.is_none() {
            self.queue = dev.newCommandQueue();
        }
        self.queue.clone()
    }
}

#[cfg(test)]
#[path = "present_defer_tests.rs"]
mod tests;

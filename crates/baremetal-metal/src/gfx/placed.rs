//! Only extend Metal ownership. The wrapper, its liveness token and all heap edits
//! stay on the submitting thread, at the same points as an ordinary drop.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// An A/B phase holds the switch off.
static HELD: AtomicBool = AtomicBool::new(false);

pub fn hold_placed_let_go(held: bool) {
    HELD.store(held, Relaxed);
}

// Metadata only. A completed mark says nothing about independent Metal views or
// whether the next upload will overwrite every mip. Never retain a texture here.
#[derive(Default)]
pub(crate) struct Matches {
    entries: std::collections::VecDeque<(TextureDesc, u64, u64)>,
    bytes: u64,
}

const LIMIT: u64 = 64 << 20;

impl Matches {
    fn retire(&mut self, desc: TextureDesc, mark: u64, bytes: u64) -> u64 {
        if bytes == 0 || bytes > LIMIT {
            return 1;
        }
        let mut evicted = 0;
        while self.bytes + bytes > LIMIT {
            self.bytes -= self.entries.pop_front().unwrap().2;
            evicted += 1;
        }
        self.entries.push_back((desc, mark, bytes));
        self.bytes += bytes;
        evicted
    }

    fn request(&mut self, desc: &TextureDesc, done: impl FnOnce(u64) -> bool) -> Metric {
        let Some(i) = self.entries.iter().position(|entry| &entry.0 == desc) else {
            return Metric::StreamTextureMiss;
        };
        // Marks grow in retirement order. If the first match is busy, so are all later ones.
        if !done(self.entries[i].1) {
            return Metric::StreamTextureBusy;
        }
        self.bytes -= self.entries.remove(i).unwrap().2;
        Metric::StreamTextureHit
    }
}

impl Metal {
    pub fn trace_placed_match(&self, desc: &TextureDesc) {
        if frame_time::streaming() && frame_time::enabled() {
            frame_time::count(self.placed_matches.borrow_mut().request(desc, work_done), 1);
        }
    }

    fn trace_retirement(&self, t: &Rc<Texture>) {
        if Rc::strong_count(t) != 1 {
            frame_time::count(Metric::StreamTextureShared, 1);
            return;
        }
        // Invert create_texture for device roots. Storage is shared, samples one,
        // swizzle and compression default. Format and UAV imply the atomic usage.
        let m = &t.meta;
        if m.is_buffer
            || m.has_parent
            || m.sample_count != 1
            || t.tex.storageMode() != MTLStorageMode::Shared
        {
            return;
        }
        let dim = match m.ty {
            MTLTextureType::Type2D => TexDim::D2,
            MTLTextureType::Type2DArray => TexDim::D2Array,
            MTLTextureType::Type3D => TexDim::D3,
            _ => return,
        };
        let desc = TextureDesc {
            dim,
            format: t.format,
            width: m.width,
            height: m.height,
            depth_or_layers: if dim == TexDim::D3 {
                t.tex.depth()
            } else {
                m.slices
            },
            mips: m.mip_levels,
            render_target: t.tex.usage().contains(MTLTextureUsage::RenderTarget),
            unordered_access: t.can_write,
        };
        let n = self
            .placed_matches
            .borrow_mut()
            .retire(desc, work_mark(), self.texture_bytes(t));
        frame_time::count(Metric::StreamTextureEvicted, n);
    }

    pub fn retire_placed_texture(&self, texture: Rc<Texture>) {
        if frame_time::streaming() && frame_time::enabled() {
            self.trace_retirement(&texture);
        }
        static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let mode = MODE.get_or_init(|| baremetal_core::switches::PLACED_LET_GO.value());
        let verify = mode == "verify";
        let defer = mode == "1"
            && !HELD.load(Relaxed)
            && self.residency_sets
            && rec::encode_let_go::on()
            && rec::mode() == rec::Mode::Thread;
        self.retire_placed_inner(texture, defer, verify);
    }

    fn retire_placed_inner(&self, texture: Rc<Texture>, defer: bool, verify: bool) {
        let _time = frame_time::placed_timer(Metric::PlacedDrop);
        if !(defer || verify) || texture.meta.is_buffer || texture.meta.has_parent {
            return drop(texture);
        }
        // A list or another owner still has it. Do not empty a live view cache.
        let Ok(mut t) = Rc::try_unwrap(texture) else {
            return;
        };
        // Inventory the ordinary drop before moving anything. Compare multisets:
        // two cache entries can each own a reference to the same Metal object.
        let expected = verify.then(|| {
            use crate::dense::ViewKey;
            let views = t.views.borrow();
            let mut ids = vec![t.tex.view_key()];
            ids.extend(t.present_view.get().map(ViewKey::view_key));
            ids.extend(views.0.values().map(|v| v.tex.view_key()));
            ids.extend(views.1.values().map(|v| v.tex.view_key()));
            ids
        });
        let (hot, cold) = t.views.get_mut();
        let mut objects = Vec::with_capacity(
            1 + hot.len() + cold.len() + usize::from(t.present_view.get().is_some()),
        );
        objects.push(t.tex.clone());
        objects.extend(t.present_view.take());
        objects.extend(hot.drain().chain(cold.drain()).map(|(_, view)| view.tex));
        drop(t);
        if let Some(mut expected) = expected {
            let mut actual: Vec<_> = objects
                .iter()
                .map(crate::dense::ViewKey::view_key)
                .collect();
            actual.sort_unstable();
            expected.sort_unstable();
            frame_time::count(Metric::PlacedChecked, expected.len() as u64);
            frame_time::count(Metric::PlacedWrong, u64::from(actual != expected));
        } else {
            let n = objects.len();
            self.keep_objects(Vec::new(), objects, n);
            frame_time::count(Metric::PlacedKept, n as u64);
        }
    }
}

impl Heap {
    pub(super) fn commit_set_mode(&self, metal: &Metal, eager: bool) -> bool {
        let _time = frame_time::placed_timer(Metric::PlacedSet);
        self.reconcile_set(metal, eager)
    }
}

impl Texture {
    pub(super) fn new_view(
        &self,
        format: MTLPixelFormat,
        ty: MTLTextureType,
        levels: NSRange,
        layers: NSRange,
        swizzle: [u8; 4],
    ) -> Option<TextureObject> {
        let _time = frame_time::placed_timer(Metric::PlacedView);
        let channel = |c: u8| match c {
            0..=3 => MTLTextureSwizzle(MTLTextureSwizzle::Red.0 + c),
            4 => MTLTextureSwizzle::Zero,
            _ => MTLTextureSwizzle::One,
        };
        // SAFETY: create_texture_view validated the ranges and type against this texture.
        unsafe {
            if swizzle == ViewDesc::IDENTITY {
                self.tex
                    .newTextureViewWithPixelFormat_textureType_levels_slices(
                        format, ty, levels, layers,
                    )
            } else {
                let [red, green, blue, alpha] = swizzle.map(channel);
                self.tex
                    .newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                        format,
                        ty,
                        levels,
                        layers,
                        MTLTextureSwizzleChannels {
                            red,
                            green,
                            blue,
                            alpha,
                        },
                    )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_wait_for_completion_and_are_consumed_once() {
        let mut pool = Matches::default();
        let d = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        pool.retire(d, 7, 512);
        for other in [
            TextureDesc { mips: 2, ..d },
            TextureDesc {
                unordered_access: true,
                ..d
            },
            TextureDesc {
                render_target: true,
                ..d
            },
            TextureDesc {
                dim: TexDim::D2Array,
                ..d
            },
        ] {
            assert!(matches!(
                pool.request(&other, |_| true),
                Metric::StreamTextureMiss
            ));
        }
        assert!(matches!(
            pool.request(&d, |mark| mark < 7),
            Metric::StreamTextureBusy
        ));
        assert!(matches!(
            pool.request(&d, |mark| mark == 7),
            Metric::StreamTextureHit
        ));
        assert!(matches!(
            pool.request(&d, |_| true),
            Metric::StreamTextureMiss
        ));
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn matches_charge_pending_allocations_and_evict_oldest_first() {
        let mut pool = Matches::default();
        let d = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        assert_eq!(pool.retire(d, 1, LIMIT / 2), 0);
        assert_eq!(pool.retire(d, 2, LIMIT / 2), 0);
        assert_eq!(pool.retire(d, 3, 1), 1);
        assert_eq!(pool.retire(d, 4, LIMIT + 1), 1);
        assert!(matches!(
            pool.request(&d, |mark| mark == 2),
            Metric::StreamTextureHit
        ));
        assert_eq!(pool.bytes, 1);
    }

    #[test]
    fn placed_descriptor_survives_retirement_without_keeping_the_root() {
        let m = Metal::new().unwrap();
        let desc = TextureDesc {
            dim: TexDim::D2Array,
            depth_or_layers: 3,
            mips: 2,
            unordered_access: true,
            render_target: true,
            ..TextureDesc::d2(Format::Rgba8Unorm, 8, 8)
        };
        let t = Rc::new(m.create_texture(&desc).unwrap());
        let other = t.clone();
        m.trace_retirement(&t);
        assert!(m.placed_matches.borrow().entries.is_empty());
        drop(other);
        m.trace_retirement(&t);
        assert_eq!(Rc::strong_count(&t), 1);
        assert!(matches!(
            m.placed_matches.borrow_mut().request(&desc, |_| true),
            Metric::StreamTextureHit
        ));
    }

    #[test]
    fn only_the_last_owner_can_retire_a_placed_texture() {
        let m = Metal::new().unwrap();
        let texture = Rc::new(
            m.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
                .unwrap(),
        );
        let alive = texture.alive.clone();
        m.retire_placed_inner(texture.clone(), true, false);
        assert!(alive.is_alive());
        assert!(m.kept_until_done.borrow().is_empty());
        m.retire_placed_inner(texture, false, true);
        assert!(!alive.is_alive());
        assert!(m.kept_until_done.borrow().is_empty());
    }

    #[test]
    fn root_dies_now_but_metal_and_cached_view_wait_for_the_flight() {
        let _order = FLIGHTS_IN_TESTS.write().unwrap_or_else(|e| e.into_inner());
        let m = Metal::new().unwrap();
        let texture = Rc::new(
            m.create_texture(&TextureDesc {
                mips: 2,
                ..TextureDesc::d2(Format::Rgba8Unorm, 8, 8)
            })
            .unwrap(),
        );
        let view = m
            .create_texture_view(
                &texture,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    dim: None,
                    mips: (1, 1),
                    slices: (0, 1),
                    swizzle: ViewDesc::IDENTITY,
                },
            )
            .unwrap();
        let alive = texture.alive.clone();
        let weak = objc2::rc::Weak::from_retained(&view.tex);
        drop(view);
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let owed = std::sync::Arc::new(Owed::of(Vec::new(), &[], 0));
        flights().push_back(Flight {
            serial,
            queue: 0,
            since: std::time::Instant::now(),
            owed,
        });
        m.retire_placed_inner(texture, true, false);
        m.let_go_of_done();
        let held = weak.load().is_some();
        let count = m
            .kept_until_done
            .borrow()
            .back()
            .map(|entry| (entry.views.len(), entry.placed));
        landed(serial, 0, false);
        assert!(!alive.is_alive());
        assert!(held);
        assert_eq!(count, Some((2, 2)));
        m.let_go_of_done();
        assert!(weak.load().is_none());
    }
}

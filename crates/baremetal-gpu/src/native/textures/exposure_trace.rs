//! `BAREMETAL_TRACE_EXPOSURE=1`: names the frame in which the title's automatic exposure jumps.
//!
//! The title keeps it in small images of 32-bit floats: the measured light (1x1), its range (5x1)
//! and two 1x1 targets that take turns. One draw a frame reads the exposure of the frame before
//! from the one and writes the next into the other, a small share of the way to its target:
//! `(2^ev, ev, target, _)`. This reads the images at every submission, with no work for the GPU.
//!
//! An `exposure jump` line names an exposure more than a factor of 1.4 from the one before, or a
//! target more than a factor of 2 from the one before. `share` is the part of the way it went: a
//! step's is above 0 and below 0.1, 1 is a reset, and any other says that the draw did not read
//! the exposure before. The `exposure step` lines around it hold what changed, with how often the
//! host filled the image from title memory (`uploads`) and the host texture's address.
//!
//! shortcut: the GPU may be writing meanwhile, so a line can name the frame after; order fences
//! around the read when the frame alone does not settle a question.

use super::super::host::DescriptorBackend;
use super::*;
use std::collections::VecDeque;
use std::sync::Mutex;

/// `log2(1.4)`.
const JUMP: f32 = 0.485_426_8;
/// Changes logged before a jump and after it.
const BEFORE: usize = 12;
const AFTER: u32 = 60;

struct Image {
    key: usize,
    name: &'static str,
    texels: Vec<f32>,
    /// `uploads` and the host texture's address when the texels were read.
    host: (u64, usize),
}

struct Watch {
    images: Vec<Image>,
    /// The newest exposure: `ev` and its target.
    last: Option<[f32; 2]>,
    lines: VecDeque<String>,
    after: u32,
    steps: u64,
    jumps: u64,
}

static WATCH: Mutex<Watch> = Mutex::new(Watch {
    images: Vec::new(),
    last: None,
    lines: VecDeque::new(),
    after: 0,
    steps: 0,
    jumps: 0,
});

fn on() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TRACE_EXPOSURE)
}

/// The title made texture `key`.
pub(super) fn made(key: usize, info: &TextureInfo) {
    let name = match (info.format, info.width, info.height) {
        (2, 1, 1) if info.render_target() => "exposure",
        (2, 1, 1) => "light",
        (2, 5, 1) => "range",
        _ => return,
    };
    if on() {
        let mut watch = WATCH.lock().unwrap_or_else(|e| e.into_inner());
        watch.images.retain(|i| i.key != key);
        watch.images.push(Image {
            key,
            name,
            texels: Vec::new(),
            host: (0, 0),
        });
    }
}

/// `ev` and the target of an image that holds an exposure.
fn exposure(texels: &[f32]) -> Option<[f32; 2]> {
    let &[x, ev, target, _] = texels else {
        return None;
    };
    ((x - ev.exp2()).abs() <= x * 1e-3).then_some([ev, target])
}

/// The share of the way to its target that the exposure went, if it or its target jumped.
fn jumped([was, aim_was]: [f32; 2], [is, aim]: [f32; 2]) -> Option<f32> {
    ((is - was).abs() > JUMP || (aim - aim_was).abs() > 1.0).then(|| (is - was) / (aim - was))
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Logs what the exposure did since the last call (see the head of this file).
    pub(super) fn log_exposure(&self) {
        if !on() {
            return;
        }
        let present = crate::native::glue::presents();
        let mut watch = WATCH.lock().unwrap_or_else(|e| e.into_inner());
        let watch = &mut *watch;
        let mut changes = Vec::new();
        let mut jump = None;
        for image in &mut watch.images {
            let Some(t) = self.textures.get(&self.owner_of(image.key)) else {
                continue;
            };
            let row = t.info.width as usize * 16;
            let mut raw = vec![0u8; row];
            self.host
                .backend
                .read_texture(&t.texture, 0, 0, &mut raw, row, row);
            let texels: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let host = (t.uploads, Rc::as_ptr(&t.texture) as usize);
            if image
                .texels
                .iter()
                .map(|v| v.to_bits())
                .eq(texels.iter().map(|v| v.to_bits()))
                && image.host == host
            {
                continue;
            }
            changes.push(format!(
                "{} {:#x} {texels:?} uploads={} host={:#x}",
                image.name, image.key, host.0, host.1
            ));
            if image.name == "exposure"
                && let Some(is) = exposure(&texels)
            {
                watch.steps += 1;
                if watch.steps.is_power_of_two() {
                    tracing::info!(
                        present,
                        steps = watch.steps,
                        jumps = watch.jumps,
                        "exposure watched"
                    );
                }
                if let Some(was) = watch.last.replace(is)
                    && let Some(share) = jumped(was, is)
                {
                    jump = Some((was, is, share));
                }
            }
            (image.texels, image.host) = (texels, host);
        }
        if !changes.is_empty() {
            let line = format!("present={present} {}", changes.join("; "));
            if watch.after > 0 {
                watch.after -= 1;
                tracing::info!("exposure step {line}");
            } else {
                watch.lines.push_back(line);
                if watch.lines.len() > BEFORE {
                    watch.lines.pop_front();
                }
            }
        }
        if let Some(([was, aim_was], [is, aim], share)) = jump {
            watch.jumps += 1;
            for line in watch.lines.drain(..) {
                tracing::info!("exposure step {line}");
            }
            watch.after = AFTER;
            tracing::info!(
                present,
                jump = watch.jumps,
                steps = watch.steps,
                factor = (is - was).exp2(),
                was,
                is,
                target_was = aim_was,
                target = aim,
                share,
                "exposure jump"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_told_from_a_reset_and_from_a_lost_exposure() {
        assert_eq!(exposure(&[0.25, -2.0, -1.5, 0.0]), Some([-2.0, -1.5]));
        assert_eq!(exposure(&[0.0; 4]), None);
        // On its way to a target that holds still.
        assert_eq!(jumped([-2.0, -1.5], [-1.98, -1.5]), None);
        // The target moved: still a step.
        let step = jumped([-2.0, -1.5], [-1.76, 4.0]).unwrap();
        assert!((0.039..0.041).contains(&step), "{step}");
        // A reset goes the whole way.
        assert_eq!(jumped([-2.0, -1.5], [1.0, 1.0]), Some(1.0));
        // The draw read 0 for the exposure before: far past a target that holds still.
        assert!(jumped([-2.0, -1.9], [-0.08, -1.9]).unwrap() > 10.0);
    }
}

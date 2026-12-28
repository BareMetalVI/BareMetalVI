//! `BAREMETAL_SPLIT_TAPS`: the title's own temporal upscaler works out the same costly function of the
//! nine texels round each of its output pixels, at twice the width and height about 36 times a texel. Here
//! that is a pass of its own over the texels, and the program reads what it stored
//! (`baremetal_shader::emit::Options::split_taps`). `verify` works everything out as before too, and
//! counts the pixels where a dword differs.
//!
//! Both programs bind what the title's does, and the store's address behind it.

use super::command_verify::PrepMode;
use super::host::{DescriptorBackend, NativeHost};
use super::list::{ComputePso, Root};
use baremetal_backend::resources::GraphicsBackend;
use baremetal_metal::frame_time::{Metric, count};
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::{HostShader, Part, TAPS_HEAD, TAPS_SLOT};
use std::rc::Rc;

/// The programs taken, and the table entries (root slot, entry) of the textures whose texels they work on.
// shortcut: the program of this build of the title, as in `frame_inputs`. Another runs as it is.
const PROGRAMS: [(&str, [(usize, usize); 2]); 1] = [("compute 22f4971293b8fdcc", [(1, 4), (1, 7)])];
/// What the names of the two programs end in.
const WORK: &str = " texels";
const READ: &str = " split";

/// The two programs that take a program's place.
pub(super) struct Split<B: GraphicsBackend> {
    work: Rc<ComputePso<B>>,
    pub(super) read: Rc<ComputePso<B>>,
    /// The dwords a texel takes.
    words: u32,
    textures: [(usize, usize); 2],
}

fn launch() -> PrepMode {
    static MODE: std::sync::OnceLock<PrepMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| PrepMode::read(&baremetal_core::switches::SPLIT_TAPS))
}

pub(super) fn at_launch() -> bool {
    launch() != PrepMode::Off
}

/// Whether `name` is the pass over the texels, which has no part in the frame's end.
pub(super) fn is_work(name: &str) -> bool {
    name.ends_with(WORK)
}

/// The name of the program that `work` is the pass over the texels of.
pub(super) fn whole(work: &str) -> &str {
    work.trim_end_matches(WORK)
}

/// The name of the program that takes the place of `whole` behind that pass.
pub(super) fn read(whole: &str) -> String {
    format!("{whole}{READ}")
}

/// The two programs of compute program `name`, with their names; none where the switch is off or it is
/// not one of [`PROGRAMS`]. `translate` makes a part.
pub(super) fn forms(
    name: &str,
    first: &HostShader,
    translate: impl Fn(Part) -> Result<HostShader, String>,
) -> Vec<(String, HostShader)> {
    if !at_launch() || !PROGRAMS.iter().any(|p| p.0 == name) {
        return Vec::new();
    }
    let read = if launch() == PrepMode::Verify {
        Part::Check
    } else {
        Part::Read
    };
    let mut made = Vec::new();
    for (part, end) in [(Part::Work, WORK), (read, READ)] {
        let why = match translate(part) {
            Ok(mut shader) => {
                // The host adds the store itself (`Binding::split_taps`).
                shader.root_srvs.retain(|&slot| slot != TAPS_SLOT);
                shader.root_uavs.retain(|&slot| slot != TAPS_SLOT);
                if baremetal_shader::emit::Notes::of(&shader.dxil).split_taps == 0 {
                    "it is no such filter".to_string()
                } else if !super::shaders::binds_alike(first, &shader) {
                    "it binds other arguments".to_string()
                } else {
                    made.push((format!("{name}{end}"), shader));
                    continue;
                }
            }
            Err(e) => e,
        };
        tracing::warn!("{name} is not split: {why}");
        return Vec::new();
    }
    made
}

/// The first texel past `size` on each side and one before it, as groups of 8 by 8, and the store's bytes.
fn extent(size: [usize; 2], words: u32) -> ([u32; 3], usize) {
    let [x, y] = size.map(|n| (n + 2).div_ceil(8));
    (
        [x as u32, y as u32, 1],
        TAPS_HEAD as usize + x * y * 64 * 4 * words as usize,
    )
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Tells the host the two programs of `first`.
    pub(super) fn pair_split(
        &self,
        name: &str,
        first: &Rc<ComputePso<B>>,
        work: &Rc<ComputePso<B>>,
        read: &Rc<ComputePso<B>>,
    ) {
        let words = work.binding.as_ref().map_or(0, |b| b.split_taps);
        let Some((_, textures)) = PROGRAMS.iter().find(|p| p.0 == name) else {
            return;
        };
        let split = Split {
            work: work.clone(),
            read: read.clone(),
            words,
            textures: *textures,
        };
        self.splits
            .borrow_mut()
            .insert(Rc::as_ptr(first) as usize, split);
    }
}

impl NativeHost<Metal> {
    /// What takes the place of a dispatch of `pso` with these arguments: the pass over the texels, its
    /// groups, and the program that reads its store. `None`: the title's own program runs.
    pub(super) fn split(
        &self,
        pso: &Rc<ComputePso<Metal>>,
        root: &[Option<Root<Metal>>],
    ) -> Option<(Rc<ComputePso<Metal>>, [u32; 3], Rc<ComputePso<Metal>>)> {
        let splits = self.splits.borrow();
        let split = splits.get(&(Rc::as_ptr(pso) as usize))?;
        if !super::ab::Switch::SplitTaps.enabled(at_launch()) {
            return None;
        }
        // The shaders take the larger of the textures each way, as here.
        let mut size = [0; 2];
        for at in split.textures {
            let Some(texture) = self.ambient_image(root, at, false) else {
                count(Metric::SplitTapsMissed, 1);
                return None;
            };
            let (width, height) = texture.dimensions();
            size = [size[0].max(width), size[1].max(height)];
        }
        let (groups, bytes) = extent(size, split.words);
        let differ = match self.taps_store(bytes) {
            Ok(differ) => differ,
            Err(e) => {
                tracing::warn!("no store for the split upscaler: {e}");
                count(Metric::SplitTapsMissed, 1);
                return None;
            }
        };
        count(Metric::SplitTaps, 1);
        count(Metric::SplitTapsDiffer, u64::from(differ));
        Some((split.work.clone(), groups, split.read.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pass_covers_a_texel_more_on_each_side() {
        // 1922 by 1082 texels are 241 by 136 groups.
        assert_eq!(
            extent([1920, 1080], 6),
            ([241, 136, 1], 16 + 241 * 136 * 64 * 24)
        );
        // 14 and the two outside just fill two groups.
        assert_eq!(extent([14, 15], 1).0, [2, 3, 1]);
    }
}

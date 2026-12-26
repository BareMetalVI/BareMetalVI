//! `BAREMETAL_WHOLE_WIRES`: the border of thin cables comes in four times as fast.
//!
//! The title draws a cable as wide as it is plus a border of half a unit on each side, a unit being a
//! pixel of a picture of 960 lines. One thinner than a unit gets that share of the border: it is
//! drawn one and a half times as wide as it is, and the temporal pass makes a line of the pixels it
//! hits. At the console's 1440 lines a power line hits one in about half of the columns and stays
//! whole; at 720 it hits one in a quarter of them and becomes crawling dashes. With the whole border
//! from a quarter of a unit on it is three times as wide as it is, which at 720 lines hits as many
//! pixels as the title's rule does at 1440. A cable of a unit or more stays as it is.

use super::ab::Switch;
use super::glue::{MetalTitle, linked_pipe};
use super::shaders::binds_alike;
use super::state::Graphics;
use super::title::Pipe;
use crate::pipeline::{Linked, Shader};
use baremetal_backend::resources::{Draw, DrawCall, GraphicsBackend};
use baremetal_core::fast_hash::HashMap;
use baremetal_core::switches::{AB_SCHEDULE, WHOLE_WIRES};
use baremetal_metal::frame_time::{self, Metric};
use baremetal_metal::metal::Metal;
use std::rc::Rc;

/// The mesh program that draws cables into the G-buffer.
const CABLE: &str = "38ad582f523fd7cf";
/// Where it takes the share of the border from the width, for this picture's place and for the last
/// one's: `v_max_f32 share, width, width clamp`.
const SHARES: [[u32; 2]; 2] = [[0xd510_8016, 0x0002_3f1f], [0xd510_801f, 0x0002_2512]];
/// The output modifier "times four" of such an instruction, which comes before the clamp.
const TIMES_FOUR: u32 = 2 << 27;

/// The pipelines made in both forms.
pub(super) struct Wires<P> {
    on: bool,
    /// The second form, by the address of the title's, which stays here so that no other pipeline
    /// gets that address.
    made: HashMap<usize, (Rc<P>, Rc<P>)>,
}

impl<P> Default for Wires<P> {
    fn default() -> Self {
        Wires {
            on: WHOLE_WIRES.on(),
            made: HashMap::default(),
        }
    }
}

impl<P> Wires<P> {
    /// The second form of a pass's cables.
    pub(super) fn widen<'a, B: GraphicsBackend<RenderPipeline = P>>(
        &'a self,
        draws: &mut [Draw<'a, B>],
    ) {
        if self.made.is_empty() || !Switch::WholeWires.enabled(self.on) {
            return;
        }
        let mut cables = 0;
        for d in draws
            .iter_mut()
            .filter(|d| matches!(d.call, DrawCall::Mesh { .. }))
        {
            if let Some((_, whole)) = self.made.get(&(std::ptr::from_ref(d.pipeline) as usize)) {
                d.pipeline = whole;
                cables += 1;
            }
        }
        if cables > 0 {
            frame_time::count(Metric::WholeWires, cables);
        }
    }
}

/// Makes the second form of the title's pipeline `made`, if it draws cables and a run may use it.
/// One that is put off is asked for again with the title's own.
pub(super) fn pair(
    t: &mut MetalTitle,
    mesh: &Shader,
    pixel: Option<&Shader>,
    linked: &Linked,
    g: &Graphics,
    made: &Pipe<Metal>,
) {
    let Pipe::Render(title, _) = made else { return };
    let wanted = || {
        t.host.whole_wires.borrow().on || AB_SCHEDULE.var().is_ok_and(|s| s.contains("WHOLE_WIRES"))
    };
    if mesh.hash != CABLE || !wanted() {
        return;
    }
    let name = format!("mesh {} with the whole border", mesh.hash);
    let alike = |whole: &Linked| {
        whole.pixel == linked.pixel
            && whole.passes.len() == linked.passes.len()
            && whole
                .passes
                .iter()
                .zip(&linked.passes)
                .all(|(a, b)| binds_alike(b, a))
    };
    let Some(whole) = mesh.link_changed(pixel, widened).filter(alike) else {
        return t.refused_translation(&name, "not the program it was made for".into());
    };
    if let Pipe::Render(whole, _) = linked_pipe(t, &whole, g, &name) {
        tracing::info!(name, "a cable pipeline that also draws the whole border");
        t.host
            .whole_wires
            .borrow_mut()
            .made
            .insert(Rc::as_ptr(title) as usize, (title.clone(), whole));
    }
}

/// The cable program's container with [`TIMES_FOUR`] at both [`SHARES`]; none for another program.
fn widened(container: &[u8]) -> Option<Vec<u8>> {
    // The packed code: magic, version, the sizes packed and unpacked, then a zlib stream.
    const HEADER: usize = 24;
    let blob = container.windows(4).position(|w| w == b"XBCH")?;
    let size =
        |at: usize| Some(u64::from_le_bytes(container.get(at..at + 8)?.try_into().ok()?) as usize);
    let (packed, unpacked) = (size(blob + 8)?, size(blob + 16)?);
    let stream = container.get(blob + HEADER..)?.get(..packed)?;
    let mut code =
        miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, unpacked).ok()?;
    for share in SHARES {
        let old = share.map(u32::to_le_bytes).concat();
        let at = code.windows(8).position(|w| w == old)?;
        if code[at + 1..].windows(8).any(|w| w == old) {
            return None;
        }
        code[at + 4..at + 8].copy_from_slice(&(share[1] | TIMES_FOUR).to_le_bytes());
    }
    // It goes where the old stream was, so nothing after it moves.
    let new = miniz_oxide::deflate::compress_to_vec_zlib(&code, 10);
    let mut out = container.to_vec();
    out[blob + 8..blob + 16].copy_from_slice(&(new.len() as u64).to_le_bytes());
    out[blob + HEADER..][..packed]
        .get_mut(..new.len())?
        .copy_from_slice(&new);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(code: &[u8]) -> Vec<u8> {
        // Poorly packed, as room for the new stream.
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(code, 0);
        let mut out = b"before".to_vec();
        out.extend(b"XBCH\x03\0\0\0");
        out.extend(
            [packed.len() as u64, code.len() as u64]
                .map(u64::to_le_bytes)
                .concat(),
        );
        out.extend(&packed);
        out.extend(b"after");
        out
    }

    /// Both shares get the modifier and nothing else changes; a program without both, or with one
    /// twice, is left alone.
    #[test]
    fn only_the_two_shares_of_the_border_change() {
        let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let [now, last] = SHARES;
        let code = |second: [u32; 2]| {
            words(&[
                0xbf80_0000,
                now[0],
                now[1],
                0xbf80_0001,
                second[0],
                second[1],
                0xbf81_0000,
            ])
        };
        let old = blob(&code(last));
        let new = widened(&old).unwrap();
        assert_eq!(new.len(), old.len());
        assert!(new.starts_with(b"beforeXBCH\x03\0\0\0") && new.ends_with(b"after"));
        let packed = u64::from_le_bytes(new[14..22].try_into().unwrap()) as usize;
        let changed = miniz_oxide::inflate::decompress_to_vec_zlib(&new[30..30 + packed]).unwrap();
        assert_eq!(
            changed,
            words(&[
                0xbf80_0000,
                now[0],
                0x1002_3f1f,
                0xbf80_0001,
                last[0],
                0x1002_2512,
                0xbf81_0000
            ])
        );
        assert_eq!(widened(&blob(&code([1, 2]))), None, "one share is missing");
        assert_eq!(widened(&blob(&code(now))), None, "one share is there twice");
        assert_eq!(widened(b"no code"), None);
    }

    /// The title's own program, from your own dump (`BAREMETAL_TITLE_SHADERS`, as `mesh_tests::title_pairs`): it
    /// takes the change, and links with its pixel program as before but for the code.
    #[test]
    fn the_title_s_cables_take_the_whole_border() {
        let Some(dir) = std::env::var_os("BAREMETAL_TITLE_SHADERS").map(std::path::PathBuf::from)
        else {
            return;
        };
        let read = |name: &str| std::fs::read(dir.join(name)).ok();
        let (Some(mesh), Some(pixel)) = (
            read(&format!("mesh_{CABLE}.bin")),
            read("pixel_d42a2d8a9d2c954a.bin"),
        ) else {
            return;
        };
        let whole = widened(&mesh).expect("the program the change was made for");
        let link = |mesh: &[u8]| crate::pipeline::link(mesh, Some(&pixel), true).unwrap();
        let (title, whole) = (link(&mesh), link(&whole));
        assert!(whole.pixel == title.pixel && whole.passes.len() == title.passes.len());
        for (a, b) in title.passes.iter().zip(&whole.passes) {
            assert!(binds_alike(a, b) && a.dxil != b.dxil);
        }
    }
}

//! `BAREMETAL_FSR4`: finds what the title's own upscaler reads and writes, so that FSR 4 can make its
//! picture (`gfx::title_upscale` in baremetal-metal). The dispatch stays as it is and goes along: it
//! runs wherever FSR 4 does not.

use super::super::ab;
use super::super::frame_inputs::Role;
use super::*;

/// Table entries (root slot, entry) of the program.
const COLOR: (usize, usize) = (1, 7);
const DEPTH: (usize, usize) = (1, 4);
const MOTION: (usize, usize) = (1, 10);
const EXPOSURE: (usize, usize) = (1, 9);
const HISTORY: (usize, usize) = (1, 17);
const LOCKS: (usize, usize) = (1, 18);
const OUTPUT: (usize, usize) = (1, 20);
const NUMBERS: (usize, usize) = (1, 22);
/// Two floats: what the colour is multiplied by, and what the output is.
const FACTORS: (usize, usize) = (0, 4);

/// Of [`NUMBERS`]: the render size, the output's, and the jitter, two floats each.
const JITTER: usize = 0x40;
const USED: usize = 0xbc;

#[cfg(test)]
thread_local! {
    /// A test's own `BAREMETAL_FSR4`, `BAREMETAL_FSR4_BOTH` and live switch.
    pub(in crate::native) static FORCED: Cell<Option<(bool, bool)>> = const { Cell::new(None) };
}

/// Whether `cmd` is the title's upscaler, and FSR 4 is there to stand in for it.
pub(super) fn is<B: GraphicsBackend>(cmd: &Cmd<B>) -> bool {
    on() && matches!(cmd, Cmd::Dispatch { pso, .. }
        if pso.binding.as_ref().is_some_and(|b| b.role == Some(Role::Upscale)))
}

pub(super) fn on() -> bool {
    #[cfg(test)]
    if FORCED.get().is_some() {
        return true;
    }
    baremetal_metal::fsr4::active()
}

/// Whether FSR 4's picture is wanted, and whether both are to be made.
fn wanted() -> (bool, bool) {
    #[cfg(test)]
    if let Some(forced) = FORCED.get() {
        return forced;
    }
    (
        ab::Switch::Fsr4.enabled(true),
        baremetal_core::switch_on!(baremetal_core::switches::FSR4_BOTH),
    )
}

/// What the program's numbers say.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Numbers {
    jitter: [f32; 2],
    reset: bool,
    exposure_line: [f32; 2],
    locks: bool,
}

/// Reads the numbers of an upscale from `render` to `output`, or says why FSR 4 cannot make it.
fn numbers(
    bytes: &[u8; USED],
    render: [usize; 2],
    output: [usize; 2],
) -> Result<Numbers, &'static str> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    let pair = |at: usize| [word(at), word(at + 4)].map(f32::from_bits);
    // Another size than the textures': the numbers are not there yet, or not where we look.
    if pair(0) != render.map(|s| s as f32) || pair(0x20) != output.map(|s| s as f32) {
        return Err("its numbers name another size than its textures have");
    }
    let jitter = pair(JITTER);
    // MetalFX takes a pixel at most.
    if !jitter.iter().all(|j| j.abs() <= 1.0) {
        return Err("a jitter of more than a pixel");
    }
    if word(0x48) != 0 {
        return Err("it writes its masks too");
    }
    if word(0x68) != 0 {
        return Err("it keeps its history packed");
    }
    Ok(Numbers {
        jitter,
        reset: word(0x60) != 0,
        exposure_line: pair(0xb4),
        locks: word(0xa4) != 0,
    })
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// For a command that [`is`] says yes to, behind `before` in its submission.
    pub(super) fn title_upscale(&self, cmd: &Cmd<B>, before: &[&Cmd<B>]) -> TitleUpscale<B> {
        let Cmd::Dispatch { root, .. } = cmd else {
            unreachable!()
        };
        let (shown, both) = wanted();
        let parts = if shown || both {
            self.upscale_parts(root, before)
        } else {
            Err("")
        };
        TitleUpscale { parts, shown, both }
    }

    fn upscale_parts(
        &self,
        root: &[Option<Root<B>>],
        before: &[&Cmd<B>],
    ) -> Result<UpscaleParts<B>, &'static str> {
        let image = |at, write| self.ambient_image(root, at, write);
        let color = image(COLOR, false).ok_or("no colour")?;
        let output = image(OUTPUT, true).ok_or("no output")?;
        let va = self.constants_at(root, NUMBERS, USED).ok_or("no numbers")?;
        let (buffer, at) = self.resolve(va, USED as u64).map_err(|_| "no numbers")?;
        // SAFETY: inside the range just found.
        let jitter_at = (buffer, unsafe { at.add(JITTER) });
        // The GPU has yet to copy this picture's numbers there: they are read where they come from.
        let from = copied_from(before, va)?;
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                copied = from.is_some(),
                "FSR 4: where the title's numbers are read"
            )
        });
        let now = match from {
            Some(from) => {
                self.resolve(from, USED as u64)
                    .map_err(|_| "numbers from nowhere")?
                    .1
            }
            None => at,
        };
        let mut bytes = [0; USED];
        if !super::super::safe_read(now, &mut bytes) {
            return Err("numbers that cannot be read");
        }
        let size = |t: &B::Texture| self.backend.texture_size(t);
        let read = numbers(&bytes, size(&color), size(&output))?;
        Ok(UpscaleParts {
            color,
            depth: image(DEPTH, false).ok_or("no depth")?,
            motion: image(MOTION, false).ok_or("no motion")?,
            exposure: image(EXPOSURE, false).ok_or("no exposure")?,
            exposure_line: read.exposure_line,
            output,
            history: image(HISTORY, true).ok_or("no history")?,
            locks: read
                .locks
                .then(|| image(LOCKS, true).ok_or("no locks"))
                .transpose()?,
            factors: {
                let va = self.constants_at(root, FACTORS, 8).ok_or("no factors")?;
                self.resolve(va, 8).map_err(|_| "no factors")?
            },
            jitter_at,
            jitter: read.jitter,
            reset: read.reset,
        })
    }

    /// The title's address of the constants at `entry` of the table at root `slot`, if there are `len`
    /// bytes.
    fn constants_at(
        &self,
        root: &[Option<Root<B>>],
        (slot, entry): (usize, usize),
        len: usize,
    ) -> Option<u64> {
        let Some(Some(Root::Table(heap, start))) = root.get(slot) else {
            return None;
        };
        let index = start
            .checked_add(entry)
            .filter(|&i| heap.kind == HeapKind::Resource && i < heap.count)?;
        self.entry_buffer(heap, index)
            .filter(|(_, size)| *size as usize >= len)
            .map(|(at, _)| at)
    }
}

/// Where the last copy of `before` onto the numbers at `va` takes them from, if there is one.
fn copied_from<B: GraphicsBackend>(
    before: &[&Cmd<B>],
    va: u64,
) -> Result<Option<u64>, &'static str> {
    let end = va + USED as u64;
    let last = before.iter().rev().find_map(|cmd| match **cmd {
        Cmd::Copy { dst, src, len } if dst < end && va < dst + len as u64 => {
            Some((dst, src, len as u64))
        }
        _ => None,
    });
    match last {
        None => Ok(None),
        Some((dst, src, len)) if dst <= va && end <= dst + len => Ok(Some(src + (va - dst))),
        Some(_) => Err("its numbers come in pieces"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[(usize, u32)]) -> [u8; USED] {
        let mut out = [0; USED];
        let floats = [
            (0, 1920.0f32),
            (4, 1080.0),
            (0x20, 3840.0),
            (0x24, 2160.0),
            (0x40, 0.25),
            (0x44, -0.5),
            (0xb4, 2.0),
            (0xb8, 0.125),
        ];
        for (at, word) in floats.map(|(at, v)| (at, v.to_bits())).iter().chain(words) {
            out[*at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// The last copy onto them counts, from the byte that lands on the first of them.
    #[test]
    fn the_numbers_are_read_where_the_gpu_copies_them_from() {
        type C = Cmd<baremetal_metal::metal::Metal>;
        let copy = |dst, src, len| C::Copy { dst, src, len };
        let from = |cmds: &[C]| copied_from(&cmds.iter().collect::<Vec<_>>(), 0x1000);
        assert_eq!(from(&[]), Ok(None));
        assert_eq!(
            from(&[
                copy(0x800, 0x9000, 0x800),
                copy(0x1000 + USED as u64, 0x9000, 64)
            ]),
            Ok(None),
            "beside them"
        );
        assert_eq!(
            from(&[copy(0x1000, 0x5000, 256), copy(0xf00, 0x9000, 0x400)]),
            Ok(Some(0x9100))
        );
        assert!(from(&[copy(0x1000, 0x5000, 256), copy(0x1040, 0x9000, 8)]).is_err());
    }

    #[test]
    fn the_numbers_are_read_or_refused() {
        let (render, output) = ([1920, 1080], [3840, 2160]);
        let plain = Numbers {
            jitter: [0.25, -0.5],
            reset: false,
            exposure_line: [2.0, 0.125],
            locks: false,
        };
        assert_eq!(numbers(&bytes(&[]), render, output), Ok(plain));
        let cut = numbers(&bytes(&[(0x60, 1), (0xa4, 1)]), render, output);
        assert_eq!(
            cut,
            Ok(Numbers {
                reset: true,
                locks: true,
                ..plain
            })
        );
        assert!(
            numbers(&bytes(&[]), [1280, 720], output)
                .unwrap_err()
                .contains("another size")
        );
        assert!(
            numbers(&bytes(&[]), render, [1920, 1080])
                .unwrap_err()
                .contains("another size")
        );
        for (at, word, why) in [
            (0x40, f32::NAN.to_bits(), "jitter"),
            (0x44, 1.5f32.to_bits(), "jitter"),
            (0x48, 1, "masks"),
            (0x68, 1, "packed"),
        ] {
            let refused = numbers(&bytes(&[(at, word)]), render, output).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
    }
}

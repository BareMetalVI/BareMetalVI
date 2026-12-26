//! What the title made a frame from ([`FrameInputs`]), noted as its lists are submitted, for
//! `BAREMETAL_PRESENT_INTERPOLATION=scene`.
//!
//! The title ends a frame with three programs, known here by their hashes: its own upscaler, which
//! reads the depth and motion of the frame; a draw of the finished picture, still without the
//! interface, onto the texture it presents; and a draw of the interface's layer over that. A frame
//! that does not end like this (a menu, a loading screen, something else drawn on the picture) has no
//! inputs. Copies and compute writes onto the picture are not looked for: the title made none.
//!
//! Nothing has to wait for these textures: the title writes them by draws and the host by copies,
//! which Metal's hazard tracking sees. It would not see a compute write through a heap.

use super::host::{DescriptorBackend, NativeHost};
use super::list::Cmd;
use baremetal_backend::resources::{BlendFactor, BlendOp, ColorState, FrameInputs};
use std::rc::Rc;

/// What a program does for the finished picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Upscale,
    Scene,
    Interface { premultiplied: bool },
}

/// The table entries (root slot, entry) of what the programs read: the upscaler's depth and motion,
/// the finished picture, and the interface's layer.
const DEPTH: (usize, usize) = (1, 4);
const MOTION: (usize, usize) = (1, 10);
const PICTURE: (usize, usize) = (1, 0);
const LAYER: (usize, usize) = (0, 1);

impl Role {
    /// The role of the pipeline `name` (its programs' hashes), whose targets blend by `color`.
    // shortcut: the programs of this build of the title. Those of another have no role, and every
    // frame counts as one without inputs.
    pub(super) fn of(name: &str, color: &[ColorState]) -> Option<Role> {
        let blend = color.first().and_then(|c| c.blend);
        let role = if name.starts_with("compute 22f4971293b8fdcc") {
            Role::Upscale
        } else if name.ends_with("pixel b30b0ce52e51bc0c") && blend.is_none() {
            Role::Scene
        } else if name.ends_with("pixel a78d088fa55aa495") {
            use BlendFactor::{InvSrcAlpha, One, SrcAlpha};
            let blend = blend.filter(|b| b.op == BlendOp::Add && b.dst == InvSrcAlpha);
            let premultiplied = match blend.map(|b| b.src) {
                Some(One) => true,
                Some(SrcAlpha) => false,
                _ => {
                    tracing::warn!(
                        name,
                        ?color,
                        "frame inputs: another blend for the interface"
                    );
                    return None;
                }
            };
            Role::Interface { premultiplied }
        } else {
            return None;
        };
        tracing::info!(
            name,
            ?role,
            "frame inputs: a program that ends the title's frame"
        );
        Some(role)
    }
}

/// The inputs of the frame under way, as far as they were submitted.
pub struct Noted<T> {
    /// The depth and the motion.
    upscaled: Option<[Rc<T>; 2]>,
    /// The finished picture and what it was drawn on.
    scene: Option<[Rc<T>; 2]>,
    /// The interface's layer, and whether its colours are multiplied by its alpha.
    interface: Option<(Rc<T>, bool)>,
    /// What was missing last, and how often that may still be said.
    missing: &'static str,
    lines: u8,
}

impl<T> Default for Noted<T> {
    fn default() -> Self {
        Noted {
            upscaled: None,
            scene: None,
            interface: None,
            missing: "",
            lines: 32,
        }
    }
}

impl<T> Noted<T> {
    /// The upscaler runs: a new frame's picture begins.
    fn upscale(&mut self, read: impl Fn((usize, usize)) -> Option<Rc<T>>) {
        self.next_frame();
        self.upscaled = read(DEPTH)
            .zip(read(MOTION))
            .map(|(depth, motion)| [depth, motion]);
    }

    /// A draw onto `targets`; `view` tells whether one is a view of the other.
    fn draw(
        &mut self,
        role: Option<Role>,
        targets: &[Rc<T>],
        view: impl Fn(&T, &T) -> bool,
        read: impl Fn((usize, usize)) -> Option<Rc<T>>,
    ) {
        let same = |t: &Rc<T>, on: &Rc<T>| Rc::ptr_eq(t, on) || view(t, on) || view(on, t);
        let over = self
            .scene
            .as_ref()
            .is_some_and(|[_, on]| targets.iter().any(|t| same(t, on)));
        match role {
            Some(Role::Scene) if self.scene.is_none() => {
                self.scene = read(PICTURE)
                    .zip(targets.first().cloned())
                    .map(|(picture, on)| [picture, on]);
            }
            Some(Role::Interface { premultiplied }) if over && self.interface.is_none() => {
                self.interface = read(LAYER).map(|layer| (layer, premultiplied));
            }
            // Something else is on the picture now, over the interface or under it.
            _ if over => self.next_frame(),
            _ => {}
        }
    }

    /// The inputs of the frame that is presented now, if all of them are known. `plane`: with the
    /// interface in a plane of its own, so that nothing draws it over the picture.
    pub(super) fn complete(&mut self, plane: bool) -> Option<FrameInputs<Rc<T>>> {
        let missing = match (&self.upscaled, &self.scene, &self.interface) {
            (Some([depth, motion]), Some([scene, drawn_on]), interface)
                if plane || interface.is_some() =>
            {
                self.missing = "";
                return Some(FrameInputs {
                    scene: scene.clone(),
                    interface: interface.clone(),
                    drawn_on: drawn_on.clone(),
                    depth: depth.clone(),
                    motion: motion.clone(),
                });
            }
            (None, ..) => "the upscaler, or something else was drawn on the picture",
            (_, None, _) => "the finished picture",
            _ => "the interface",
        };
        if missing != self.missing && self.lines > 0 {
            self.lines -= 1;
            tracing::info!(missing, "frame inputs: not all of them are known");
        }
        self.missing = missing;
        None
    }

    /// Forgets the frame: it was presented.
    pub(super) fn next_frame(&mut self) {
        (self.upscaled, self.scene, self.interface) = (None, None, None);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Notes what `cmds`, submitted in this order, do for the finished picture.
    #[cfg(target_os = "macos")]
    pub(super) fn note_frame_inputs(&self, cmds: &[&Cmd<B>]) {
        let mut noted = self.frame_inputs.borrow_mut();
        for &cmd in cmds {
            match cmd {
                Cmd::Dispatch { pso, root, .. } => {
                    if pso
                        .binding
                        .as_ref()
                        .is_some_and(|b| b.role == Some(Role::Upscale))
                    {
                        noted.upscale(|at| self.ambient_image(root, at, false));
                    }
                }
                Cmd::Draw {
                    binding,
                    root,
                    targets,
                    ..
                } => {
                    let role = binding.as_ref().and_then(|b| b.role);
                    let view =
                        |a: &B::Texture, b: &B::Texture| self.backend.is_texture_view_of(a, b);
                    noted.draw(role, &targets.color, view, |at| {
                        self.ambient_image(root, at, false)
                    });
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::Blend;

    const LAYER_OVER: Option<Role> = Some(Role::Interface {
        premultiplied: true,
    });

    #[test]
    fn the_programs_that_end_a_frame_have_their_roles() {
        use BlendFactor::{InvSrcAlpha, One, SrcAlpha, Zero};
        let color = |src, dst| {
            let blend = Blend {
                src,
                dst,
                op: BlendOp::Add,
                src_alpha: One,
                dst_alpha: Zero,
                op_alpha: BlendOp::Add,
            };
            [ColorState {
                blend: Some(blend),
                ..ColorState::default()
            }]
        };
        let none = [ColorState::default()];
        assert_eq!(
            Role::of("compute 22f4971293b8fdcc by thread counts", &[]),
            Some(Role::Upscale)
        );
        let scene = "vertex 89f4093036398691 pixel b30b0ce52e51bc0c";
        assert_eq!(Role::of(scene, &none), Some(Role::Scene));
        assert_eq!(
            Role::of(scene, &color(One, InvSrcAlpha)),
            None,
            "it copies the picture"
        );
        let layer = "vertex 0602c2384acbb3b2 pixel a78d088fa55aa495";
        assert_eq!(Role::of(layer, &color(One, InvSrcAlpha)), LAYER_OVER);
        assert_eq!(
            Role::of(layer, &color(SrcAlpha, InvSrcAlpha)),
            Some(Role::Interface {
                premultiplied: false
            })
        );
        assert_eq!(Role::of(layer, &color(One, One)), None);
        assert_eq!(Role::of(layer, &none), None);
        assert_eq!(
            Role::of("vertex 0602c2384acbb3b2 pixel 0123456789abcdef", &none),
            None
        );
    }

    /// Only a frame with each of the three, in their order and with nothing else drawn on the
    /// picture, is complete; the next one starts empty.
    #[test]
    fn a_frame_is_complete_only_with_nothing_else_on_the_picture() {
        let [back, view, other] =
            ["back", "view of back", "other"].map(|name| Rc::new(name.to_owned()));
        let read = |at: (usize, usize)| Some(Rc::new(format!("{at:?}")));
        let is_view = |a: &String, b: &String| *a == format!("view of {b}");
        // u: the upscaler; s: the picture, i: the interface, d: another draw, on what is presented;
        // v: that by a view of it; o: another draw elsewhere; p: the present, P: with the interface
        // in a plane of its own.
        let run = |steps: &str| {
            let mut noted = Noted::default();
            let mut last = None;
            for step in steps.chars() {
                let on = |t: &Rc<String>| [t.clone()];
                match step {
                    'u' => noted.upscale(read),
                    's' => noted.draw(Some(Role::Scene), &on(&back), is_view, read),
                    'i' => noted.draw(LAYER_OVER, &on(&back), is_view, read),
                    'd' => noted.draw(None, &on(&back), is_view, read),
                    'v' => noted.draw(None, &on(&view), is_view, read),
                    'o' => noted.draw(None, &on(&other), is_view, read),
                    _ => {
                        last = noted.complete(step == 'P');
                        noted.next_frame();
                    }
                }
            }
            last
        };
        let inputs = run("ousooiop").expect("a whole frame");
        let (interface, premultiplied) = inputs.interface.expect("a layer");
        assert!(Rc::ptr_eq(&inputs.drawn_on, &back) && premultiplied);
        let names = [&inputs.depth, &inputs.motion, &inputs.scene, &interface];
        assert_eq!(
            names.map(|t| t.as_str()),
            ["(1, 4)", "(1, 10)", "(1, 0)", "(0, 1)"]
        );
        assert!(run("usipusip").is_some(), "the next frame too");
        assert!(
            run("usP").is_some_and(|inputs| inputs.interface.is_none()),
            "no layer to look for"
        );
        for steps in [
            "p", "sip", "uip", "usp", "uisp", "usdip", "usidp", "usivp", "ussip", "usiip", "usipp",
            "usiup", "uP", "sP", "usdP",
        ] {
            assert!(run(steps).is_none(), "{steps}");
        }
    }
}

//! `BAREMETAL_ENCODE_SUBMISSION` on the host's side ([`super::super::frozen`]): each test says when
//! the passes of a submission are made, on a thread of its own in place of the encode thread.

use super::super::frozen::{MOST, WAITING};
use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::from_ref;
use std::rc::Weak;
use std::sync::mpsc;
use std::thread;

type List = NativeList<Recording>;

/// Passes as far as a test tells them apart: what `Recording` captures, and the pipeline and the
/// heaps of each dispatch and draw.
type Captured = (Vec<CapturedPass>, Vec<CapturedHeapAccess>, Vec<[usize; 3]>);

fn capture(passes: &[Pass<'_, Recording>]) -> Captured {
    let there = Recording::default();
    there.capture_passes.set(true);
    let work = PassSubmission {
        waits: &[],
        passes,
        signals: &[],
    };
    there.submit_passes(&(), &work).unwrap();
    let bound = |pipeline: &(), heaps: &Heaps<'_, Recording>| {
        let heap = |heap: Option<&Heap>| heap.map_or(0, |heap| from_ref(heap) as usize);
        let pipeline = from_ref(pipeline) as usize;
        [pipeline, heap(heaps.resource), heap(heaps.sampler)]
    };
    let mut with = Vec::new();
    for pass in passes {
        match pass {
            Pass::Compute(all) => with.extend(all.iter().map(|d| bound(d.pipeline, &d.heaps))),
            Pass::Render(pass) => {
                with.extend(pass.draws.iter().map(|d| bound(d.pipeline, &d.heaps)));
            }
            _ => {}
        }
    }
    (
        there.captured_passes.take(),
        there.captured_heap_access.take(),
        with,
    )
}

fn fills<'a>(ops: impl Iterator<Item = &'a BlitOp<'a, Recording>>) -> Vec<(*const u8, usize, u8)> {
    let fill = |op: &BlitOp<'_, Recording>| match op {
        BlitOp::Fill { dst, len, value } => Some((dst.1, *len, *value)),
        _ => None,
    };
    ops.filter_map(fill).collect()
}

/// What the encode thread gets of a submission, and the passes it was handed over with.
pub(super) struct Later {
    make: MakePasses<Recording>,
    then: Captured,
}

// SAFETY: who gets it only runs `make` and drops it, as the encode thread does.
unsafe impl Send for Later {}

impl Later {
    /// Makes the passes, which must be those of then, and refuses these.
    fn play(self, refused: Vec<usize>) {
        (self.make)(&mut |passes| {
            assert!(capture(passes) == self.then, "the passes changed");
            (!refused.is_empty()).then(|| SubmitFailure {
                committed: true,
                refused: refused.clone(),
                error: "refused for the test".into(),
            })
        });
    }

    fn encode(self, refused: Vec<usize>) {
        thread::spawn(|| self.play(refused)).join().unwrap();
    }
}

impl Recording {
    /// `submit_passes_later`: checks what comes beside `make`, and gives that to the test.
    pub(super) fn send_later(&self, later: LaterPasses<'_, Self>) -> Result<(), SubmitFailure> {
        if self.refuse_submits.get() {
            return Err(SubmitFailure::uncommitted("refused for the test"));
        }
        let mut then = Captured::default();
        (later.make)(&mut |passes| {
            assert_eq!(passes.len(), later.passes);
            let blits = passes.iter().filter_map(|pass| match pass {
                Pass::Blit(ops) => Some(ops),
                _ => None,
            });
            assert_eq!(fills(later.fills.iter()), fills(blits.flatten()));
            then = capture(passes);
            None
        });
        let mut heaps: Vec<_> = then.2.iter().flat_map(|with| &with[1..]).copied().collect();
        heaps.sort_unstable();
        heaps.dedup();
        heaps.retain(|&heap| heap != 0);
        let mut told: Vec<_> = later.heaps.iter().map(|h| from_ref(*h) as usize).collect();
        told.sort_unstable();
        assert_eq!(told, heaps);
        let values = later.signals.iter().map(|(_, value)| *value);
        self.signalled.borrow_mut().extend(values);
        let make = later.make;
        self.later.borrow().as_ref().unwrap()(Later { make, then });
        Ok(())
    }
}

/// Another thread makes the passes of `all`, once this one waits for a submission.
#[must_use]
fn once_waited(all: Vec<Later>) -> Waited {
    let (to, started) = mpsc::channel();
    let play = || all.into_iter().for_each(|later| later.play(Vec::new()));
    let start = move || to.send(thread::spawn(play)).unwrap();
    WAITING.set(Some(Box::new(start)));
    Waited(started)
}

struct Waited(mpsc::Receiver<thread::JoinHandle<()>>);

impl Waited {
    #[track_caller]
    fn check(self) {
        let play = self.0.try_recv().expect("nobody waited");
        play.join().unwrap();
    }
}

const VA: u64 = 0x7000_0000;

/// A host whose submissions stay in `sent` until a test encodes them.
struct Scene {
    host: NativeHost<Recording>,
    sent: mpsc::Receiver<Later>,
    heap: Rc<NativeHeap<Recording>>,
    compute: Rc<ComputePso<Recording>>,
    graphics: Rc<()>,
    vertices: Rc<Binding>,
    target: Rc<usize>,
    memory: Box<[u8]>,
    _records: Box<[[u32; 8]; 16]>,
}

impl Scene {
    fn new() -> Self {
        let host = NativeHost::new(Recording::default());
        host.met_strides.borrow_mut().repair = true;
        let (to, sent) = mpsc::channel();
        let send: Box<dyn Fn(Later)> = Box::new(move |later| to.send(later).unwrap());
        host.backend.later.replace(Some(send));
        let memory = vec![0u8; 0x1_0000].into_boxed_slice();
        let pool = PoolInfo {
            id: 1,
            base: memory.as_ptr() as usize,
            len: memory.len(),
            memory_entry: None,
        };
        host.memory.mapped(VA as usize, pool.len, &pool, 0);
        let records = Box::new([[0u32; 8]; 16]);
        let start = records.as_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, start, 16).unwrap();
        let constants = baremetal_shader::emit::UserData {
            index: 0,
            slot: 0,
            root: baremetal_shader::RootType::Constants,
            dword: 0,
        };
        let compute = Binding {
            dwords: 4,
            user_data: vec![constants],
            views: vec![(1, super::super::super::list::View::Cbv)],
            ..Binding::default()
        };
        let stream = VertexStream {
            slot: 0,
            stride: 16,
            per_instance: false,
            constant: false,
        };
        Scene {
            sent,
            heap,
            compute: Rc::new(ComputePso {
                pso: (),
                threads: [8, 8, 1],
                binding: Some(compute),
            }),
            graphics: Rc::new(()),
            vertices: Rc::new(Binding {
                streams: vec![stream],
                ..Binding::default()
            }),
            target: Rc::new(7),
            memory,
            _records: records,
            host,
        }
    }

    /// The commands of a submission, other ones for each `n`: a pass of each kind that a list has
    /// without rays.
    fn list(&self, n: u32) -> Rc<List> {
        let mut l = List::default();
        let at = |page: u64| VA + 0x1000 * page + 0x100 * u64::from(n);
        l.set_heaps(Some(&self.heap), None);
        l.set_compute_pipeline(&self.compute);
        l.set_compute_root_constants(0, &[n, 10 * n]);
        l.set_compute_root_view(1, at(0));
        l.dispatch(n, 1, 1).unwrap();
        l.dispatch_indirect(at(1)).unwrap();
        l.copy_buffer_region(at(2), at(3), 16);
        l.fill(at(4), 8, n as u8);
        l.set_render_targets(std::slice::from_ref(&self.target), None);
        l.clear_render_target(&self.target, [n as f32; 4]);
        l.set_graphics_pipeline(&self.graphics, Topology::Triangles);
        l.set_graphics_binding(Some(self.vertices.clone()));
        // Not the stride of the layout: the draw takes the open form of its pipeline.
        l.set_vertex_buffer_sized(0, at(5), 96, 24);
        l.draw_instanced(3 * n, 1, 0, 0).unwrap();
        Rc::new(l)
    }

    /// Submits the list and lets go of it, as the title does.
    fn try_submit(&self, list: Rc<List>) -> Result<Weak<List>, String> {
        let done = self.host.backend.create_fence(0).unwrap();
        let lists = std::slice::from_ref(&list);
        self.host
            .execute_held(&(), &[&*list], Some(lists), &[], &[(&done, 1)])?;
        Ok(Rc::downgrade(&list))
    }

    fn submit(&self, list: Rc<List>) -> Weak<List> {
        self.try_submit(list).unwrap()
    }

    fn next(&self) -> Later {
        self.sent.try_recv().expect("a submission")
    }
}

/// Five submissions are handed over before the passes of the first are made. Meanwhile the title
/// lets go of its lists and of its memory and writes a descriptor again, and the host makes other
/// forms of the pipeline: each submission still has its own passes.
#[test]
fn passes_made_later_are_those_of_their_own_submission() {
    let s = Scene::new();
    let mut lists = Vec::new();
    for n in 1..=5 {
        let open = Some(Rc::new(()));
        s.host
            .met_strides
            .borrow_mut()
            .insert(&s.graphics, open.clone());
        lists.push(s.submit(s.list(n)));
        let slot = s.heap.start + 32 * u64::from(n % 2);
        let view = crate::descriptor::View::Constant(VA + 0x100 * u64::from(n), 256);
        crate::descriptor::record(slot, view);
        s.host.mirror(slot).unwrap();
    }
    let open = s.host.met_strides.borrow().forms.clone();
    s.host
        .met_strides
        .borrow_mut()
        .insert(&s.graphics, Some(Rc::new(())));
    s.host.memory.unmapped(VA as usize, s.memory.len());
    s.host.take_back();
    assert_eq!(s.host.held(), 5, "nothing is encoded yet");

    let sent: Vec<_> = (0..5).map(|_| s.next()).collect();
    let mut forms: Vec<_> = sent.iter().map(|l| l.then.2.last().unwrap()[0]).collect();
    let last = open[&(Rc::as_ptr(&s.graphics) as usize)]
        .1
        .as_deref()
        .unwrap();
    assert_eq!(forms.last(), Some(&(from_ref(last) as usize)));
    forms.sort_unstable();
    forms.dedup();
    assert_eq!(forms.len(), 5, "each draw had an open form of its own");
    for (gone, later) in sent.into_iter().enumerate() {
        let there = |list: &Weak<List>| list.upgrade().is_some();
        assert!(!lists[..gone].iter().any(there), "all read, but kept");
        assert!(lists[gone..].iter().all(there), "let go of too early");
        later.encode(Vec::new());
        s.host.take_back();
        assert_eq!(s.host.held(), 4 - gone);
    }
    assert_eq!(*s.host.backend.signalled.borrow(), [1; 5]);
}

/// A submission is only waited for where [`MOST`] are away, and then only the oldest.
#[test]
fn a_full_queue_waits_for_its_oldest_submission() {
    let s = Scene::new();
    let count = MOST as u32;
    let lists: Vec<_> = (1..=count).map(|n| s.submit(s.list(n))).collect();
    assert_eq!(s.host.held(), MOST, "nobody waited until here");
    let oldest = once_waited(vec![s.next()]);
    s.submit(s.list(1));
    oldest.check();
    assert_eq!(s.host.held(), MOST);
    let there = lists.iter().map(|list| list.upgrade().is_some());
    assert!(there.eq((0..MOST).map(|n| n > 0)));
    (0..MOST).for_each(|_| s.next().encode(Vec::new()));
    s.host.take_back();
    assert_eq!(s.host.held(), 0);
}

/// The end of the host waits for all that is still read.
#[test]
fn a_host_ends_only_once_its_submissions_are_encoded() {
    let s = Scene::new();
    let lists = [1, 2, 3].map(|n| s.submit(s.list(n)));
    let all = once_waited(vec![s.next(), s.next(), s.next()]);
    drop(s.host);
    all.check();
    assert!(lists.iter().all(|list| list.upgrade().is_none()));
}

/// So does a panic of the submitting thread once the encode thread has a submission.
#[test]
fn a_panic_behind_the_hand_over_waits_for_the_encode_thread() {
    let s = Scene::new();
    let waited = Rc::new(RefCell::new(None));
    let theirs = waited.clone();
    s.host.backend.later.replace(Some(Box::new(move |later| {
        theirs.replace(Some(once_waited(vec![later])));
        panic!("for the test");
    })));
    let list = s.list(1);
    let there = Rc::downgrade(&list);
    let submitted = catch_unwind(AssertUnwindSafe(|| s.try_submit(list)));
    assert!(submitted.is_err());
    waited.take().expect("handed over").check();
    assert!(there.upgrade().is_none());
}

/// Nothing of it was committed: its parts are the host's again, which makes its value writes itself.
#[test]
fn a_submission_that_never_committed_is_paid_at_once() {
    let s = Scene::new();
    s.host.backend.refuse_submits.set(true);
    let list = s.list(9);
    assert!(s.try_submit(list.clone()).is_err());
    assert_eq!(s.host.held(), 0);
    assert_eq!(Rc::strong_count(&list), 1);
    assert_eq!(s.memory[0x4900..0x4910], [[9; 8], [0; 8]].concat());
}

/// What the encode thread has no means for is made and encoded at once.
#[test]
fn a_clear_of_rectangles_stays_with_the_submitting_thread() {
    let s = Scene::new();
    s.host.backend.capture_passes.set(true);
    let mut l = List::default();
    let rect = ClearRect {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    };
    l.clear_render_target_rects(&s.target, [1.0; 4], &[rect]);
    s.submit(Rc::new(l));
    assert!(s.sent.try_recv().is_err());
    assert_eq!(s.host.backend.captured_passes.borrow().len(), 1);
    assert_eq!(s.host.held(), 0);
}

/// The copy between a depth texture and its twin is refused where the passes are made. The next use
/// plans it again, unless a later submission wrote one of the two: a copy would take that away.
#[test]
fn a_twin_copy_refused_late_is_planned_again_only_over_nothing_newer() {
    let s = Scene::new();
    let desc = TextureDesc {
        render_target: true,
        unordered_access: true,
        ..TextureDesc::d2(Format::D32Float, 16, 16)
    };
    let depth = s.host.texture(&desc).unwrap();
    let twin = Rc::new(Twin::new(&s.host.backend, &depth, &desc).unwrap());
    s.host.twins.borrow_mut().insert(101, Some(twin.clone()));
    twin.newer.set(twin::TWIN);
    let size = [16, 16, 1];
    for (written, newer) in [(false, twin::TWIN), (true, twin::DEPTH)] {
        let mut l = List::default();
        l.clear_render_target(&twin.planes[0].texture, [1.0; 4]);
        l.copy_texture_region(&depth, 0, 0, [0; 3], size, &s.target, 0, 0, [0; 3]);
        s.submit(Rc::new(l));
        assert_eq!(twin.newer.get(), twin::BOTH, "a copy was planned");
        let later = s.next();
        if written {
            let mut l = List::default();
            l.clear_depth(&depth, 0.5);
            s.submit(Rc::new(l));
        }
        // The clear, the copy of the twin, the copy of the texture.
        assert_eq!(later.then.0.len(), 3);
        later.encode(vec![1]);
        s.host.take_back();
        assert_eq!(twin.newer.get(), newer);
    }
    s.next().encode(Vec::new());
}

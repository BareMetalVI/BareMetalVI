//! `BAREMETAL_BLANK_SHARE`: textures whose title memory is still all zero show one common texture of zeros.
//!
//! The title places thousands of textures long before it streams anything into them. Each had a host texture of its own, 16 KiB
//! at least, that nothing had written yet. After [`AFTER`] frames without a byte those of one description (kind, format, size
//! and levels of the host texture) share the first one's; the others give theirs back.
//!
//! * Shared are only textures that title memory alone fills: no target, nothing viewed for unordered access, nothing the GPU was
//!   told to write, nothing that a resource object or another key shows too. Metal lets no shader write such a texture.
//! * All else about such a texture stays: it is probed and scanned as before, and its serial and hashes are its own.
//! * Before its first bytes are uploaded it gets a texture of its own ([`own`]), and its entries show that one before the
//!   submission's work ([`Title::show_filled`]), resident first. Work under way goes on reading zeros, never half an upload.
//! * What a command names itself, a copy or a present, asks [`Title::texture_of`], which gives it one at once.
//!
//! `verify` shares nothing: a thread reads what would be shared, and `blank_share_wrong` counts the textures that held
//! something though no upload and no write had been seen. `blank_named` counts those that the tables of a submission named.

use std::rc::Rc;
use std::sync::mpsc::{Receiver, TryRecvError};

use baremetal_backend::resources::{PresentBackend, ResourceBackend, TextureDesc};
use baremetal_core::fast_hash::{HashMap, HashSet};
use baremetal_core::switches::BLANK_SHARE;
use baremetal_metal::frame_time::{Metric, Timer, count, maximum};
use baremetal_metal::gfx::{Why, because};

use super::super::host::{DescriptorBackend, NativeHost};
use super::names::Mode;
use super::{DEPTH_STENCIL, RENDER_TARGET, Title, Tracked, UNORDERED_ACCESS, host_texture_bytes};

/// The frames for which a texture has been blank before it shares: most of those that are filled soon never do.
const AFTER: u64 = 60;
/// The blank textures looked at in a frame, and how many of them may change to the common texture: their entries are written again.
const LOOKS: usize = 256;
const AT_ONCE: usize = 32;
/// The textures `verify` reads together.
const READ: usize = 256;

/// What a texture was when it was looked at: its serial and its uploads.
type Generation = (u64, u64);

pub(in crate::native) struct BlankShare<T> {
    pub(super) mode: Mode,
    /// By description, the texture that all blank ones show; none with `verify`.
    common: HashMap<TextureDesc, Option<Rc<T>>>,
    /// The textures that share (with `verify`: would), and the bytes each has given back.
    sharing: HashMap<usize, (Generation, u64)>,
    /// shortcut: the first of a description gives nothing back, also after it got its own and the common one stays for others;
    /// to correct if there are ever more than some hundred descriptions.
    saved: u64,
    /// Since which frame a texture has been blank.
    since: HashMap<usize, (Generation, u64)>,
    /// Textures with bytes, whose entries show the common one until [`Title::show_filled`].
    to_show: Vec<usize>,
    /// The place in the list of blank textures ([`Title::blank_keys`]) looked at last.
    at: usize,
    frame: u64,
    /// To verify: what a thread reads, and those that work named while blank.
    look: Option<(Vec<(usize, Generation)>, Receiver<Vec<bool>>)>,
    named: HashSet<usize>,
    wrong: u64,
}

impl<T> Default for BlankShare<T> {
    fn default() -> Self {
        Self {
            mode: Mode::of(&BLANK_SHARE.value()),
            common: Default::default(),
            sharing: Default::default(),
            saved: 0,
            since: Default::default(),
            to_show: Vec::new(),
            at: 0,
            frame: 0,
            look: None,
            named: Default::default(),
            wrong: 0,
        }
    }
}

impl<T> BlankShare<T> {
    pub(super) fn on(&self) -> bool {
        self.mode == Mode::On
    }

    #[cfg(test)]
    pub(in crate::native) fn switch_on(&mut self) {
        self.mode = Mode::On;
    }

    /// Whether texture `key` shows the common one.
    pub(super) fn shares(&self, key: usize) -> bool {
        self.on() && self.sharing.contains_key(&key)
    }

    /// Texture `key` goes, or gets another host texture: nothing noted here holds for it any more.
    pub(super) fn forget(&mut self, key: usize) {
        if self.mode == Mode::Off {
            return;
        }
        if let Some((_, bytes)) = self.sharing.remove(&key) {
            self.saved -= bytes;
        }
        self.since.remove(&key);
        self.named.remove(&key);
        self.to_show.retain(|&k| k != key);
    }

    /// To verify: work names texture `key`.
    pub(super) fn note_named(&mut self, key: usize) {
        if self.mode == Mode::Verify && self.sharing.contains_key(&key) && self.named.insert(key) {
            count(Metric::BlankNamed, 1);
        }
    }

    /// What would be saved or is, for the memory report.
    pub(super) fn report(&self) -> String {
        format!(
            "{} share {} ({} MiB given back), {} of them named by work, {} wrong",
            self.sharing.len(),
            self.common.len(),
            self.saved >> 20,
            self.named.len(),
            self.wrong
        )
    }
}

/// Texture `t` (title texture `key`) is about to be written: it gets a host texture of its own, which holds zeros as the common one
/// does. Its entries go on showing that. `false`: there is none, so it must not be written.
pub(super) fn own<B: PresentBackend + DescriptorBackend>(
    host: &NativeHost<B>,
    share: &mut BlankShare<B::Texture>,
    live: &mut u64,
    key: usize,
    t: &mut Tracked<B>,
) -> bool {
    if !share.sharing.contains_key(&key) {
        return true;
    }
    if share.on() {
        let _own = Timer::new(Metric::BlankOwnMs);
        let Some(desc) = t.info.host_desc_without(t.dropped) else {
            return false;
        };
        let texture = match host.texture(&desc) {
            Ok(texture) => texture,
            Err(e) => {
                tracing::warn!(error = %e, ?desc, "no host texture for the first bytes of a blank one");
                return false;
            }
        };
        let bytes = bytes_of(host, &texture, &desc);
        *live = live.saturating_sub(t.host_bytes) + bytes;
        (t.texture, t.host_bytes) = (texture, bytes);
    }
    count(Metric::BlankOwn, 1);
    share.forget(key);
    if share.on() {
        share.to_show.push(key);
    }
    true
}

fn bytes_of<B: PresentBackend + DescriptorBackend>(
    host: &NativeHost<B>,
    texture: &B::Texture,
    desc: &TextureDesc,
) -> u64 {
    match host.backend.texture_bytes(texture) {
        0 => host_texture_bytes(desc),
        bytes => bytes,
    }
}

fn generation<B: ResourceBackend>(t: &Tracked<B>) -> Generation {
    (t.serial, t.uploads)
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// [`own`] for title texture `key`.
    pub(super) fn own_blank(&mut self, key: usize) -> bool {
        let Title {
            host,
            textures,
            blank_share,
            budget,
            ..
        } = self;
        textures
            .get_mut(&key)
            .is_none_or(|t| own(host, blank_share, &mut budget.live, key, t))
    }

    /// A command names texture `key` itself and may write it.
    pub(super) fn own_blank_at_once(&mut self, key: usize) {
        if self.blank_share.sharing.contains_key(&key)
            && self.own_blank(key)
            && self.blank_share.on()
        {
            self.blank_share.to_show.retain(|&k| k != key);
            self.show_own(&[key]);
        }
    }

    /// The entries of `keys` show the textures these have now, resident before.
    fn show_own(&mut self, keys: &[usize]) {
        let (slots, _why) = (self.make_grown_resident(keys), because(Why::Grown));
        for &key in keys {
            self.show_texture(key);
            count(Metric::BlankShareStale, self.host.stale_entries_of(key));
        }
        for slot in slots {
            self.free_slot(slot);
        }
    }

    /// Whether nothing but zeros from title memory ever came into texture `key`, and only its own entries show it.
    fn is_blank(&self, key: usize, t: &Tracked<B>) -> bool {
        t.blank && t.uploads > 0 && t.uploaded_mips == 0
            && !t.gpu_written && !t.barrier_owned
            && t.info.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) == 0
            && t.info.desc().is_some_and(|d| !d.format.is_depth())
            && !self.host.ever_unordered(key)
            && !self.full.contains(&key) && !self.grown.contains(&key) && !self.unloaded.contains(&key)
            && !self.shared.contains_key(&key) && !self.budget.alias_index.has_sharers(key)
            // The title's list and the host's: no work holds it.
            && Rc::strong_count(&t.texture) == 2
    }

    /// Texture `key` is read whole next, not by its parts: only then the GPU detiles it.
    #[cfg(test)]
    pub(in crate::native) fn forget_parts(&mut self, key: usize) {
        self.textures.get_mut(&key).unwrap().parts = Default::default();
    }

    /// Once a frame: some of the textures that have been blank for long enough share from now on.
    pub(in crate::native) fn share_blank(&mut self, frame: u64) {
        if self.blank_share.mode == Mode::Off || self.blank_share.frame == frame {
            return;
        }
        let _share = Timer::new(Metric::BlankShareMs);
        self.blank_share.frame = frame;
        if self.blank_share.mode == Mode::Verify {
            self.verify_blank();
        }
        let mut change = Vec::new();
        let listed = self.blank_keys.now().len();
        for _ in 0..LOOKS.min(listed) {
            if change.len() == AT_ONCE {
                break;
            }
            self.blank_share.at = (self.blank_share.at + 1) % listed;
            let key = self.blank_keys.now()[self.blank_share.at];
            if self.blank_share.sharing.contains_key(&key) {
                continue;
            }
            let Some(t) = self.textures.get(&key).filter(|t| self.is_blank(key, t)) else {
                continue;
            };
            // A late wake must fill the private copy its prepared entry already names.
            if self.rest_active && super::watch(|w| w.resting.contains_key(&key)) {
                continue;
            }
            let now = generation(t);
            let since = self.blank_share.since.entry(key).or_insert((now, frame));
            if since.0 != now {
                *since = (now, frame);
            }
            if frame.saturating_sub(since.1) < AFTER {
                continue;
            }
            let Some(desc) = t.info.host_desc_without(t.dropped) else {
                continue;
            };
            self.blank_share.since.remove(&key);
            let there = self.blank_share.common.get(&desc).cloned();
            let bytes = if there.is_some() { t.host_bytes } else { 0 };
            match there {
                // The first one's serves the others: nothing changes for it before it has bytes.
                None => {
                    let common = self.blank_share.on().then(|| t.texture.clone());
                    self.blank_share.common.insert(desc, common);
                }
                Some(Some(common)) => {
                    self.budget.live = self.budget.live.saturating_sub(bytes);
                    let t = self.textures.get_mut(&key).expect("looked at above");
                    (t.texture, t.host_bytes) = (common, 0);
                    change.push(key);
                }
                Some(None) => {}
            }
            self.blank_share.sharing.insert(key, (now, bytes));
            self.blank_share.saved += bytes;
            count(Metric::BlankShared, 1);
        }
        if !change.is_empty() {
            self.show_own(&change);
        }
        if frame % 256 == 0 {
            self.blank_share
                .common
                .retain(|_, texture| texture.as_ref().is_none_or(|t| Rc::strong_count(t) > 1));
        }
        maximum(Metric::BlankShareMb, self.blank_share.saved >> 20);
    }

    /// Reads some of the textures that would share, on a thread, and counts those that hold more than zeros though they are what
    /// they were when that began.
    fn verify_blank(&mut self) {
        if let Some((keys, answer)) = self.blank_share.look.take() {
            match answer.try_recv() {
                Ok(zeros) => {
                    count(Metric::BlankShareLooked, zeros.len() as u64);
                    for ((key, then), _) in keys.into_iter().zip(zeros).filter(|&(_, zeros)| !zeros)
                    {
                        let same = self
                            .textures
                            .get(&key)
                            .filter(|t| generation(t) == then && !t.gpu_written);
                        let Some(t) = same.filter(|_| self.blank_share.sharing.contains_key(&key))
                        else {
                            continue;
                        };
                        count(Metric::BlankShareWrong, 1);
                        self.blank_share.wrong += 1;
                        tracing::warn!(
                            texture = format!("{key:#x}"),
                            format = t.info.format,
                            w = t.info.width,
                            h = t.info.height,
                            flags = t.info.flags,
                            "a blank texture that would share holds something, and no write of it was seen"
                        );
                    }
                }
                Err(TryRecvError::Empty) => {
                    self.blank_share.look = Some((keys, answer));
                    return;
                }
                Err(TryRecvError::Disconnected) => {}
            }
        }
        let blank = self.blank_keys.now();
        let n = blank.len();
        let next = (0..READ.min(n)).map(|i| blank[(self.blank_share.at + i) % n]);
        let keys: Vec<_> = next
            .filter(|key| self.blank_share.sharing.contains_key(key))
            .filter_map(|key| {
                self.textures
                    .get(&key)
                    .filter(|t| !t.gpu_written)
                    .map(|t| (key, generation(t)))
            })
            .collect();
        if !keys.is_empty() {
            let answer = self
                .host
                .backend
                .look_for_zeros(keys.iter().map(|(key, _)| &*self.textures[key].texture));
            self.blank_share.look = Some((keys, answer));
        }
    }

    /// Before the work of a submission: the entries of the textures that got their first bytes show them.
    pub(super) fn show_filled(&mut self) {
        let keys = std::mem::take(&mut self.blank_share.to_show);
        if !keys.is_empty() {
            let _own = Timer::new(Metric::BlankOwnMs);
            self.show_own(&keys);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AFTER, Mode};
    use crate::native::host::mirror_tests::CoveredCopies;

    /// Two blank textures of one description, the second under the entry, after `frames` frames of `mode`.
    fn world(mode: Mode, frames: u64) -> (CoveredCopies, [usize; 2]) {
        let mut f = CoveredCopies::new();
        f.title.blank_share.mode = mode;
        fill(&mut f, 0, 0);
        let keys = [0, 0x4000].map(|at| f.place(at, 32));
        f.title.sync_dirty();
        f.show(keys[1]);
        for key in keys {
            let t = &f.title.textures[&key];
            assert!(t.blank && t.uploads == 1 && t.uploaded_mips == 0);
        }
        // The next one looked at is the first, so the entry has to change.
        f.title.blank_share.at = f
            .title
            .blank_keys
            .iter()
            .position(|&k| k == keys[1])
            .unwrap();
        (1..=frames).for_each(|frame| f.title.share_blank(frame));
        (f, keys)
    }

    /// The memory from word `from` on holds `value`.
    fn fill(f: &mut CoveredCopies, from: usize, value: u32) {
        f.memory[from..].fill(value);
    }

    fn texture(f: &CoveredCopies, key: usize) -> usize {
        *f.title.textures[&key].texture
    }

    fn entry(f: &CoveredCopies) -> usize {
        let heap = f.title.host.heaps.borrow()[0].clone();
        f.entry(&heap).0
    }

    #[test]
    fn blank_textures_share_one_once_they_stayed_blank() {
        for (mode, frames) in [(Mode::Off, 200), (Mode::Verify, 200), (Mode::On, AFTER)] {
            let (f, [a, b]) = world(mode, frames);
            assert!(
                texture(&f, a) != texture(&f, b) && entry(&f) == texture(&f, b),
                "nothing changes"
            );
        }
        let (alone, _) = world(Mode::Off, 0);
        let (f, [a, b]) = world(Mode::On, AFTER + 2);
        assert_eq!(
            (texture(&f, b), entry(&f)),
            (texture(&f, a), texture(&f, a)),
            "and the entry shows it"
        );
        let given = f.title.textures[&a].host_bytes;
        assert!(given > 0 && f.title.textures[&b].host_bytes == 0);
        assert_eq!(
            (f.title.blank_share.saved, f.title.budget.live),
            (given, alone.title.budget.live - given)
        );
        assert_eq!(f.title.host.stale_entries_of(b), 0);
    }

    /// The first bytes of one go into a texture of its own; its entry shows that before the work, not before it is loaded, and
    /// both are resident while work under way may read either. The other one goes on reading zeros.
    #[test]
    fn the_first_bytes_never_reach_the_common_texture() {
        let (mut f, [a, b]) = world(Mode::On, AFTER + 2);
        let common = texture(&f, a);
        f.title.host.backend.work.set(Some((7, 4)));
        f.title.host.backend.joins.take();
        fill(&mut f, 0x1000, 0x55);
        for batch in super::super::batches(f.title.jobs(vec![b])) {
            let prepared = super::super::prepare(&batch);
            f.title.sync_apply(prepared);
        }
        let own = texture(&f, b);
        assert!(
            own != common && entry(&f) == common,
            "loaded, not shown yet"
        );
        let uploads = f.title.host.backend.uploads.borrow().clone();
        assert!(
            uploads.iter().any(|u| u.0 == own && !u.3) && uploads.iter().all(|u| u.0 != common)
        );
        f.title.show_grown();
        assert_eq!((entry(&f), f.title.host.stale_entries_of(b)), (own, 0));
        let joins = f.title.host.backend.joins.take();
        let [join] = &joins[..] else {
            panic!("one commit: {joins:?}")
        };
        for texture in [common, own] {
            assert!(
                join.iter().any(|e| e.1 == texture),
                "{texture} is resident: {join:?}"
            );
        }
        assert_eq!((texture(&f, a), f.title.blank_share.saved), (common, 0));
        assert!(f.title.blank_share.shares(a) && !f.title.blank_share.shares(b));
    }

    /// The first one's own texture is the common one: it leaves that to the others, too.
    #[test]
    fn the_first_one_gets_another_as_well() {
        let (mut f, [a, b]) = world(Mode::On, AFTER + 2);
        let common = texture(&f, b);
        fill(&mut f, 0, 0x55);
        f.memory[0x1000..].fill(0);
        f.title.sync_textures();
        assert!(texture(&f, a) != common && texture(&f, b) == common && entry(&f) == common);
        assert!(
            f.title
                .host
                .backend
                .uploads
                .borrow()
                .iter()
                .all(|u| u.0 != common)
        );
    }

    /// What a command names itself may be written by the GPU: it has its own, shown, before the command gets it.
    #[test]
    fn a_command_never_gets_the_common_texture() {
        for written in [false, true] {
            let (mut f, [a, b]) = world(Mode::On, AFTER + 2);
            if written {
                f.title.gpu_written(b);
            }
            let named = *f.title.texture_of(b).unwrap();
            assert!(named != texture(&f, a) && named == texture(&f, b) && entry(&f) == named);
            assert!(f.title.textures[&b].host_bytes > 0 && f.title.blank_share.to_show.is_empty());
            (AFTER + 3..3 * AFTER).for_each(|frame| f.title.share_blank(frame));
            assert_eq!(
                f.title.blank_share.shares(b),
                !written,
                "what the GPU wrote never shares"
            );
        }
    }

    #[test]
    fn a_released_one_leaves_the_others_theirs() {
        for released in [0, 1] {
            let (mut f, keys) = world(Mode::On, AFTER + 2);
            let common = std::rc::Rc::downgrade(&f.title.textures[&keys[0]].texture);
            let live = f.title.textures[&keys[1 - released]].host_bytes;
            f.title.host.release_resource(keys[released]);
            f.title.texture_released(keys[released]);
            assert!(
                !f.title.blank_share.shares(keys[released])
                    && f.title.blank_share.shares(keys[1 - released])
            );
            assert_eq!(f.title.budget.live, live);
            assert!(released == 0 || f.title.blank_share.saved == 0);
            f.title.host.release_resource(keys[1 - released]);
            f.title.texture_released(keys[1 - released]);
            f.title.share_blank(1024);
            assert!(
                common.upgrade().is_none(),
                "the common one goes with the last"
            );
        }
    }

    #[test]
    fn verify_finds_what_holds_more_than_zeros() {
        for wrong in [false, true] {
            let (mut f, [_, b]) = world(Mode::Verify, 0);
            if wrong {
                let texture = texture(&f, b);
                f.title.host.backend.filled.borrow_mut().insert(texture);
            }
            (1..AFTER + 4).for_each(|frame| f.title.share_blank(frame));
            f.title.blank_share.note_named(b);
            assert_eq!(
                (
                    f.title.blank_share.wrong > 0,
                    f.title.blank_share.named.len()
                ),
                (wrong, 1)
            );
            assert_eq!(f.title.blank_share.sharing.len(), 2);
        }
    }
}

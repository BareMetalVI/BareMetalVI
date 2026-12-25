//! `BAREMETAL_TEXTURE_AT_USE`: small linear textures that the title's CPU writes again are compared with
//! title memory whole at each `ExecuteCommandLists`, on the thread that calls it.
//!
//! A host texture is a copy. That the CPU has written one again is found by samples, once a frame, and
//! only while the texture is hot; a cold one waits for the scanner, whose round takes many seconds in the
//! world. What its CPU draws every frame the title keeps in three copies, one for each frame the GPU may be
//! at. The occluders' depth picture is one (128x72 and its levels; the culling's depth pyramid takes it in):
//! in a still view it stops changing and goes cold, so after a cut each copy showed the last view's
//! occluders until the scanner got there, and what stands far away was culled in one or two of three frames.
//!
//! What a submission reads the title has written before it calls `ExecuteCommandLists`, and it writes that
//! copy again only once the GPU is past the work. So a comparison inside the call sees the finished picture,
//! whichever way the work names the texture (a table, a heap index), and costs the submit thread only the
//! upload: a changed texture gets the mark the scanner gives, which the submission takes before its work.
//! The first time a texture is written again is still found the old way.
//!
//! What was not written for a while and never often, each frame's first call looks at alone. So all of them can
//! stay listed, thousands on a road, and the picture of a car that has just come near is not lost for them.
//!
//! `verify` leaves the copies as they are without the switch and logs those a submission's tables name that
//! are not what memory holds, and those whose memory changed between their submission and the next frame.
//! `check` does both: it must log no listed texture for a program that reads it. (Both go by the range a
//! table declares, and a program may read less of it.)

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

use baremetal_backend::resources::ResourceBackend;
use baremetal_core::fast_hash::HashMap;
use baremetal_formats::texture::Swizzle;
use baremetal_metal::frame_time::{Metric, count};
use baremetal_metal::metal::Metal;

use super::super::content_hash::Hash;
use super::super::glue::{Lists, presents};
use super::{FastMap, Title, Tracked, UNORDERED_ACCESS, WATCH, Watch, Watched, probe_hash, watch, watch_in};

/// Guess: what a CPU draws every frame is linear and small. (All the title's linear textures are.)
const SMALL: usize = 64 << 10;
/// Guess: uploads from which on every call looks at a texture, also while it rests: the occluders have hundreds.
const OFTEN: u64 = 64;
/// Guess: the frames after its last upload in which every call looks at a texture.
const LATELY: u64 = 64;
/// Bytes listed at most, which a frame reads once: 0.6 ms from the cache. shortcut: what a full list loses is left
/// to the scanner again, to be raised when `texture_at_use_out` counts.
const MOST: usize = 16 << 20;

/// Whether the textures are compared and renewed, and whether old copies read are logged.
fn mode() -> (bool, bool) {
    static MODE: OnceLock<(bool, bool)> = OnceLock::new();
    *MODE.get_or_init(|| match &*baremetal_core::switches::TEXTURE_AT_USE.value() {
        "1" => (true, false),
        "verify" => (false, true),
        "check" => (true, true),
        _ => (false, false),
    })
}

fn small_linear<B: ResourceBackend>(t: &Tracked<B>) -> bool {
    let info = &t.info;
    info.layout.desc.swizzle == Swizzle::LINEAR && info.size <= SMALL
        && !info.render_target() && info.flags & UNORDERED_ACCESS == 0 && !t.kept_from_memory()
}

/// The copy `t` was filled from memory.
pub(super) fn uploaded<B: ResourceBackend>(key: usize, t: &Tracked<B>) {
    if mode() != (false, false) {
        watch(|w| list(w, presents(), key, t));
    }
}

/// Lists `t` if its memory was written again since its first upload.
fn list<B: ResourceBackend>(w: &mut Watch, now: u64, key: usize, t: &Tracked<B>) {
    if t.uploads >= 2 && small_linear(t) {
        w.rewritten.insert(key, (t.info.size, t.uploads, now));
    }
}

/// A full list loses what was written longest ago.
fn trim(listed: &mut FastMap<usize, (usize, u64, u64)>) {
    let mut bytes: usize = listed.values().map(|r| r.0).sum();
    if bytes <= MOST {
        return;
    }
    let mut oldest: Vec<_> = listed.iter().map(|(&key, r)| (r.2, key, r.0)).collect();
    oldest.sort_unstable();
    for (_, key, size) in oldest {
        if bytes <= MOST {
            break;
        }
        listed.remove(&key);
        bytes -= size;
        count(Metric::TextureAtUseOut, 1);
    }
}

/// The title is about to submit work.
pub(in crate::native) fn submitting() {
    thread_local!(static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) });
    let (renew, look) = mode();
    if renew || look {
        let [compared, bytes, renewed] = BUF.with_borrow_mut(|buf| compare(&WATCH, presents(), renew, buf));
        count(Metric::TextureAtUse, compared);
        count(Metric::TextureAtUseKib, bytes >> 10);
        count(Metric::TextureRenewed, renewed);
    }
}

/// Reads the listed textures, in the first call of frame `now` all of them and then those written lately or often.
/// To `renew` them, marks those that are not what was last read of them. How many were read, their bytes, and how
/// many were marked.
///
/// Unlike the scanner it does not ask whether a submission has read one meanwhile: that may have been before
/// the title was done writing, and what is read here is what the work about to be submitted has to see.
fn compare(watched: &Watched, now: u64, renew: bool, buf: &mut Vec<u8>) -> [u64; 3] {
    let listed: Vec<_> = watch_in(watched, |w| {
        let all = std::mem::replace(&mut w.looked, now) != now;
        if all {
            trim(&mut w.rewritten);
        }
        w.rewritten.iter().filter_map(|(&key, &(_, uploads, written))| {
            if !all && uploads < OFTEN && written + LATELY < now {
                return None;
            }
            Some((key, *w.entries.get(&key)?, w.pools.get(&key).cloned(), w.partial.contains(&key), w.seen.get(&key).copied()))
        }).collect()
    });
    let mut done = [0; 3];
    for (key, entry, pool, partial, seen) in listed {
        let (at, size, ..) = entry;
        let hash = probe_hash(pool.as_deref(), at, size, None, true, partial, buf);
        done[0] += 1;
        done[1] += size as u64;
        done[2] += u64::from(renew && seen != Some(hash) && watch_in(watched, |w| {
            w.entries.get(&key) == Some(&entry) && w.seen.insert(key, hash) != Some(hash) && w.dirty.insert(key)
        }));
    }
    done
}

/// To verify.
#[derive(Default)]
struct Look {
    present: u64,
    /// What memory held of each texture that this present's submissions read.
    read: HashMap<usize, Hash>,
    /// The uploads of each texture when last looked at, and since which present they are that many.
    copied: HashMap<usize, (u64, u64)>,
}

impl Title<Metal> {
    /// To verify: the submission of `lists` has its textures and is about to get its work.
    pub(in crate::native) fn log_old_copies(&self, lists: &Lists) {
        static LOOK: Mutex<Option<Look>> = Mutex::new(None);
        if !mode().1 {
            return;
        }
        let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
        let look = look.get_or_insert_default();
        let (pools, present, mut buf) = (self.host.memory(), presents(), Vec::new());
        let mut now = |t: &Tracked<Metal>| probe_hash(Some(&pools), t.info.memory as usize, t.info.size, None, true, t.partial, &mut buf);
        let name = |key: usize, t: &Tracked<Metal>| {
            let (i, listed) = (&t.info, watch(|w| w.rewritten.contains_key(&key)));
            let levels = i.layout.mips.len();
            format!("{:#x} f{} {}x{}, levels {levels}, bytes {}, listed {listed}", i.memory as usize, i.format, i.width, i.height, i.size)
        };
        if std::mem::replace(&mut look.present, present) != present {
            for (key, hash) in look.read.drain() {
                if let Some(t) = self.textures.get(&key).filter(|t| now(t) != hash) {
                    count(Metric::TextureWrittenLate, 1);
                    tracing::info!(present, "texture written after the submission that reads it: {}", name(key, t));
                }
            }
        }
        for (key, programs) in super::super::list_local::placed_readers(self, lists) {
            let key = self.owner_of(key);
            let Some(t) = self.textures.get(&key).filter(|t| t.last.is_some() && small_linear(t)) else { continue };
            let copied = look.copied.entry(key).or_insert((t.uploads, present));
            if copied.0 != t.uploads {
                *copied = (t.uploads, present);
            }
            let hash = now(t);
            let first = look.read.insert(key, hash).is_none();
            if t.last != Some(hash) {
                count(Metric::TextureOldRead, 1);
                if first {
                    let (age, hot) = (present - copied.1, t.hot_until != 0);
                    tracing::info!(present, age, hot, uploads = t.uploads, ?programs, "old texture copy read: {}", name(key, t));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::content_hash;
    use super::super::super::memory::{PoolInfo, PoolObserver};
    use super::super::{TextureInfo, placed_key};
    use super::*;
    use crate::native::host::mirror_tests::CoveredCopies;
    use baremetal_formats::texture::{Desc, Dimension, Layout};

    /// The title's CPU draws its occluders into three pictures in turns. In a still view they go cold. After a cut
    /// the work of the next frames reads the last view's without the comparison, and its own with it.
    #[test]
    fn three_pictures_drawn_in_turns_are_new_after_a_cut() {
        const WORDS: usize = SMALL / 4;
        let mut memory = vec![7u32; 3 * WORDS];
        let mut f = CoveredCopies::new();
        watch(|w| w.rewritten.clear()); // other tests fill it when the switch is on
        let pool = PoolInfo { id: 2, base: memory.as_ptr() as usize, len: 3 * SMALL, memory_entry: None };
        f.title.host.memory.mapped(pool.base, pool.len, &pool, 0);
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 128, height: 72, depth: 1, mips: 7,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR,
        }).unwrap();
        let size = layout.size as usize;
        assert!(size <= SMALL);
        let keys = [0, 1, 2].map(|i| {
            let at = (pool.base + i * SMALL) as u64;
            let key = placed_key(at, &[128; 14]);
            let info = TextureInfo {
                dimension: Dimension::Tex2d, format: 41, width: 128, height: 72, depth_or_layers: 1, flags: 0,
                layout: layout.clone(), memory: at as *const u8, size,
            };
            f.title.placed_view(at, key, 2, info, 0, true);
            key
        });
        // One word, between the samples by which a hot texture is probed.
        let mut draw = |i: usize, depth: u32| {
            memory[i * WORDS + 128 * 50] = depth;
            content_hash::hash(&memory[i * WORDS..][..size / 4].iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>())
        };
        let listed = |key| watch(|w| w.rewritten.contains_key(&key));

        f.title.sync_dirty();
        for n in 0..9 {
            let i = n % 3;
            watch(|w| list(w, 0, keys[i], &f.title.textures[&keys[i]]));
            assert_eq!(listed(keys[i]), n >= 3, "from the first time it was written again");
            let drawn = draw(i, n as u32);
            watch(|w| w.dirty.insert(keys[i]));
            f.title.sync_dirty();
            assert_eq!(f.title.textures[&keys[i]].last, Some(drawn));
        }

        f.title.hot_keys.clear();
        for key in keys {
            f.title.textures.get_mut(&key).unwrap().hot_until = 0;
        }
        // The scanner does not get to them: in the world it takes seconds.
        let entries = watch(|w| {
            w.dirty.clear();
            keys.map(|k| w.entries.remove(&k).unwrap())
        });
        let mut buf = Vec::new();
        for i in 0..3 {
            let drawn = draw(i, 100);
            f.title.sync_dirty();
            assert_ne!(f.title.textures[&keys[i]].last, Some(drawn), "frame {i} reads the last view's");
        }
        for i in 0..3 {
            let drawn = draw(i, 200);
            watch(|w| w.entries.insert(keys[i], entries[i]));
            assert_eq!(compare(&WATCH, 1, false, &mut buf), [i as u64 + 1, (i as u64 + 1) * size as u64, 0], "to look only");
            compare(&WATCH, 1, true, &mut buf);
            f.title.sync_dirty();
            assert_eq!(f.title.textures[&keys[i]].last, Some(drawn), "frame {i} reads its own");
        }

        // At rest a frame's first call looks at them, and every call at one written again.
        for key in keys {
            watch(|w| list(w, 0, key, &f.title.textures[&key])); // with the switch on, an upload listed it at a frame of its own
        }
        let rest = LATELY + 1;
        let mut looks = |now| [(); 2].map(|()| compare(&WATCH, now, false, &mut buf)[0]);
        assert_eq!([looks(rest - 1), looks(rest)], [[3, 3], [3, 0]]);
        watch(|w| list(w, rest, keys[0], &f.title.textures[&keys[0]]));
        assert_eq!(looks(rest + 1), [3, 1]);

        // On a road the list is full of what was written far more often. The second write of what has just come near is seen
        // all the same, and what was written longest ago makes room.
        let other = |n: usize| usize::MAX - n;
        watch(|w| {
            w.rewritten.clear();
            w.rewritten.extend((0..MOST / SMALL).map(|n| (other(n), (SMALL, u64::MAX, n as u64))));
        });
        let now = (MOST / SMALL) as u64;
        f.title.textures.get_mut(&keys[1]).unwrap().uploads = 2;
        watch(|w| list(w, now, keys[1], &f.title.textures[&keys[1]]));
        let drawn = draw(1, 300);
        assert_eq!(compare(&WATCH, now + 1, true, &mut buf), [1, size as u64, 1]);
        f.title.sync_dirty();
        assert_eq!(f.title.textures[&keys[1]].last, Some(drawn));
        assert_eq!([other(0), other(1), keys[1]].map(listed), [false, true, true]);

        watch(|w| w.released(keys[1]));
        assert!(!listed(keys[1]));
        watch(|w| w.rewritten.clear());
    }
}

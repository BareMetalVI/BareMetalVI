//! `BAREMETAL_TRACE_LATE_CAUSE=1`: why commands of a submission read their tables again, and what that changed.
//!
//! The tables of a submission are read once, at its start. When title memory is mapped, a resource or a buffer over several
//! pools is made, or an entry is written while its commands are prepared, every command behind reads its tables again
//! ([`Check::sync_tables`], `slot_late`). One line a submission says what moved, between which programs, and which entries
//! differ after the second read. An entry that such a look took from its reader may be put right before the submission runs
//! ([`NativeHost::keep_typed_views`]), so what is lost is told at the end.
use super::quick_run::TypedReads;
use super::*;
use std::collections::BTreeMap;

/// Of a longer tail only what moved and what was lost is written out.
const SHORT: usize = 64;
/// So many of each are written out.
const SHOWN: usize = 48;

/// An entry's words, and who writes it.
type Entry = (Option<Words>, &'static str);

#[derive(Default)]
pub(super) struct Late {
    /// What the tables were last read under, and the program of the last command that found them covered.
    under: Option<table_clean::Dependencies>,
    before: String,
    moved: Vec<String>,
    programs: Vec<String>,
    commands: usize,
    changes: usize,
    changed: Vec<String>,
    /// Those that showed a texture or texels, which an earlier command may read, and did not after a look, by heap and place.
    lost: BTreeMap<(u64, usize), Lost>,
}

struct Lost {
    look: usize,
    behind: String,
    entry: String,
    /// Else it showed a texture, and nothing here knows who reads those.
    texels: bool,
    reader: Option<String>,
}

fn name(binding: Option<&Binding>) -> String {
    binding.map_or_else(|| "none".into(), |b| b.name.to_string())
}

impl Late {
    /// For the submission being prepared, with the switch on.
    pub(super) fn new() -> Option<Box<Self>> {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| baremetal_core::switches::TRACE_LATE_CAUSE.on());
        ON.then(Box::default)
    }

    /// A command finds its tables covered.
    pub(super) fn covered<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, binding: Option<&Binding>) {
        self.under = host.clean_tables.covered.get();
        self.before = name(binding);
        host.clean_tables.uncovered.set(None);
    }

    /// A command is about to read its tables again; what they hold goes to [`Self::done`].
    pub(super) fn look<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, root: &[Option<Root<B>>], binding: Option<&Binding>) -> Vec<Entry> {
        self.commands += 1;
        self.moved(host);
        self.programs.push(name(binding));
        let mut entries = Vec::new();
        each_entry(host, root, binding, |_, _, _, entry| entries.push(entry));
        entries
    }

    pub(super) fn done<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, root: &[Option<Root<B>>], binding: Option<&Binding>, before: Vec<Entry>) {
        let mut before = before.into_iter();
        each_entry(host, root, binding, |slot, heap, index, now| {
            let Some(was) = before.next().filter(|was| *was != now) else { return };
            self.changes += 1;
            let lost = shows(was) && !shows(now);
            if !lost && self.changed.len() >= SHOWN { return }
            let behind = self.programs.iter().rev().nth(1).unwrap_or(&self.before).clone();
            let view = host.address_words(host.entry_view_of(heap, index).as_ref());
            let entry = format!("table {slot} entry {index} view {view:x?}: {was:x?} -> {now:x?}");
            if lost {
                let texels = was.0.is_some_and(|words| words[0] != 0);
                self.lost.insert((heap.start, index), Lost { look: self.commands, behind, entry, texels, reader: None });
            } else {
                self.changed.push(format!("#{} behind {behind}: {entry}", self.commands));
            }
        });
    }

    /// Once the submission is ready to run: leaves in `lost` what one of its `commands` still reads and no longer finds.
    /// Returns how many entries show texels again, and how many none of the commands reads as typed.
    fn settle<'a, B: DescriptorBackend + 'a>(
        &mut self, host: &NativeHost<B>, commands: impl Iterator<Item = (&'a [Option<Root<B>>], Option<&'a Binding>)>,
    ) -> (usize, usize) {
        let taken = self.lost.len();
        let heaps = host.heaps.borrow();
        self.lost.retain(|&(start, index), _| {
            heaps.iter().find(|heap| heap.start == start).is_none_or(|heap| !shows(entry_now(host, heap, index)))
        });
        let kept = taken - self.lost.len();
        if self.lost.is_empty() { return (kept, 0) }
        for (root, binding) in commands {
            let typed = TypedReads::of(binding);
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(heap, first)) = r else { continue };
                let span = NativeHost::table_span(heap, slot, *first, binding);
                for (&(_, index), lost) in self.lost.range_mut((heap.start, span.start)..(heap.start, span.end)) {
                    if lost.reader.is_none() && (binding.is_none() || typed.table(slot, *first).wants(index)) {
                        lost.reader = Some(name(binding));
                    }
                }
            }
        }
        let still = self.lost.len();
        self.lost.retain(|_, lost| !lost.texels || lost.reader.is_some());
        (kept, still - self.lost.len())
    }

    /// Notes what has changed since the last command.
    fn moved<B: DescriptorBackend>(&mut self, host: &NativeHost<B>) {
        let now = host.batch_dependencies();
        let was = self.under.replace(now);
        let mut say = |what: String| {
            if self.moved.len() < SHOWN {
                self.moved.push(format!("#{}: {what}", self.commands));
            }
        };
        let Some(was) = was else { return say("the tables were not covered".into()) };
        if let Some((heap, first, end)) = host.clean_tables.uncovered.take() {
            say(format!("entries {first}..{end} of the heap at {heap:#x} written"));
        }
        if now.memory != was.memory {
            match host.memory.changed_since(was.memory) {
                Some(ranges) => ranges.iter().for_each(|&(a, b)| say(format!("mapping: {}", host.describe_title(a as u64, b - a)))),
                None => say("more mappings than are kept".into()),
            }
        }
        if now.resources != was.resources {
            say(format!("{} changes of resources", now.resources - was.resources));
            let resources = host.resources.borrow();
            for (key, _) in host.resource_versions.borrow().iter().filter(|v| *v.1 > was.resources) {
                say(match resources.get(key) {
                    Some(Res::Buffer(addr, len)) => format!("buffer {key:#x} at {addr:#x}+{len:#x}"),
                    Some(Res::Texture(t)) => format!("texture {key:#x} of {} bytes", host.backend.texture_bytes(t)),
                    None => format!("{key:#x} gone"),
                });
            }
        }
        for (at, s) in host.spans.borrow().iter().filter(|s| s.1.version > was.spans) {
            say(format!("span {:#x}+{:#x} of {} pieces", at.0, at.1, s.layout.len()));
        }
    }

    pub(super) fn report<B: DescriptorBackend>(mut self, host: &NativeHost<B>, lists: &[&NativeList<B>], submission: u64) {
        if self.commands == 0 {
            return;
        }
        let (kept, unread) = self.settle(host, host.table_commands(lists));
        let lost: Vec<_> = self.lost.values().take(SHOWN).map(|lost| {
            let reader = lost.reader.as_deref().unwrap_or("unknown");
            format!("#{} behind {}, read by {reader}: {}", lost.look, lost.behind, lost.entry)
        }).collect();
        let short = self.commands <= SHORT;
        tracing::info!(
            present = crate::native::glue::presents(), submission, commands = self.commands, before = self.before, moved = ?self.moved, changes = self.changes, kept, unread, ?lost,
            programs = ?if short { self.programs } else { Vec::new() }, changed = ?if short { self.changed } else { Vec::new() },
            "tables read again"
        );
    }
}

/// Whether a shader finds a texture or texels there when the submission runs.
fn shows((words, by): Entry) -> bool {
    !by.starts_with("gpu") && words.is_some_and(|words| words[1] != 0)
}

fn entry_now<B: DescriptorBackend>(host: &NativeHost<B>, heap: &NativeHeap<B>, index: usize) -> Entry {
    (host.backend.argument_words(&heap.heap, index), heap.guest.borrow().written_by(index))
}

/// Every entry that a look at these tables covers, in order.
fn each_entry<B: DescriptorBackend>(host: &NativeHost<B>, root: &[Option<Root<B>>], binding: Option<&Binding>, mut f: impl FnMut(usize, &NativeHeap<B>, usize, Entry)) {
    for (slot, r) in root.iter().enumerate() {
        let Some(Root::Table(heap, first)) = r else { continue };
        for index in NativeHost::table_span(heap, slot, *first, binding) {
            f(slot, heap, index, entry_now(host, heap, index));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::mirror_tests::{Recording, constant_views};
    use super::*;
    use crate::descriptor::{View, forget, record};
    use crate::native::memory::{PoolInfo, PoolObserver as _};

    /// A mapping made and entries written between two commands: the second one is late, by that mapping, and the entries are
    /// named with their words of before and after. Of those that showed texels only one is lost: the other shows them again.
    #[test]
    fn a_late_look_names_what_moved_and_what_it_changed() {
        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::Off;
        // With it no command is late by a mapping that no slot shows.
        host.slots.keep = false;
        host.slots.hold.mode = PrepMode::Off;
        host.backend.capture_details.set(true);
        let mut slots = [0u32; 8 * 32];
        let heap = constant_views(&host, &mut slots);
        let root = [Some(Root::Table(heap.clone(), 0))];
        let (key, typed, again) = (heap.start as usize, heap.start + 5 * 32, heap.start + 6 * 32);
        host.register_buffer(key, 0x7000_0C04, 64);
        let mut srv = [0; 10];
        (srv[0], srv[1], srv[6]) = (41, 1, 4);
        record(typed, View::Shader(key, Some(srv)));
        record(again, View::Shader(key, Some(srv)));
        let _scope = host.clean_tables.begin(true);
        let mut check = Check { late: Some(Box::default()), ..Check::default() };
        check.sync_tables(&host, &root, None);
        assert_eq!(check.late.take().unwrap().moved, ["#1: the tables were not covered"]);

        check.late = Some(Box::default());
        host.materialize_typed_buffers(&root, None, None);
        host.clean_tables.cover(host.batch_dependencies());
        check.sync_tables(&host, &root, None);
        assert_eq!(check.late.as_ref().unwrap().commands, 0);
        let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
        host.memory.mapped(0x9000_0000, 0x1000, &pool, 0);
        record(heap.start + 2 * 32, View::Constant(0x7000_2800, 16));
        record(typed, View::Constant(0x7000_0C04, 16));
        record(again, View::Constant(0x7000_0C04, 16));
        check.sync_tables(&host, &root, None);
        let mut late = check.late.take().unwrap();
        assert_eq!((late.commands, late.changes, late.moved.len()), (1, 3, 1), "{:?} {:?}", late.moved, late.changed);
        assert_eq!(late.lost.keys().map(|at| at.1).collect::<Vec<_>>(), [5, 6]);
        assert!(late.lost.values().all(|lost| lost.look == 1 && lost.behind == "none" && lost.texels));
        assert!(late.moved[0].starts_with("#1: mapping: title 0x90000000+4096 "), "{:?}", late.moved);
        assert!(late.changed[0].starts_with("#1 behind none: table 0 entry 2 "), "{:?}", late.changed);

        record(again, View::Shader(key, Some(srv)));
        host.memory.mapped(0x9000_1000, 0x1000, &pool, 0);
        check.sync_tables(&host, &root, None);
        host.materialize_typed_buffers(&root, None, None);
        assert_eq!(late.settle(&host, [(&root[..], None)].into_iter()), (1, 0));
        assert!(late.lost.len() == 1 && late.lost[&(heap.start, 5)].reader.is_some());
        late.lost.values_mut().for_each(|lost| lost.reader = None);
        let reads_none = Binding::default();
        assert_eq!(late.settle(&host, [(&root[..], Some(&reads_none))].into_iter()), (0, 1));
        assert!(late.lost.is_empty());
        forget(key);
    }
}

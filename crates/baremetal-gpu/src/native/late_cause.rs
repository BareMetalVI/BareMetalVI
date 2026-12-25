//! `BAREMETAL_TRACE_LATE_CAUSE=1`: why commands of a submission read their tables again, and what that changed.
//!
//! The tables of a submission are read once, at its start. When title memory is mapped, a resource or a buffer over several
//! pools is made, or an entry is written while its commands are prepared, every command behind reads its tables again
//! ([`Check::sync_tables`], `slot_late`). One line a submission says what moved, between which programs, and which entries
//! differ after the second read.
use super::*;

/// So many commands of a submission are compared; a longer tail is only counted.
const LOOKS: usize = 64;
/// So many changed entries are written out.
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
        if self.commands > LOOKS {
            return Vec::new();
        }
        self.programs.push(name(binding));
        let mut entries = Vec::new();
        each_entry(host, root, binding, |_, _, _, entry| entries.push(entry));
        entries
    }

    pub(super) fn done<B: DescriptorBackend>(&mut self, host: &NativeHost<B>, root: &[Option<Root<B>>], binding: Option<&Binding>, before: Vec<Entry>) {
        if before.is_empty() {
            return;
        }
        let mut before = before.into_iter();
        each_entry(host, root, binding, |slot, heap, index, now| {
            let Some(was) = before.next().filter(|was| *was != now) else { return };
            self.changes += 1;
            if self.changed.len() < SHOWN {
                let view = host.address_words(host.entry_view_of(heap, index).as_ref());
                self.changed.push(format!("#{} table {slot} entry {index} view {view:x?}: {was:x?} -> {now:x?}", self.commands));
            }
        });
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

    pub(super) fn report(self, submission: u64) {
        if self.commands == 0 {
            return;
        }
        let short = self.commands <= LOOKS;
        tracing::info!(
            present = crate::native::glue::presents(), submission, commands = self.commands, before = self.before, moved = ?self.moved, changes = self.changes,
            programs = ?if short { self.programs } else { Vec::new() }, changed = ?if short { self.changed } else { Vec::new() },
            "tables read again"
        );
    }
}

/// Every entry that a look at these tables covers, in order.
fn each_entry<B: DescriptorBackend>(host: &NativeHost<B>, root: &[Option<Root<B>>], binding: Option<&Binding>, mut f: impl FnMut(usize, &NativeHeap<B>, usize, Entry)) {
    for (slot, r) in root.iter().enumerate() {
        let Some(Root::Table(heap, first)) = r else { continue };
        for index in NativeHost::table_span(heap, slot, *first, binding) {
            let by = heap.guest.borrow().written_by(index);
            f(slot, heap, index, (host.backend.argument_words(&heap.heap, index), by));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::mirror_tests::{Recording, constant_views};
    use super::*;
    use crate::native::memory::{PoolInfo, PoolObserver as _};

    /// A mapping made and an entry written between two commands: the second one is late, by that mapping, and the entry is
    /// named with its words of before and after.
    #[test]
    fn a_late_look_names_what_moved_and_what_it_changed() {
        let mut host = NativeHost::new(Recording::default());
        host.guest_mode = PrepMode::Off;
        let mut slots = [0u32; 8 * 32];
        let heap = constant_views(&host, &mut slots);
        let root = [Some(Root::Table(heap.clone(), 0))];
        let _scope = host.clean_tables.begin(true);
        let mut check = Check { late: Some(Box::default()), ..Check::default() };
        check.sync_tables(&host, &root, None);
        assert_eq!(check.late.take().unwrap().moved, ["#1: the tables were not covered"]);

        check.late = Some(Box::default());
        host.clean_tables.cover(host.batch_dependencies());
        check.sync_tables(&host, &root, None);
        assert_eq!(check.late.as_ref().unwrap().commands, 0);
        let pool = PoolInfo { id: 1, base: 0x3000_0000, len: 65536, memory_entry: None };
        host.memory.mapped(0x9000_0000, 0x1000, &pool, 0);
        crate::descriptor::record(heap.start + 2 * 32, crate::descriptor::View::Constant(0x7000_2800, 16));
        check.sync_tables(&host, &root, None);
        let late = check.late.take().unwrap();
        assert_eq!((late.commands, late.changes, late.moved.len()), (1, 1, 1), "{:?} {:?}", late.moved, late.changed);
        assert!(late.moved[0].starts_with("#1: mapping: title 0x90000000+4096 "), "{:?}", late.moved);
        assert!(late.changed[0].starts_with("#1 table 0 entry 2 "), "{:?}", late.changed);
    }
}

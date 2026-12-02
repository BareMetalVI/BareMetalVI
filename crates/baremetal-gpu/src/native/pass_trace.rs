//! The pass trace's submission half (`BAREMETAL_TRACE_PASSES`; `glue::pass_note` writes the `PASS`
//! notes while the title records): which note of a command was made when its work ran, and which
//! of the table entries its `PASS` line listed read differently when the submission queued the
//! work, as the `PASSSUB` line. #890: both were scans before — a submission read the whole list of
//! notes for every command, and the whole note for every entry, which cost the trace windows a
//! quarter of the CPU — so the notes are indexed once per list here, and the note parsed once per
//! command.

#[cfg(any(test, target_os = "macos"))]
use std::collections::{HashMap, HashSet};

/// The pass trace's notes of work that ran (`out="ran"`), by the command they note: the first
/// such note of each command, which is what `NativeHost::pass_at_submit` acted on when it scanned
/// the list's notes for every command (#890). Built once per list at submission, when its window
/// is open; a list recorded outside it holds no notes, so the map is empty.
#[cfg(any(test, target_os = "macos"))]
pub(super) fn ran_notes(notes: &[(usize, String)]) -> HashMap<usize, &str> {
    let mut ran: HashMap<usize, &str> = HashMap::with_capacity(notes.len());
    for (at, n) in notes {
        if n.contains("out=\"ran") && !ran.contains_key(at) {
            ran.insert(*at, n.as_str());
        }
    }
    ran
}

/// The entries (`<slot>.<index>=<view>`) of `now` (at submission) that read otherwise than in
/// `note` (at recording), and those whose mirror is still not current (`:mir=`, see
/// `host::mirror_note`). Only the mirror note changing does not count: entries are mirrored when
/// the work is submitted.
#[cfg(any(test, target_os = "macos"))]
pub(super) fn changed_entries<'a>(
    note: &str,
    now: impl Iterator<Item = &'a String>,
) -> Vec<&'a String> {
    // The note is parsed once (#890), not scanned for every entry.
    let recorded = recorded_entries(note);
    now.filter(|e| e.contains(":mir=") || !recorded.contains(e.as_str()))
        .collect()
}

/// What `note`'s recorded entries are, as a set: every quoted span of the line — a recorded entry
/// holds no quote (`glue::pass_note` builds it of formats and hex), so each entry is one span —
/// with a mirror note's suffix (`:mir=none`, `:mir=stale`) taken off, so an entry recorded in any
/// mirror state matches the same entry at submission. A span kept whole, a prefix of an entry is
/// not that entry.
#[cfg(any(test, target_os = "macos"))]
fn recorded_entries(note: &str) -> HashSet<&str> {
    note.split('"')
        .skip(1)
        .step_by(2)
        .map(|e| {
            e.strip_suffix(":mir=none")
                .or_else(|| e.strip_suffix(":mir=stale"))
                .unwrap_or(e)
        })
        .collect()
}

/// The `PASSSUB` line of a command whose table entries read differently at submission than at
/// recording, in the shape the pass timing analysis reads (`docs/native-host-diagnostics.md`).
#[cfg(any(test, target_os = "macos"))]
pub(super) fn passsub_line(exec: u64, li: usize, ci: usize, changed: &[&String]) -> String {
    format!("PASSSUB exec={exec} li={li} ci={ci} changed={changed:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scan `changed_entries` replaced (#890), as the reference the new lookup must agree
    /// with: the emitted lines stay byte-identical, which the tooling that reads them relies on.
    fn changed_entries_scan(note: &str, now: &[String]) -> Vec<String> {
        now.iter()
            .filter(|e| {
                e.contains(":mir=")
                    || ![String::new(), ":mir=none".into(), ":mir=stale".into()]
                        .iter()
                        .any(|m| note.contains(&format!("\"{e}{m}\"")))
            })
            .cloned()
            .collect()
    }

    fn changed(note: &str, now: &[String]) -> Vec<String> {
        changed_entries(note, now.iter())
            .into_iter()
            .map(|e| e.to_string())
            .collect()
    }

    #[test]
    fn an_entry_rewritten_after_recording_is_listed_at_submit() {
        let note = r#"kind=draw rd=["1.29=0x10:f54:240x135@0xa0", "1.30=null:f34:dim4"] wr=[]"#;
        let now = [
            "1.29=0x10:f54:240x135@0xa0".to_owned(),
            "1.30=0x20:f34:1280x720@0xb0".to_owned(),
        ];
        assert_eq!(changed_entries(note, now.iter()), [&now[1]]);
        // A prefix of an entry is not that entry.
        assert_eq!(
            changed_entries(r#"rd=["1.3=0x2"]"#, ["1.3=0x".to_owned()].iter()).len(),
            1
        );
        // Mirrored at submission as recorded: not listed. Still not current after it: listed.
        let note = r#"rd=["1.2=0x10:f28:64x64@0xa0:mir=none"]"#;
        assert!(changed_entries(note, ["1.2=0x10:f28:64x64@0xa0".to_owned()].iter()).is_empty());
        assert_eq!(
            changed_entries(
                note,
                ["1.2=0x10:f28:64x64@0xa0:mir=stale".to_owned()].iter()
            )
            .len(),
            1
        );
    }

    #[test]
    fn changed_entries_agrees_with_the_scan_it_replaces() {
        let note = r#"kind=draw n=6 out="ran" sh=["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"] tg=["0x1032:f95:240x135@0xa0"] rd=["1.29=0x10:f54:240x135@0xa0", "1.30=null:f34:dim4", "1.31=0x10:f28:64x64@0xa0:mir=stale"] wr=["2.0=0x0"] none=1 topo=3"#;
        let now = [
            "1.29=0x10:f54:240x135@0xa0".to_owned(), // recorded as it reads now: not listed
            "1.30=0x20:f34:1280x720@0xb0".to_owned(), // rewritten after recording: listed
            "1.31=0x10:f28:64x64@0xa0".to_owned(),   // recorded with a mirror note: not listed
            "1.32=0x20:f34:1280x720@0xb0".to_owned(), // never recorded: listed
            "2.0=0x1".to_owned(),                    // a write, rewritten: listed
            "2.0=0x1".to_owned(),                    // twice over: each one is listed
            "1.33=0x10:f28:64x64@0xa0:mir=none".to_owned(), // not current at submission: listed
            "1.29=0x1".to_owned(),                   // a prefix of a recorded entry is not it
        ];
        assert_eq!(changed(note, &now), changed_entries_scan(note, &now));
        assert_eq!(
            changed(note, &now),
            [&now[1], &now[3], &now[4], &now[5], &now[6], &now[7]].map(|e| e.to_string())
        );
        // A note without the entry at all, one with an empty `rd`, and one with another mirror
        // state recorded, all through the same reference.
        for (note, now) in [
            (
                r#"kind=dispatch[64,1,1] out="ran" rd=[] wr=[]"#,
                vec!["1.0=0x0".to_owned()],
            ),
            (
                r#"rd=["1.2=0x10:f28:64x64@0xa0:mir=none"]"#,
                vec!["1.2=0x10:f28:64x64@0xa0".to_owned()],
            ),
            (
                r#"rd=["1.2=0x10:f28:64x64@0xa0"]"#,
                vec!["1.2=0x10:f28:64x64@0xa0".to_owned()],
            ),
        ] {
            assert_eq!(
                changed(note, &now),
                changed_entries_scan(note, &now),
                "{note}"
            );
        }
    }

    #[test]
    fn ran_notes_holds_each_commands_first_note_that_ran() {
        let notes = [
            (0, r#"kind=title-barrier unk"#.to_owned()),
            (
                0,
                r#"kind=draw n=6 out="ran" rd=["1.29=0x10:f54:240x135@0xa0"]"#.to_owned(),
            ),
            (0, r#"kind=draw n=7 out="ran" rd=["9.9=0x1"]"#.to_owned()),
            (
                1,
                r#"kind=mesh n=1 out="refused {failure:?}" rd=[]"#.to_owned(),
            ),
            (
                3,
                r#"kind=dispatch-threads[64,1,1] out="ran" wr=["2.0=0x0"]"#.to_owned(),
            ),
        ];
        let ran = ran_notes(&notes);
        for ci in 0..5 {
            assert_eq!(
                ran.get(&ci).copied(),
                notes
                    .iter()
                    .find(|(at, n)| *at == ci && n.contains("out=\"ran"))
                    .map(|(_, n)| n.as_str()),
                "ci={ci}"
            );
        }
        assert_eq!(
            ran.len(),
            2,
            "a command whose work did not run is not noted"
        );
        assert_eq!(
            ran[&0],
            notes[1].1.as_str(),
            "the first note that ran, not the last"
        );
    }

    #[test]
    fn a_passsub_line_is_pinned() {
        // The exact bytes the trace tooling parses (docs/native-host-diagnostics.md), for a
        // representative noted draw: two of its entries changed between recording and submitting.
        let note = r#"kind=draw n=6 out="ran" sh=["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"] tg=["0x1032:f95:240x135@0xa0"] rd=["1.29=0x10:f54:240x135@0xa0", "1.30=null:f34:dim4"] wr=[] none=1 topo=3"#;
        let now = [
            "1.29=0x10:f54:240x135@0xa0".to_owned(),
            "1.30=0x20:f34:1280x720@0xb0".to_owned(),
            "1.31=0x10:f28:64x64@0xa0:mir=stale".to_owned(),
        ];
        let changed = changed_entries(note, now.iter());
        assert_eq!(changed, [&now[1], &now[2]]);
        assert_eq!(
            passsub_line(7, 0, 17, &changed),
            "PASSSUB exec=7 li=0 ci=17 changed=[\"1.30=0x20:f34:1280x720@0xb0\", \"1.31=0x10:f28:64x64@0xa0:mir=stale\"]"
        );
    }
}

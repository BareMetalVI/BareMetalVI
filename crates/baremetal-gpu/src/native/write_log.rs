//! Bounded, opt-in record of writes the native host already sees. The scanner and probes
//! remain authoritative. Producers never take the title lock or call the HLE from here.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

// The first 180 s run published 536,983 records, including 41,400 in one
// sampling interval. A cold texture may go many frames between observations.
const CHANGES_KEPT: usize = 1 << 20;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Space {
    Title,
    Pool(usize),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Range {
    pub space: Space,
    pub start: u64,
    pub end: u64,
}

impl Range {
    pub fn new(space: Space, start: u64, len: u64) -> Option<Self> {
        let end = start.checked_add(len)?;
        (start < end).then_some(Self { space, start, end })
    }

    fn overlaps(self, other: Self) -> bool {
        self.space == other.space && self.start < other.end && other.start < self.end
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    PoolMap,
    PoolUnmap,
    DirectStorage,
    ReadFile,
}

#[derive(Clone, Copy)]
struct Event {
    seq: u64,
    time: Instant,
    range: Range,
    source: Source,
}

pub struct WriteLog {
    entries: Mutex<VecDeque<Event>>,
    published: AtomicU64,
    limit: usize,
}

impl Default for WriteLog {
    fn default() -> Self {
        Self::new(CHANGES_KEPT)
    }
}

impl WriteLog {
    fn new(limit: usize) -> Self {
        Self {
            entries: Mutex::new(VecDeque::new()),
            published: AtomicU64::new(0),
            limit,
        }
    }

    pub fn cursor(&self) -> u64 {
        self.published.load(Ordering::Acquire)
    }

    pub fn note(&self, range: Range, source: Source) {
        self.note_many(std::iter::once(range), source);
    }

    fn note_many(&self, ranges: impl IntoIterator<Item = Range>, source: Source) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut seq = self.cursor();
        let time = Instant::now();
        for range in ranges {
            seq += 1;
            if entries.len() == self.limit {
                entries.pop_front();
            }
            entries.push_back(Event {
                seq,
                time,
                range,
                source,
            });
        }
        self.published.store(seq, Ordering::Release);
    }

    /// Sorted, merged ranges after the cursor. A gap in history makes the answer unknown.
    pub fn since(&self, cursor: u64) -> Option<Vec<Range>> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<_> = events_between(&entries, cursor, u64::MAX)?
            .map(|event| event.range)
            .collect();
        drop(entries);
        ranges.sort_unstable();
        let mut merged: Vec<Range> = Vec::with_capacity(ranges.len());
        for range in ranges {
            match merged.last_mut() {
                Some(last) if last.space == range.space && range.start <= last.end => {
                    last.end = last.end.max(range.end);
                }
                _ => merged.push(range),
            }
        }
        Some(merged)
    }

    // Shadow needs the original sequence, source and time, so it uses the same ring without
    // merging records. Use the most recent overlap for a single attribution per observation.
    fn latest(&self, after: u64, through: u64, ranges: &[Range]) -> Result<Option<Event>, ()> {
        if after >= through {
            return Ok(None);
        }
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut events = events_between(&entries, after, through).ok_or(())?;
        Ok(events
            .find(|e| ranges.iter().any(|range| e.range.overlaps(*range)))
            .copied())
    }
}

// The ring keeps contiguous sequence numbers. Slice directly to the requested
// window so delayed probes do not walk the newer records before matching.
fn events_between(
    entries: &VecDeque<Event>,
    after: u64,
    through: u64,
) -> Option<impl Iterator<Item = &Event>> {
    let base = entries.front().map_or(0, |first| first.seq - 1);
    let start = after.checked_sub(base)?.min(entries.len() as u64) as usize;
    let end = through.saturating_sub(base).min(entries.len() as u64) as usize;
    Some(entries.range(start..end.max(start)).rev())
}

pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BAREMETAL_WRITE_LOG").is_some_and(|v| v == "1"))
}

pub(super) fn shadow_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        enabled() && std::env::var_os("BAREMETAL_EVENT_SHADOW").is_some_and(|v| v == "1")
    })
}

pub fn log() -> &'static WriteLog {
    static LOG: OnceLock<WriteLog> = OnceLock::new();
    LOG.get_or_init(WriteLog::default)
}

pub(super) fn note_title(at: usize, len: usize, source: Source) {
    if enabled()
        && let Some(range) = Range::new(Space::Title, at as u64, len as u64)
    {
        log().note(range, source);
    }
}

/// HLE title-address writes also get a physical identity at publication, while the pool table
/// view is stable. A subsequent remap must not change which alias an old write names.
#[cfg(target_os = "macos")]
pub fn note_hle_title(at: usize, len: usize, source: Source) {
    note_address(log(), super::glue::pools(), at as u64, len as u64, source);
}

#[cfg(any(test, target_os = "macos"))]
fn note_address(
    log: &WriteLog,
    pools: &super::memory::PoolTable,
    at: u64,
    len: u64,
    source: Source,
) {
    if let Some(range) = Range::new(Space::Title, at, len) {
        pools.with_pool_ranges(at, len, |chunks| {
            log.note_many(
                std::iter::once(range).chain(
                    chunks
                        .into_iter()
                        .filter_map(|(id, offset, len)| Range::new(Space::Pool(id), offset, len)),
                ),
                source,
            );
        });
    }
}

#[cfg(target_os = "macos")]
pub fn note_hle_pool(id: usize, offset: usize, len: usize) {
    if let Some(range) = Range::new(Space::Pool(id), offset as u64, len as u64) {
        log().note(range, Source::DirectStorage);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Stamp {
    pub(super) seq: u64,
    observed: Instant,
}

impl Stamp {
    /// Capture before reading title memory. A write racing the read remains eligible on the
    /// next read, even if this upload is applied after the write was logged.
    pub(super) fn before_read() -> Option<Self> {
        shadow_enabled().then(|| Self {
            seq: log().cursor(),
            observed: Instant::now(),
        })
    }

    pub(super) fn after_read(self) -> Self {
        Self {
            observed: Instant::now(),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Outcome {
    Explained(Source, u64),
    Miss,
    False(Source),
    Overflow,
}

#[derive(Default)]
pub(super) struct Shadow {
    upload: u64,
    checked: u64,
    reported_change: bool,
}

impl Shadow {
    pub(super) fn baseline(&mut self, stamp: Stamp) {
        *self = Self {
            upload: stamp.seq,
            checked: stamp.seq,
            reported_change: false,
        };
    }

    // A whole submission read may disprove an earlier probe hit. Let the next change
    // be reported even if this read did not cause an upload.
    pub(super) fn reconcile_unchanged(&mut self, stamp: Stamp) {
        if stamp.seq >= self.checked {
            self.reported_change = false;
        }
    }

    pub(super) fn wants_observation(&self, stamp: Stamp, changed: bool) -> bool {
        !self.reported_change
            && stamp.seq >= self.upload
            && (stamp.seq > self.checked || changed && stamp.seq == self.checked)
    }

    fn observe(
        &mut self,
        log: &WriteLog,
        stamp: Stamp,
        ranges: &[Range],
        changed: bool,
    ) -> Option<Outcome> {
        if !self.wants_observation(stamp, changed) {
            return None;
        }
        let matched = log.latest(self.checked, stamp.seq, ranges);
        self.checked = self.checked.max(stamp.seq);
        if changed {
            self.reported_change = true;
            Some(match matched {
                Ok(Some(e)) => Outcome::Explained(
                    e.source,
                    stamp.observed.saturating_duration_since(e.time).as_nanos() as u64,
                ),
                Ok(None) => Outcome::Miss,
                Err(()) => Outcome::Overflow,
            })
        } else {
            match matched {
                Ok(Some(e)) => Some(Outcome::False(e.source)),
                _ => None,
            }
        }
    }

    pub(super) fn report(
        &mut self,
        stamp: Stamp,
        changed: bool,
        ranges: &[Range],
        class: Class,
    ) -> bool {
        let Some(outcome) = self.observe(log(), stamp, ranges, changed) else {
            return false;
        };
        let mut guard = STATS.lock().unwrap_or_else(|e| e.into_inner());
        let stats = guard.get_or_insert_with(Stats::new);
        let row = &mut stats.rows[class as usize];
        match outcome {
            Outcome::Explained(source, ns) => {
                row.explained[source as usize] += 1;
                row.lead_ns[source as usize] += ns;
            }
            Outcome::Miss => row.miss += 1,
            Outcome::False(source) => row.false_reads[source as usize] += 1,
            Outcome::Overflow => row.overflow += 1,
        }
        drop(guard);
        #[cfg(target_os = "macos")]
        {
            use baremetal_metal::frame_time::{Metric, count};
            match outcome {
                Outcome::Explained(_, ns) => {
                    count(Metric::EventExplained, 1);
                    count(Metric::EventLead, ns);
                }
                Outcome::Miss => count(Metric::EventMiss, 1),
                Outcome::False(_) => count(Metric::EventFalse, 1),
                Outcome::Overflow => count(Metric::EventOverflow, 1),
            }
        }
        // Log details on the first miss and then at most once a second across all observers.
        if outcome != Outcome::Miss {
            return false;
        }
        let mut guard = LAST_MISS.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some_and(|last| last.elapsed().as_secs() < 1) {
            return false;
        }
        *guard = Some(Instant::now());
        true
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Class {
    Blank,
    Hot,
    Glyph,
    Cold,
    Target,
}

#[derive(Clone, Copy, Default)]
struct Row {
    explained: [u64; 4],
    miss: u64,
    false_reads: [u64; 4],
    overflow: u64,
    lead_ns: [u64; 4],
}

impl std::fmt::Debug for Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("")
            .field("explained", &self.explained)
            .field("miss", &self.miss)
            .field("false", &self.false_reads)
            .field("overflow", &self.overflow)
            .field("lead_ms", &self.lead_ns.map(|n| n as f64 / 1_000_000.0))
            .finish()
    }
}

struct Stats {
    rows: [Row; 5],
    last_log: Instant,
}

impl Stats {
    fn new() -> Self {
        Self {
            rows: [Row::default(); 5],
            last_log: Instant::now(),
        }
    }
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);
static LAST_MISS: Mutex<Option<Instant>> = Mutex::new(None);

#[derive(Default)]
struct ShadowOutput(AtomicBool);

impl ShadowOutput {
    fn close(&self) {
        self.0.store(true, Ordering::Release);
    }

    fn emit(&self, log: impl FnOnce()) {
        if !self.0.load(Ordering::Acquire) {
            log();
        }
    }
}

static SHADOW_OUTPUT: ShadowOutput = ShadowOutput(AtomicBool::new(false));

/// libc can run exit callbacks after destroying the tracing formatter's TLS.
pub fn stop_shadow_reporting() {
    SHADOW_OUTPUT.close();
}

/// Periodic lines are cumulative too, so a timed stop still leaves usable numbers.
pub fn log_shadow_totals(final_line: bool) {
    if shadow_enabled() {
        SHADOW_OUTPUT.emit(|| emit_shadow_totals(final_line));
    }
}

fn emit_shadow_totals(final_line: bool) {
    let mut guard = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let stats = guard.get_or_insert_with(Stats::new);
    if !final_line && stats.last_log.elapsed().as_secs() < 1 {
        return;
    }
    stats.last_log = Instant::now();
    let [blank, hot, glyph, cold, target] = stats.rows;
    drop(guard);
    tracing::info!(
        final_line,
        records = log().cursor(),
        sources = "pool_map,pool_unmap,dstorage,read_file",
        ?blank,
        ?hot,
        ?glyph,
        ?cold,
        ?target,
        "texture event shadow totals"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(space: Space, start: u64, len: u64) -> Range {
        Range::new(space, start, len).unwrap()
    }

    fn stamp(log: &WriteLog) -> Stamp {
        Stamp {
            seq: log.cursor(),
            observed: Instant::now(),
        }
    }

    #[test]
    fn concurrent_notes_publish_contiguous_sequences_and_overflow() {
        let limit = 32;
        let log = WriteLog::new(limit);
        std::thread::scope(|s| {
            for i in 0..4 {
                let log = &log;
                s.spawn(move || {
                    for _ in 0..limit / 4 + 1 {
                        log.note(range(Space::Title, i, 1), Source::PoolMap);
                    }
                });
            }
        });
        assert_eq!(log.cursor(), limit as u64 + 4);
        let entries = log.entries.lock().unwrap();
        for (i, e) in events_between(&entries, 4, log.cursor())
            .unwrap()
            .enumerate()
        {
            assert_eq!(e.seq, log.cursor() - i as u64);
        }
        drop(entries);
        assert_eq!(log.since(3), None);
        assert!(log.since(4).is_some());
        assert_eq!(log.latest(3, log.cursor(), &[]).err(), Some(()));
    }

    #[test]
    fn a_delayed_probe_searches_only_its_retained_sequence_window() {
        let log = WriteLog::new(4);
        let texture = range(Space::Title, 0x1000, 16);
        for source in [
            Source::PoolUnmap,
            Source::DirectStorage,
            Source::PoolMap,
            Source::ReadFile,
            Source::ReadFile,
        ] {
            log.note(texture, source);
        }
        assert_eq!(
            log.latest(1, 3, &[texture]).unwrap().unwrap().source,
            Source::PoolMap
        );
        assert!(log.latest(0, 3, &[texture]).is_err());
        assert!(log.latest(5, 8, &[texture]).unwrap().is_none());
    }

    #[test]
    fn the_shutdown_hook_skips_the_formatter_after_thread_local_destruction() {
        use std::cell::RefCell;

        struct ExitHook(Option<Box<dyn FnOnce()>>);

        impl Drop for ExitHook {
            fn drop(&mut self) {
                if let Some(hook) = self.0.take() {
                    hook();
                }
            }
        }

        thread_local! {
            static HOOK: RefCell<ExitHook> = const { RefCell::new(ExitHook(None)) };
            static FORMATTER: String = const { String::new() };
        }

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let output = ShadowOutput::default();
            let mut emitted = false;
            output.emit(|| emitted = true);
            assert!(emitted);
            HOOK.with(|hook| {
                hook.borrow_mut().0 = Some(Box::new(move || {
                    let destroyed = FORMATTER.try_with(|_| ()).is_err();
                    output.close();
                    let mut called = false;
                    output.emit(|| called = true);
                    tx.send((destroyed, called)).unwrap();
                }));
            });
            // TLS destructors run in reverse initialization order.
            FORMATTER.with(|_| ());
        })
        .join()
        .unwrap();
        assert_eq!(rx.recv().unwrap(), (true, false));
    }

    #[test]
    fn merges_only_ranges_in_the_same_space_after_the_cursor() {
        let log = WriteLog::default();
        log.note(range(Space::Title, 1, 30), Source::PoolUnmap);
        let cursor = log.cursor();
        for r in [
            range(Space::Pool(1), 10, 5),
            range(Space::Title, 11, 10),
            range(Space::Title, 10, 1),
            range(Space::Title, 12, 4),
            range(Space::Title, 30, 2),
            range(Space::Pool(2), 10, 5),
        ] {
            log.note(r, Source::ReadFile);
        }
        assert_eq!(
            log.since(cursor).unwrap(),
            [
                range(Space::Title, 10, 11),
                range(Space::Title, 30, 2),
                range(Space::Pool(1), 10, 5),
                range(Space::Pool(2), 10, 5),
            ]
        );
        assert!(Range::new(Space::Title, u64::MAX, 1).is_none());
        assert!(Range::new(Space::Title, 0, 0).is_none());
    }

    #[test]
    fn shadow_explains_aliases_counts_false_once_and_detects_misses() {
        let log = WriteLog::default();
        let mut shadow = Shadow::default();
        let backing = range(Space::Pool(5), 10, 20);
        let alias = [range(Space::Title, 200, 20), backing];
        shadow.baseline(stamp(&log));
        log.note(backing, Source::DirectStorage);
        assert_eq!(
            shadow.observe(&log, stamp(&log), &alias, false),
            Some(Outcome::False(Source::DirectStorage))
        );
        assert_eq!(shadow.observe(&log, stamp(&log), &alias, false), None);
        log.note(backing, Source::DirectStorage);
        let second_write = log.entries.lock().unwrap().back().unwrap().time;
        let reading = Stamp {
            seq: log.cursor(),
            observed: second_write + std::time::Duration::from_millis(4),
        };
        assert_eq!(
            shadow.observe(&log, reading, &alias, true),
            Some(Outcome::Explained(Source::DirectStorage, 4_000_000))
        );
        assert_eq!(shadow.observe(&log, stamp(&log), &alias, true), None);
        shadow.baseline(stamp(&log));
        log.note(range(Space::Pool(5), 30, 1), Source::PoolMap);
        assert_eq!(
            shadow.observe(&log, stamp(&log), &alias, true),
            Some(Outcome::Miss)
        );
    }

    #[test]
    fn an_address_write_keeps_the_physical_identity_of_its_original_mapping() {
        use super::super::memory::{PoolInfo, PoolObserver, PoolTable};

        let log = WriteLog::default();
        let pools = PoolTable::default();
        let pool = PoolInfo {
            id: 17,
            base: 0x1000,
            len: 0x1000,
            memory_entry: None,
        };
        pools.mapped(0x8000, 64, &pool, 128);
        pools.mapped(0x9000, 64, &pool, 128);
        let mut shadow = Shadow::default();
        shadow.baseline(stamp(&log));
        note_address(&log, &pools, 0x8004, 8, Source::ReadFile);
        pools.unmapped(0x8000, 64);
        let [(id, offset, len)] = pools.pool_ranges(0x9004, 8).try_into().unwrap();
        let alias = [
            range(Space::Title, 0x9004, 8),
            range(Space::Pool(id), offset, len),
        ];
        assert!(matches!(
            shadow.observe(&log, stamp(&log), &alias, true),
            Some(Outcome::Explained(Source::ReadFile, _))
        ));
    }

    #[test]
    fn an_upload_cannot_consume_an_event_logged_after_its_read_started() {
        let log = WriteLog::default();
        let mut shadow = Shadow::default();
        let texture = range(Space::Title, 50, 50);
        let reading = stamp(&log);
        log.note(texture, Source::ReadFile);
        shadow.baseline(reading);
        assert_eq!(shadow.observe(&log, reading, &[texture], false), None);
        assert!(matches!(
            shadow.observe(&log, stamp(&log), &[texture], true),
            Some(Outcome::Explained(Source::ReadFile, _))
        ));
    }
}

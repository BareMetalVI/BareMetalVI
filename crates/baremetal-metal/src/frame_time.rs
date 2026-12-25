//! Optional native-host wall-time accounting. Legacy counters charge a scope at its end
//! and a GPU buffer at its callback. The interval tracker clips CPU and GPU spans to the
//! same present boundaries and allows two presents for timestamps to arrive.

mod intervals;

use self::intervals::{Totals, Tracker, Window};
use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use baremetal_core::wait_trace;

static ORIGIN: OnceLock<Instant> = OnceLock::new();
static INTERVALS: Mutex<Tracker<Option<(u64, bool)>>> = Mutex::new(Tracker::new());

fn host_clock() -> u64 {
    host_nanos(objc2_quartz_core::CACurrentMediaTime())
}

fn host_nanos(seconds: f64) -> u64 {
    (seconds * 1e9).round() as u64
}

fn intervals() -> std::sync::MutexGuard<'static, Tracker<Option<(u64, bool)>>> {
    INTERVALS.lock().unwrap_or_else(|e| e.into_inner())
}

/// How much of the frame line is measured.
#[derive(Clone, Copy, PartialEq)]
enum Level {
    Off,
    /// `BAREMETAL_TRACE_FRAME_TIME=3`: only [`Metric::light`], and [`Metric::step`] of one command in
    /// [`STEPPED`]: nothing timed per draw (#23).
    Light,
    Full,
}

#[inline]
fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let trace = &baremetal_core::switches::TRACE_FRAME_TIME;
        let on = trace.on()
            || baremetal_core::switches::AB_SCHEDULE.var().is_ok_and(|s| !s.trim().is_empty());
        if !on {
            return Level::Off;
        }
        let _ = ORIGIN.set(Instant::now());
        intervals().start(host_clock());
        if trace.var().is_ok_and(|v| v.trim() == "3") {
            step_cost();
            Level::Light
        } else {
            Level::Full
        }
    })
}

/// Whether the frame line is written at all.
#[inline]
pub fn enabled() -> bool {
    level() != Level::Off
}

/// Whether work per draw, dispatch or descriptor is measured too.
#[inline]
pub fn detailed() -> bool {
    level() == Level::Full
}

#[inline]
fn wants(level: Level, metric: Metric) -> bool {
    match level {
        Level::Off => false,
        Level::Light => metric.light() || metric.step() && UNTIL_STEPPED.load(Relaxed) == 0,
        Level::Full => true,
    }
}

/// With the light level the submit thread times the steps of one command in this many, and counts
/// them for all. A prime, so that it does not fall in with how the title repeats its commands.
const STEPPED: u64 = 101;
/// Commands left before the next one whose steps are timed; 0 while that one is prepared. Only the
/// submit thread writes it.
static UNTIL_STEPPED: AtomicU64 = AtomicU64::new(1);
/// Steps timed so far.
static STEPS: AtomicU64 = AtomicU64::new(0);

/// What the timer of a step adds to its own time, and to that of a step around it, in nanoseconds.
fn step_cost() -> (i64, i64) {
    static COST: OnceLock<(i64, i64)> = OnceLock::new();
    *COST.get_or_init(|| {
        const TIMERS: u32 = 10_000;
        let started = Instant::now();
        let own: Duration = (0..TIMERS).map(|_| std::hint::black_box(Instant::now()).elapsed()).sum();
        let around = started.elapsed() / TIMERS;
        ((own / TIMERS).as_nanos() as i64, around.as_nanos() as i64)
    })
}

#[derive(Clone, Copy)]
enum Unit {
    Ms,
    Count,
}

macro_rules! metrics {
    ($($metric:ident => ($name:literal, $unit:ident)),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub enum Metric { $($metric),+ }
        const METRICS: &[Metric] = &[$(Metric::$metric),+];
        const FIELDS: &[(&str, Unit)] = &[$(($name, Unit::$unit)),+];
    };
}

metrics! {
    LockHeld => ("lock_held", Ms),
    LockWait => ("lock_wait", Ms),
    LockTakes => ("lock_takes", Count),
    LockMaxHold => ("lock_max_hold", Ms),
    HoldSubmit => ("hold_submit", Ms),
    HoldSync => ("hold_sync", Ms),
    HoldTimer => ("hold_timer", Ms),
    SyncJobs => ("sync_jobs", Ms),
    SyncApplyProbes => ("sync_apply_probes", Ms),
    SyncUpload => ("sync_upload", Ms),
    SyncBegin => ("sync_begin", Ms),
    SyncPoolAliases => ("sync_pool_aliases", Ms),
    SyncBudget => ("sync_budget", Ms),
    SyncNamed => ("sync_named", Ms),
    SyncNamedOfflockScan => ("sync_named_offlock_scan", Ms),
    // The submit thread waiting for a scan that had begun.
    SyncNamedOfflockWait => ("sync_named_offlock_wait", Ms),
    // Under the lock: whether what the scan read is still so.
    SyncNamedOfflockRecheck => ("sync_named_offlock_recheck", Ms),
    // Buffers that changed since and were read again.
    SyncNamedOfflockChanged => ("sync_named_offlock_changed", Count),
    // Submissions scanned again under the lock: a heap slot or an index word changed.
    SyncNamedOfflockMoved => ("sync_named_offlock_moved", Count),
    // `verify`: mismatches the early scan finds when run again: written between the recheck and
    // the locked scan.
    SyncNamedOfflockRaced => ("sync_named_offlock_raced", Count),
    // `verify`: submissions where the locked scan itself missed an index written while it ran.
    SyncNamedOfflockLockedRaced => ("sync_named_offlock_locked_raced", Count),
    SyncNamedOfflockHits => ("sync_named_offlock_hits", Count),
    SyncNamedOfflockStale => ("sync_named_offlock_stale", Count),
    SyncNamedOfflockMismatch => ("sync_named_offlock_mismatch", Count),
    SyncNamedListScan => ("sync_named_list_scan", Ms),
    // Submissions whose lists several threads scanned, the time of all threads in it, and of the
    // submit thread waiting for the last helper.
    SyncNamedSplit => ("sync_named_split", Count),
    SyncNamedSplitScan => ("sync_named_split_scan", Ms),
    SyncNamedSplitWait => ("sync_named_split_wait", Ms),
    // Pieces of lists, and those of them the submit thread took.
    SyncNamedSplitChunks => ("sync_named_split_chunks", Count),
    SyncNamedSplitOwn => ("sync_named_split_own", Count),
    // `verify`: submissions where the scan on several threads and today's disagree, and where they
    // did only until they ran again: written in between.
    SyncNamedSplitMismatch => ("sync_named_split_mismatch", Count),
    SyncNamedSplitRaced => ("sync_named_split_raced", Count),
    SyncNamedScanTexIdx => ("sync_named_scan_tex_idx", Ms),
    SyncNamedScanTables => ("sync_named_scan_tables", Ms),
    SyncNamedScanBufs => ("sync_named_scan_bufs", Ms),
    SyncNamedFrameNames => ("sync_named_frame_names", Ms),
    SyncNamedScanHeld => ("sync_named_scan_held", Ms),
    HeldRevalRecords => ("held_reval_records", Ms),
    HeldRevalWords => ("held_reval_words", Ms),
    HeldRevalBufs => ("held_reval_bufs", Ms),
    HeldRevalRecordCount => ("held_reval_record_count", Count),
    HeldRevalBytes => ("held_reval_bytes", Count),
    HeldHashRecordDisagreements => ("held_hash_record_disagreements", Count),
    HeldHashBufferDisagreements => ("held_hash_buffer_disagreements", Count),
    SyncNamedEnsure => ("sync_named_ensure", Ms),
    BakeHeldScanned => ("bake_held_scanned", Count),
    BakeHeldSkipped => ("bake_held_skipped", Count),
    // Of those, the ones served by the scan of their own submission.
    BakeHeldKept => ("bake_held_kept", Count),
    // Their buffers that held something else by then and were searched again.
    BakeHeldChangedBufs => ("bake_held_changed_bufs", Count),
    // Old buffers' table entries, half covered by the title's data, in scans that still held.
    BakeHeldTails => ("bake_held_tails", Count),
    BakeHeldRevalidated => ("bake_held_revalidated", Count),
    BakeHeldChanged => ("bake_held_changed", Count),
    BakeSkipMissed => ("bake_skip_missed", Count),
    BakeHeldMissedSegs => ("bake_held_missed_segs", Count),
    BakeHeldRace => ("bake_held_race", Count),
    BakeHeldTwiceDiffers => ("bake_held_twice_differs", Count),
    BakeHeldTwiceMissed => ("bake_held_twice_missed", Count),
    BakeMemoHits => ("bake_memo_hits", Count),
    BakeMemoMissed => ("bake_memo_missed", Count),
    BakeScanFastBufs => ("bake_scan_fast_bufs", Count),
    BakeScanRawViewHits => ("bake_scan_raw_view_hits", Count),
    BakeScanFastMismatch => ("bake_scan_fast_mismatch", Count),
    EnsureFastHits => ("ensure_fast_hits", Count),
    EnsureFastNonVvie => ("ensure_fast_non_vvie", Count),
    EnsureFastNegHits => ("ensure_fast_neg_hits", Count),
    EnsureFastMismatch => ("ensure_fast_mismatch", Count),
    MemoryTableFastBuilds => ("memory_table_fast_builds", Count),
    MemoryTableFastReused => ("memory_table_fast_reused", Count),
    MemoryTableFastMismatch => ("memory_table_fast_mismatch", Count),
    NoteWrittenFastHits => ("note_written_fast_hits", Count),
    NoteWrittenFastMismatch => ("note_written_fast_mismatch", Count),
    ResourceRegistryHits => ("resource_registry_hits", Count),
    ResourceRegistryMismatch => ("resource_registry_mismatch", Count),
    DrainDeferredFastOps => ("drain_deferred_fast_ops", Count),
    DrainDeferredFastSkipped => ("drain_deferred_fast_skipped", Count),
    ArgPlanStages => ("arg_plan_stages", Count),
    ArgPlanMismatch => ("arg_plan_mismatch", Count),
    TwinFastHits => ("twin_fast_hits", Count),
    TwinFastMismatch => ("twin_fast_mismatch", Count),
    // Commands whose twins `BAREMETAL_TWIN_BITS` looked up; `twin` is the time.
    TwinBits => ("twin_bits", Count),
    EnsureFastRefreshed => ("ensure_fast_refreshed", Count),
    SyncSnapshot => ("sync_snapshot", Ms),
    SubmitPrepTitle => ("submit_segments", Ms),
    HoldList => ("hold_list", Ms),
    HoldMirror => ("hold_mirror", Ms),
    HoldFence => ("hold_fence", Ms),
    HoldResource => ("hold_resource", Ms),
    HoldOther => ("hold_other", Ms),
    HoldListTargets => ("hold_list_targets", Ms),
    HoldListClearRtv => ("hold_list_clear_rtv", Ms),
    HoldListClearDsv => ("hold_list_clear_dsv", Ms),
    HoldListCopyResource => ("hold_list_copy_resource", Ms),
    HoldListCopyRegion => ("hold_list_copy_region", Ms),
    SubmitQueueDepth => ("submit_queue_depth", Count),
    SubmitBusy => ("submit_busy", Ms),
    // The kernel's priority of the thread that writes the line, the submit thread when there is
    // one (`BAREMETAL_TITLE_QOS`).
    SubmitPriority => ("submit_priority", Count),
    // Of `submit_busy`: the title lock held by the submit thread, for every kind of work and with
    // what it drained, and the submit thread waiting for that lock.
    SubmitHeld => ("submit_held", Ms),
    SubmitLockWait => ("submit_lock_wait", Ms),
    // What the thread that writes the line used since the one before: processor time, the kernel's
    // part of it (page faults), its part on the slower cores, instructions and cycles.
    SubmitCpu => ("submit_cpu", Ms),
    SubmitSystem => ("submit_system", Ms),
    SubmitSlowCore => ("submit_slow_core", Ms),
    SubmitInstructions => ("submit_instructions", Count),
    SubmitCycles => ("submit_cycles", Count),
    PaceFrame => ("pace_frame", Ms),
    PaceFrameWaits => ("pace_frame_waits", Count),
    PaceSubmit => ("pace_submit", Ms),
    PaceSubmitWaits => ("pace_submit_waits", Count),
    // The submit thread with no job to run.
    SubmitIdle => ("submit_idle", Ms),
    SubmitEnqueue => ("submit_enqueue", Ms),
    // Of it, on the title thread that presents: the others' waits overlap.
    SubmitEnqueuePresenter => ("submit_enqueue_presenter", Ms),
    // List resets that went on without waiting (`BAREMETAL_SUBMIT_LEAD`).
    SubmitLeadResets => ("submit_lead_resets", Count),
    DrainDeferred => ("drain_deferred", Ms),
    DrainRetired => ("drain_retired", Ms),
    TimerPump => ("timer_pump", Ms),
    TimerFences => ("timer_fences", Ms),
    // Due refreshes a sync or submit hold left to the next lock drop (`BAREMETAL_LIST_TARGETS_LOCAL`).
    RefreshesLeft => ("refreshes_left", Count),
    Submits => ("submits", Count),
    SubmitReexec => ("submit_reexec", Count),
    OrderWait => ("order_wait", Ms),
    SyncProbe => ("sync_probe", Ms),
    PipeOfflock => ("pipe_offlock", Ms),
    PipeOfflocks => ("pipe_offlocks", Count),
    // Compute pipelines made ahead that the title's dispatches took.
    ComputeAhead => ("compute_ahead", Count),
    // Pipelines of the kinds that are made ahead (`solid_ahead`), at the title's first draw with
    // them: there, or made for it.
    SolidAhead => ("solid_ahead", Count),
    SolidLate => ("solid_late", Count),
    // Render pipelines given what Metal had compiled for one that differs only in what a draw sets.
    PipeShared => ("pipe_shared", Count),
    // Programs translated again while the title runs, for how a draw or dispatch uses them
    // (integer targets, rectangles, thread counts, layers): the plain translation did not do.
    FormsLate => ("forms_late", Count),
    ProbeReads => ("probe_reads", Count),
    ProbeStale => ("probe_stale", Count),
    SyncPrepare => ("sync_prepare", Ms),
    Pump => ("pump", Ms),
    Pumps => ("pumps", Count),
    Execute => ("execute", Ms),
    Executes => ("executes", Count),
    // Of those, the ones without lists: a title Signal by itself, and the GPU waits before a present.
    ExecuteLone => ("execute_lone", Ms),
    LoneSignals => ("lone_signals", Count),
    LoneWaits => ("lone_waits", Count),
    Prep => ("prep", Ms),
    // The same five during `prep`.
    PrepCpu => ("prep_cpu", Ms),
    PrepSystem => ("prep_system", Ms),
    PrepSlowCore => ("prep_slow_core", Ms),
    PrepInstructions => ("prep_instructions", Count),
    PrepCycles => ("prep_cycles", Count),
    // Of `prep`: sorting the lists' value writes, which looks through the commands of later lists.
    PrepValueWrites => ("prep_value_writes", Ms),
    TranslateGuests => ("translate_guests", Ms),
    Cmds => ("cmds", Count),
    PrepDispatch => ("prep_dispatch", Ms),
    PrepDispatches => ("prep_dispatches", Count),
    // Dispatches that ran a program's second form (`BAREMETAL_SHADER_OPT_B`).
    SecondForm => ("second_form", Count),
    // Those that ran the first after all, for a view shorter than the second's fixed reads.
    SecondShort => ("second_short", Count),
    // `BAREMETAL_LIGHT_LAYERS`: passes drawn with a layer a light, and the lights in them.
    LightLayersPasses => ("light_layers_passes", Count),
    LightLayers => ("light_layers", Count),
    PrepDraw => ("prep_draw", Ms),
    PrepDraws => ("prep_draws", Count),
    PrepOtherCmd => ("prep_other", Ms),
    PrepOthers => ("prep_others", Count),
    PrepForget => ("prep_forget", Ms),
    PrepResolve => ("prep_resolve", Ms),
    PrepTrace => ("prep_trace", Ms),
    PrepRemirror => ("prep_remirror", Ms),
    PrepTyped => ("prep_typed", Ms),
    PrepTranslated => ("prep_translated", Ms),
    PrepMemory => ("prep_memory", Ms),
    PrepViewAddr => ("prep_view_addr", Ms),
    GuestSlots => ("guest_slots", Count),
    GuestFallback => ("guest_fallback", Count),
    GuestLateFallback => ("guest_late_fallback", Count),
    // Entries the CPU wrote while a job the GPU had yet to run held an older view of them.
    GuestRecalled => ("guest_recalled", Count),
    GuestRejectRange => ("guest_reject_range", Count),
    GuestRejectNoPair => ("guest_reject_no_pair", Count),
    GuestRejectMixed => ("guest_reject_mixed", Count),
    GuestRejectNullPair => ("guest_reject_null_pair", Count),
    GuestRejectPastEnd => ("guest_reject_past_end", Count),
    GdDirectConstant => ("gd_direct_constant", Count),
    GdDirectShader => ("gd_direct_shader", Count),
    GdDirectPlaced => ("gd_direct_placed", Count),
    GdDirectUavKept => ("gd_direct_uav_kept", Count),
    GdDirectRejected => ("gd_direct_rejected", Count),
    PrepPairs => ("prep_pairs", Ms),
    PrepLocks => ("prep_locks", Ms),
    PrepRootArgs => ("prep_root_args", Ms),
    PrepRanges => ("prep_ranges", Ms),
    PrepNoteWritten => ("prep_note_written", Ms),
    NoteWrittenMemoMismatch => ("note_written_memo_mismatch", Count),
    EntriesPageLiveMismatch => ("entries_page_live_mismatch", Count),
    PrepMore => ("prep_more", Ms),
    Mirror => ("mirror", Ms),
    Mirrors => ("mirrors", Count),
    PoolLast => ("pool_last", Count),
    PoolSearch => ("pool_search", Count),
    PoolMapSignatureCompared => ("pool_map_signature_compared", Count),
    PoolMapSignatureMismatch => ("pool_map_signature_mismatch", Count),
    BufferFast => ("buffer_fast", Count),
    BufferRetained => ("buffer_retained", Count),
    TableClean => ("table_clean", Count),
    TableScan => ("table_scan", Count),
    TableEntriesSkipped => ("table_entries_skipped", Count),
    TableEntriesScanned => ("table_entries_scanned", Count),
    // `BAREMETAL_SLOT_RUNS`: the submit thread's time reading descriptor slots, with the switch on and off.
    SlotTime => ("slot_time", Ms),
    SlotRuns => ("slot_runs", Count),
    // `BAREMETAL_SLOT_COPIES`: slots the title copied a view to, read before the submission.
    SlotCopies => ("slot_copies", Count),
    SlotReads => ("slot_reads", Count),
    // Slots a table's scan still finished: image, typed and other views.
    SlotViews => ("slot_views", Count),
    // Of those: stamped for the same view already; and of the views that could have gone `BAREMETAL_SLOT_VIEWS`' short way,
    // those the mirror cache did not have, those with more than an entry (a span, a twin), and those whose texel buffer a
    // command had yet to make.
    SlotSame => ("slot_same", Count),
    SlotUncached => ("slot_uncached", Count),
    SlotMore => ("slot_more", Count),
    SlotUntexelled => ("slot_untexelled", Count),
    // Buffer slots left to the GPU's translation.
    SlotStrided => ("slot_strided", Count),
    SlotRanges => ("slot_ranges", Count),
    // Slots without a view that ended one, slots of cached views written with no stamp, and such ones stamped after all
    // for code that asked.
    SlotEmpty => ("slot_empty", Count),
    SlotLight => ("slot_light", Count),
    SlotSettled => ("slot_settled", Count),
    SlotLetGo => ("slot_let_go", Count),
    // Commands whose tables were looked at in their turn, as with the switch off.
    SlotLate => ("slot_late", Count),
    // `verify`: slots that differ from today's, and those written again before the first command that reaches them; of
    // these, the ones a shader says it reads.
    SlotDiffers => ("slot_differs", Count),
    SlotRaced => ("slot_raced", Count),
    SlotRacedUsed => ("slot_raced_used", Count),
    // Slots given another view before the GPU's job with the old one finished: buffers, left to the next job, and others,
    // over which that job may still write the old view.
    SlotBehind => ("slot_behind", Count),
    SlotOvertaken => ("slot_overtaken", Count),
    SlotOldImage => ("slot_old_image", Count),
    // `BAREMETAL_TYPED_ONCE`: buffers that shaders read as typed, written as such in the read of a submission's slots, and
    // left to their commands; commands with such shaders that found none left to do; of the texel buffers that a command had
    // left to the GPU again although another reads them, those made again and, also with the switch off, those that are plain
    // buffers for this submission; `verify`: entries compared, and those that differ.
    TypedOnce => ("typed_once", Count),
    TypedLeft => ("typed_left", Count),
    TypedSkipped => ("typed_skipped", Count),
    TypedKept => ("typed_kept", Count),
    TypedLost => ("typed_lost", Count),
    TypedCompared => ("typed_compared", Count),
    TypedDiffers => ("typed_differs", Count),
    // Entries that showed a typed view when a table over them was read again for a command that does not read it as one:
    // those still typed once all commands of the submission are prepared; those that are plain buffers then, as happens with
    // `BAREMETAL_KEEP_TYPED_VIEWS=0`; and those that no command of this submission reads as typed, but one still on the GPU may.
    TypedViewKept => ("typed_view_kept", Count),
    TypedViewLost => ("typed_view_lost", Count),
    TypedViewPast => ("typed_view_past", Count),
    // Slots that a shader of the submission says it reads, as typed, and that show no texels once it is ready to run, though
    // their view could: by what the slots are then, not by what the counts above were told; and such slots that none says it
    // reads, past the end of a table or in one bound for another pipeline, which the title may write meanwhile. The entries
    // themselves are asked only by `verify` and with `BAREMETAL_TRACE_LATE_CAUSE=1`.
    TypedPlain => ("typed_plain", Count),
    TypedBeyond => ("typed_beyond", Count),
    ToldTake => ("told_take", Ms),
    ToldSlots => ("told_slots", Count),
    ToldCopied => ("told_copied", Count),
    ToldKept => ("told_kept", Count),
    ToldUnread => ("told_unread", Count),
    ToldSlotsScanned => ("told_slots_scanned", Count),
    ToldDrawsSkipped => ("told_draws_skipped", Count),
    ToldDependencyChanges => ("told_dependency_changes", Count),
    ToldUntoldViews => ("told_untold_views", Count),
    ToldUntoldOther => ("told_untold_other", Count),
    ToldEntryDiffers => ("told_entry_differs", Count),
    RemirrorFastMismatch => ("remirror_fast_mismatch", Count),
    MissCold => ("miss_cold", Count),
    MissEvicted => ("miss_evicted", Count),
    MissStale => ("miss_stale", Count),
    MissUncacheable => ("miss_uncacheable", Count),
    MissDisabled => ("miss_disabled", Count),
    MissConstant => ("miss_constant", Count),
    MissTyped => ("miss_typed", Count),
    MissBuffer => ("miss_buffer", Count),
    MissImage => ("miss_image", Count),
    MissSampler => ("miss_sampler", Count),
    MissNull => ("miss_null", Count),
    MissUnknown => ("miss_unknown", Count),
    MissEmpty => ("miss_empty", Count),
    MissForeign => ("miss_foreign", Count),
    MissDeadView => ("miss_dead_view", Count),
    DeadViewUsed => ("dead_view_used", Count),
    MissUnregistered => ("miss_unregistered", Count),
    MissUnregisteredAgain => ("miss_unregistered_again", Count),
    MirrorQuick => ("mirror_quick", Count),
    QuickBufferCleanupCompared => ("quick_buffer_cleanup_compared", Count),
    QuickBufferCleanupMismatch => ("quick_buffer_cleanup_mismatch", Count),
    GuestMatch => ("guest_match", Count),
    GuestMismatch => ("guest_mismatch", Count),
    GuestGpuDiffers => ("guest_gpu_differs", Count),
    GuestSizeDiffers => ("guest_size_differs", Count),
    GuestCpuPending => ("guest_cpu_pending", Count),
    GuestPendingDead => ("guest_pending_dead", Count),
    GuestPendingUnregistered => ("guest_pending_unregistered", Count),
    GuestPendingDeferred => ("guest_pending_deferred", Count),
    GuestPendingNever => ("guest_pending_never", Count),
    RecordLoads => ("record_loads", Count),
    RegionQueries => ("region_queries", Count),
    CacheWorking => ("cache_working", Count),
    CacheEntriesMax => ("cache_entries_max", Count),
    CacheEvictions => ("cache_evictions", Count),
    MirrorCached => ("mirror_cached", Count),
    MirrorDirect => ("mirror_direct", Count),
    MirrorSame => ("mirror_same", Count),
    StampRevalidated => ("stamp_revalidated", Count),
    MirrorBuffer => ("mirror_buffer", Count),
    MirrorTyped => ("mirror_typed", Count),
    MirrorImage => ("mirror_image", Count),
    MirrorSampler => ("mirror_sampler", Count),
    MirrorNull => ("mirror_null", Count),
    ViewMade => ("view_made", Count),
    ViewCached => ("view_cached", Count),
    // Views of a format Metal cannot cast the texture to: left in a heap over an object made anew.
    ViewRefused => ("view_refused", Count),
    TexbufMade => ("texbuf_made", Count),
    TexbufCached => ("texbuf_cached", Count),
    EntrySame => ("entry_same", Count),
    EntryCacheHits => ("entry_cache_hits", Count),
    EntryCacheMissed => ("entry_cache_missed", Count),
    SetCommits => ("set_commits", Count),
    SetAdds => ("set_adds", Count),
    SetRemoves => ("set_removes", Count),
    SetCommit => ("set_commit", Ms),
    SafeReads => ("safe_reads", Count),
    SafeRead => ("safe_read", Ms),
    PlainReads => ("plain_reads", Count),
    KernelReads => ("kernel_reads", Count),
    ListFallback => ("list_fallback", Count),
    ListLocal => ("list_local", Count),
    MirrorBatches => ("mirror_batches", Count),
    MirrorsDeferred => ("mirrors_deferred", Count),
    DeviceMirrors => ("device_mirrors", Count),
    DeviceMirror => ("device_mirror", Ms),
    Realize => ("realize", Ms),
    Remirror => ("remirror", Ms),
    Remirrors => ("remirrors", Count),
    RefreshSpans => ("refresh_spans", Ms),
    Twin => ("twin", Ms),
    Backend => ("backend", Ms),
    Follow => ("follow", Ms),
    FollowVisited => ("follow_visited", Count),
    // Views written over another range since the last look that it files, and its walks over every view.
    FollowFiled => ("follow_filed", Count),
    FollowRebuilds => ("follow_rebuilds", Count),
    // Room in the stamp list the table scans share: 0 while each has its own.
    StampsKept => ("stamps_kept", Count),
    SmallCutsMismatch => ("small_cuts_mismatch", Count),
    Released => ("released", Ms),
    Resident => ("resident", Ms),
    Build => ("build", Ms),
    Cbs => ("cbs", Count),
    PassesCompute => ("passes_compute", Count),
    PassesRender => ("passes_render", Count),
    PassesBlit => ("passes_blit", Count),
    PassesClear => ("passes_clear", Count),
    // Clears that the pass drawing next did as it loaded its target, and the compute encoders
    // that check indirect records ahead of a render pass (#526).
    ClearsFolded => ("clears_folded", Count),
    GateEncoders => ("gate_encoders", Count),
    Dispatches => ("dispatches", Count),
    // `BAREMETAL_HIT_SKIP`: hit-shading dispatches left out; `verify`: records checked on the GPU,
    // and those that asked for groups.
    HitSkip => ("hit_skip", Count),
    HitSkipChecked => ("hit_skip_checked", Count),
    HitSkipAsked => ("hit_skip_asked", Count),
    // Placed copies given up because a newer placement covers them. `BAREMETAL_COVERED_LEVELS`:
    // placements that covered less than their mip chain, and of them those that showed a finer level
    // than the texture's view before. `BAREMETAL_COVERED_NAMED`: copies made again because a dispatch's
    // or a draw's table names them, and their KiB. `covered_no_room`: views believed at once and copies
    // left away for want of room.
    CoveredGone => ("covered_gone", Count),
    CoveredLevels => ("covered_levels", Count),
    CoveredUnsure => ("covered_unsure", Count),
    CoveredDispatch => ("covered_dispatch", Count),
    CoveredDraw => ("covered_draw", Count),
    CoveredKib => ("covered_kib", Count),
    CoveredNoRoom => ("covered_no_room", Count),
    // `BAREMETAL_COVERED_UNDER_WAY`: covered copies kept for work the GPU had not finished; `verify`:
    // copies given up under such work.
    CoveredUnderWay => ("covered_under_way", Count),
    // `BAREMETAL_TEXTURE_AT_USE`: small linear textures compared with memory at `ExecuteCommandLists`, their
    // KiB, those found changed, and those that a full list lost; `verify`: old copies that a submission's
    // tables name, and textures written after the submission that reads them.
    TextureAtUse => ("texture_at_use", Count),
    TextureAtUseKib => ("texture_at_use_kib", Count),
    TextureRenewed => ("texture_renewed", Count),
    TextureAtUseOut => ("texture_at_use_out", Count),
    TextureOldRead => ("texture_old_read", Count),
    TextureWrittenLate => ("texture_written_late", Count),
    // `BAREMETAL_SHOWN_LEVELS`: textures made without the levels no view shows and the KiB of title
    // memory those take, textures made again with a finer level, views that no entry showed; and what a
    // submission's entries name that was not there for it (0 if the switch works).
    ShownLevels => ("shown_levels", Count),
    ShownKib => ("shown_kib", Count),
    ShownGrown => ("shown_grown", Count),
    ShownUnseen => ("shown_unseen", Count),
    ShownLate => ("shown_late", Count),
    // `BAREMETAL_BVH_SKIP`: builds of the title's own ray structures left out, and software walks
    // dispatched; `verify`: draws and dispatches given such a structure, the builder's own, others, and
    // those that are given it for their ray queries but can also read memory by address.
    BvhSkip => ("bvh_skip", Count),
    BvhSkipWalks => ("bvh_skip_walks", Count),
    BvhSkipOwn => ("bvh_skip_own", Count),
    BvhSkipReaders => ("bvh_skip_readers", Count),
    BvhSkipQueryViews => ("bvh_skip_query_views", Count),
    BarrierCalls => ("barrier_calls", Count),
    BarrierCallsKept => ("barrier_calls_kept", Count),
    BarrierTransitionCalls => ("barrier_transition_calls", Count),
    BarrierTransition => ("barrier_transition", Count),
    BarrierTransitionKept => ("barrier_transition_kept", Count),
    BarrierAliasingCalls => ("barrier_aliasing_calls", Count),
    BarrierAliasing => ("barrier_aliasing", Count),
    BarrierAliasingKept => ("barrier_aliasing_kept", Count),
    BarrierUavCalls => ("barrier_uav_calls", Count),
    BarrierUav => ("barrier_uav", Count),
    BarrierUavKept => ("barrier_uav_kept", Count),
    BarrierOtherCalls => ("barrier_other_calls", Count),
    BarrierOther => ("barrier_other", Count),
    BarrierOtherKept => ("barrier_other_kept", Count),
    BarrierEnhancedCalls => ("barrier_enhanced_calls", Count),
    BarrierSyncCalls => ("barrier_sync_calls", Count),
    BarrierMarkersRecorded => ("barrier_markers_recorded", Count),
    BarrierMarkersSubmitted => ("barrier_markers_submitted", Count),
    ComputeDispatches => ("compute_dispatches", Count),
    ComputeBarriersTitle => ("compute_barriers_title", Count),
    ComputeBarriersList => ("compute_barriers_list", Count),
    ComputeBarriersSynthetic => ("compute_barriers_synthetic", Count),
    // Dispatches whose ranges the analysis of our own barriers decoded and compared, and those
    // that `BAREMETAL_COMPUTE_BARRIER_AFTER` spared it (#526).
    ComputeHazardAnalyzed => ("compute_hazard_analyzed", Count),
    ComputeHazardSkipped => ("compute_hazard_skipped", Count),
    // Pipelines made without the converter's bounds checks (`BAREMETAL_TYPED_WRITES_UNCHECKED`).
    TypedUnchecked => ("typed_unchecked", Count),
    // Those of draws whose vertex or mesh program has range checks of its own (`BAREMETAL_SHADER_OPT` bit 4096).
    OwnDrawChecks => ("own_draw_checks", Count),
    ComputeHazardRaw => ("compute_hazard_barriers_raw", Count),
    ComputeHazardWaw => ("compute_hazard_barriers_waw", Count),
    ComputeHazardWar => ("compute_hazard_barriers_war", Count),
    ComputeHazardExact => ("compute_hazard_barriers_exact", Count),
    ComputeHazardConservative => ("compute_hazard_barriers_conservative", Count),
    ComputeHazardWholeBuffer => ("compute_hazard_barriers_whole_buffer", Count),
    ComputeHazardHeapUnknown => ("compute_hazard_barriers_heap_unknown", Count),
    ComputeHazardAllWrites => ("compute_hazard_barriers_all_writes", Count),
    ComputeHazardRawBindless => ("compute_hazard_barriers_raw_bindless", Count),
    ComputeHazardCoveredSynthetic => ("compute_hazard_barriers_covered_synthetic", Count),
    ComputeHazardCoveredTitle => ("compute_hazard_barriers_covered_title", Count),
    ComputeHazardSamePipeline => ("compute_hazard_barriers_same_pipeline", Count),
    ComputeHazardIdentical => ("compute_hazard_barriers_identical", Count),
    ComputeHazardPartial => ("compute_hazard_barriers_partial", Count),
    ComputeHazardBarriersDropped => ("compute_hazard_barriers_dropped", Count),
    ComputeBarriersSkippable => ("compute_barriers_skippable", Count),
    ComputeBarriersFull => ("compute_barriers_full", Count),
    ComputeBarriersBuffers => ("compute_barriers_buffers", Count),
    ComputeBarriersVerifyDiff => ("compute_barriers_verify_diff", Count),
    ComputeBarrierPassBoundaries => ("compute_barrier_pass_boundaries", Count),
    RenderBarrierPassBoundaries => ("render_barrier_pass_boundaries", Count),
    Draws => ("draws", Count),
    // Numbers of the title's that hold a scaled value (`BAREMETAL_DRAW_DISTANCE`, `_CROWD_DENSITY`,
    // `_TRAFFIC_DENSITY`).
    TitleScalesHeld => ("title_scales_held", Count),
    EncCompute => ("enc_compute", Ms),
    EncRender => ("enc_render", Ms),
    EncBlit => ("enc_blit", Ms),
    EncGate => ("enc_gate", Ms),
    Gates => ("gates", Count),
    // `BAREMETAL_CHECK_EARLY`: waves, and draw passes, whose indirect records were checked beside the wave before.
    // `verify`: records it compared, and those that changed in between.
    CheckEarly => ("check_early", Count),
    CheckEarlyPasses => ("check_early_passes", Count),
    CheckEarlyCompared => ("check_early_compared", Count),
    CheckEarlyDiffers => ("check_early_differs", Count),
    Commit => ("commit", Ms),
    EncodeReplay => ("encode_replay", Ms),
    EncodeReplays => ("encode_replays", Count),
    // Freeing what finished command buffers held: this thread's time, and the encode thread's
    // (`BAREMETAL_ENCODE_LET_GO`) with the objects it was given.
    LetGo => ("let_go", Ms),
    EncodeLetGo => ("encode_let_go", Ms),
    EncodeLetGoMoved => ("encode_let_go_moved", Count),
    EncodeRefused => ("encode_refused", Count),
    EncodeDrain => ("encode_drain", Ms),
    EncodeDispatches => ("encode_dispatches", Ms),
    EncodeDispatchesMoved => ("encode_dispatches_moved", Count),
    EncodeDispatchesChecked => ("encode_dispatches_checked", Count),
    EncodeDispatchesDiffers => ("encode_dispatches_differs", Count),
    EncodeDraws => ("encode_draws", Ms),
    EncodeDrawsMoved => ("encode_draws_moved", Count),
    EncodeDrawsBack => ("encode_draws_back", Ms),
    EncodeDrawsLists => ("encode_draws_lists", Ms),
    EncodeDrawsChecked => ("encode_draws_checked", Count),
    EncodeDrawsDiffers => ("encode_draws_differs", Count),
    EncRenderParallel => ("enc_render_parallel", Count),
    HeapSets => ("heap_sets", Ms),
    Gpu => ("gpu", Ms),
    Kernel => ("kernel", Ms),
    // What command buffers wait for on the GPU (`gfx/fast_order.rs`): the one before on the queue, on
    // a shared event or a plain one; title fences not reached yet, by the queue that signals them,
    // those already reached (no wait), and the command buffers with one or more not reached. Then
    // the empty command buffers that raised plain events.
    GpuWaitsOrder => ("gpu_waits_order", Count),
    // Fences made to order the encoders of a command buffer (`BAREMETAL_QUEUE_FENCE` keeps them).
    OrderFences => ("order_fences", Count),
    GpuWaitsOrderFast => ("gpu_waits_order_fast", Count),
    GpuWaitsFence => ("gpu_waits_fence", Count),
    GpuWaitsFenceSameQueue => ("gpu_waits_fence_same_queue", Count),
    GpuWaitsFenceReached => ("gpu_waits_fence_reached", Count),
    GpuWaitsFenceCbs => ("gpu_waits_fence_cbs", Count),
    GpuWaitRescues => ("gpu_wait_rescues", Count),
    // Lists the title gave its compute queues (`BAREMETAL_TITLE_ASYNC`), and queue heads that had waited 100 ms or
    // more for a memory value when they went on.
    ComputeQueueLists => ("compute_queue_lists", Count),
    HeldLong => ("held_long", Count),
    // Memory values lists write and wait for (`native/title.rs`, `BAREMETAL_VALUE_EVENTS`): writes
    // whose event was at their number before the writer had run, writes signalled on their queue's
    // own event, waits put on the GPU further ahead of the writer than the limit, and by how long.
    ValueEventEarly => ("value_event_early", Count),
    ValueEventsOwn => ("value_events_own", Count),
    ValueWaitsAhead => ("value_waits_ahead", Count),
    ValueAheadSaved => ("value_ahead_saved", Ms),
    // Its `verify` (`native/textures/held_late.rs`): pieces of work looked at again once their value was there, the view
    // slots read for them, slots of a table that had changed by then, names in constants that had, those of them whose
    // texture was not in place, and pieces looked at too late to tell.
    ValueLatePieces => ("value_late_pieces", Count),
    ValueLateSlots => ("value_late_slots", Count),
    ValueLateDiffers => ("value_late_differs", Count),
    ValueLateNamed => ("value_late_named", Count),
    ValueLateMissed => ("value_late_missed", Count),
    ValueLateUnjudged => ("value_late_unjudged", Count),
    // `BAREMETAL_HELD_ARRIVE`: looks of submissions at lists that wait which were left out, looks at lists whose waits
    // hold, the lists in them, their time, and the longest that a list which could go was kept by them (microseconds).
    // `verify`: view slots in which such a look differs from a scan right before the lists go, and lists that a second
    // pump left although their waits held.
    HeldArriveSaved => ("held_arrive_saved", Count),
    HeldArriveLooks => ("held_arrive_looks", Count),
    HeldArriveLists => ("held_arrive_lists", Count),
    HeldArrive => ("held_arrive", Ms),
    HeldArriveWaitUs => ("held_arrive_wait_us", Count),
    HeldArriveDiffers => ("held_arrive_differs", Count),
    HeldArriveMissed => ("held_arrive_missed", Count),
    CbsDone => ("cbs_done", Count),
    CbLatency => ("cb_latency", Ms),
    CbLatencyMax => ("cb_latency_max", Ms),
    Present => ("present", Ms),
    Drawable => ("drawable", Ms),
    FenceWait => ("fence_wait", Ms),
    FenceWaits => ("fence_waits", Count),
    FencePolls => ("fence_polls", Count),
    FenceOfflockHits => ("fence_offlock_hits", Count),
    TimerSkipped => ("timer_skipped", Count),
    TimerTicks => ("timer_ticks", Count),
    Segments => ("segments", Ms),
    Drain => ("drain", Ms),
    NoteWritten => ("note_written", Ms),
    Typed => ("typed", Ms),
    Args => ("args", Ms),
    MemoryTable => ("memory_table", Ms),
    MemoryTables => ("memory_tables", Count),
    MoreRecords => ("more_records", Ms),
    Texbuf => ("texbuf", Ms),
    CopyBack => ("copy_back", Ms),
    CopyBackBytes => ("copy_back_bytes", Count),
    InterpEncodes => ("interp_encodes", Count),
    InterpShown => ("interp_shown", Count),
    InterpGpu => ("interp_gpu", Ms),
    SameLaneDiffers => ("same_lane_differs", Count),
    SameLaneChecks => ("same_lane_checks", Count),
    RtCalls => ("rt_calls", Count),
    RtJoined => ("rt_joined", Count),
    RtRead => ("rt_read", Ms),
    RtPrep => ("rt_prep", Ms),
    RtEncode => ("rt_encode", Ms),
    RtBottoms => ("rt_bottoms", Count),
    RtRefits => ("rt_refits", Count),
    RtTops => ("rt_tops", Count),
    RtRefused => ("rt_refused", Count),
    // Builds left out by `BAREMETAL_METAL_RT_HOLD`.
    RtHeld => ("rt_held", Count),
    // The longest command buffer on the GPU of the submissions that trace rays.
    RtCbMax => ("rt_cb_max", Ms),
    // Bottom levels built in full while refits are asked about, by reason (`structures_refit.rs`).
    RtFullNotAsked => ("rt_full_not_asked", Count),
    RtFullSource => ("rt_full_source", Count),
    RtFullOff => ("rt_full_off", Count),
    RtFullNew => ("rt_full_new", Count),
    RtFullShape => ("rt_full_shape", Count),
    RtFullFormat => ("rt_full_format", Count),
    RtFullIndices => ("rt_full_indices", Count),
    RtFullDropped => ("rt_full_dropped", Count),
    RtFullLost => ("rt_full_lost", Count),
    RtFullSettling => ("rt_full_settling", Count),
    RtFullDue => ("rt_full_due", Count),
    // Top levels refitted, and those built in full with `BAREMETAL_METAL_RT_TOP_REFIT`, by reason
    // (`structures_seats.rs`).
    RtTopRefits => ("rt_top_refits", Count),
    RtTopFullOff => ("rt_top_full_off", Count),
    RtTopFullNew => ("rt_top_full_new", Count),
    RtTopFullRoom => ("rt_top_full_room", Count),
    RtTopFullOthers => ("rt_top_full_others", Count),
    RtTopFullDue => ("rt_top_full_due", Count),
    // Dispatches of the programs `BAREMETAL_SHADER_OPT` bit 1073741824 has changed.
    EveryWayDispatches => ("every_way_dispatches", Count),
}

impl Metric {
    fn samples_cpu(self) -> bool {
        matches!(
            self,
            Self::HoldSubmit | Self::HoldSync | Self::HoldTimer | Self::HoldList
                | Self::HoldMirror | Self::HoldResource | Self::HoldFence
                | Self::SyncProbe | Self::SyncPrepare | Self::Execute | Self::Backend
        )
    }

    /// Measured by the light level: what is timed at most once per lock hold, submission, list,
    /// command buffer or step of a new pipeline, `SlotTime` of a sample of the commands, and plain
    /// counts, those of passes too. `cpu_union` needs every metric of [`Self::samples_cpu`]. [`Self::step`] has
    /// the rest.
    #[inline]
    fn light(self) -> bool {
        self.samples_cpu()
            || matches!(
                self,
                Self::LockHeld | Self::LockWait | Self::LockTakes | Self::LockMaxHold
                    | Self::HoldOther | Self::DrainDeferred | Self::DrainRetired
                    | Self::SubmitHeld | Self::SubmitLockWait
                    | Self::SubmitCpu | Self::SubmitSystem | Self::SubmitSlowCore | Self::SubmitInstructions | Self::SubmitCycles
                    | Self::PrepCpu | Self::PrepSystem | Self::PrepSlowCore | Self::PrepInstructions | Self::PrepCycles
                    | Self::PrepValueWrites | Self::TranslateGuests | Self::RefreshSpans | Self::Released | Self::Resident
                    | Self::Segments | Self::SyncJobs | Self::SyncApplyProbes | Self::SyncUpload
                    | Self::SubmitBusy | Self::SubmitPriority | Self::SubmitIdle | Self::SubmitQueueDepth | Self::SubmitEnqueue
                    | Self::SubmitLeadResets | Self::Submits | Self::SubmitReexec | Self::OrderWait
                    | Self::PaceFrame | Self::PaceFrameWaits | Self::PaceSubmit | Self::PaceSubmitWaits
                    | Self::SyncNamed | Self::SyncNamedListScan | Self::SyncNamedScanHeld | Self::SyncNamedEnsure
                    | Self::BakeHeldScanned | Self::BakeHeldSkipped | Self::BakeHeldKept
                    | Self::BakeHeldChangedBufs
                    | Self::SyncNamedSplit | Self::SyncNamedSplitScan | Self::SyncNamedSplitWait
                    | Self::SyncNamedSplitChunks | Self::SyncNamedSplitOwn
                    | Self::SyncNamedSplitMismatch | Self::SyncNamedSplitRaced
                    | Self::SyncNamedOfflockScan | Self::SyncNamedOfflockWait | Self::SyncNamedOfflockRecheck
                    | Self::SyncNamedOfflockHits | Self::SyncNamedOfflockStale
                    | Self::PipeOfflock | Self::PipeOfflocks | Self::ComputeAhead | Self::SolidAhead | Self::SolidLate
                    | Self::PipeShared | Self::FormsLate
                    | Self::Pump | Self::Pumps | Self::Executes | Self::Follow | Self::Prep
                    | Self::FollowFiled | Self::FollowRebuilds | Self::StampsKept | Self::SmallCutsMismatch
                    | Self::ExecuteLone | Self::LoneSignals | Self::LoneWaits
                    | Self::Commit | Self::Cbs | Self::Cmds | Self::Draws | Self::TitleScalesHeld | Self::ViewRefused
                    | Self::LetGo | Self::EncodeLetGo | Self::EncodeLetGoMoved
                    | Self::EncodeDraws | Self::EncodeDrawsMoved | Self::EncodeDrawsBack | Self::EncodeDrawsLists
                    | Self::Build
                    | Self::EncodeDrawsChecked | Self::EncodeDrawsDiffers
                    | Self::EncodeDispatches | Self::EncodeDispatchesMoved
                    | Self::EncodeDispatchesChecked | Self::EncodeDispatchesDiffers
                    | Self::HitSkip | Self::HitSkipChecked | Self::HitSkipAsked | Self::SecondForm | Self::SecondShort
                    | Self::LightLayersPasses | Self::LightLayers
                    | Self::CoveredGone | Self::CoveredLevels | Self::CoveredUnsure | Self::CoveredDispatch | Self::CoveredDraw
                    | Self::CoveredKib | Self::CoveredNoRoom | Self::CoveredUnderWay
                    | Self::TextureAtUse | Self::TextureAtUseKib | Self::TextureRenewed | Self::TextureAtUseOut
                    | Self::TextureOldRead | Self::TextureWrittenLate
                    | Self::ShownLevels | Self::ShownKib | Self::ShownGrown | Self::ShownUnseen | Self::ShownLate
                    | Self::BvhSkip | Self::BvhSkipWalks | Self::BvhSkipOwn | Self::BvhSkipReaders | Self::BvhSkipQueryViews
                    | Self::Gpu | Self::Kernel | Self::CbsDone | Self::CbLatency | Self::CbLatencyMax
                    | Self::Present | Self::Drawable | Self::FenceWait | Self::FenceWaits | Self::GuestRecalled
                    | Self::ComputeBarriersSynthetic | Self::ComputeHazardAnalyzed | Self::ComputeHazardSkipped
                    | Self::TypedUnchecked | Self::OwnDrawChecks
                    | Self::OrderFences | Self::GpuWaitsOrder | Self::GpuWaitsOrderFast | Self::GpuWaitsFence
                    | Self::GpuWaitsFenceSameQueue | Self::GpuWaitsFenceReached | Self::GpuWaitsFenceCbs
                    | Self::GpuWaitRescues | Self::ComputeQueueLists | Self::HeldLong
                    | Self::SlotTime | Self::SlotRuns | Self::SlotCopies | Self::SlotReads | Self::SlotViews | Self::SlotStrided
                    | Self::SlotSame | Self::SlotUncached | Self::SlotMore | Self::SlotUntexelled
                    | Self::SlotRanges | Self::SlotEmpty | Self::SlotLight | Self::SlotSettled | Self::SlotLetGo | Self::SlotLate | Self::SlotDiffers
                    | Self::SlotRaced | Self::SlotRacedUsed | Self::SlotBehind | Self::SlotOvertaken | Self::SlotOldImage
                    | Self::TypedOnce | Self::TypedLeft | Self::TypedSkipped | Self::TypedKept | Self::TypedLost
                    | Self::TypedCompared | Self::TypedDiffers
                    | Self::TypedViewKept | Self::TypedViewLost | Self::TypedViewPast | Self::TypedPlain | Self::TypedBeyond
                    | Self::ValueEventEarly | Self::ValueEventsOwn
                    | Self::ValueWaitsAhead | Self::ValueAheadSaved
                    | Self::EveryWayDispatches
                    | Self::MissDeadView | Self::MissUnregistered | Self::MissUnregisteredAgain
                    | Self::CheckEarly | Self::CheckEarlyPasses | Self::CheckEarlyCompared | Self::CheckEarlyDiffers
                    | Self::ValueLatePieces | Self::ValueLateSlots | Self::ValueLateDiffers | Self::ValueLateNamed
                    | Self::ValueLateMissed | Self::ValueLateUnjudged
                    | Self::HeldArriveSaved | Self::HeldArriveLooks | Self::HeldArriveLists | Self::HeldArrive
                    | Self::HeldArriveWaitUs | Self::HeldArriveDiffers | Self::HeldArriveMissed
                    | Self::RtRead | Self::RtPrep | Self::RtBottoms | Self::RtRefits | Self::RtFullDue
                    | Self::RtTops | Self::RtTopRefits | Self::RtTopFullDue | Self::RtHeld | Self::RtCbMax
                    | Self::RefreshesLeft | Self::FenceOfflockHits
                    | Self::TimerFences | Self::CopyBack | Self::Twin | Self::TwinBits | Self::TwinFastMismatch
                    | Self::PassesCompute | Self::PassesRender | Self::PassesBlit | Self::PassesClear
                    | Self::ClearsFolded | Self::GateEncoders
            )
    }

    /// The preparation of one command, by its kind.
    #[inline]
    fn command(self) -> bool {
        matches!(self, Self::PrepDispatch | Self::PrepDraw | Self::PrepOtherCmd)
    }

    /// The preparation of a command and its steps, with their counts: the light level estimates
    /// these from one command in [`STEPPED`].
    #[inline]
    fn step(self) -> bool {
        self.command()
            || matches!(
                self,
                Self::PrepDispatches | Self::PrepDraws | Self::PrepOthers
                    | Self::PrepResolve | Self::PrepRemirror | Self::Typed | Self::Args
                    | Self::PrepTranslated | Self::PrepMemory | Self::PrepViewAddr | Self::PrepPairs
                    | Self::PrepLocks | Self::PrepRootArgs | Self::PrepRanges
                    | Self::NoteWritten | Self::MoreRecords
            )
    }
}

const N: usize = FIELDS.len();

struct Counters {
    values: [AtomicU64; N],
    gpu_first: AtomicU64,
    gpu_last: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            values: [const { AtomicU64::new(0) }; N],
            gpu_first: AtomicU64::new(u64::MAX),
            gpu_last: AtomicU64::new(0),
        }
    }

    fn add(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_add(value, Relaxed);
    }

    fn max(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_max(value, Relaxed);
    }

    fn gpu_range(&self, first: u64, last: u64) {
        self.gpu_first.fetch_min(first, Relaxed);
        self.gpu_last.fetch_max(last, Relaxed);
    }

    fn snapshot(&self) -> Snapshot {
        let values = std::array::from_fn(|i| self.values[i].swap(0, Relaxed));
        let first = self.gpu_first.swap(u64::MAX, Relaxed);
        let last = self.gpu_last.swap(0, Relaxed);
        Snapshot {
            level: level(),
            values,
            gpu_span: last.saturating_sub(first),
        }
    }
}

static TOTAL: Counters = Counters::new();

struct Snapshot {
    level: Level,
    values: [u64; N],
    gpu_span: u64,
}

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (((name, unit), value), metric) in FIELDS.iter().zip(self.values).zip(METRICS) {
            // Left out, not zero: the light level did not measure it.
            if self.level == Level::Light && !metric.light() && !metric.step() {
                continue;
            }
            match unit {
                // The estimate of a step too short to time can end below zero.
                Unit::Ms if self.level == Level::Light && metric.step() => {
                    write!(f, " {name}={:.3}", (value as i64).max(0) as f64 / 1_000_000.0)?;
                }
                Unit::Ms => write!(f, " {name}={:.1}", value as f64 / 1_000_000.0)?,
                Unit::Count => write!(f, " {name}={value}")?,
            }
        }
        let full = self.values[Metric::ComputeBarriersFull as usize];
        let dispatches = self.values[Metric::Dispatches as usize];
        if dispatches > 0 {
            write!(f, " compute_barriers_full_pct={:.2}", 100.0 * full as f64 / dispatches as f64)?;
        }
        write!(f, " gpu_span={:.1}", self.gpu_span as f64 / 1_000_000.0)
    }
}

#[inline]
pub fn count(metric: Metric, n: u64) {
    if wants(level(), metric) {
        TOTAL.add(metric, n);
    }
}

/// Largest observed value in the current frame interval (diagnostics only).
#[inline]
pub fn maximum(metric: Metric, n: u64) {
    if wants(level(), metric) { TOTAL.max(metric, n); }
}

#[inline]
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

fn nanos(time: Duration) -> u64 {
    time.as_nanos().min(u128::from(u64::MAX)) as u64
}

/// A timed host-work scope. Use after acquiring any explicit pacing waits.
pub(crate) struct CpuScope(u64);

impl CpuScope {
    pub(crate) fn new() -> Option<Self> {
        enabled().then(Self::start)
    }

    fn start() -> Self {
        let mut tracker = intervals();
        let start = host_clock();
        tracker.cpu_start(start);
        Self(start)
    }
}

impl Drop for CpuScope {
    fn drop(&mut self) {
        intervals().cpu_end(self.0, host_clock());
    }
}

type ThreadCounts = [[u64; 4]; 2];

/// Adds what the calling thread used since `before`: processor time, the kernel's part of it, its
/// part on the slower cores, instructions and cycles. Returns the counts now.
fn used_since(before: Option<ThreadCounts>, metrics: [Metric; 5]) -> Option<ThreadCounts> {
    let now = baremetal_platform::thread::self_counts();
    if let (Some(before), Some(now)) = (before, now) {
        let of = |core: usize, i: usize| now[core][i] - before[core][i];
        let both = |i| of(0, i) + of(1, i);
        let used = [both(2) + both(3), both(3), of(1, 2) + of(1, 3), both(0), both(1)];
        metrics.into_iter().zip(used).for_each(|(metric, n)| TOTAL.add(metric, n));
    }
    now
}

/// What the thread uses during [`Metric::Prep`].
struct PrepCounts(Option<ThreadCounts>);

impl Drop for PrepCounts {
    fn drop(&mut self) {
        use Metric::*;
        used_since(self.0, [PrepCpu, PrepSystem, PrepSlowCore, PrepInstructions, PrepCycles]);
    }
}

thread_local! {
    /// Whether this is the submit thread, the one that times [`Metric::SubmitBusy`].
    static SUBMITS: Cell<bool> = const { Cell::new(false) };
}

/// A disabled timer neither reads the clock nor updates counters. Counted scopes record
/// their time and count together on exit, including early returns and errors.
pub struct Timer {
    started: Option<Instant>,
    metric: Metric,
    count: Option<Metric>,
    /// [`STEPS`] at the start.
    steps: u64,
    _cpu: Option<CpuScope>,
    _used: Option<PrepCounts>,
}

impl Timer {
    #[inline]
    pub fn new(metric: Metric) -> Self {
        Self::with_count(metric, None)
    }

    #[inline]
    pub fn counted(metric: Metric, count: Metric) -> Self {
        Self::with_count(metric, Some(count))
    }

    #[inline]
    fn with_count(metric: Metric, count: Option<Metric>) -> Self {
        let level = level();
        if metric.command() && level == Level::Light {
            let left = UNTIL_STEPPED.load(Relaxed);
            UNTIL_STEPPED.store(if left == 0 { STEPPED - 1 } else { left - 1 }, Relaxed);
        }
        let on = wants(level, metric);
        if on && matches!(metric, Metric::SubmitBusy) {
            SUBMITS.set(true);
        }
        let used = (on && matches!(metric, Metric::Prep)).then(|| PrepCounts(baremetal_platform::thread::self_counts()));
        let steps = if on && metric.step() { STEPS.load(Relaxed) } else { 0 };
        let started = on.then(Instant::now);
        let cpu = started.filter(|_| metric.samples_cpu()).map(|_| CpuScope::start());
        // The light level counts passes and does not time them.
        if let Some(count) = count.filter(|&count| !on && wants(level, count)) {
            TOTAL.add(count, 1);
        }
        Self { started, metric, count, steps, _cpu: cpu, _used: used }
    }

    /// Counts a step of one command for all, without what its timer and those inside it cost.
    fn add_step(&self, took: Duration) {
        let (own, around) = step_cost();
        let inside = STEPS.fetch_add(1, Relaxed) - self.steps;
        let ns = nanos(took) as i64 - own - inside as i64 * around;
        // Below zero where the clock is too coarse: the sum over many commands is right.
        TOTAL.add(self.metric, (ns * STEPPED as i64) as u64);
        if let Some(count) = self.count {
            TOTAL.add(count, STEPPED);
        }
    }

    #[inline]
    pub fn started(&self) -> Option<Instant> {
        self.started
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            let took = started.elapsed();
            if self.metric.step() && level() == Level::Light {
                return self.add_step(took);
            }
            TOTAL.add(self.metric, nanos(took));
            let always = matches!(self.metric, Metric::SubmitIdle | Metric::SubmitBusy | Metric::SubmitEnqueue);
            wait_trace::step(FIELDS[self.metric as usize].0, started, took, always);
            if let Some(count) = self.count {
                TOTAL.add(count, 1);
            }
            if matches!(self.metric, Metric::PipeOfflock) && took >= Duration::from_millis(20) {
                tracing::info!(ms = took.as_millis() as u64, "a new pipeline held one of the title's threads");
            }
        }
    }
}

pub struct LockTiming {
    held: Instant,
    _cpu: Option<CpuScope>,
}

/// Called just after TITLE.lock(), only when `start()` returned a timestamp.
pub fn lock_acquired(waiting: Instant, kind: Metric) -> LockTiming {
    let held = Instant::now();
    TOTAL.add(Metric::LockWait, nanos(held.duration_since(waiting)));
    if SUBMITS.get() {
        TOTAL.add(Metric::SubmitLockWait, nanos(held.duration_since(waiting)));
    }
    wait_trace::step("title_lock_wait", waiting, held.duration_since(waiting), false);
    TOTAL.add(Metric::LockTakes, 1);
    LockTiming { held, _cpu: kind.samples_cpu().then(CpuScope::start) }
}

/// Called immediately before the TITLE guard unlocks. `drained` nanoseconds of the hold were
/// billed to their own counters, so `kind` does not get them.
pub fn lock_released(timing: LockTiming, kind: Metric, drained: u64) {
    let held = timing.held.elapsed();
    wait_trace::step(FIELDS[kind as usize].0, timing.held, held, false);
    let ns = nanos(held);
    TOTAL.add(Metric::LockHeld, ns);
    if SUBMITS.get() {
        TOTAL.add(Metric::SubmitHeld, ns);
    }
    TOTAL.add(kind, ns.saturating_sub(drained));
    TOTAL.max(Metric::LockMaxHold, ns);
}

/// `BAREMETAL_TRACE_FRAME_TIME=2` or `3`: where the GPU's idle time
/// between command buffers goes, appended to the frame line (#23).
pub fn idle_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let trace = &baremetal_core::switches::TRACE_FRAME_TIME;
        enabled() && trace.var().is_ok_and(|v| matches!(v.trim(), "2" | "3"))
    })
}

/// `BAREMETAL_TRACE_HOLD=2`: the idle trace also logs each command buffer's times.
pub fn hold_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::TRACE_HOLD.var().is_ok_and(|v| v.trim() == "2"))
}

/// The clock of a command buffer's GPU times.
pub fn host_seconds() -> f64 {
    objc2_quartz_core::CACurrentMediaTime()
}

/// Command buffers completed this frame: `[commit, GPU start, GPU end, kernel start]` in host seconds.
static CBS: Mutex<Vec<[f64; 4]>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT_MAX: AtomicU64 = AtomicU64::new(0);
/// Nanoseconds this frame: queue heads held on a memory value, on a fence, on an action (a
/// present waiting for its drawable, a signal retried); title fence events from
/// SetEventOnCompletion to set; the frame thread's sleep to the next origin tick.
static WAITS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[derive(Clone, Copy)]
pub enum Wait {
    HeldValue,
    HeldFence,
    HeldAction,
    Event,
    Origin,
}

pub fn waited(kind: Wait, time: Duration) {
    if idle_enabled() {
        WAITS[kind as usize].fetch_add(nanos(time), Relaxed);
    }
}

/// The host time (`CACurrentMediaTime`, the clock of `GPUStartTime`) of a commit about to happen,
/// 0 with the idle trace off. Counts the command buffer in flight.
pub fn commit_host_time() -> f64 {
    if !idle_enabled() {
        return 0.0;
    }
    let n = IN_FLIGHT.fetch_add(1, Relaxed) + 1;
    IN_FLIGHT_MAX.fetch_max(n, Relaxed);
    objc2_quartz_core::CACurrentMediaTime()
}

/// GPU idle split by cause over command buffers `[commit, start, end, kernel]` (seconds), in ms:
/// `(busy, idle_starved, idle_sched, sched_lat, idle_encode)`. A gap before a command buffer
/// committed after the GPU last went idle is starved (the GPU waited for the CPU) up to that commit;
/// the rest of the gap is the GPU's own (event waits, scheduling). Of that rest, `idle_encode` is
/// the time before the kernel had the command buffer: the encode thread commits it to Metal later.
fn idle_split(cbs: &mut [[f64; 4]]) -> [f64; 5] {
    cbs.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let (mut busy, mut starved, mut sched, mut lat, mut encode) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut end = cbs.first().map_or(0.0, |c| c[1]);
    for &[commit, start, stop, kernel] in cbs.iter() {
        if start > end {
            let gap = start - end;
            let s = (commit - end).clamp(0.0, gap);
            starved += s;
            sched += gap - s;
            encode += (kernel - end - s).clamp(0.0, gap - s);
        }
        busy += (stop - start.max(end)).max(0.0);
        end = end.max(stop);
        lat += (start - commit).max(0.0);
    }
    [busy, starved, sched, lat, encode].map(|s| s * 1e3)
}

fn idle_report() -> String {
    let mut cbs = std::mem::take(&mut *CBS.lock().unwrap_or_else(|e| e.into_inner()));
    let [busy, starved, sched, lat, encode] = idle_split(&mut cbs);
    if hold_trace() {
        // Commit in seconds, then in us: from there to the GPU's start, that to its end, commit to kernel.
        let us = |s: f64| (s * 1e6).round();
        let of = |[c, start, end, kernel]: &[f64; 4]| {
            format!(" {c:.6},{},{},{}", us(start - c), us(end - start), us(kernel - c))
        };
        tracing::info!("hold buffers:{}", cbs.iter().map(of).collect::<String>());
    }
    let w: Vec<f64> = WAITS.iter().map(|w| w.swap(0, Relaxed) as f64 / 1e6).collect();
    let max = IN_FLIGHT_MAX.swap(IN_FLIGHT.load(Relaxed), Relaxed);
    format!(
        " gpu_busy={busy:.1} idle_starved={starved:.1} idle_sched={sched:.1} idle_encode={encode:.1} sched_lat={lat:.1} in_flight_max={max} held_value={:.1} held_fence={:.1} held_action={:.1} event_wait={:.1} origin_wait={:.1}",
        w[0], w[1], w[2], w[3], w[4]
    )
}

/// Crosses the commit-to-completion boundary of a traced command buffer.
pub(crate) struct GpuSubmission {
    started: Instant,
    submitted: u64,
    /// [`commit_host_time`] (0 with the idle trace off).
    commit: f64,
}

impl GpuSubmission {
    pub(crate) fn begin(started: Instant) -> Self {
        let mut tracker = intervals();
        let submitted = host_clock();
        tracker.gpu_start(submitted);
        Self { started, submitted, commit: commit_host_time() }
    }

    /// Starts interval tracking for a present command buffer whose completion handler calls
    /// [`Self::execution`] (not [`completed`]), so it must not increment `IN_FLIGHT`.
    pub(crate) fn begin_present(started: Instant) -> Self {
        let mut tracker = intervals();
        let submitted = host_clock();
        tracker.gpu_start(submitted);
        Self { started, submitted, commit: 0.0 }
    }

    pub(crate) fn execution(&self, first: f64, last: f64) {
        let execution = valid_timestamps(first, last).then(|| Window {
            start: host_nanos(first),
            end: host_nanos(last),
        });
        intervals().gpu_end(self.submitted, host_clock(), execution);
    }
}

fn valid_timestamps(first: f64, last: f64) -> bool {
    first.is_finite() && last.is_finite() && first > 0.0 && last >= first
}

/// Only called by the existing submit-path completion handlers.
pub(crate) fn completed(
    submission: &GpuSubmission,
    gpu_start: f64,
    gpu_end: f64,
    kernel_start: f64,
    kernel_end: f64,
) {
    TOTAL.add(Metric::CbsDone, 1);
    let commit = submission.commit;
    if commit > 0.0 {
        IN_FLIGHT.fetch_sub(1, Relaxed);
        if gpu_start > 0.0 && gpu_end >= gpu_start {
            CBS.lock().unwrap_or_else(|e| e.into_inner()).push([commit, gpu_start, gpu_end, kernel_start]);
        }
    }
    let latency = nanos(submission.started.elapsed());
    TOTAL.add(Metric::CbLatency, latency);
    TOTAL.max(Metric::CbLatencyMax, latency);
    submission.execution(gpu_start, gpu_end);
    if valid_timestamps(gpu_start, gpu_end) {
        TOTAL.add(Metric::Gpu, ((gpu_end - gpu_start) * 1e9) as u64);
        TOTAL.gpu_range((gpu_start * 1e9) as u64, (gpu_end * 1e9) as u64);
    }
    if valid_timestamps(kernel_start, kernel_end) {
        TOTAL.add(Metric::Kernel, ((kernel_end - kernel_start) * 1e9) as u64);
    }
}

/// The A/B settings used since this instant. An untagged report uses the launch settings.
#[derive(Clone, Copy)]
pub struct Phase {
    pub number: u64,
    pub started: Instant,
}

struct FrameLine<'a> {
    phase: Option<Phase>,
    now: Instant,
    wall: Duration,
    snapshot: &'a Snapshot,
    unions: Option<&'a Totals<Option<(u64, bool)>>>,
}

impl fmt::Display for FrameLine<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "frame time: wall={:.1}", self.wall.as_secs_f64() * 1e3)?;
        if let Some((phase, settled)) = phase_tag(self.phase, self.now, self.wall) {
            write!(f, " ab_phase={phase} ab_settled={}", u8::from(settled))?;
        }
        write!(f, "{}", self.snapshot)?;
        if let Some(totals) = self.unions {
            let ms = |ns: u64| ns as f64 / 1_000_000.0;
            write!(
                f,
                " union_lag={} union_wall={:.1} cpu_union={:.1} gpu_union={:.1} cpu_gpu_overlap={:.1} gpu_union_complete={}",
                intervals::LAG, ms(totals.wall), ms(totals.cpu), ms(totals.gpu),
                ms(totals.overlap), u8::from(totals.gpu_complete),
            )?;
            if let Some((phase, settled)) = totals.tag {
                write!(f, " union_phase={phase} union_settled={}", u8::from(settled))?;
            }
        }
        Ok(())
    }
}

fn phase_tag(phase: Option<Phase>, now: Instant, wall: Duration) -> Option<(u64, bool)> {
    phase.map(|phase| {
        let age = now.duration_since(phase.started);
        let settled = age.saturating_sub(wall) >= Duration::from_secs(5);
        (phase.number, settled)
    })
}

/// One line after the title lock and present timer drop. Report before changing A/B settings.
pub fn report(phase: Option<Phase>) {
    wait_trace::frame(phase.map_or(0, |p| p.number));
    if !enabled() {
        return;
    }
    // Serialize the snapshots and their log lines. Interval writers use a separate mutex.
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let wall = now.duration_since(last.replace(now).unwrap_or(*ORIGIN.get().expect("enabled")));
    TOTAL.max(Metric::SubmitPriority, baremetal_platform::thread::current_priority() as u64);
    thread_local! {
        static BEFORE: Cell<Option<ThreadCounts>> = const { Cell::new(None) };
    }
    BEFORE.with(|before| {
        use Metric::*;
        before.set(used_since(before.get(), [SubmitCpu, SubmitSystem, SubmitSlowCore, SubmitInstructions, SubmitCycles]));
    });
    let snapshot = TOTAL.snapshot();
    crate::pass_timing::frame_ended(snapshot.values[Metric::Draws as usize]);
    let unions = intervals().present(host_clock(), phase_tag(phase, now, wall));
    let idle = if idle_enabled() { idle_report() } else { String::new() };
    let line = FrameLine { phase, now, wall, snapshot: &snapshot, unions: unions.as_ref() };
    tracing::warn!("{line}{idle}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_compute_barrier_fraction_uses_the_existing_dispatch_count() {
        let counters = Counters::new();
        counters.add(Metric::Dispatches, 8);
        counters.add(Metric::ComputeDispatches, 4);
        counters.add(Metric::ComputeBarriersFull, 1);
        counters.add(Metric::ComputeBarriersBuffers, 2);
        assert!(counters.snapshot().to_string().contains(" compute_barriers_full_pct=12.50 "));
    }

    #[test]
    fn report_tags_the_completed_phase_and_excludes_intervals_that_overlap_warmup() {
        let started = Instant::now();
        let snapshot = Counters::new().snapshot();
        let line = |number: Option<u64>, elapsed_ms, wall_ms| {
            let phase = number.map(|number| Phase { number, started });
            let now = started + Duration::from_millis(elapsed_ms);
            let wall = Duration::from_millis(wall_ms);
            FrameLine { phase, now, wall, snapshot: &snapshot, unions: None }.to_string()
        };
        assert!(line(None, 0, 16).starts_with("frame time: wall=16.0 lock_held=0.0"));
        assert!(line(Some(1), 5015, 16).starts_with("frame time: wall=16.0 ab_phase=1 ab_settled=0 "));
        assert!(line(Some(1), 5016, 16).starts_with("frame time: wall=16.0 ab_phase=1 ab_settled=1 "));
        assert!(line(Some(2), 16, 16).starts_with("frame time: wall=16.0 ab_phase=2 ab_settled=0 "));
    }

    #[test]
    fn line_labels_delayed_clocks_with_their_own_ab_phase() {
        let now = Instant::now();
        let snapshot = Counters::new().snapshot();
        let unions = Totals {
            tag: Some((1, true)),
            wall: 10_000_000,
            cpu: 8_000_000,
            gpu: 5_000_000,
            overlap: 4_000_000,
            gpu_complete: true,
        };
        let line = FrameLine {
            phase: Some(Phase { number: 2, started: now }),
            now,
            wall: Duration::from_millis(11),
            snapshot: &snapshot,
            unions: Some(&unions),
        }
        .to_string();
        assert!(line.starts_with("frame time: wall=11.0 ab_phase=2 ab_settled=0 "));
        assert!(line.ends_with(
            " union_lag=2 union_wall=10.0 cpu_union=8.0 gpu_union=5.0 cpu_gpu_overlap=4.0 gpu_union_complete=1 union_phase=1 union_settled=1"
        ));
    }

    #[test]
    fn metal_execution_timestamps_use_the_present_clock() {
        use objc2_foundation::NSRange;
        use objc2_metal::*;

        let Some(device) = MTLCreateSystemDefaultDevice() else {
            assert!(!baremetal_core::switches::REQUIRE_GPU.on(), "Metal device required");
            return;
        };
        objc2::rc::autoreleasepool(|_| {
            let queue = device.newCommandQueue().expect("command queue");
            let cb = queue.commandBuffer().expect("command buffer");
            let buf = device
                .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .expect("buffer");
            let blit = cb.blitCommandEncoder().expect("blit encoder");
            blit.fillBuffer_range_value(&buf, NSRange::new(0, 4096), 1);
            blit.endEncoding();

            let submitted = host_clock();
            cb.commit();
            cb.waitUntilCompleted();
            let completed = host_clock();
            let first = cb.GPUStartTime();
            let last = cb.GPUEndTime();
            assert!(cb.error().is_none(), "{:?}", cb.error());
            assert!(valid_timestamps(first, last));
            assert!(submitted <= host_nanos(first));
            assert!(host_nanos(last) <= completed);
        });
    }

    #[test]
    fn add_and_snapshot_reset_totals_maxima_and_gpu_bounds() {
        // Local counters, independent of both the process environment and concurrent users.
        let counters = Counters::new();
        counters.add(Metric::Submits, 1);
        counters.add(Metric::Submits, 2);
        counters.add(Metric::LockHeld, 1_500_000);
        counters.add(Metric::LockHeld, 2_000_000);
        counters.max(Metric::LockMaxHold, 2_000_000);
        counters.max(Metric::LockMaxHold, 1_500_000);
        counters.gpu_range(10_000_000, 12_000_000);
        counters.gpu_range(9_000_000, 11_000_000);
        let snapshot = counters.snapshot();
        assert_eq!(snapshot.values[Metric::Submits as usize], 3);
        assert_eq!(snapshot.values[Metric::LockHeld as usize], 3_500_000);
        assert_eq!(snapshot.values[Metric::LockMaxHold as usize], 2_000_000);
        assert_eq!(snapshot.gpu_span, 3_000_000);
        let line = snapshot.to_string();
        assert!(line.contains(" lock_held=3.5"));
        assert!(line.contains(" submits=3 "));
        assert!(line.ends_with(" gpu_span=3.0"));
        let empty = counters.snapshot();
        assert_eq!(empty.values, [0; N]);
        assert_eq!(empty.gpu_span, 0);
        counters.gpu_range(20_000_000, 21_000_000);
        assert_eq!(counters.snapshot().gpu_span, 1_000_000);
    }

    #[test]
    fn baseline_counters_sum_and_print_in_their_units() {
        let counters = Counters::new();
        counters.add(Metric::CopyBack, 1_000_000);
        counters.add(Metric::CopyBack, 200_000);
        counters.add(Metric::CopyBackBytes, 65_536);
        counters.add(Metric::CopyBackBytes, 4096);
        let line = Snapshot { level: Level::Full, ..counters.snapshot() }.to_string();
        let expected = " copy_back=1.2 copy_back_bytes=69632 ";
        assert!(line.contains(expected), "{line}");
    }

    #[test]
    fn idle_gaps_are_split_into_waiting_for_the_cpu_and_the_gpus_own() {
        // [commit, start, end, kernel start] in seconds, out of order as completion handlers
        // report them.
        let mut cbs = [
            [0.009, 0.010, 0.012, 0.009], // committed while the GPU was busy: 1 ms of its own wait
            [0.000, 0.001, 0.005, 0.000],
            [0.004, 0.005, 0.009, 0.004], // back to back with the first
            // Committed 8 ms after the GPU went idle: 8 starved, 1 own, 0.4 of it before the kernel.
            [0.020, 0.021, 0.022, 0.0204],
            [0.020, 0.021, 0.0215, 0.0204], // overlaps the one before (another queue)
        ];
        let [busy, starved, sched, lat, encode] = idle_split(&mut cbs);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(near(busy, 11.0), "{busy}");
        assert!(near(starved, 8.0), "{starved}");
        assert!(near(sched, 2.0), "{sched}");
        assert!(near(lat, 5.0), "{lat}");
        assert!(near(encode, 0.4), "{encode}");
        assert_eq!(idle_split(&mut []), [0.0; 5]);
    }

    #[test]
    fn submission_prep_timers_read_no_clock_and_stay_zero_with_tracing_off() {
        if enabled() {
            return; // Run with BAREMETAL_TRACE_FRAME_TIME set: nothing to check.
        }
        use Metric::*;
        let timed = [
            Segments,
            Drain,
            NoteWritten,
            Typed,
            Args,
            MoreRecords,
            Texbuf,
            CopyBack,
        ];
        for metric in timed {
            assert!(Timer::new(metric).started().is_none());
        }
        count(CopyBackBytes, 4096);
        let table = Timer::counted(MemoryTable, MemoryTables);
        assert!(table.started().is_none());
        drop(table);
        let counted = [MemoryTable, MemoryTables, CopyBackBytes];
        for metric in timed.into_iter().chain(counted) {
            assert_eq!(TOTAL.values[metric as usize].load(Relaxed), 0);
        }
    }

    #[test]
    fn the_light_level_keeps_the_frame_figures_and_drops_what_is_timed_per_draw() {
        use Metric::*;
        let kept = [
            LockHeld, SubmitBusy, PaceFrame, Execute, Backend, HoldSubmit, HoldSync, Gpu, Draws,
            SyncNamedScanHeld, SyncNamedEnsure, BakeHeldScanned, BakeHeldSkipped, BakeHeldKept,
            BakeHeldChangedBufs, PipeOfflock, PipeOfflocks, PassesRender, ClearsFolded,
        ];
        let dropped = [Remirror, PrepRemirror, PrepDraw, Args, Typed, Mirror, SafeRead, EncGate, EncRender, ListLocal];
        for metric in kept {
            assert!(wants(Level::Light, metric), "{}", FIELDS[metric as usize].0);
        }
        for metric in dropped {
            assert!(!wants(Level::Light, metric), "{}", FIELDS[metric as usize].0);
        }
        let counters = Counters::new();
        counters.add(Draws, 12_856);
        let line = Snapshot { level: Level::Light, ..counters.snapshot() }.to_string();
        assert!(line.contains(" draws=12856 ") && line.contains(" lock_held=") && !line.contains(" remirror="));
        for &metric in METRICS {
            assert!(wants(Level::Full, metric) && !wants(Level::Off, metric));
            assert!(!metric.samples_cpu() || metric.light());
        }
    }

    #[test]
    fn a_step_counts_for_all_commands_without_what_the_timers_in_it_cost() {
        let step = |steps| Timer {
            started: None, metric: Metric::PrepDraw, count: Some(Metric::PrepDraws), steps, _cpu: None, _used: None,
        };
        let total = |metric: Metric| TOTAL.values[metric as usize].swap(0, Relaxed) as i64;
        let (own, around) = step_cost();
        STEPS.fetch_add(3, Relaxed);
        step(STEPS.load(Relaxed) - 3).add_step(Duration::from_nanos(1000));
        assert_eq!(total(Metric::PrepDraw), (1000 - own - 3 * around) * STEPPED as i64);
        assert_eq!(total(Metric::PrepDraws), STEPPED as i64);
        // One the clock saw no time pass in, then a long one: the sum keeps what the first lacked.
        step(STEPS.load(Relaxed)).add_step(Duration::ZERO);
        step(STEPS.load(Relaxed)).add_step(Duration::from_nanos(500));
        assert_eq!(total(Metric::PrepDraw), (500 - 2 * own) * STEPPED as i64);
        assert_eq!(total(Metric::PrepDraws), 2 * STEPPED as i64);
        let counters = Counters::new();
        counters.add(Metric::PrepLocks, -70_000_i64 as u64);
        counters.add(Metric::PrepRanges, 1_234_000);
        let line = Snapshot { level: Level::Light, ..counters.snapshot() }.to_string();
        assert!(line.contains(" prep_locks=0.000 prep_root_args=0.000 prep_ranges=1.234 "), "{line}");
    }

    #[test]
    fn begin_present_does_not_increment_in_flight() {
        let before = IN_FLIGHT.load(Relaxed);
        let sub = GpuSubmission::begin_present(Instant::now());
        assert_eq!(sub.commit, 0.0);
        assert_eq!(IN_FLIGHT.load(Relaxed), before);
        sub.execution(0.0, 0.0);
        assert_eq!(IN_FLIGHT.load(Relaxed), before);
    }
}

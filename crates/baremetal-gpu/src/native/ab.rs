//! Opt-in A/B phases. Publish all overrides together, between presents and submissions.

use super::command_verify::PrepMode;
use super::textures::bake::list_split;
use super::textures::bake::named_offlock::{Mode, offlock_launch};
use baremetal_core::switches::{self, AB_SCHEDULE};
use baremetal_metal::frame_time::{self, Phase};
use baremetal_metal::gfx::structures;
use baremetal_platform::thread::{self, TitleQos};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) enum Switch {
    ProbeOnce = 0,
    PlainReads,
    TextureHelpers,
    EncodeThread,
    EncodeDraws,
    SyncNamedOfflock,
    ArgPlan,
    BarrierAfter,
    FastOrder,
    FoldClears,
    DrawDistance,
    CrowdDensity,
    TrafficDensity,
    SmallCuts,
    SlotRuns,
    BakeHeldFirst,
    SubmitLookahead,
    SyncNamedThreads,
    HitSkip,
    SubmitLead,
    TitleQos,
    ValueEvents,
    SlotViews,
    ShaderOptB,
    SplitTaps,
    MetalRtRefit,
    MetalRtTopRefit,
    MetalRtRefitBunch,
    BvhSkip,
    MetalRtHold,
    MetalRtZeroTiny,
    ListTargetsLocal,
    FenceOfflock,
    TwinBits,
    CoveredLevels,
    LoadedEntries,
    CoveredNamed,
    RayQueries,
    TypedOnce,
    TitleAsync,
    QueueFence,
    EncodeLetGo,
    HeldArrive,
    CheckEarly,
    LightLayers,
    MergeDraws,
    KeepTypedViews,
    EncodeDispatches,
    EncodePasses,
    EncodeSubmission,
    SlotCopies,
    SyncNamedAhead,
    SlotNamed,
    SlotThreads,
    MirrorCacheKeep,
    KeepCover,
    KeepCoverWide,
    OneAddress,
    PresentInterpolation,
    FramePace,
    OwnRange,
    PlacedSizes,
    DisplaySync,
    WholeWires,
    WrittenBeforeSync,
    TexelsStay,
    TablePages,
    LowerEdge,
    PresentBeside,
    PresentAside,
    GrownResident,
    LoadedResident,
    TextureAtRest,
    TextureAtUseFast,
    TextureAtUseShared,
    VertexStride,
    TextureAtUseRest,
    SpanIndex,
    PassByProgram,
    BvhSkipAll,
    SunShadowChecker,
    PlacedLetGo,
    LoadedBatch,
    KeepCoverLocal,
    CoverAgain,
    CoverHold,
    TextureHashReuse,
    TextureSplit,
    RoadEdge,
    PresentFactor,
    PresentMadeSize,
    PlacedIndex,
    ResidencyDeadList,
    ExactOrder,
    ExactFences,
    FilmsFastLook,
    SoundThreads,
    SoundBelow,
    Fsr4,
    KeyLists,
}

impl Switch {
    /// A switch with levels has an entry for each, one after the other: `2` turns on the first two.
    const ALL: [(Self, switches::Switch); 100] = [
        (Self::ProbeOnce, switches::PROBE_ONCE_A_FRAME),
        (Self::PlainReads, switches::PLAIN_READS),
        (Self::TextureHelpers, switches::TEXTURE_HELPERS),
        (Self::EncodeThread, switches::ENCODE_THREAD),
        (Self::EncodeDraws, switches::ENCODE_DRAWS),
        (Self::SyncNamedOfflock, switches::SYNC_NAMED_OFFLOCK),
        (Self::ArgPlan, switches::ARG_PLAN),
        (Self::BarrierAfter, switches::COMPUTE_BARRIER_AFTER),
        (Self::FastOrder, switches::FAST_ORDER),
        (Self::FoldClears, switches::RENDER_FOLD_CLEARS),
        (Self::DrawDistance, switches::DRAW_DISTANCE),
        (Self::CrowdDensity, switches::CROWD_DENSITY),
        (Self::TrafficDensity, switches::TRAFFIC_DENSITY),
        (Self::SmallCuts, switches::SMALL_CUTS),
        (Self::SlotRuns, switches::SLOT_RUNS),
        (Self::BakeHeldFirst, switches::BAKE_HELD_FIRST),
        (Self::SubmitLookahead, switches::SUBMIT_LOOKAHEAD),
        (Self::SyncNamedThreads, switches::SYNC_NAMED_THREADS),
        (Self::HitSkip, switches::HIT_SKIP),
        (Self::SubmitLead, switches::SUBMIT_LEAD),
        (Self::TitleQos, switches::TITLE_QOS),
        (Self::ValueEvents, switches::VALUE_EVENTS),
        (Self::SlotViews, switches::SLOT_VIEWS),
        (Self::ShaderOptB, switches::SHADER_OPT_B),
        (Self::SplitTaps, switches::SPLIT_TAPS),
        (Self::MetalRtRefit, switches::METAL_RT_REFIT),
        (Self::MetalRtTopRefit, switches::METAL_RT_TOP_REFIT),
        (Self::MetalRtRefitBunch, switches::METAL_RT_REFIT_BUNCH),
        (Self::BvhSkip, switches::BVH_SKIP),
        (Self::BvhSkipAll, switches::BVH_SKIP),
        (Self::MetalRtHold, switches::METAL_RT_HOLD),
        (Self::MetalRtZeroTiny, switches::METAL_RT_ZERO_TINY),
        (Self::ListTargetsLocal, switches::LIST_TARGETS_LOCAL),
        (Self::FenceOfflock, switches::FENCE_OFFLOCK),
        (Self::TwinBits, switches::TWIN_BITS),
        (Self::CoveredLevels, switches::COVERED_LEVELS),
        (Self::LoadedEntries, switches::LOADED_ENTRIES),
        (Self::CoveredNamed, switches::COVERED_NAMED),
        (Self::RayQueries, switches::RAY_QUERIES),
        (Self::TypedOnce, switches::TYPED_ONCE),
        (Self::TitleAsync, switches::TITLE_ASYNC),
        (Self::QueueFence, switches::QUEUE_FENCE),
        (Self::EncodeLetGo, switches::ENCODE_LET_GO),
        (Self::HeldArrive, switches::HELD_ARRIVE),
        (Self::CheckEarly, switches::CHECK_EARLY),
        (Self::LightLayers, switches::LIGHT_LAYERS),
        (Self::MergeDraws, switches::MERGE_DRAWS),
        (Self::KeepTypedViews, switches::KEEP_TYPED_VIEWS),
        (Self::EncodeDispatches, switches::ENCODE_DISPATCHES),
        (Self::EncodePasses, switches::ENCODE_PASSES),
        (Self::EncodeSubmission, switches::ENCODE_SUBMISSION),
        (Self::SlotCopies, switches::SLOT_COPIES),
        (Self::SyncNamedAhead, switches::SYNC_NAMED_AHEAD),
        (Self::SlotNamed, switches::SLOT_NAMED),
        (Self::SlotThreads, switches::SLOT_THREADS),
        (Self::MirrorCacheKeep, switches::MIRROR_CACHE_KEEP),
        (Self::KeepCover, switches::KEEP_COVER),
        (Self::KeepCoverWide, switches::KEEP_COVER_WIDE),
        (Self::OneAddress, switches::ONE_ADDRESS),
        (Self::PresentInterpolation, switches::PRESENT_INTERPOLATION),
        (Self::FramePace, switches::FRAME_PACE_TARGET),
        (Self::OwnRange, switches::OWN_RANGE),
        (Self::PlacedSizes, switches::PLACED_SIZES),
        (Self::DisplaySync, switches::DISPLAY_SYNC),
        (Self::WholeWires, switches::WHOLE_WIRES),
        (Self::WrittenBeforeSync, switches::WRITTEN_BEFORE_SYNC),
        (Self::TexelsStay, switches::TEXELS_STAY),
        (Self::TablePages, switches::TABLE_PAGES),
        (Self::LowerEdge, switches::PRESENT_LOWER_EDGE),
        (Self::PresentBeside, switches::PRESENT_BESIDE),
        (Self::PresentAside, switches::PRESENT_BESIDE),
        (Self::GrownResident, switches::GROWN_RESIDENT),
        (Self::LoadedResident, switches::LOADED_RESIDENT),
        (Self::TextureAtRest, switches::TEXTURE_AT_REST),
        (Self::TextureAtUseFast, switches::TEXTURE_AT_USE_FAST),
        (Self::TextureAtUseShared, switches::TEXTURE_AT_USE_FAST),
        (Self::TextureAtUseRest, switches::TEXTURE_AT_USE_FAST),
        (Self::SpanIndex, switches::SPAN_INDEX),
        (Self::VertexStride, switches::VERTEX_STRIDE),
        (Self::PassByProgram, switches::PASS_TIMING_BY_PROGRAM),
        (Self::SunShadowChecker, switches::SUN_SHADOW_CHECKER),
        (Self::PlacedLetGo, switches::PLACED_LET_GO),
        (Self::LoadedBatch, switches::LOADED_BATCH),
        (Self::KeepCoverLocal, switches::KEEP_COVER_LOCAL),
        (Self::CoverAgain, switches::COVER_AGAIN),
        (Self::CoverHold, switches::COVER_HOLD),
        (Self::TextureHashReuse, switches::TEXTURE_HASH_REUSE),
        (Self::TextureSplit, switches::TEXTURE_SPLIT),
        (Self::RoadEdge, switches::PRESENT_ROAD_EDGE),
        (Self::PresentFactor, switches::PRESENT_INTERPOLATION_FACTOR),
        (Self::PresentMadeSize, switches::PRESENT_MADE_SIZE),
        (Self::PlacedIndex, switches::PLACED_INDEX),
        (Self::ResidencyDeadList, switches::RESIDENCY_DEAD_LIST),
        (Self::ExactOrder, switches::EXACT_ORDER),
        (Self::ExactFences, switches::EXACT_FENCES),
        (Self::FilmsFastLook, switches::FILMS_FAST_LOOK),
        (Self::SoundThreads, switches::SOUND_THREADS),
        (Self::SoundBelow, switches::SOUND_THREADS),
        (Self::Fsr4, switches::FSR4),
        (Self::KeyLists, switches::KEY_LISTS),
    ];

    /// The switch whose full name is `name`.
    pub(super) fn named(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|(_, registered)| registered.name == name).map(|&(switch, _)| switch)
    }

    /// Its word of [`Overrides`], and its bit there.
    fn place(self) -> (usize, u64) {
        (self as usize / 32, 1 << (self as usize % 32))
    }

    #[inline]
    pub(super) fn enabled(self, launch: bool) -> bool {
        let (word, bit) = self.place();
        Self::in_word(OVERRIDES[word].load(Relaxed), bit, launch)
    }

    /// The mode of a switch that was `launch` at the start: a phase that turns it on keeps its `verify`.
    #[inline]
    pub(super) fn mode(self, launch: PrepMode) -> PrepMode {
        match (self.enabled(launch != PrepMode::Off), launch) {
            (false, _) => PrepMode::Off,
            (true, PrepMode::Off) => PrepMode::On,
            (true, launch) => launch,
        }
    }

    /// Its value in `overrides`, when they select it.
    fn selected(self, overrides: Overrides) -> Option<bool> {
        let [off, on] = [false, true].map(|launch| Self::resolve(overrides, self, launch));
        (off == on).then_some(on)
    }

    /// [`Self::selected`], but off in a phase with `BAREMETAL_EXACT_FENCES`, whose fences the encode
    /// thread does not know.
    fn unfenced(self, overrides: Overrides) -> Option<bool> {
        if Self::ExactFences.selected(overrides) == Some(true) {
            return Some(false);
        }
        self.selected(overrides)
    }

    fn resolve(overrides: Overrides, switch: Self, launch: bool) -> bool {
        let (word, bit) = switch.place();
        Self::in_word(overrides[word], bit, launch)
    }

    #[inline]
    fn in_word(overrides: u64, bit: u64, launch: bool) -> bool {
        if overrides & (bit << 32) != 0 {
            overrides & bit != 0
        } else {
            launch
        }
    }
}

// 32 switches a word. High half selects switches to override. Low half holds their values.
const WORDS: usize = Switch::ALL.len().div_ceil(32);
type Overrides = [u64; WORDS];
static OVERRIDES: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];

/// The programs whose second form (`BAREMETAL_SHADER_OPT_B`) a phase runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Pick {
    All,
    /// Those whose place among all of them has this bit set, or clear.
    Bit(u32, bool),
    /// The one whose hash starts with these 8 digits, or all others.
    Program(u32, bool),
}

impl Pick {
    fn parse(entry: &str) -> Option<Self> {
        let (name, alone) = entry.strip_prefix('-').map_or((entry, true), |name| (name, false));
        if name.len() == 8 {
            return u32::from_str_radix(name, 16).ok().map(|program| Self::Program(program, alone));
        }
        match entry.parse().ok()? {
            0 => Some(Self::All),
            n @ 1..=10 => Some(Self::Bit(n - 1, true)),
            n @ 11..=20 => Some(Self::Bit(n - 11, false)),
            _ => None,
        }
    }

    pub(super) fn takes(self, program: u32, place: usize) -> bool {
        match self {
            Self::All => true,
            Self::Bit(bit, set) => (place >> bit & 1 != 0) == set,
            Self::Program(named, alone) => (program == named) == alone,
        }
    }
}

/// The entries of `BAREMETAL_SHADER_OPT_B_PICK`; an unreadable list picks nothing out.
fn picks() -> &'static [(String, Pick)] {
    static PICKS: OnceLock<Vec<(String, Pick)>> = OnceLock::new();
    PICKS.get_or_init(|| {
        let list = switches::SHADER_OPT_B_PICK.value();
        let entries = list.split(',').map(str::trim).filter(|entry| !entry.is_empty());
        entries
            .map(|entry| Some((entry.to_owned(), Pick::parse(entry)?)))
            .collect::<Option<_>>()
            .unwrap_or_else(|| {
                tracing::warn!("BAREMETAL_SHADER_OPT_B_PICK={list} is not a list of picks: all second forms run");
                Vec::new()
            })
    })
}

/// The entry of [`picks`] that is due: the phase of the schedule, counted from 0.
static PICKED: AtomicUsize = AtomicUsize::new(0);

fn picked() -> Option<&'static (String, Pick)> {
    let picks = picks();
    picks.get(PICKED.load(Relaxed).checked_rem(picks.len())?)
}

/// Whose second forms run now, where [`Switch::ShaderOptB`] has them on.
pub(super) fn pick() -> Pick {
    picked().map_or(Pick::All, |&(_, pick)| pick)
}

/// Whether this run may switch.
pub(super) fn scheduled() -> bool {
    static SCHEDULED: OnceLock<bool> = OnceLock::new();
    *SCHEDULED.get_or_init(|| AB_SCHEDULE.var().is_ok_and(|s| !s.trim().is_empty()))
}

struct Schedule {
    /// The overrides of each phase in turn.
    sets: Vec<Overrides>,
    interval: Duration,
}

impl Schedule {
    fn parse(spec: &str) -> Result<Self, String> {
        let (sets, interval) = spec.trim().split_once(';').ok_or("expected SET;Ns or SET/SET;Ns")?;
        let seconds = interval
            .trim()
            .strip_suffix('s')
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&s| s > 1)
            .ok_or("phase length must be a whole number of seconds greater than 1")?;
        let mut sets = sets.split('/').map(Self::parse_set).collect::<Result<Vec<_>, _>>()?;
        if let [a] = sets[..] {
            // One set: against all its values the other way round.
            sets.push(a.map(|word| word ^ word >> 32));
        }
        Ok(Self {
            sets,
            interval: Duration::from_secs(seconds),
        })
    }

    fn parse_set(set: &str) -> Result<Overrides, String> {
        let mut overrides = Overrides::default();
        for assignment in set.split(',') {
            let (name, value) = assignment
                .split_once('=')
                .ok_or("expected SWITCH=0 or SWITCH=1")?;
            let name = name.trim();
            let levels: Vec<_> = Switch::ALL.iter().filter(|(_, registered)| {
                registered.name.strip_prefix("BAREMETAL_") == Some(name) || registered.name == name
            }).collect();
            let Some(&&(switch, registered)) = levels.first() else {
                return Err(format!(
                    "{name:?} is launch-only or unavailable in this build"
                ));
            };
            let ready = match switch {
                // Only a run started with it on keeps the buffer registry its scan reads.
                Switch::SyncNamedOfflock => offlock_launch() != Mode::Off,
                // `1` stands for the number of threads it was started with.
                Switch::SyncNamedThreads | Switch::SyncNamedAhead => {
                    list_split::Mode::launch().threads != 0
                }
                // And here for the lead it was started with.
                Switch::SubmitLead => super::glue::submit_lead() != 0,
                // And for the number of command buffers it was started with, `0` for the default.
                Switch::FramePace => {
                    super::glue::frame_pace_at_launch()
                        != baremetal_metal::gfx::FRAME_BOUNDARY_TARGET_FLIGHTS
                }
                // `1` is `fixed`, `0` the default priority: a thread cannot return to a QoS class.
                Switch::TitleQos => TitleQos::configured() == TitleQos::Fixed,
                // A plain event is made with the shared event it stands in for.
                Switch::FastOrder => baremetal_metal::gfx::fast_order_at_launch(),
                Switch::ResidencyDeadList => registered.value() == "1",
                // 1 is the scale of the launch, 0 the title's own.
                Switch::DrawDistance | Switch::CrowdDensity | Switch::TrafficDensity => {
                    super::title_scales::holds_for(registered.name)
                }
                // 1 is the value of the launch.
                Switch::ValueEvents => super::title::value_events_at_launch() != 0,
                // The second forms are made before the title starts.
                Switch::ShaderOptB => super::shaders::second_bits() != 0,
                Switch::SplitTaps => super::split_taps::at_launch(),
                // 1 is the value of the launch, which the decode passes and the ray programs are made for.
                Switch::MetalRtRefit
                | Switch::MetalRtRefitBunch
                | Switch::MetalRtHold
                | Switch::MetalRtZeroTiny => registered.on(),
                Switch::MetalRtTopRefit => structures::top_refits() != 0,
                // Its programs are looked at from the start, and what `2` leaves out is never built later.
                Switch::BvhSkip => {
                    super::bvh_skip::at_launch()
                        && (value.trim() != "2" || super::bvh_skip::all_at_launch())
                }
                // The registry of fences is made as the title starts; a heap's maps are made fast or not with the heap.
                Switch::FenceOfflock => registered.on(),
                // Only a run started with it logs when its pictures came up, or what it changed in them.
                Switch::DisplaySync | Switch::LowerEdge | Switch::RoadEdge => registered.on(),
                // 1 is the value of the launch, 0 is 100.
                Switch::PresentMadeSize => !matches!(registered.value().trim(), "" | "100"),
                // 1 is the value of the launch, 0 is 2.
                Switch::PresentFactor => matches!(registered.value().trim(), "3" | "4"),
                // The index takes in the placements from the start on.
                Switch::PlacedIndex => PrepMode::read(&switches::PLACED_INDEX) != PrepMode::Off,
                // An Enum: only `1` hands anything over, and only with the switch that frees on that thread.
                Switch::PlacedLetGo => registered.value() == "1" && switches::ENCODE_LET_GO.on(),
                // The pipelines of a run with `count` note the strides of their layouts too, and `1` stands for the number of threads
                // that the run was started with.
                Switch::TwinBits | Switch::VertexStride | Switch::SlotThreads => registered.value() != "0",
                // The title's own walks are made before it starts.
                Switch::RayQueries => super::shaders::walks_in_turn(),
                // 1 is the title's own, and only a run started with 0 has looked for its byte.
                Switch::TitleAsync => super::title_async::held(),
                // The runtime is loaded before the title starts; 0 is the title's own upscaler.
                Switch::Fsr4 => super::fsr4::active(),
                // 0 is the title's own.
                Switch::SunShadowChecker => super::title_knobs::sun_held(),
                // 1 is the mode it is started with, `on` or `scene`, with its layer and window title.
                Switch::PresentInterpolation => {
                    use baremetal_metal::present_pair::Mode;
                    Mode::parse(registered.var().ok().as_deref()).is_ok_and(Mode::shows)
                }
                _ => true,
            };
            if !ready {
                return Err(format!("{name} must also be on at launch"));
            }
            if switch.selected(overrides).is_some() {
                return Err(format!("{name} appears twice"));
            }
            let Some(level) = value.trim().parse().ok().filter(|&level: &usize| level <= levels.len()) else {
                return Err(format!("expected 0 to {} for {name}", levels.len()));
            };
            for (i, (switch, _)) in levels.into_iter().enumerate() {
                let (word, bit) = switch.place();
                overrides[word] |= bit << 32 | if i < level { bit } else { 0 };
            }
        }
        Ok(overrides)
    }

    fn next(&self, phase: Option<Phase>, now: Instant) -> Option<Phase> {
        let number = match phase {
            Some(old) if now.duration_since(old.started) < self.interval => return None,
            Some(old) => old.number + 1,
            None => 1,
        };
        Some(Phase {
            number,
            started: now,
        })
    }

    fn overrides(&self, phase: Phase) -> Overrides {
        self.sets[(phase.number as usize - 1) % self.sets.len()]
    }

    fn label(&self, overrides: Overrides) -> String {
        Switch::ALL
            .chunk_by(|a, b| a.1.name == b.1.name)
            .filter_map(|levels| {
                levels[0].0.selected(overrides)?;
                let level = levels.iter().take_while(|(switch, _)| switch.selected(overrides) == Some(true)).count();
                Some(format!("{}={level}", levels[0].1.name))
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

enum Source {
    File(PathBuf),
    Schedule(Schedule),
    Disabled,
}

impl Source {
    fn parse(spec: &str) -> Self {
        match Schedule::parse(spec) {
            Ok(schedule) => Self::Schedule(schedule),
            Err(error) => {
                tracing::warn!("A/B schedule disabled: {error}");
                Self::Disabled
            }
        }
    }
}

struct Controller {
    source: Source,
    phase: Option<Phase>,
    last_poll: Option<Instant>,
}

impl Controller {
    fn poll(&mut self, now: Instant) {
        let Source::File(path) = &self.source else {
            return;
        };
        if self
            .last_poll
            .is_some_and(|last| now.duration_since(last) < Duration::from_secs(1))
        {
            return;
        }
        self.last_poll = Some(now);
        self.source = match std::fs::read_to_string(path) {
            Ok(spec) => Source::parse(&spec),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => {
                tracing::warn!("A/B schedule file disabled: {error}");
                Source::Disabled
            }
        };
    }
}

pub(super) fn present(shown: bool, submit_order: &Mutex<()>) {
    baremetal_metal::gfx::log_barrier_pairs();
    static CONTROLLER: OnceLock<Option<Mutex<Controller>>> = OnceLock::new();
    let controller = CONTROLLER.get_or_init(|| {
        let spec = AB_SCHEDULE.var().ok()?;
        let spec = spec.trim();
        if spec.is_empty() {
            return None;
        }
        let source = match spec.strip_prefix('@') {
            Some(path) => Source::File(path.into()),
            None => Source::parse(spec),
        };
        Some(Mutex::new(Controller {
            source,
            phase: None,
            last_poll: None,
        }))
    });
    let Some(controller) = controller else {
        frame_time::report(None);
        return;
    };
    let mut controller = controller.lock().unwrap_or_else(|e| e.into_inner());
    if !shown && controller.phase.is_some() {
        return;
    }
    let now = Instant::now();
    if shown {
        controller.poll(now);
    }
    let phase = controller.phase;
    if let Source::Schedule(schedule) = &controller.source
        && shown
        && let Some(mut next) = schedule.next(phase, now)
    {
        // The title lock was released by present. Never acquire submission order under it.
        let _submit = submit_order.lock().unwrap_or_else(|e| e.into_inner());
        frame_time::report(phase);
        let overrides = schedule.overrides(next);
        PICKED.store(next.number as usize - 1, Relaxed);
        let pick = picked().map_or(String::new(), |(entry, _)| format!(",BAREMETAL_SHADER_OPT_B_PICK={entry}"));
        tracing::warn!("ab phase {}: {}{pick}", next.number, schedule.label(overrides));
        next.started = Instant::now();
        for (word, set) in OVERRIDES.iter().zip(overrides) {
            word.store(set, Relaxed);
        }
        baremetal_metal::gfx::set_encode_thread(Switch::EncodeThread.selected(overrides));
        baremetal_metal::gfx::set_encode_draws(Switch::EncodeDraws.selected(overrides));
        baremetal_metal::gfx::set_merge_draws(Switch::MergeDraws.selected(overrides));
        baremetal_metal::gfx::set_encode_dispatches(Switch::EncodeDispatches.selected(overrides));
        baremetal_metal::gfx::set_encode_passes(Switch::EncodePasses.unfenced(overrides));
        baremetal_metal::gfx::set_encode_submission(Switch::EncodeSubmission.unfenced(overrides));
        baremetal_metal::gfx::set_encode_let_go(Switch::EncodeLetGo.selected(overrides));
        baremetal_metal::gfx::set_barrier_after(Switch::BarrierAfter.selected(overrides));
        baremetal_metal::gfx::set_check_early(Switch::CheckEarly.selected(overrides));
        baremetal_metal::gfx::set_fast_order(Switch::FastOrder.selected(overrides));
        baremetal_metal::metal::set_residency_walk(Switch::ResidencyDeadList.selected(overrides) == Some(false));
        baremetal_metal::gfx::set_queue_fence(Switch::QueueFence.selected(overrides));
        baremetal_metal::present::set_interpolation(Switch::PresentInterpolation.selected(overrides));
        baremetal_metal::present::set_display_sync(Switch::DisplaySync.selected(overrides));
        baremetal_metal::present::set_beside(
            Switch::PresentBeside.selected(overrides).map(|on| u8::from(on) + u8::from(Switch::PresentAside.selected(overrides) == Some(true))),
        );
        baremetal_metal::present::set_lower_edge(Switch::LowerEdge.selected(overrides));
        baremetal_metal::gfx::hold_placed_let_go(Switch::PlacedLetGo.selected(overrides) == Some(false));
        baremetal_metal::present::set_road_edge(Switch::RoadEdge.selected(overrides));
        baremetal_metal::present::set_made_size(Switch::PresentMadeSize.selected(overrides));
        baremetal_metal::present::set_factor(Switch::PresentFactor.selected(overrides));
        thread::set_sound_level(
            Switch::SoundThreads.selected(overrides).map(|on| u8::from(on) + u8::from(Switch::SoundBelow.selected(overrides) == Some(true))),
        );
        thread::set_fixed_priority(Switch::TitleQos.selected(overrides) != Some(false));
        let held = |switch: Switch| switch.selected(overrides) == Some(false);
        structures::hold_refits(
            held(Switch::MetalRtRefit),
            held(Switch::MetalRtTopRefit),
            held(Switch::MetalRtRefitBunch),
            held(Switch::MetalRtHold),
            held(Switch::MetalRtZeroTiny),
        );
        controller.phase = Some(next);
    } else {
        frame_time::report(phase);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrides_all_selected_switches_and_keeps_launch_values_for_the_rest() {
        let schedule =
            Schedule::parse("PROBE_ONCE_A_FRAME=0, BAREMETAL_PLAIN_READS=1;60s").unwrap();
        let start = Instant::now();
        let a = schedule.next(None, start).unwrap();
        assert_eq!(a.number, 1);
        assert_eq!(
            schedule.label(schedule.overrides(a)),
            "BAREMETAL_PROBE_ONCE_A_FRAME=0,BAREMETAL_PLAIN_READS=1"
        );
        assert!(
            schedule
                .next(Some(a), start + Duration::from_secs(59))
                .is_none()
        );
        let b = schedule
            .next(Some(a), start + Duration::from_secs(62))
            .unwrap();
        assert_eq!(b.number, 2);
        assert_eq!(
            schedule.label(schedule.overrides(b)),
            "BAREMETAL_PROBE_ONCE_A_FRAME=1,BAREMETAL_PLAIN_READS=0"
        );
        assert!(
            schedule
                .next(Some(b), start + Duration::from_secs(120))
                .is_none()
        );
        let a2 = schedule
            .next(Some(b), start + Duration::from_secs(122))
            .unwrap();
        let b2 = schedule
            .next(Some(a2), start + Duration::from_secs(182))
            .unwrap();
        assert_eq!(schedule.overrides(a), schedule.overrides(a2));
        assert_eq!(schedule.overrides(b), schedule.overrides(b2));
        assert!(!Switch::resolve(
            schedule.overrides(a),
            Switch::ProbeOnce,
            true
        ));
        assert!(Switch::resolve(
            schedule.overrides(b),
            Switch::ProbeOnce,
            false
        ));
        assert_eq!(
            Switch::ProbeOnce.selected(schedule.overrides(b)),
            Some(true)
        );
        assert_eq!(Switch::EncodeThread.selected(schedule.overrides(b)), None);
        let last = Schedule::parse("RENDER_FOLD_CLEARS=1;60s").unwrap();
        for (phase, on) in [(a, true), (b, false)] {
            assert_eq!(Switch::FoldClears.selected(last.overrides(phase)), Some(on));
            assert_eq!(Switch::BarrierAfter.selected(last.overrides(phase)), None);
        }
        for phase in [a, b, a2, b2] {
            for launch in [false, true] {
                let bits = schedule.overrides(phase);
                assert_eq!(
                    Switch::resolve(bits, Switch::TextureHelpers, launch),
                    launch
                );
                assert_eq!(Switch::resolve(Overrides::default(), Switch::PlainReads, launch), launch);
            }
        }
    }

    #[test]
    fn each_switch_is_overridden_alone() {
        for (i, (switch, _)) in Switch::ALL.iter().enumerate() {
            let (word, bit) = switch.place();
            let set = |value| {
                let mut set = Overrides::default();
                set[word] = bit << 32 | value;
                set
            };
            let schedule = Schedule {
                sets: vec![set(bit), set(0)],
                interval: Duration::from_secs(60),
            };
            for (j, (other, _)) in Switch::ALL.iter().enumerate() {
                let selected = [1, 2].map(|number| {
                    let started = Instant::now();
                    other.selected(schedule.overrides(Phase { number, started }))
                });
                let expected = [true, false].map(|on| (i == j).then_some(on));
                assert_eq!(selected, expected, "{i} {j}");
            }
        }
    }

    #[test]
    fn a_switch_with_levels_takes_turns_in_all_of_them() {
        use Switch::{TextureAtUseFast, TextureAtUseRest, TextureAtUseShared};
        let name = "TEXTURE_AT_USE_FAST";
        let schedule = Schedule::parse(&format!("{name}=0/{name}=1/{name}=2,ARG_PLAN=1/{name}=3;2s")).unwrap();
        let levels = [1, 2, 3, 4].map(|number| {
            let set = schedule.overrides(Phase { number, started: Instant::now() });
            let on = [TextureAtUseFast, TextureAtUseShared, TextureAtUseRest].map(|s| s.selected(set).unwrap());
            (on, schedule.label(set).rsplit(',').next().unwrap().to_owned())
        });
        let expected = [[false, false, false], [true, false, false], [true, true, false], [true, true, true]];
        for (level, (got, on)) in levels.into_iter().zip(expected).enumerate() {
            assert_eq!(got, (on, format!("BAREMETAL_{name}={level}")));
        }
        for wrong in ["TEXTURE_AT_USE_FAST=4;2s", "ARG_PLAN=2;2s", "ARG_PLAN=x;2s", "TEXTURE_AT_USE_FAST=1,TEXTURE_AT_USE_FAST=2;2s"] {
            assert!(Schedule::parse(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn leaving_out_every_structure_build_must_be_the_value_of_the_launch() {
        use super::super::bvh_skip::{TEST_ALL, TEST_MODE};
        TEST_MODE.set(Some(super::super::command_verify::PrepMode::On));
        let taken = |all, spec| {
            TEST_ALL.set(all);
            Schedule::parse(spec).is_ok()
        };
        assert!(taken(false, "BVH_SKIP=1;2s") && !taken(false, "BVH_SKIP=2/BVH_SKIP=1;2s"));
        assert!(taken(true, "BVH_SKIP=2/BVH_SKIP=1;2s"));
        TEST_ALL.set(false);
        TEST_MODE.set(None);
    }

    #[test]
    fn slot_runs_can_change_inside_a_run() {
        let schedule = Schedule::parse("SLOT_RUNS=1;15s").unwrap();
        let [on, off] = [1, 2].map(|number| schedule.overrides(Phase { number, started: Instant::now() }));
        assert!(Switch::resolve(on, Switch::SlotRuns, false) && !Switch::resolve(off, Switch::SlotRuns, true));
        assert!(!Switch::resolve(on, Switch::ArgPlan, false));
    }

    #[test]
    fn a_pick_takes_programs_by_place_or_by_name() {
        let takes = |entry: &str| {
            let pick = Pick::parse(entry).unwrap();
            [(0x2f03_a2df, 0), (0x4268_3eeb, 1), (0xcbf9_b65f, 2), (0xe318_72b8, 3)].map(|(program, place)| pick.takes(program, place))
        };
        assert_eq!(takes("0"), [true; 4]);
        assert_eq!((takes("1"), takes("11")), ([false, true, false, true], [true, false, true, false]));
        assert_eq!((takes("2"), takes("12")), ([false, false, true, true], [true, true, false, false]));
        assert_eq!((takes("10"), takes("20")), ([false; 4], [true; 4]));
        assert_eq!((takes("cbf9b65f"), takes("-cbf9b65f")), ([false, false, true, false], [true, true, false, true]));
        for wrong in ["21", "-1", "cbf9b65", "cbf9b65g", "all"] {
            assert_eq!(Pick::parse(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn several_sets_take_turns() {
        use Switch::{BakeHeldFirst, SubmitLookahead};
        let spec = "SUBMIT_LOOKAHEAD=1,BAKE_HELD_FIRST=1/SUBMIT_LOOKAHEAD=1,BAKE_HELD_FIRST=0/SUBMIT_LOOKAHEAD=0;15s";
        let schedule = Schedule::parse(spec).unwrap();
        let mut now = Instant::now();
        let (mut phase, mut seen) = (None, Vec::new());
        for _ in 0..4 {
            phase = schedule.next(phase, now);
            now += Duration::from_secs(15);
            let set = schedule.overrides(phase.unwrap());
            seen.push([SubmitLookahead, BakeHeldFirst].map(|s| s.selected(set)));
        }
        let first = [Some(true); 2];
        assert_eq!(seen, [first, [Some(true), Some(false)], [Some(false), None], first]);
    }

    #[test]
    fn rejects_launch_only_malformed_and_duplicate_switches() {
        for spec in [
            "TEXTURE_WRITE_WATCH=1;60s",
            "DESCRIPTOR_BATCH_SYNC=1;60s",
            "AMBIENT_LIST_LOCAL=1;60s",
            "TIMER_COALESCE_PUMP=1;60s",
            "NOT_A_SWITCH=1;60s",
            "DRAW_DISTANCE=1;60s",
            "TRAFFIC_DENSITY=1;60s",
            "TITLE_ASYNC=1;60s",
            "PRESENT_INTERPOLATION=1;60s",
            "SHADER_OPT=1;60s",
            "ENCODE_THREAD=2;60s",
            "TEXTURE_HELPERS=2;60s",
            "TEXTURE_HELPERS=1",
            "TEXTURE_HELPERS=1;1s",
            "TEXTURE_HELPERS=1,BAREMETAL_TEXTURE_HELPERS=0;60s",
            "TEXTURE_HELPERS=1/;60s",
            "TEXTURE_HELPERS=1/NOT_A_SWITCH=1;60s",
        ] {
            assert!(Schedule::parse(spec).is_err(), "{spec}");
        }
        assert!(Schedule::parse("HIT_SKIP=1;2s").is_ok());
        assert!(Schedule::parse("LIST_TARGETS_LOCAL=1;2s").is_ok());
        for (spec, on) in [
            ("FAST_ORDER=0;60s", baremetal_metal::gfx::fast_order_at_launch()),
            ("SUBMIT_LEAD=1;60s", crate::native::glue::submit_lead() != 0),
            (
                "FRAME_PACE_TARGET=1;60s",
                crate::native::glue::frame_pace_at_launch() != baremetal_metal::gfx::FRAME_BOUNDARY_TARGET_FLIGHTS,
            ),
            ("TITLE_QOS=1;60s", TitleQos::configured() == TitleQos::Fixed),
            ("VALUE_EVENTS=1;60s", crate::native::title::value_events_at_launch() != 0),
            ("SHADER_OPT_B=1;60s", crate::native::shaders::second_bits() != 0),
            ("FENCE_OFFLOCK=1;60s", switches::FENCE_OFFLOCK.on()),
            ("TWIN_BITS=1;60s", switches::TWIN_BITS.value() != "0"),
            ("RAY_QUERIES=0;60s", crate::native::shaders::walks_in_turn()),
        ] {
            assert_eq!(Schedule::parse(spec).is_ok(), on, "{spec}: only in a run started with it on");
        }
    }

    #[test]
    fn exact_fences_keep_the_passes_with_the_submitting_thread() {
        for (set, passes) in [
            ("ENCODE_PASSES=1,ENCODE_SUBMISSION=1", Some(true)),
            ("ENCODE_PASSES=1,ENCODE_SUBMISSION=1,EXACT_FENCES=0", Some(true)),
            ("ENCODE_PASSES=1,ENCODE_SUBMISSION=1,EXACT_FENCES=1", Some(false)),
            ("EXACT_FENCES=1", Some(false)),
            ("EXACT_FENCES=0", None),
        ] {
            for switch in [Switch::EncodePasses, Switch::EncodeSubmission] {
                assert_eq!(switch.unfenced(Schedule::parse_set(set).unwrap()), passes, "{set}");
            }
        }
    }

    #[test]
    fn file_arms_once_and_does_not_restart_the_clock_when_rewritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("schedule");
        let mut controller = Controller {
            source: Source::File(path.clone()),
            phase: None,
            last_poll: None,
        };
        let start = Instant::now();
        controller.poll(start);
        assert!(matches!(controller.source, Source::File(_)));
        std::fs::write(&path, "TEXTURE_HELPERS=1;60s").unwrap();
        controller.poll(start);
        assert!(matches!(controller.source, Source::File(_)));
        controller.poll(start + Duration::from_secs(1));
        std::fs::write(path, "TEXTURE_HELPERS=0;60s").unwrap();
        controller.poll(start + Duration::from_secs(2));
        let Source::Schedule(schedule) = controller.source else {
            panic!("schedule not armed")
        };
        assert_eq!(Switch::TextureHelpers.selected(schedule.sets[0]), Some(true));
    }
}

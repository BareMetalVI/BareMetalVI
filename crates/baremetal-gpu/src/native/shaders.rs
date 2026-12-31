//! Title shaders on the native host: the console container translated to DXIL for a 32-lane
//! host (`Options { wave32_host: true, .. }`: the console's wave64 compute programs run as two host
//! waves), DXIL to a Metal library through the converter (`create_compute_pipeline` and
//! `create_render_pipeline` on the backend: every library is its own file name, because Metal
//! keeps libraries by URL), pipelines cached by the content of their DXIL, and what the host
//! cannot run refused, logged and counted instead of failing the submission.
//!
//! Title memory at addresses the shader computes is found through the page table of
//! `baremetal_shader`'s "Title memory", which `super::addr` fills with views of the pools
//! themselves (the pool-offset contract). What a translated shader needs
//! from the host that this one does not give yet, and is refused for: buffer views read from the
//! heap by index, and the write marks and view addresses of the shadow-copy design. Graphics
//! pipelines are given the page table as compute ones are, for the vertex and the pixel stage
//! ([`gfx_page_table`]). See docs/metal-backend.md.

use super::frame_inputs::Role;
use super::list::{Binding, ComputePso};
use super::state::{self, Graphics};
use super::title::{why, MeshRefusal, Pipe, Title};
use std::collections::HashMap;
use std::rc::Rc;
use baremetal_backend::resources::*;
use baremetal_shader::emit::{HostShader, Options};

/// One policy for dispatch and translation, fixed for the process before prewarm workers run.
/// Opting in restores the existing builder path; it does not make refused stages supported.
pub(crate) fn builder_runs() -> bool {
    static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RUNS.get_or_init(|| {
        let runs = baremetal_core::switches::BVH_BUILDER.on();
        if !runs {
            tracing::info!("ray-tracing structure builder off (BAREMETAL_BVH_BUILDER=1 runs it)");
        }
        runs
    })
}

/// With the ray-tracing structure builder on (`BAREMETAL_BVH_BUILDER=1`), its own programs
/// translate with their atomics and coherent loads between global memory fences
/// (`Options::builder_fenced`; the fence half of #422's port of bulbulogludemir's VIctory-Metal
/// fork). Without them the arm64 title faults at world entry (#920). Part of the shader cache key.
#[cfg(target_os = "macos")]
fn builder_fenced() -> bool {
    baremetal_core::switches::BVH_BUILDER.on()
}

/// `o` for `container`: with [`builder_fenced`], a builder program (found as the pipeline
/// layer finds them, `crate::pipeline::is_builder_container`) gets `builder_fenced`.
fn fenced_options(container: &[u8], o: Options) -> Options {
    #[cfg(target_os = "macos")]
    return fenced_builder(builder_fenced(), container, ray_counted(container, ray_options(container, o)));
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        o
    }
}

/// [`fenced_options`] with the switch `on`.
#[cfg(target_os = "macos")]
pub(crate) fn fenced_builder(on: bool, container: &[u8], o: Options) -> Options {
    Options { builder_fenced: on && crate::pipeline::is_builder_container(container), ..o }
}

pub(super) fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::SAMPLE_MASK.on())
}

/// The translation settings of the native host.
pub fn options() -> Options {
    Options {
        wave32_host: true,
        volume_uav_range: baremetal_core::switch_on!(baremetal_core::switches::VOLUME_UAV_RANGE),
        zero_copy_memory: true,
        bvh_no_hit: !builder_runs(),
        shadow_occlusion: baremetal_core::switches::SHADER_SHADOW_OCCLUSION.on(),
        bvh_branch: bvh_branch(),
        ray_queries: ray_programs().map(|_| ray_bounds()),
        particle_local_waves: baremetal_core::switches::SHADER_PARTICLE_LOCAL_WAVES.on(),
        no_if_convert: baremetal_core::env_on("BAREMETAL_NO_IF_CONVERT"),
        no_sync_loops: baremetal_core::env_on("BAREMETAL_NO_SYNC_LOOPS"),
        no_comm_waves: baremetal_core::env_on("BAREMETAL_NO_COMM_WAVES"),
        // Lockstep in the paired form as the retry for compute groups of several console waves
        // that the other forms refuse (#376, #2); BAREMETAL_PAIRED_WAVES=0 turns it off. Part of
        // the options, so of the shader cache key.
        paired_waves: paired_waves(std::env::var("BAREMETAL_PAIRED_WAVES").ok().as_deref()),
        atomic_locks: atomic_locks(),
        barrier_fence: barrier_fence(),
        lds_bounds: baremetal_core::switches::LDS_BOUNDS.on(),
        lds_first_init: baremetal_core::switches::LDS_FIRST_INIT.on(),
        wide_loop_exits: baremetal_core::switches::SHADER_WIDE_LOOP_EXITS.on(),
        water_tile_lighting: baremetal_core::switches::SHADER_WATER_TILE_LIGHTING.on(),
        quad_sample_mask: sample_mask_on(),
        // `BAREMETAL_NATIVE_F16=1`: 16-bit multiply-adds as native halves (#708). Part of the
        // options, so of the shader cache key.
        native_f16: baremetal_core::switches::NATIVE_F16.on(),
        // Host companion sampler-words side buffer (`t3, space 2`) for #11 sampler-dword reads.
        sampler_words: true,
        ..Options::default()
    }
}

/// The programs `BAREMETAL_RAY_QUERIES` names: `1` every one (an empty list), else those whose hash
/// begins as one of a comma-separated list. `None` with it unset or 0, or without the structures.
fn ray_programs() -> Option<&'static [String]> {
    use baremetal_core::switches::{METAL_RT, RAY_QUERIES};
    static NAMED: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    NAMED.get_or_init(|| RAY_QUERIES.var().ok().filter(|_| METAL_RT.on()).and_then(|v| named_programs(&v))).as_deref()
}

/// Whether ray programs are given host ray queries at all.
#[cfg(target_os = "macos")]
pub(super) fn queries_on() -> bool {
    ray_programs().is_some()
}

/// The ray programs that keep the software walk, by hash.
static WALKING: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Whether the program of `hash`, once translated, keeps the software walk ([`note_ray_queries`]).
#[cfg(target_os = "macos")]
pub(crate) fn walks_in_software(hash: &str) -> bool {
    WALKING.lock().unwrap_or_else(|e| e.into_inner()).contains(hash)
}

fn named_programs(value: &str) -> Option<Vec<String>> {
    match value.trim() {
        "0" => None,
        "1" => Some(Vec::new()),
        list => Some(list.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect::<Vec<_>>())
            .filter(|named| !named.is_empty()),
    }
}

/// `o` for `container`: no ray queries where `BAREMETAL_RAY_QUERIES` names other programs.
#[cfg(target_os = "macos")]
fn ray_options(container: &[u8], o: Options) -> Options {
    let named = ray_programs().unwrap_or_default();
    if o.ray_queries.is_none() || named.is_empty() {
        return o;
    }
    let hash = blake3::hash(container).to_hex();
    Options { ray_queries: o.ray_queries.filter(|_| named.iter().any(|h| hash.starts_with(h.as_str()))), ..o }
}

/// The programs whose walks `BAREMETAL_RAY_COUNT` counts, by the start of their hashes; each one's
/// place in the list is its number (`Options::ray_count`).
fn counted_programs() -> &'static [String] {
    static NAMED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMED.get_or_init(|| {
        let mut named = baremetal_core::switches::RAY_COUNT.var().ok().and_then(|v| named_programs(&v)).unwrap_or_default();
        named.truncate(if walks_in_turn() { OWN_COUNTS } else { 2 * OWN_COUNTS });
        named
    })
}

/// Where the counters of the title's own walks start, in programs, in a run that has both walks
/// ([`walks_in_turn`]): past those of the queries.
const OWN_COUNTS: usize = baremetal_shader::emit::queries::COUNT_PROGRAMS as usize / 2;

#[cfg(target_os = "macos")]
fn ray_counted(container: &[u8], o: Options) -> Options {
    let named = counted_programs();
    if named.is_empty() {
        return o;
    }
    let hash = blake3::hash(container).to_hex();
    let own = if walks_in_turn() && o.ray_queries.is_none() { OWN_COUNTS } else { 0 };
    Options { ray_count: named.iter().position(|h| hash.starts_with(h.as_str())).map(|n| (n + own) as u8), ..o }
}

/// Every 5 s, what the walks `BAREMETAL_RAY_COUNT` counts met since the last time, from the counters
/// at `words` (`baremetal_shader`'s `queries::COUNT_WORDS`), which the GPU goes on adding to.
pub(super) fn note_ray_counts(words: *const u32) {
    use baremetal_shader::emit::queries::{COUNT_WALKS, COUNT_WORDS};
    use std::time::{Duration, Instant};
    static LAST: std::sync::Mutex<Option<(Instant, Vec<u32>)>> = std::sync::Mutex::new(None);
    let named = counted_programs();
    if named.is_empty() {
        return;
    }
    let mut last = LAST.lock().unwrap();
    let programs = named.len() + if walks_in_turn() { OWN_COUNTS } else { 0 };
    let n = programs * (COUNT_WALKS * COUNT_WORDS) as usize;
    let (at, before) = last.get_or_insert_with(|| (Instant::now(), vec![0; n]));
    if at.elapsed() < Duration::from_secs(5) {
        return;
    }
    *at = Instant::now();
    // SAFETY: the lock words hold `COUNT_PROGRAMS` programs' counters, and `programs` is not more.
    let now: Vec<u32> = (0..n).map(|k| unsafe { words.add(k).read_volatile() }).collect();
    let since: Vec<u32> = now.iter().zip(before.iter()).map(|(a, b)| a.wrapping_sub(*b)).collect();
    *before = now;
    for (k, walk) in since.chunks(COUNT_WORDS as usize).enumerate().filter(|(_, w)| w[0] > 0) {
        let (place, walk_no) = (k / COUNT_WALKS as usize, k % COUNT_WALKS as usize);
        let own_walk = walks_in_turn() && place >= OWN_COUNTS;
        let Some(program) = named.get(if own_walk { place - OWN_COUNTS } else { place }) else { continue };
        let c = RayCount::of(walk);
        tracing::info!(program, walk = walk_no, own_walk, rays = c.rays, hits = c.hits, share = c.share, mean = c.mean, p10 = c.at[0], p50 = c.at[1], p90 = c.at[2], "ray count");
    }
}

/// What one walk's counters say: the hits, their share of the rays, and their distance (each
/// counter's is the middle of what it covers): the mean and the 10th, 50th and 90th percentiles.
#[derive(Debug, PartialEq)]
pub(super) struct RayCount {
    pub rays: u32,
    pub hits: u64,
    pub share: f64,
    pub mean: f64,
    pub at: [f64; 3],
}

impl RayCount {
    pub(super) fn of(words: &[u32]) -> RayCount {
        use baremetal_shader::emit::queries::{COUNT_DISTANCES, COUNT_SMALLEST};
        let distance = |k: usize| {
            let edge = |k: usize| f64::from(f32::from_bits((COUNT_SMALLEST + k as u32) << 21));
            (edge(k) + edge(k + 1)) / 2.0
        };
        // (Past the largest finite t there is nothing.)
        let bins: Vec<(f64, u64)> = words[COUNT_DISTANCES as usize..]
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(k, &n)| (distance(k), u64::from(n)))
            .collect();
        let hits: u64 = bins.iter().map(|b| b.1).sum();
        let mean = bins.iter().map(|b| b.0 * b.1 as f64).sum::<f64>() / hits.max(1) as f64;
        let at = [10, 50, 90].map(|p| {
            let mut left = (hits * p).div_ceil(100);
            bins.iter().find(|b| { let here = left <= b.1; left = left.saturating_sub(b.1); here }).map_or(0.0, |b| b.0)
        });
        RayCount { rays: words[0], hits, share: hits as f64 / f64::from(words[0].max(1)), mean, at }
    }
}

/// `BAREMETAL_RAY_QUERY_REACH`: the longest ray a query traces, in the title's units; and whether
/// top levels keep their instances' seats (`BAREMETAL_METAL_RT_TOP_REFIT`).
fn ray_bounds() -> baremetal_shader::emit::queries::Bounds {
    let reach = baremetal_core::switches::RAY_QUERY_REACH.var().ok().and_then(|v| v.trim().parse::<f32>().ok());
    baremetal_shader::emit::queries::Bounds {
        reach: reach.filter(|r| *r > 0.0).map(f32::to_bits),
        seated: baremetal_metal::gfx::structures::top_refits() > 0,
        ..Default::default()
    }
}

/// `BAREMETAL_BVH_BRANCH`: how the ray node tests are written (`Options::bvh_branch`); 0 while the
/// builder is off, as no node is read then. Part of the options, so of the shader cache key.
fn bvh_branch() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match baremetal_core::switches::BVH_BRANCH.var().as_deref().map(str::trim) {
        Ok("1") if builder_runs() => 1,
        Ok("2") if builder_runs() => 2,
        _ => 0,
    })
}

/// `BAREMETAL_BARRIER_FENCE`: the form of group barriers that fence both LDS and UAVs (`emit`'s
/// `BarrierFence`, #323): `combined`, `lds` or `split`; unset, the translator's own. An A/B for the
/// converter's lowering of the combined barrier; another value warns once and is ignored. Part of
/// the options, so of the shader cache key.
fn barrier_fence() -> baremetal_shader::emit::BarrierFence {
    static FORM: std::sync::OnceLock<baremetal_shader::emit::BarrierFence> = std::sync::OnceLock::new();
    *FORM.get_or_init(|| {
        let value = std::env::var("BAREMETAL_BARRIER_FENCE").ok();
        baremetal_shader::emit::BarrierFence::from_switch(value.as_deref()).unwrap_or_else(|e| {
            tracing::warn!("BAREMETAL_BARRIER_FENCE: {e}; the translator's own barriers are kept");
            Default::default()
        })
    })
}

/// Whether the paired retry is on for `BAREMETAL_PAIRED_WAVES` set to `value`: unless it is `0`.
pub fn paired_waves(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Whether 64-bit image atomics run under lock words (`emit`, "Atomic locks"): on a GPU without
/// them (Apple7, #117). `BAREMETAL_ATOMIC_LOCKS=0` or `1` overrides. Part of the options, so of
/// the shader cache key.
fn atomic_locks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| locks_wanted(std::env::var("BAREMETAL_ATOMIC_LOCKS").ok().as_deref(), gpu_image_atomics_64()))
}

/// [`atomic_locks`] for a switch value and whether the GPU has the atomics.
pub(super) fn locks_wanted(switch: Option<&str>, gpu_has_them: bool) -> bool {
    match switch.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => !gpu_has_them,
    }
}

#[cfg(target_os = "macos")]
fn gpu_image_atomics_64() -> bool {
    baremetal_metal::metal::image_atomics_64()
}

#[cfg(not(target_os = "macos"))]
fn gpu_image_atomics_64() -> bool {
    true
}

/// A console shader container as DXIL for the native host.
pub fn translate(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, options())
}

/// A translation and whether it came from a valid cache entry. A repaired entry is a miss.
pub fn translate_with_cache_status(container: &[u8]) -> (Result<HostShader, String>, bool) {
    use std::sync::atomic::{AtomicBool, Ordering};

    let translated = AtomicBool::new(false);
    let result = translate_cached_on_miss(container, options(), || {
        translated.store(true, Ordering::Relaxed);
    });
    (result, !translated.load(Ordering::Relaxed))
}

/// Whether [`translate`]'s translation is in the disk cache already.
pub fn cached(container: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    return crate::shader_cache::native_present(
        container,
        &format!("{:?}", fenced_options(container, super::exposure::configure(container, options()))),
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        false
    }
}

/// Keeps `container`, as the run is about to translate it, for later warm-ups
/// (`crate::prewarm::keep`); nothing with the shader cache off.
#[cfg(target_os = "macos")]
pub fn keep(container: &[u8]) {
    if let Some(dir) = crate::prewarm::kept_dir() {
        crate::prewarm::keep(&dir, &blake3::hash(container).to_hex()[..16], container);
    }
}

/// The files of the containers earlier runs kept ([`keep`]).
#[cfg(target_os = "macos")]
pub fn kept() -> Vec<std::path::PathBuf> {
    crate::prewarm::kept_dir().map(|dir| crate::prewarm::kept(&dir)).unwrap_or_default()
}

/// Notes that a run linked `mesh` to `pixel` (`crate::prewarm::keep_pair`), for later warm-ups.
#[cfg(target_os = "macos")]
pub(crate) fn keep_pair(mesh: &[u8], pixel: Option<&[u8]>) {
    if let Some(dir) = crate::prewarm::pairs_dir() {
        let short = |c: &[u8]| blake3::hash(c).to_hex()[..16].to_string();
        crate::prewarm::keep_pair(&dir, &short(mesh), pixel.map(short).as_deref());
    }
}

/// The mesh+pixel pairs earlier runs linked ([`keep_pair`]): the files of their kept containers
/// ([`kept`]), the pixel one `None` for a mesh program drawn without one.
#[cfg(target_os = "macos")]
pub fn linked_pairs() -> Vec<(std::path::PathBuf, Option<std::path::PathBuf>)> {
    let (Some(pairs), Some(kept)) = (crate::prewarm::pairs_dir(), crate::prewarm::kept_dir()) else {
        return Vec::new();
    };
    crate::prewarm::pairs(&pairs)
        .into_iter()
        .map(|(mesh, pixel)| (kept.join(mesh), pixel.map(|p| kept.join(p))))
        .collect()
}

/// Links the containers `mesh` and `pixel` into the linked shader cache, as a run's draw would
/// (`Shader::native_linked`). Returns whether the cache held them already, and whether the link
/// was made (a refusal is cached too, and is `false`).
#[cfg(target_os = "macos")]
pub fn link(mesh: &[u8], pixel: Option<&[u8]>) -> (bool, bool) {
    let (cached, linked) = crate::pipeline::link_cached(mesh, pixel, false, true);
    (cached, linked.is_some())
}

/// The container in one of [`kept`]'s files; `None` if it is damaged.
#[cfg(target_os = "macos")]
pub fn read_kept(file: &std::path::Path) -> Option<Vec<u8>> {
    crate::prewarm::read_kept(file)
}

/// [`baremetal_shader::emit::translate_with`] through the on-disk cache (`shader_cache::native_shader`):
/// `o` is part of the key.
fn translate_cached(container: &[u8], o: Options) -> Result<HostShader, String> {
    translate_cached_on_miss(container, o, || {})
}

/// [`translate_cached`] in another form than the plain one, for how a draw or dispatch uses the
/// program; `forms_late=` counts those the cache did not hold.
fn translate_form(container: &[u8], o: Options) -> Result<HostShader, String> {
    translate_cached_on_miss(container, o, || {
        #[cfg(target_os = "macos")]
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::FormsLate, 1);
    })
}

fn translate_cached_on_miss(
    container: &[u8],
    o: Options,
    on_miss: impl Fn() + Send + Sync,
) -> Result<HostShader, String> {
    let o = fenced_options(container, super::exposure::configure(container, o));
    let translate = |c: &[u8]| {
        on_miss();
        baremetal_shader::emit::translate_with(c, o).map_err(|e| e.to_string())
    };
    #[cfg(target_os = "macos")]
    let shader = crate::shader_cache::native_shader(container, &format!("{o:?}"), translate);
    #[cfg(not(target_os = "macos"))]
    let shader = translate(container);
    if o.bvh_branch > 0 && shader.as_ref().is_ok_and(|s| s.stage == baremetal_shader::HwStage::Cs) {
        note_node_tests(container, o.bvh_branch);
    }
    if ray_programs().is_some() {
        let why = baremetal_shader::emit::queries::last();
        let why = if o.ray_queries.is_some() { why } else { Some(Err("not a program the switch names".into())) };
        if let Ok(s) = &shader {
            note_ray_queries(container, s, why);
        }
    }
    shader
}

/// The ray node tests (`image_bvh_intersect_ray`, `image_bvh64_intersect_ray`) in a compute
/// container's code, which it holds packed; also in one the host put together from pieces.
fn node_tests(container: &[u8]) -> usize {
    instructions(container, |name| name.starts_with("image_bvh"))
}

/// How many instructions of `container`'s programs have such a name.
fn instructions(container: &[u8], such: impl Fn(&str) -> bool) -> usize {
    use baremetal_shader::FourCC;
    let programs = baremetal_shader::Container::parse(container)
        .ok()
        .and_then(|c| baremetal_shader::native_programs(c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?.data).ok())
        .unwrap_or_default();
    let list = programs.iter().filter_map(|p| baremetal_shader::gfx10::decode(&p.code).ok()).flatten();
    list.filter(|i| i.name().is_some_and(&such)).count()
}

/// Says that a ray program was given `BAREMETAL_BVH_BRANCH`'s node tests, translated now or taken
/// from the cache.
fn note_node_tests(container: &[u8], mode: u8) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static PROGRAMS: AtomicUsize = AtomicUsize::new(0);
    let node_tests = node_tests(container);
    if node_tests > 0 {
        let programs = PROGRAMS.fetch_add(1, Relaxed) + 1;
        let program = &blake3::hash(container).to_hex()[..8];
        tracing::info!(program, node_tests, mode, programs, "bvh branch: a ray program");
    }
}

/// Whether `shader` traces ray queries: it binds a structure for them.
fn traces_queries(shader: &HostShader) -> bool {
    use baremetal_shader::emit::queries::{SLOT_STRUCTURE, STRUCTURES};
    shader.root_srvs.iter().any(|s| (SLOT_STRUCTURE..SLOT_STRUCTURE + STRUCTURES).contains(s))
}

/// Whether ray programs are made with the title's own walk too: `BAREMETAL_AB_SCHEDULE` names
/// `RAY_QUERIES`, which compares the two walks inside one run.
pub(super) fn walks_in_turn() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let named = || baremetal_core::switches::AB_SCHEDULE.var().is_ok_and(|s| s.contains("RAY_QUERIES"));
    *ON.get_or_init(|| ray_programs().is_some() && named())
}

/// Counts the ray programs `BAREMETAL_RAY_QUERIES` gave host ray queries and those that keep the
/// software walk, and says which and why, translated now or taken from the cache.
fn note_ray_queries(container: &[u8], shader: &HostShader, why: Option<Result<usize, String>>) {
    use baremetal_shader::emit::queries;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static TAKEN: AtomicUsize = AtomicUsize::new(0);
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    if shader.stage != baremetal_shader::HwStage::Cs {
        return;
    }
    let taken = traces_queries(shader);
    let node_tests = node_tests(container);
    if node_tests == 0 {
        return;
    }
    let count = if taken { &TAKEN } else { &KEPT };
    count.fetch_add(1, Relaxed);
    let hash = blake3::hash(container).to_hex();
    if !taken {
        WALKING.lock().unwrap_or_else(|e| e.into_inner()).insert(hash[..16].to_owned());
    }
    let why = match why {
        Some(Err(why)) => why,
        Some(Ok(walks)) => format!("{walks} walks"),
        None => "from the cache".into(),
    };
    let (hardware, software) = (TAKEN.load(Relaxed), KEPT.load(Relaxed));
    let program = &hash[..8];
    tracing::info!(program, node_tests, taken, hardware, software, why, "ray queries: a ray program");
}

/// A compute shader's container translated for dispatches of thread counts
/// (`Options::thread_counts`).
pub fn translate_threads(container: &[u8]) -> Result<HostShader, String> {
    translate_form(container, Options { thread_counts: true, ..options() })
}

/// `BAREMETAL_SHADER_OPT_B`: the bits of the second form of compute programs; 0 without one.
pub(super) fn second_bits() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| baremetal_core::switches::SHADER_OPT_B.value().trim().parse().unwrap_or(0))
}

/// The one of [`second_bits`] that is the host's and not the translator's: the second form goes
/// without the bounds checks `BAREMETAL_TYPED_WRITES_UNCHECKED` leaves out.
pub(super) const SECOND_UNCHECKED: u32 = 1 << 31;

/// What a second form's name ends in, for the pass timing to tell it from the first.
pub const SECOND: &str = " second";

/// Before it in the name of a title's own walk that is dispatched together with the queries.
const SAME_RAYS: &str = " same rays";

/// The second form of compute program `name`, with its name: `container` translated with
/// [`second_bits`] besides the bits of `first`. `None` where they change nothing, and where they
/// change what the program binds, which stays the first form's ([`binds_alike`]).
///
/// Of a ray program whose walks take turns ([`walks_in_turn`]) it is the title's own walk. Where rays
/// are counted and the program writes to images only, both are dispatched each time, for the same rays.
pub fn second_form(container: &[u8], name: &str, first: &HostShader) -> Option<(String, HostShader)> {
    if walks_in_turn() && traces_queries(first) {
        let own = translate_cached(container, Options { ray_queries: None, ..options() }).ok()?;
        let not_images = |name: &str| name.contains("atomic") || name.contains("store") && !name.starts_with("image_");
        let both = !counted_programs().is_empty() && instructions(container, not_images) == 0;
        let same = if both { SAME_RAYS } else { "" };
        tracing::info!("{name} has the title's own walk too (BAREMETAL_AB_SCHEDULE){same}");
        return Some((format!("{name}{same}{SECOND}"), own));
    }
    let bits = second_bits();
    if bits == 0 {
        return None;
    }
    let named = format!("{name}{SECOND}");
    let checked = |name| compute_binding(name, first, bits).needs_bounds_check();
    let second = translate_cached(container, Options { shader_opt: bits & !SECOND_UNCHECKED, ..options() });
    let why = match second {
        Ok(second) if second.dxil == first.dxil && (bits & SECOND_UNCHECKED == 0 || checked(name) == checked(&named)) => return None,
        Ok(second) if binds_alike(first, &second) => return Some((named, second)),
        Ok(_) => "it binds other arguments".into(),
        Err(e) => e,
    };
    tracing::warn!("{name} has no second form: {why}");
    None
}

/// The two programs that take the place of compute program `name` under `BAREMETAL_SPLIT_TAPS`, if it is
/// one of those (`split_taps.rs`).
pub fn split_forms(container: &[u8], name: &str, first: &HostShader) -> Vec<(String, HostShader)> {
    super::split_taps::forms(name, first, |part| translate_cached(container, Options { split_taps: Some(part), ..options() }))
}

/// A compute program's second form, and what `BAREMETAL_SHADER_OPT_B_PICK` knows it by.
pub(super) struct SecondForm<B: GraphicsBackend> {
    pub(super) pso: Rc<ComputePso<B>>,
    /// The first 8 digits of the program's hash.
    pub(super) program: u32,
    /// Its place among all programs with a second form, sorted by `program`.
    pub(super) place: usize,
    /// Whether [`Self::fits`] has told of it.
    pub(super) told: std::cell::Cell<bool>,
}

#[cfg(target_os = "macos")]
impl<B: super::host::DescriptorBackend> SecondForm<B> {
    /// Whether a dispatch with these arguments can run it: the views of its [`Binding::fixed_reads`] are long enough. Where
    /// one is not the first form runs, which is counted, and logged once.
    pub(super) fn fits(
        &self,
        host: &super::host::NativeHost<B>,
        heap: Option<&Rc<super::list::NativeHeap<B>>>,
        root: &[Option<super::list::Root<B>>],
    ) -> bool {
        let reads = self.pso.binding.iter().flat_map(|b| b.fixed_reads.iter().flatten());
        let Some((read, found)) = reads.map(|r| (r, host.view_words(heap, root, r))).find(|(r, w)| !host.holds(r, *w)) else {
            return true;
        };
        baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::SecondShort, 1);
        if !self.told.replace(true) {
            tracing::info!("compute {:08x} runs its first form where a view is short: {read:?}, {found:x?}", self.program);
        }
        false
    }
}

/// The programs with a second form by their place, for the log. `None` where nothing picks among them.
pub fn second_forms_by_place() -> Option<String> {
    if !baremetal_core::switches::SHADER_OPT_B_PICK.is_set() {
        return None;
    }
    super::glue::with_title(|t| {
        let forms = t.host.second_forms.borrow();
        let mut places: Vec<_> = forms.values().map(|s| (s.place, s.program)).collect();
        places.sort_unstable();
        places.iter().map(|(place, program)| format!("{place}:{program:08x}")).collect::<Vec<_>>().join(" ")
    })
}

/// Whether a dispatch set up for `first` can run `second`: only their code differs.
pub(super) fn binds_alike(first: &HostShader, second: &HostShader) -> bool {
    threads_of(&first.dxil) == threads_of(&second.dxil)
        && *second == HostShader { dxil: second.dxil.clone(), ..first.clone() }
}

/// A vertex shader's rectangle variant: guessed attribute strips or described output expansion.
pub fn translate_rect(container: &[u8]) -> Result<HostShader, String> {
    translate_form(container, Options { rect_list: true, ..options() })
}

/// A vertex shader's container translated to write layers too (`Options::instance_layers`).
#[cfg(target_os = "macos")]
pub fn translate_layers(container: &[u8], step: u32, first: u32) -> Result<HostShader, String> {
    translate_form(container, Options { instance_layers: Some((step, first)), ..options() })
}

/// A guessed vertex shader's container translated for rectangle lists or not, writing the
/// `TEXCOORD` parameters in `extra` (bit n) too: those its pixel shader reads and it does not write;
/// with `pixel_reads`, exporting what its pixel shader reads (`Options::pixel_reads`).
pub fn translate_extra(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32], pixel_reads: Option<(u32, u64)>) -> Result<HostShader, String> {
    translate_form(container, Options { rect_list: rect, extra_params: extra, copy_params, pixel_reads, ..options() })
}

/// Whether [`translate_extra`]'s translation is in the disk cache already.
pub fn extra_cached(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32], pixel_reads: Option<(u32, u64)>) -> bool {
    let o = Options { rect_list: rect, extra_params: extra, copy_params, pixel_reads, ..options() };
    #[cfg(target_os = "macos")]
    return crate::shader_cache::native_present(
        container,
        &format!("{:?}", fenced_options(container, super::exposure::configure(container, o))),
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, rect, extra, copy_params, pixel_reads, o);
        false
    }
}

/// A pixel shader's container translated for colour targets of integer formats (bit n: target n).
pub fn translate_targets(container: &[u8], integer: u8) -> Result<HostShader, String> {
    translate_form(container, Options { integer_targets: integer, ..options() })
}

/// Whether [`translate_targets`]'s translation is in the disk cache already.
pub fn targets_cached(container: &[u8], integer: u8) -> bool {
    let o = Options { integer_targets: integer, ..options() };
    #[cfg(target_os = "macos")]
    return crate::shader_cache::native_present(
        container,
        &format!("{:?}", fenced_options(container, super::exposure::configure(container, o))),
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (container, o);
        false
    }
}

/// Bit n set: colour target n has an integer format.
pub fn integer_targets(color: &[Format]) -> u8 {
    color.iter().enumerate().filter(|(n, f)| *n < 8 && f.is_integer()).fold(0, |m, (n, _)| m | 1 << n)
}

/// Whether a described graphics pipeline whose vertex or pixel shader reads title memory at
/// computed addresses is given the page table (as compute, mesh and guessed pipelines always
/// are). `BAREMETAL_GFX_PAGE_TABLE=0` refuses such a pipeline as before; for comparing pictures.
pub fn gfx_page_table() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_GFX_PAGE_TABLE").as_deref() != Ok("0"))
}

/// Whether a described pipeline's rectangle list with stage-in vertex attributes is drawn (as
/// strips, [`state::rect_strip`]). `BAREMETAL_RECT_STAGE_IN=0` refuses it as before; for comparing
/// pictures.
pub fn rect_stage_in() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_RECT_STAGE_IN").as_deref() != Ok("0"))
}

/// What the host cannot give a translated shader (the reason is the refusal's); `memory`: it can
/// give the page table (compute, mesh and guessed graphics shaders, and described graphics
/// shaders unless [`gfx_page_table`] is off). A shader that indexes the resource
/// heap itself is not refused here: the bound heaps are at the converter's heap slots for every
/// stage (`bind_root_render`, `bind_root` in `baremetal-metal`).
pub fn unsupported(shader: &HostShader, memory: bool) -> Option<&'static str> {
    if shader.memory_writes {
        return Some("marks the pages it writes (translated without zero_copy_memory)");
    }
    if shader.memory && !memory {
        return Some("reads title memory through the page table in a graphics pipeline");
    }
    // The host translates without write marks, so a shader's `view_marks` is its atomics' lock
    // words, which it binds (`Binding::atomic_locks`) when the locks are on, or the counts of the
    // first-lane check, of compute's rays (`Options::ray_count`) or of missed writes, in the same buffer.
    if shader.view_marks
        && !options().atomic_locks
        && !baremetal_shader::emit::check_same_lanes()
        && !baremetal_shader::emit::count_outside()
        && shader.stage != baremetal_shader::HwStage::Cs
    {
        return Some("needs write marks");
    }
    None
}

/// Why a vertex shader and pixel shader cannot be a pipeline of the host, if they cannot.
fn refusal(vs: &HostShader, ps: Option<&HostShader>, memory: bool) -> Option<&'static str> {
    for s in [Some(vs), ps].into_iter().flatten() {
        if let Some(why) = unsupported(s, memory) {
            return Some(why);
        }
    }
    None
}

/// The thread-group size a compute container declares (`PSV0`'s runtime info).
pub fn threads_of(dxil: &[u8]) -> Option<[usize; 3]> {
    use baremetal_shader::{Container, FourCC};
    let container = Container::parse(dxil).ok()?;
    let part = container.part(FourCC::PSV0)?;
    // The runtime info is 48 bytes from version 2 on; the group size is its last three words.
    if u32::from_le_bytes(part.data.get(..4)?.try_into().ok()?) < 48 {
        return None;
    }
    let d = part.data.get(40..52)?;
    let n = |k: usize| u32::from_le_bytes(d[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
    Some([n(0), n(1), n(2)]).filter(|t| t.iter().all(|&n| n > 0))
}

/// The bytes Metal counts for a mesh program's outputs, by the translator's measure
/// (`baremetal_shader::emit::mesh_footprint`, checked against Metal's own count).
pub(crate) fn metal_mesh_bytes(dxil: &[u8]) -> Option<u32> {
    baremetal_shader::emit::metal_mesh_bytes(dxil)
}

/// Whether a mesh program over Metal's output limit is made to fit (`translate_fitted`: its
/// outputs reordered, then drawn in passes). `BAREMETAL_MESH_FIT=0` leaves it as linked, so it is
/// refused as before; for comparing pictures.
pub fn mesh_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_MESH_FIT").as_deref() != Ok("0"))
}

/// Default on for the native Metal host. The override only bypasses this
/// size guard; it does not add the missing native mesh dispatch support.
fn refuse_over_limit_mesh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BAREMETAL_MESH_OVER_LIMIT").as_deref() != Ok("1"))
}

/// Counts of what the shader path did, and why it refused what it did.
#[derive(Default, Debug, Clone)]
pub struct ShaderStats {
    /// Pipelines made.
    pub pipelines: u64,
    /// Pipelines served from the library cache.
    pub cached: u64,
    /// Times a pipeline was not compiled within `Title::compile_wait`: its work is dropped that
    /// time and nothing is cached, so a later use picks the pipeline up.
    pub put_off: u64,
    /// Refusals, by reason, with how often.
    pub refused: Vec<(String, u64)>,
    /// Mesh source shaders warned for output storage, independently of the bounded detail list.
    mesh_limits: std::collections::HashSet<String>,
    /// Pipeline variants refused for mesh output storage.
    pub mesh_over_limit: u64,
    /// Refusals whose reason came after `refused` held its 256 reasons: counted, not detailed (#17).
    pub refused_past_cap: u64,
    /// Mesh pipelines made of a program drawn in several passes to fit Metal's mesh output
    /// limit (`baremetal_shader::emit::MeshSplit`).
    pub mesh_split: u64,
    /// While `solid_ahead` makes pipelines: not the title's own work.
    pub(crate) quiet: bool,
}

impl ShaderStats {
    /// All refusals.
    pub fn refusals(&self) -> u64 {
        self.refused.iter().map(|r| r.1).sum::<u64>() + self.mesh_over_limit + self.refused_past_cap
    }

    fn mesh_limit(&mut self, shader: &str, bytes: u32) {
        self.mesh_over_limit += 1;
        if self.mesh_limits.insert(shader.to_owned()) {
            tracing::warn!(shader, bytes, limit = baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES,
                "mesh outputs exceed Metal's limit; pipeline refused");
        }
    }

    fn refuse(&mut self, what: &str, reason: String) {
        let key = format!("{what}: {reason}");
        let listed = self.refused.len() < 256;
        match self.refused.iter_mut().find(|r| r.0 == key) {
            Some(r) => r.1 += 1,
            None if listed => {
                tracing::warn!(shader = what, %reason, "title shader refused; its work is dropped");
                self.refused.push((key, 1));
            }
            None => {
                if self.refused_past_cap == 0 {
                    tracing::warn!(shader = what, %reason, "title shader refused; its work is dropped (256 reasons listed: later new reasons are counted, not logged)");
                }
                self.refused_past_cap += 1;
            }
        }
    }
}

/// What a compute pipeline is kept by: its DXIL and the rest of its translation, which holds
/// what the host binds it by and the DXIL does not. One program under two root signatures
/// translates to the same DXIL with other user data
/// (`compute_pipelines_of_one_dxil_keep_each_binding`). [`Binding::of`] reads the stage, user
/// data, root views, `memory`, `view_addresses`, `view_marks`, static samplers, table entries and
/// `heap`; the other fields (`samplers`, `memory_writes`, `heap_writes`, `splits`) are hashed too,
/// so the key covers the whole translation. Every field is named, so a new one must be placed
/// here. The pipeline's `name` is for diagnostics; only whether it is a [`SECOND`] form counts,
/// which may differ from the first by its bounds checks alone.
fn compute_key(name: &str, shader: &HostShader) -> [u8; 32] {
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory,
        memory_writes,
        view_addresses,
        sampler_words,
        heap,
        heap_writes,
        view_marks,
        splits,
        table_entries,
    } = shader;
    let mut h = blake3::Hasher::new();
    h.update(dxil);
    h.update(format!("{stage:?} {user_data:?} {samplers:?} {static_samplers:?} {root_cbvs:?} {root_srvs:?} {root_uavs:?} {memory} {memory_writes} {view_addresses} {sampler_words} {heap} {heap_writes} {view_marks} {splits:?} {table_entries:?} {}", name.ends_with(SECOND)).as_bytes());
    *h.finalize().as_bytes()
}

/// What the host binds compute program `name` by; `bits` are the [`second_bits`].
pub(super) fn compute_binding(name: &str, shader: &HostShader, bits: u32) -> Binding {
    let mut binding = Binding { name: name.into(), role: Role::of(name, &[]).filter(|_| !super::split_taps::is_work(name)), ..Binding::of(shader) };
    // (A program with fixed reads makes its other checks itself, those of its atomics too, and `SecondForm::fits` looks
    // at the fixed ones.)
    let second = name.ends_with(SECOND);
    let own = second && binding.fixed_reads.is_some();
    binding.typed_unchecked |= own || second && bits & SECOND_UNCHECKED != 0;
    binding.has_buffer_uav &= !own;
    binding
}

/// A compute program (name, translation) to be made before the title runs and, if the host can run
/// it, its key, its group size and what the host binds it by. All that is read from the DXIL, 1.4 ms
/// a program: once and on all cores, not in each round of [`Title::prepare_compute_round`], whose
/// compile threads waited for it five sixths of the time.
pub struct ToMake<'a>(&'a (String, HostShader), Option<([u8; 32], [usize; 3], Binding)>);

// SAFETY: the `Rc`s of a binding just read (its name; no pixel stage) are its alone and move with it.
unsafe impl Send for ToMake<'_> {}

impl<'a> ToMake<'a> {
    pub fn all(programs: &'a [(String, HostShader)]) -> Vec<Self> {
        baremetal_platform::thread::on_all_cores(programs, |program| {
            let (name, shader) = program;
            let threads = threads_of(&shader.dxil).filter(|_| unsupported(shader, true).is_none());
            Self(program, threads.map(|threads| (compute_key(name, shader), threads, compute_binding(name, shader, second_bits()))))
        })
    }
}

/// The pipelines made, by the content of their DXIL (and, for compute, their binding; for
/// graphics, their state).
pub struct Libraries<B: GraphicsBackend> {
    compute: HashMap<[u8; 32], Pipe<B>>,
    render: HashMap<[u8; 32], Pipe<B>>,
}

impl<B: GraphicsBackend> Default for Libraries<B> {
    fn default() -> Self {
        Libraries {
            compute: HashMap::new(),
            render: HashMap::new(),
        }
    }
}

impl<B: PresentBackend + super::host::DescriptorBackend> Title<B> {
    /// The compute pipeline of a translated shader: from the cache when its DXIL was converted
    /// before, else converted now. [`Pipe::Refused`] (counted) when the host cannot run it.
    pub fn compute_pipe(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        // Shaders indexing the heap themselves run: the heaps are bound for compute as for render
        // (`heap_tests::a_compute_shader_loads_a_texture_by_heap_index`).
        if let Some(why) = unsupported(shader, true) {
            self.shaders.refuse(name, why.into());
            return Pipe::Refused(why::UNSUPPORTED);
        }
        let key = compute_key(name, shader);
        if let Some(p) = self.libraries.compute.get(&key) {
            self.shaders.cached += 1;
            if let Pipe::Compute(c) = p {
                self.host.backend.share_pipeline(&c.pso, name);
            }
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_compute(shader, name);
        #[cfg(target_os = "macos")]
        if baremetal_metal::metal::render_compile_wait_pending() {
            return made;
        }
        if self.shaders.put_off == put_off {
            self.libraries.compute.insert(key, made.clone());
        }
        made
    }

    fn make_compute(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        let Some(threads) = threads_of(&shader.dxil) else {
            self.shaders.refuse(name, "no thread group size".into());
            return Pipe::Refused(why::NO_THREADS);
        };
        // Translator output carries no root signature: the argument buffer is laid out by the
        // binding the host fills it by.
        let binding = compute_binding(name, shader, second_bits());
        let made = self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), self.compile_wait);
        match made {
            #[cfg(target_os = "macos")]
            Ok(None) if baremetal_metal::metal::render_compile_wait_pending() => Pipe::Refused(why::PUT_OFF_COMPILE),
            Ok(None) => self.put_off(),
            Ok(Some(pso)) => {
                self.shaders.pipelines += 1;
                self.host.backend.name_pipeline(&pso, name);
                Pipe::Compute(Rc::new(ComputePso {
                    pso,
                    threads,
                    binding: Some(binding),
                }))
            }
            Err(e) => {
                #[cfg(target_os = "macos")]
                self.compile_failed(name, &e);
                self.shaders.refuse(name, format!("conversion: {e}"));
                Pipe::Refused(why::CONVERSION)
            }
        }
    }

    /// One round of making the compute pipelines of `open` ([`ToMake`]) before the title
    /// runs (`glue::prepare_compute`), into the library [`Self::compute_pipe`] looks in. The first
    /// round starts every compile on the `pipeline-compile` threads; later rounds pick up those
    /// done. Returns the ones still compiling, and how many were made and how many failed. Quiet:
    /// what the title never uses is not counted or logged as its own work, and a shader the host
    /// refuses is left for the title's use to refuse (and count) as before.
    pub fn prepare_compute_round<'a>(&mut self, open: Vec<ToMake<'a>>) -> (Vec<ToMake<'a>>, usize, usize) {
        let (mut left, mut made, mut failed) = (Vec::new(), 0, 0);
        for ToMake(program, how) in open {
            let Some((key, threads, binding)) = how.filter(|(key, ..)| !self.libraries.compute.contains_key(key)) else { continue };
            let (name, shader) = program;
            match self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), std::time::Duration::ZERO) {
                Ok(None) => left.push(ToMake(program, Some((key, threads, binding)))),
                Ok(Some(pso)) => {
                    made += 1;
                    self.host.backend.name_pipeline(&pso, name);
                    self.libraries.compute.insert(key, Pipe::Compute(Rc::new(ComputePso { pso, threads, binding: Some(binding) })));
                }
                Err(e) => {
                    failed += 1;
                    // Read at each failure: they are few (`failed=` of the warm-up line).
                    if baremetal_core::env_on("BAREMETAL_TRACE_WARM_FAILS") {
                        tracing::warn!("warm: compute pipeline {name} failed before the title: {e}");
                    }
                }
            }
        }
        (left, made, failed)
    }

    /// Tells the host the second form ([`second_form`]) of each program in `made`, where it comes
    /// right after the first; both are in the library.
    pub fn pair_second_forms(&self, made: &[(String, HostShader)]) {
        for pair in made.windows(2).filter(|pair| pair[1].0.ends_with(SECOND)) {
            let [first, second] = [0, 1].map(|i| self.libraries.compute.get(&compute_key(&pair[i].0, &pair[i].1)));
            if let (Some(Pipe::Compute(first)), Some(Pipe::Compute(second))) = (first, second) {
                self.host.backend.share_pipeline(&second.pso, &pair[1].0);
                if traces_queries(&pair[0].1) && !traces_queries(&pair[1].1) {
                    let own = (second.clone(), pair[1].0.contains(SAME_RAYS));
                    self.host.own_walks.borrow_mut().insert(Rc::as_ptr(first) as usize, own);
                    continue;
                }
                let hash = pair[0].0.trim_start_matches("compute ").get(..8);
                let program = hash.and_then(|hash| u32::from_str_radix(hash, 16).ok()).unwrap_or(0);
                let second = SecondForm { pso: second.clone(), program, place: 0, told: Default::default() };
                self.host.second_forms.borrow_mut().insert(Rc::as_ptr(first) as usize, second);
            }
        }
        // By name: a first start makes the slowest first, and other programs come in between.
        for (work, _) in made.iter().filter(|m| super::split_taps::is_work(&m.0)) {
            let of = |name: &str| made.iter().find(|m| m.0 == name).and_then(|m| self.libraries.compute.get(&compute_key(&m.0, &m.1)));
            let name = super::split_taps::whole(work);
            if let (Some(Pipe::Compute(first)), Some(Pipe::Compute(work)), Some(Pipe::Compute(read))) = (of(name), of(work), of(&super::split_taps::read(name))) {
                self.host.pair_split(name, first, work, read);
                tracing::info!("{name} runs in two passes (BAREMETAL_SPLIT_TAPS)");
            }
        }
        let mut forms = self.host.second_forms.borrow_mut();
        let mut forms: Vec<_> = forms.values_mut().collect();
        forms.sort_unstable_by_key(|second| second.program);
        for (place, second) in forms.into_iter().enumerate() {
            second.place = place;
        }
    }

    /// The title's own walk of ray program `queries`, where the two take turns, and whether both are
    /// dispatched each time.
    pub(super) fn own_walk(&self, queries: &Rc<ComputePso<B>>) -> Option<(Rc<ComputePso<B>>, bool)> {
        self.host.own_walks.borrow().get(&(Rc::as_ptr(queries) as usize)).cloned()
    }

    /// What a dispatch of `pso` is recorded with: the walk of this phase (`BAREMETAL_RAY_QUERIES`),
    /// behind the other one where both are dispatched each time.
    pub(super) fn walks(&self, pso: Rc<ComputePso<B>>) -> (Option<Rc<ComputePso<B>>>, Rc<ComputePso<B>>) {
        #[cfg(target_os = "macos")]
        if let Some((own, both)) = self.own_walk(&pso) {
            let queries = super::ab::Switch::RayQueries.enabled(true);
            baremetal_metal::frame_time::count(baremetal_metal::frame_time::Metric::SecondForm, u64::from(!queries));
            let (first, last) = if queries { (own, pso) } else { (pso, own) };
            return (both.then_some(first), last);
        }
        (None, pso)
    }

    /// The render pipeline of a translated vertex/mesh producer, pixel shader and graphics state.
    /// A mesh producer (`HwStage::Ms`: a described mesh stage of a stream pipeline, or a guessed
    /// vertex program that exports primitives) makes a mesh pipeline, also [`Pipe::Render`].
    /// For mesh pipelines `name` identifies the source mesh, independent of the pixel pairing.
    pub fn render_pipe(
        &mut self,
        vs: &HostShader,
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        self.render_pipe_passes(vs, &[], ps, graphics, name)
    }

    /// [`render_pipe`](Self::render_pipe) of a mesh program and the further passes it is drawn
    /// in (`baremetal_shader::emit::translate_fitted`): one pipeline, whose mesh draws run every
    /// pass. It is refused whole if any pass is over the limit.
    pub fn render_pipe_passes(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        if std::iter::once(&vs).chain(more).any(|pass| self.refuse_mesh(pass, name)) {
            return Pipe::MeshRefused(MeshRefusal::OverLimit);
        }
        if let Some(why) = refusal(vs, ps, graphics.is_guessed() || vs.stage == baremetal_shader::HwStage::Ms || gfx_page_table()) {
            self.shaders.refuse(name, why.into());
            return if vs.stage == baremetal_shader::HwStage::Ms { Pipe::MeshRefused(MeshRefusal::NoPipeline) } else { Pipe::Refused(why::UNSUPPORTED) };
        }
        let mut h = blake3::Hasher::new();
        h.update(&vs.dxil);
        h.update(ps.map_or(&[][..], |p| &p.dxil));
        h.update(format!("{graphics:?}").as_bytes());
        for pass in more {
            h.update(b"pass").update(&pass.dxil.len().to_le_bytes()).update(&pass.dxil);
        }
        // The arguments are part of the pipeline's binding.
        h.update(format!("{:?}{:?}", vs.user_data, ps.map(|p| &p.user_data)).as_bytes());
        let key = *h.finalize().as_bytes();
        if let Some(p) = self.libraries.render.get(&key) {
            self.shaders.cached += 1;
            self.count_solid(graphics, true);
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_render(vs, more, ps, graphics, name);
        #[cfg(target_os = "macos")]
        if baremetal_metal::metal::render_compile_wait_pending() {
            return made;
        }
        if self.shaders.put_off == put_off {
            self.libraries.render.insert(key, made.clone());
            self.count_solid(graphics, false);
        }
        made
    }

    /// Counts a pipeline of the kinds `solid_ahead` makes at the title's first draw with it: `ready`
    /// (made ahead, or another of the title's objects had it), or made for that draw.
    fn count_solid(&self, graphics: &Graphics, ready: bool) {
        #[cfg(target_os = "macos")]
        if !self.shaders.quiet && super::solid_ahead::first_stage(graphics).is_some() {
            use baremetal_metal::frame_time::{Metric, count};
            count(if ready { Metric::SolidAhead } else { Metric::SolidLate }, 1);
        }
    }

    /// A pipeline Metal is still compiling: no pipeline this time, and the caller caches nothing.
    fn put_off(&mut self) -> Pipe<B> {
        self.shaders.put_off += 1;
        if self.shaders.put_off.is_power_of_two() && !self.shaders.quiet {
            tracing::info!(put_off = self.shaders.put_off, "pipelines put off for their compiles so far");
        }
        Pipe::Refused(why::PUT_OFF_COMPILE)
    }

    fn make_render(
        &mut self,
        vs: &HostShader,
        more: &[&HostShader],
        ps: Option<&HostShader>,
        g: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        let mesh = vs.stage == baremetal_shader::HwStage::Ms;
        let failed = |w| if mesh { Pipe::MeshRefused(MeshRefusal::ConversionFailed) } else { Pipe::Refused(w) };
        for pass in std::iter::once(&vs).chain(more).filter(|_| mesh) {
            match baremetal_shader::emit::metal_mesh_bytes(&pass.dxil) {
                Some(bytes) if bytes > baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES => {
                    // A mesh can occur in many target-format variants. Warn once by source shader,
                    // but keep the refusal reason in every cached pipeline for per-dispatch counts.
                    self.shaders.mesh_limit(name, bytes);
                    return Pipe::MeshRefused(MeshRefusal::OverLimit);
                }
                None => {
                    self.shaders.refuse(name, "mesh output footprint is unknown".into());
                    return failed(why::STATE);
                }
                _ => {}
            }
        }
        let mut rect_strip = false;
        let (attributes, mut streams) = if mesh { (Vec::new(), Vec::new()) } else {
            let Some(reads) = state::vertex_inputs(&vs.dxil) else {
                self.shaders.refuse(name, "no input signature".into());
                return failed(why::STATE);
            };
            rect_strip = !g.is_guessed() && state::rect_strip(&reads);
            if rect_strip && !rect_stage_in() {
                self.shaders.refuse(name, "translation: rectangle output expansion of stage-in vertex attributes is not supported (BAREMETAL_RECT_STAGE_IN=0)".into());
                return failed(why::STATE);
            }
            // A rectangle is an instance of the strip, so nothing else can step by instance.
            if rect_strip && g.inputs().iter().any(|e| e.per_instance) {
                self.shaders.refuse(name, "a rectangle list with per-instance vertex attributes".into());
                return failed(why::STATE);
            }
            let Some((mut attributes, streams)) = g.vertex_layout(&reads) else {
                self.shaders
                    .refuse(name, "the vertex shader reads an input the layout lacks".into());
                return failed(why::STATE);
            };
            // A system value ahead of the attributes takes an attribute number: described as the
            // attribute after it, which the converter's function ignores.
            for at in state::system_gaps(&vs.dxil) {
                if let Some(next) = attributes.get(at).copied() {
                    attributes.insert(at, next);
                }
            }
            (attributes, streams)
        };
        // A guessed pipeline is made for the strides bound.
        let layout_streams = if self.draw_strides && !g.is_guessed() {
            super::vertex_stride::layout_streams(&attributes, &mut streams, rect_strip, g.open_strides)
        } else {
            Vec::new()
        };
        // Resolve colour and depth formats, reporting unknown formats as refusals.
        let (color, depth) = match (g.color_formats(), g.depth_format()) {
            (Ok(c), Ok(d)) => (c, d),
            (Err(dxgi), _) => {
                self.shaders
                    .refuse(name, format!("unknown target format {}", dxgi));
                return failed(why::STATE);
            }
            (_, Err(dxgi)) => {
                self.shaders
                    .refuse(name, format!("unknown depth format {}", dxgi));
                return failed(why::STATE);
            }
        };
        if g.samples > 1 {
            self.shaders.refuse(name, "multisampled targets".into());
            return failed(why::STATE);
        }
        let color_state = g.color_state();
        // A pixel shader with one output more than there are targets feeds target 0's second
        // blend source; the converter must be told, or Metal refuses the pipeline.
        let targets = ps.map_or_else(Vec::new, |p| state::pixel_targets(&p.dxil));
        let dual_source = state::dual_source(color.len(), &targets, &color_state);
        if env_set!("BAREMETAL_TRACE_PIPES") {
            tracing::info!(name, stencil = ?g.stencil(), depth = ?g.depth_test(), ?color_state, rect_strip, page_table = vs.memory || ps.is_some_and(|p| p.memory), "guessed pipeline state");
        }
        let ps_full = ps.map(|ps| Binding { name: name.into(), ..Binding::of(ps) });
        let mut vs_binding = Binding { name: name.into(), role: Role::of(name, &color_state), ..Binding::of(vs) };
        if let Some(p) = &ps_full {
            vs_binding.typed_buffers |= p.typed_buffers;
            vs_binding.heap_typed_buffers |= p.heap_typed_buffers;
            vs_binding.typed_buf_masks =
                super::list::combine_typed_buf_masks(vs_binding.typed_buf_masks, p.typed_buf_masks);
            vs_binding.ps_heap_access = Some(p.heap_access.clone());
            vs_binding.picks_written =
                vs_binding.picks_written.zip(p.picks_written.as_ref()).map(|(vs, ps)| [&vs[..], ps].concat());
            vs_binding.bake_buf_masks = match (vs_binding.bake_buf_masks, p.bake_buf_masks) {
                (Some(mut vm), Some(pm)) => {
                    for (v, m) in vm.iter_mut().zip(pm) {
                        *v |= m;
                    }
                    Some(vm)
                }
                _ => None,
            };
        }
        if !more.is_empty() {
            vs_binding.typed_buf_masks = None;
            vs_binding.heap_typed_buffers |= vs_binding.typed_buffers && vs_binding.heap;
            // Every pass is converted with this one layout, so without checks only where all have their own.
            if more.iter().any(|pass| baremetal_shader::emit::Notes::of(&pass.dxil).own_checks.is_none()) {
                vs_binding.fixed_reads = None;
            }
        }
        // As for compute: without the host's layout the converter makes the user-data block a
        // root CBV (a pointer), while the host writes its dwords inline, so the shader reads its
        // user data (descriptor table offsets, root constants) from address 0.
        let vs_layout = vs_binding.layout();
        let ps_layout = ps_full.as_ref().and_then(Binding::layout);
        let ps_binding = ps_full
            .filter(|b| b.memory || b.view_addresses || b.sampler_words || b.atomic_locks || b.dwords > 0 || !b.views.is_empty());
        let more_dxil: Vec<Vec<u8>> = more.iter().map(|pass| pass.dxil.to_vec()).collect();
        let desc = RenderPipelineDesc {
            vs: if mesh { &[] } else { &vs.dxil },
            mesh: mesh.then_some(MeshPipelineDesc { mesh: &vs.dxil, layout: vs_layout.as_ref(), amplification: None, amplification_layout: None, more: &more_dxil }),
            ps: ps.map(|p| &p.dxil[..]),
            vs_layout: vs_layout.as_ref(),
            ps_layout: ps_layout.as_ref(),
            attributes: &attributes,
            streams: &streams,
            color: &color,
            depth,
            depth_test: depth.and(g.depth_test()),
            cull: g.cull(),
            color_state: &color_state,
            dual_source,
            stencil: depth.and(g.stencil()),
            raster: g.raster(),
        };
        let wait = self.compile_wait;
        #[cfg(target_os = "macos")]
        let wait = {
            // Console states can leave topology unspecified until the draw. Keep a screen-like
            // vertex pass on the ordinary budget in either case.
            const UNDEFINED: u32 = 0;
            const TRIANGLE: u32 = 3;
            let screen = !mesh && !rect_strip && g.inputs().is_empty() && attributes.is_empty()
                && desc.depth_test.is_none() && desc.stencil.is_none()
                && matches!(g.topology_type, UNDEFINED | TRIANGLE);
            crate::prewarm::graphics_compile_wait(screen || g.solid_shading(), wait)
        };
        match self.host.backend.create_render_pipeline_within(&desc, wait) {
            #[cfg(target_os = "macos")]
            Ok(None) if baremetal_metal::metal::render_compile_wait_pending() => Pipe::Refused(why::PUT_OFF_COMPILE),
            Ok(None) => self.put_off(),
            Ok(Some(p)) => {
                self.shaders.pipelines += 1;
                self.shaders.mesh_split += u64::from(!more.is_empty());
                self.host.backend.name_render_pipeline(&p, name);
                Pipe::Render(Rc::new(p), Some(Rc::new(Binding {
                    ps: ps_binding.map(Rc::new),
                    rect_strip,
                    streams: layout_streams,
                    split_mesh: !more.is_empty(),
                    writes: super::host::fold_clears::writes(&desc, &targets),
                    ..vs_binding
                })))
            }
            Err(e) => {
                #[cfg(all(test, target_os = "macos"))]
                let e = FAULT.get().map_or(e, str::to_owned);
                #[cfg(target_os = "macos")]
                self.compile_failed(name, &e);
                self.shaders.refuse(name, format!("conversion: {e}"));
                #[cfg(target_os = "macos")]
                if mesh && (baremetal_metal::is_compiler_crash(&e) || e.contains(baremetal_metal::gfx::CRASHED_EARLIER)) {
                    return Pipe::MeshRefused(MeshRefusal::Crashed);
                }
                failed(why::CONVERSION)
            }
        }
    }

    /// Refuse before converting any stages of an over-limit mesh pipeline.
    pub(crate) fn refuse_mesh(&mut self, shader: &HostShader, name: &str) -> bool {
        if shader.stage == baremetal_shader::HwStage::Ms
            && refuse_over_limit_mesh()
            && let Some(bytes) = metal_mesh_bytes(&shader.dxil)
            && bytes > baremetal_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            // What is left after `translate_fitted`: outputs too large for its passes, the
            // fitting switched off, or a guessed pipeline's mesh-style vertex program.
            self.shaders.refuse(name, format!(
                "mesh outputs {bytes} bytes exceed Metal's 32,768-byte limit{} (BAREMETAL_MESH_OVER_LIMIT=1 bypasses this guard)",
                if mesh_fit() { "" } else { " and BAREMETAL_MESH_FIT=0 leaves them as they are" }
            ));
            return true;
        }
        false
    }

    /// A translation that failed, counted.
    pub fn refused_translation(&mut self, name: &str, reason: String) {
        self.shaders.refuse(name, format!("translation: {reason}"));
    }

    /// A pipeline compile that ended in `error`: if Metal's compiler died on it rather than
    /// refusing a shader the host cannot run, the frame spends the rest of its pipeline budget
    /// (`glue::compile_failed`), so the frame's other new pipelines are put off instead of each
    /// waiting about a second for a compiler that crashes (issue #181).
    #[cfg(target_os = "macos")]
    pub(crate) fn compile_failed(&mut self, name: &str, error: &str) {
        super::glue::compile_failed(name, error);
    }
}

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    /// What Metal says, for a test, of each render pipeline that this thread makes and that fails.
    pub(crate) static FAULT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod builder_tests {
    use super::*;
    use baremetal_core::switches::BVH_BUILDER;
    use std::ffi::OsStr;

    #[test]
    fn builder_switch_is_off_unless_a_non_zero_number() {
        assert!(!BVH_BUILDER.on_for(None));
        for value in ["", "0", "00", "true", "yes"] {
            assert!(!BVH_BUILDER.on_for(Some(OsStr::new(value))), "{value:?}");
        }
        for value in ["1", "01", "1 ", " 1", "2"] {
            assert!(BVH_BUILDER.on_for(Some(OsStr::new(value))), "{value:?}");
        }
    }

    #[test]
    fn the_paired_retry_is_on_unless_switched_off_with_0() {
        assert!(paired_waves(None));
        for value in ["1", "", "true", "01", " 1"] {
            assert!(paired_waves(Some(value)), "{value:?}");
        }
        for value in ["0", " 0", "0 "] {
            assert!(!paired_waves(Some(value)), "{value:?}");
        }
    }

    // Run this in separate processes with the variable absent and set to 1. No process-wide
    // environment mutation races the prewarm workers or other tests.
    #[test]
    fn builder_switch_and_traversal_options_agree() {
        let runs = BVH_BUILDER.on_for(BVH_BUILDER.var_os().as_deref());
        assert_eq!(builder_runs(), runs);
        assert_eq!(options().bvh_no_hit, !runs);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn ray_queries_are_for_the_programs_named() {
        use super::named_programs;
        assert_eq!((named_programs("0"), named_programs(""), named_programs(" , ")), (None, None, None));
        assert_eq!(named_programs("1"), Some(vec![]));
        assert_eq!(named_programs("17829AC7, f22a76fc"), Some(vec!["17829ac7".to_string(), "f22a76fc".into()]));
    }

    /// Past 256 reasons the detail stops growing but the total stays exact (#17).
    #[test]
    fn refusals_past_the_detail_cap_are_counted() {
        let mut stats = super::ShaderStats::default();
        for i in 0..300 {
            stats.refuse("pixel aa", format!("reason {i}"));
        }
        stats.refuse("pixel aa", "reason 0".into());
        assert_eq!(stats.refused.len(), 256);
        assert_eq!(stats.refused_past_cap, 44);
        assert_eq!(stats.refusals(), 301);
    }

    #[test]
    fn options_enables_sampler_words_and_layout_places_t3_between_view_addresses_and_locks() {
        use baremetal_backend::backend::RootParam;
        use baremetal_shader::emit::{MEMORY_SPACE, SAMPLER_WORDS_REG, VIEW_WRITES};

        assert!(super::options().sampler_words);
        let b = super::Binding {
            memory: true,
            view_addresses: true,
            sampler_words: true,
            atomic_locks: true,
            ..super::Binding::default()
        };
        let layout = b.layout().expect("layout");
        assert_eq!(
            layout.params,
            vec![
                RootParam::Srv { register: 0, space: MEMORY_SPACE },
                RootParam::Srv { register: 1, space: MEMORY_SPACE },
                RootParam::Srv { register: SAMPLER_WORDS_REG, space: MEMORY_SPACE },
                RootParam::Uav { register: VIEW_WRITES, space: MEMORY_SPACE },
            ]
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod sampler_words_gpu_tests {
    use super::*;
    use crate::native::host::NativeHost;
    use crate::native::list::NativeList;
    use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_metal::mem::Alias;
    use baremetal_metal::metal::Metal;
    use std::sync::Arc;

    fn run(h: &NativeHost<Metal>, lists: &[&NativeList<Metal>]) {
        let q = h.backend.create_queue().unwrap();
        let f = h.backend.create_fence(0).unwrap();
        h.execute(&q, lists, &[], &[(&f, 1)]).unwrap();
        assert!(h.backend.wait(&f, 1, 10_000), "GPU did not finish");
    }

    fn title() -> Option<Title<Metal>> {
        if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
            && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
        {
            baremetal_metal::msc::skip_or_fail("Metal Shader Converter not installed");
            return None;
        }
        Some(Title::new(Metal::for_shader_test()?, Arc::new(PoolTable::default())))
    }

    /// Compute shader that loads a sampler's four console words (`s[24:27]`) from slot 3
    /// (byte offset `0x30`) of the sampler heap (`s7`) and writes all four dwords directly
    /// to a raw buffer UAV (`s[8:11]`), triggering Retry 7 (`sampler_words == true`, `t3, space 2`).
    fn sampler_words_slot3_container() -> Vec<u8> {
        let code: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (raw UAV from table 0)
            0xBE8C_0306, // s_mov_b32 s12, s6 (resource heap)
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF40C_0406,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[12:13], 0
            0xBE8E_0307, // s_mov_b32 s14, s7 (sampler heap)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xF408_0607,
            0xFA00_0030, // s_load_dwordx4 s[24:27], s[14:15], 0x30 (sampler slot 3)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E0C_0280, // v_mov_b32 v6, 0
            0x7E3C_0500, // v_readfirstlane_b32 s30, v0
            0xBF06_801E, // s_cmp_eq_u32 s30, 0
            0xBF85_0002, // s_cbranch_scc1 SKIP (lane 0 has v0 == 0; skips sample at runtime)
            0xF09C_0F08,
            0x00C4_0600, // image_sample_lz v[6:9], v[0:1], s[16:23], s[24:27]
            // SKIP: write all four sampler dwords to UAV offsets 0..16.
            0x7E04_0218, // v_mov_b32 v2, s24
            0x7E06_0219, // v_mov_b32 v3, s25
            0x7E08_021A, // v_mov_b32 v4, s26
            0x7E0A_021B, // v_mov_b32 v5, s27
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0 offset:0
            0xE070_0004,
            0x8002_0300, // buffer_store_dword v3, off, s[8:11], 0 offset:4
            0xE070_0008,
            0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0 offset:8
            0xE070_000C,
            0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:12
            0xBF81_0000, // s_endpgm
        ];
        let mut uav = [0u8; 32];
        uav[0] = 0x41;
        uav[4..6].copy_from_slice(&[3, 3]);
        uav[16] = 1;
        uav[20..23].copy_from_slice(&[4, 4, 0]);
        crate::pipeline::test_compute_container(code, &[uav], 8)
    }

    #[test]
    fn a_compute_shader_reads_sampler_words_from_t3_space2_on_metal() {
        let container = sampler_words_slot3_container();
        let cs = translate(&container).expect("sampler-words compute shader translates");
        assert!(cs.sampler_words, "expected Retry 7 sampler_words flag");
        let binding = Binding::of(&cs);
        assert!(binding.sampler_words);
        let Some(mut t) = title() else { return };

        // Map one 64 KiB pool at a test title VA for the output UAV buffer.
        const VA: u64 = 0x18_0000_0000;
        const PAGE: usize = 0x1_0000;
        let mem = Alias::new(PAGE).unwrap();
        let pool = PoolInfo { id: 77, base: mem.primary as usize, len: PAGE, memory_entry: None };
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(VA as usize, PAGE, &pool, 0);
        let read_out = || -> [u32; 4] {
            // SAFETY: reads 4 dwords from our live mapped `mem` after GPU completion.
            unsafe {
                let s = std::slice::from_raw_parts(mem.primary.cast::<u32>(), 4);
                [s[0], s[1], s[2], s[3]]
            }
        };

        // Resource heap (16 entries) holding the output UAV at entry 2.
        let res_records = vec![0u8; 16 * 32];
        let res_start = res_records.as_ptr() as u64;
        let res_heap = t.host.heap(HeapKind::Resource, res_start, 16).unwrap();

        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        (view[1], view[4], view[8]) = (1, 64, 1);
        [view[10], view[11]] = [VA as u32, (VA >> 32) as u32];
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, res_start + 64);
        assert!(t.host.mirror(res_start + 64).unwrap());

        // Sampler heap (16 entries, 16-byte stride per sampler slot): write a console sampler
        // (`CreateSamplerX`) at slot 3.
        let samp_records = vec![0u8; 16 * 16];
        let samp_start = samp_records.as_ptr() as u64;
        let samp_heap = t.host.heap(HeapKind::Sampler, samp_start, 16).unwrap();
        let slot3 = samp_start + 3 * 16;

        let mut cw = [0u32; 27];
        cw[1] = 0; // mag point
        cw[2] = 0; // min point
        cw[3] = 1; // mip point
        cw[5] = 0; // mode plain
        cw[6..9].copy_from_slice(&[1, 2, 3]);
        cw[9] = 1.0f32.to_bits();
        cw[10] = 5.25f32.to_bits();
        cw[11] = 0.5f32.to_bits();
        cw[13] = 1;
        cw[16] = 4;
        cw[17..21].copy_from_slice(&[1.0f32; 4].map(f32::to_bits));
        let want_console = crate::sampler::encode_gfx10_words(&crate::sampler::console_fields(&cw));
        crate::descriptor::create_sampler_x(std::ptr::null_mut(), &cw, slot3);

        let Pipe::Compute(pso) = t.compute_pipe(&cs, "sampler words") else {
            panic!("compute_pipe failed: {:?}", t.shaders);
        };
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);

        let dispatch = |t: &Title<Metal>, sh: Option<&Rc<super::super::list::NativeHeap<Metal>>>| {
            // Seed sentinel words so we know the shader actually wrote fresh data.
            // SAFETY: inside `mem`'s mapped page before GPU dispatch.
            unsafe {
                std::slice::from_raw_parts_mut(mem.primary.cast::<u32>(), 4).fill(0xDEAD_BEEF);
            }
            let mut l = NativeList::default();
            l.set_heaps(Some(&res_heap), sh);
            l.set_compute_pipeline(&pso);
            l.set_compute_root_table(0, &res_heap, 2);
            l.dispatch(1, 1, 1).unwrap();
            run(&t.host, &[&l]);
            read_out()
        };

        // 1. Initial lazy populate via `each_view` reads the console sampler at slot 3.
        assert_eq!(dispatch(&t, Some(&samp_heap)), want_console);

        // 2. Updating slot 3 to a D3D12 anisotropic sampler and mirroring updates `t3, space 2`.
        let mut dw = [0u32; 13];
        dw[0] = 0x55; // D3D12_FILTER_ANISOTROPIC
        dw[1..4].copy_from_slice(&[4, 5, 3]);
        dw[4] = (-2.0f32).to_bits();
        dw[5] = 8;
        dw[6] = 4;
        dw[7..11].copy_from_slice(&[1.0f32; 4].map(f32::to_bits));
        dw[11] = 0.0f32.to_bits();
        dw[12] = f32::MAX.to_bits();
        let want_d3d = crate::sampler::encode_gfx10_words(&crate::sampler::d3d12_fields(&dw));
        crate::descriptor::create_sampler(std::ptr::null_mut(), &dw, slot3);
        assert!(t.host.mirror(slot3).unwrap());
        assert_eq!(dispatch(&t, Some(&samp_heap)), want_d3d);

        // 3. Replaying the cached console sampler record via `mirror_cache::cached_mirror`
        //    must also update `heap.sampler_words`.
        let slot4 = samp_start + 4 * 16;
        crate::descriptor::create_sampler_x(std::ptr::null_mut(), &cw, slot4);
        assert!(t.host.mirror(slot4).unwrap());
        let rec4 = super::super::host::record_at(slot4);
        // SAFETY: `slot3` lies inside our live `samp_records` buffer.
        unsafe { std::ptr::copy_nonoverlapping(rec4.as_ptr(), slot3 as *mut u8, 12); }
        assert!(t.host.mirror(slot3).unwrap());
        assert_eq!(dispatch(&t, Some(&samp_heap)), want_console);

        // 4. Dispatching with no bound sampler heap (`heaps.1 == None`) binds the shared zeroed
        //    32 KiB fallback buffer and reads `[0, 0, 0, 0]`.
        assert_eq!(dispatch(&t, None), [0, 0, 0, 0]);

        drop((res_records, samp_records, mem));
    }
}

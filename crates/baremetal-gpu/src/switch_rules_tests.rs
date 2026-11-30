//! The GPU host's switches: each switch this crate reads with `Switch::on` follows the one on/off rule of the
//! registry (#513): `1`, `true` or `on` is on, `0`, `false` or `off` is off, unset is the default.

use std::ffi::OsStr;

use baremetal_core::switches::{self as switches, Kind, Switch};

/// The switches this crate reads with `on()` or `switch_on!`.
const READ_WITH_ON: &[Switch] = &[
    switches::BUFFER_FAST,
    switches::BVH_BUILDER,
    switches::COLD_HEAP_EVICT,
    switches::CONSOLE_COMPUTE,
    switches::CONSOLE_PIPELINES,
    switches::COVERED_CLEAR,
    switches::DEBUG_FILL_INPUT,
    switches::DEBUG_NO_DEPTH,
    switches::DEBUG_NO_DEPTH_ATTACH,
    switches::DEBUG_ONLY_INDEXED,
    switches::DENSE_ENTRIES,
    switches::DEPTH_TWINS,
    switches::DUMP_ALL_SHADERS,
    switches::DUMP_DESC,
    switches::DUMP_STATE,
    switches::FOLLOW_CHANGED,
    switches::FOLLOW_POOL_VIEWS,
    switches::GFX_PAGE_TABLE,
    switches::GUESS_BLEND_ONLY,
    switches::GUESS_GRAPHICS,
    switches::LIST_BINDS_LOCAL,
    switches::LIST_LOCAL,
    switches::MAGENTA,
    switches::MESH_FIT,
    switches::MESH_OVER_LIMIT,
    switches::MIRROR_BATCH,
    switches::MIRROR_CACHE,
    switches::MIRROR_DEFER,
    switches::NAMES_SKIP_PROTECTED,
    switches::NO_COMM_WAVES,
    switches::NO_CONSOLE_FLOW,
    switches::NO_CPU_WARN,
    switches::NO_IF_CONVERT,
    switches::NO_SHADER_CACHE,
    switches::NO_SHADER_PREWARM,
    switches::NO_SYNC_LOOPS,
    switches::PAIRED_WAVES,
    switches::PASS_TIMING_BY_PROGRAM,
    switches::PLACED_AGAIN,
    switches::PROBES_ASYNC,
    switches::RECORD_LOADS,
    switches::RECT_STAGE_IN,
    switches::SCAN_TARGETS,
    switches::SKIP_DRAWS_ALTERNATE,
    switches::SUBMIT_TIMING,
    switches::TIMER_IDLE,
    switches::TIMER_NONBLOCK,
    switches::TRACE_BIND,
    switches::TRACE_DISPATCH_FLAGS,
    switches::TRACE_FLOW_DRAWS,
    switches::TRACE_FORMATS,
    switches::TRACE_FREED,
    switches::TRACE_GPU_FAILS,
    switches::TRACE_HOLD,
    switches::TRACE_KIT,
    switches::TRACE_MESH_COUNTS,
    switches::TRACE_PASSES_DUMP_EACH,
    switches::TRACE_PASSES_KEY,
    switches::TRACE_PIPES,
    switches::TRACE_RECORD_WRITERS,
    switches::TRACE_RECTS,
    switches::TRACE_ROOT_SIGNATURES,
    switches::TRACE_SHADER_CACHE,
    switches::TRACE_SILENT,
    switches::TRACE_STREAM,
    switches::TRACE_TARGETS,
    switches::TRACE_TEXTURE_SYNC,
    switches::TRACE_TITLE_LOCK,
    switches::TRACE_TWIN,
    switches::TRACE_UNMAPPED_LEVELS,
    switches::TRACE_WARM_FAILS,
    switches::TRACE_WATCH,
    switches::TRACE_WRITES,
    switches::TRACE_XMEM_PROTECT,
];

#[test]
fn switches_read_with_on_follow_the_one_rule() {
    for s in READ_WITH_ON {
        let on = |v: &str| s.on_for(Some(OsStr::new(v)));
        if s.kind == Kind::Bool {
            assert!(on("1") && on("true") && on("on"), "{}", s.name);
            assert!(!on("0") && !on("false") && !on("off"), "{}", s.name);
            assert_eq!(s.on_for(None), s.default == "on", "{}", s.name);
            assert_eq!(
                on(""),
                s.default == "on",
                "{}: empty is the default",
                s.name
            );
        } else {
            // A value switch read with on() is on when set, whatever the value.
            assert!(on("0") && !s.on_for(None), "{}", s.name);
        }
    }
}

/// The switches `native::shaders::options` reads change what the translator makes, so the
/// translation cache must key on them (`baremetal_shader::emit::translation_switches`).
#[test]
fn the_options_switches_are_translation_switches() {
    for s in [
        switches::BVH_BUILDER,
        switches::NO_IF_CONVERT,
        switches::NO_SYNC_LOOPS,
        switches::NO_COMM_WAVES,
        switches::PAIRED_WAVES,
        switches::ATOMIC_LOCKS,
        switches::BARRIER_FENCE,
    ] {
        assert!(s.translation, "{} is not marked translation", s.name);
    }
}

use std::sync::OnceLock;

use baremetal_formats::texture::{Dimension, Swizzle};

use super::{PoolTable, TextureInfo, count_unmapped_leading_mips};

pub(super) fn candidate(info: &TextureInfo, pools: &PoolTable) -> usize {
    // Linear volumes store the mip chain separately in each depth slice.
    let layout = &info.layout;
    if layout.desc.swizzle != Swizzle::LINEAR
        || layout.desc.dimension != Dimension::Tex3d
        || (layout.desc.width, layout.desc.height, layout.desc.depth)
            != (info.width, info.height, info.depth_or_layers)
        || layout.size > info.size as u64
    {
        return 0;
    }
    let generation = pools.generation();
    let levels = count_unmapped_leading_mips(info, pools);
    if generation == pools.generation() {
        levels
    } else {
        0
    }
}

pub(super) fn leading_mips(info: &TextureInfo, pools: &PoolTable) -> usize {
    #[derive(Clone, Copy)]
    enum Mode {
        Off,
        On,
        Check,
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    match MODE.get_or_init(|| {
        match baremetal_core::switches::TEXTURE_VOLUME_MIPS
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    }) {
        Mode::Off => 0,
        Mode::On => candidate(info, pools),
        Mode::Check => {
            let levels = candidate(info, pools);
            if levels > 0 {
                tracing::info!(
                    levels,
                    width = info.width,
                    height = info.height,
                    depth = info.depth_or_layers,
                    "volume mips: leading levels eligible for deferred allocation"
                );
            }
            0
        }
    }
}

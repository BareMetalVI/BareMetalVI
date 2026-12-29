//! `BAREMETAL_HAND_SHADERS=<folder>`: compute programs written by hand in Metal, `<hash>.metal`, that run in place of the
//! title's translated ones. The folder is the user's own: a file made from the title's code is never part of this tree.
//!
//! A hand-written program reads its arguments where Apple's converter puts them (the resource heap in buffer 0, the argument
//! buffer in buffer 2). So it says for which root parameters it was written, in a line `// params: ` with
//! [`params`]' text; for others the translated program runs, and the log says so. It has no second form and is not split.

use baremetal_backend::backend::RootLayout;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

fn sources() -> &'static HashMap<String, String> {
    static SOURCES: OnceLock<HashMap<String, String>> = OnceLock::new();
    SOURCES.get_or_init(|| {
        let Ok(folder) = baremetal_core::switches::HAND_SHADERS.var() else { return HashMap::new() };
        let found = read(Path::new(&folder));
        tracing::info!("{} compute programs written by hand in {folder} (BAREMETAL_HAND_SHADERS)", found.len());
        found
    })
}

/// The programs of `folder` by the title's name for them.
fn read(folder: &Path) -> HashMap<String, String> {
    let files = std::fs::read_dir(folder).map(|d| d.flatten().map(|f| f.path()).collect::<Vec<_>>());
    let files = files.unwrap_or_else(|e| {
        tracing::warn!("BAREMETAL_HAND_SHADERS: {}: {e}", folder.display());
        Vec::new()
    });
    let named = files.iter().filter(|f| f.extension().is_some_and(|e| e == "metal"));
    named.filter_map(|f| Some((format!("compute {}", f.file_stem()?.to_str()?), with_headers(folder, &std::fs::read_to_string(f).ok()?)))).collect()
}

/// `source` with the folder's own headers put where it includes them: Metal compiles text, and sees no folder.
fn with_headers(folder: &Path, source: &str) -> String {
    let header = |l: &str| {
        let name = l.strip_prefix("#include \"")?.strip_suffix('"')?;
        let file = folder.join(Path::new(name).file_name()?);
        Some(with_headers(folder, &std::fs::read_to_string(file).ok()?).trim_end_matches('\n').to_string())
    };
    source.lines().map(|l| header(l).unwrap_or_else(|| l.to_string()) + "\n").collect()
}

/// Whether compute program `name` is one written by hand.
pub(super) fn has(name: &str) -> bool {
    sources().contains_key(name)
}

/// The root parameters of `layout`, as a hand-written program names them.
pub fn params(layout: Option<&RootLayout>) -> String {
    layout.map_or("none".into(), |l| format!("{:?}", l.params))
}

/// What compute program `name` is compiled from: the hand-written Metal if there is one for `layout`, else `dxil`.
pub(super) fn code<'a>(name: &str, dxil: &'a [u8], layout: Option<&RootLayout>) -> Cow<'a, [u8]> {
    match sources().get(name).map(|source| (source, fits(source, layout))) {
        None => Cow::Borrowed(dxil),
        Some((source, true)) => {
            tracing::info!("{name} is the one written by hand");
            Cow::Owned(source.clone().into_bytes())
        }
        Some((_, false)) => {
            tracing::warn!("{name}: the one written by hand is for other parameters than {}", params(layout));
            Cow::Borrowed(dxil)
        }
    }
}

fn fits(source: &str, layout: Option<&RootLayout>) -> bool {
    source.lines().find_map(|l| l.strip_prefix("// params: ")).is_some_and(|p| p.trim() == params(layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_runs_only_for_the_parameters_it_names() {
        let layout = RootLayout::default();
        assert!(fits("// about\n// params: []\nkernel", Some(&layout)));
        assert!(!fits("// params: []", None));
        assert!(!fits("kernel", Some(&layout)));
    }

    #[test]
    fn a_folder_gives_its_metal_files_by_program() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("00ff.metal"), "#include \"kit.h\"\na").unwrap();
        std::fs::write(folder.path().join("kit.h"), "#include \"base.h\"\nk\n").unwrap();
        std::fs::write(folder.path().join("base.h"), "b\n").unwrap();
        std::fs::write(folder.path().join("notes.txt"), "b").unwrap();
        assert_eq!(read(folder.path()), HashMap::from([("compute 00ff".to_string(), "b\nk\na\n".to_string())]));
        assert!(read(&folder.path().join("gone")).is_empty());
    }
}

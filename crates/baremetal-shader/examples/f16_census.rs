//! Counts the 16-bit instructions of shader containers by mnemonic, for choosing which
//! lowerings `BAREMETAL_NATIVE_F16` should take next (#745). Counts only: no instruction text,
//! operands or code is printed.
//! `cargo run --release -p baremetal-shader --example f16_census -- <folder> [--list FILE] [--top N] [NAME...]`
//! prints, per mnemonic that names a 16-bit form, its instruction count and the number of
//! programs using it; then the `--top` programs (default 12) by 16-bit instructions. The folder
//! holds game data: keep it outside the repo.

use std::collections::BTreeMap;

fn is_sixteen(m: &str) -> bool {
    [
        "_f16",
        "_i16",
        "_u16",
        "_pk_",
        "_pk",
        "_b16",
        "cvt_f16",
        "_f16_",
        "fract_f16",
    ]
    .iter()
    .any(|s| m.contains(s))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .expect("usage: f16_census <folder> [--list FILE] [--top N] [NAME...]");
    let (mut list, mut top, mut names) = (None, 12usize, Vec::<String>::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--list" => list = args.next(),
            "--top" => top = args.next().and_then(|v| v.parse().ok()).unwrap_or(12),
            other => names.push(other.to_owned()),
        }
    }
    if let Some(l) = list {
        names.extend(
            std::fs::read_to_string(l)
                .expect("list")
                .lines()
                .map(str::to_owned),
        );
    }
    let mut by_mnemonic: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut per_program: Vec<(u64, u64, String)> = Vec::new();
    let (mut programs, mut with16, mut total) = (0u64, 0u64, 0u64);
    for name in &names {
        let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join(name)) else {
            continue;
        };
        let Ok(c) = baremetal_shader::Container::parse(&bytes) else {
            continue;
        };
        // A graphics container keeps its programs in the DXIL part; a compute container's
        // program is an FSPX block in the ACCC part (its code is not patched).
        let (progs, patched) = if let Some(dxil) = c.part(baremetal_shader::FourCC::DXIL) {
            (baremetal_shader::native_programs(dxil.data), true)
        } else if let Some(accc) = c
            .part(baremetal_shader::FourCC::ACCC)
            .filter(|a| a.data.starts_with(b"FSPX"))
        {
            (baremetal_shader::native_programs(accc.data), false)
        } else {
            continue;
        };
        let Ok(progs) = progs else { continue };
        for p in progs {
            let code = if patched {
                p.patched_code()
            } else {
                p.code.clone()
            };
            let Ok(list) = baremetal_shader::gfx10::decode(&code) else {
                continue;
            };
            programs += 1;
            let mut seen = BTreeMap::<String, u64>::new();
            let mut n16 = 0u64;
            for i in &list {
                total += 1;
                let text = i.text(p.wave64);
                let m = text.split_whitespace().next().unwrap_or("");
                if is_sixteen(m) {
                    *seen.entry(m.to_owned()).or_default() += 1;
                    n16 += 1;
                }
            }
            if n16 > 0 {
                with16 += 1;
                per_program.push((n16, list.len() as u64, name.clone()));
            }
            for (m, k) in seen {
                let e = by_mnemonic.entry(m).or_default();
                e.0 += k;
                e.1 += 1;
            }
        }
    }
    println!("{programs} programs, {with16} with 16-bit instructions, {total} instructions in all");
    let mut rows: Vec<_> = by_mnemonic.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1.0));
    println!("{:<28} {:>10} {:>9}", "mnemonic", "count", "programs");
    for (m, (k, p)) in rows {
        println!("{m:<28} {k:>10} {p:>9}");
    }
    per_program.sort_by_key(|r| std::cmp::Reverse(r.0));
    println!("\ntop programs by 16-bit instructions: name, 16-bit, all");
    for (n, all, name) in per_program.into_iter().take(top) {
        println!("{name} {n} {all}");
    }
}
